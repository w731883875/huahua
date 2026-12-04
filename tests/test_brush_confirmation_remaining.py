"""Nov 29 failures: retained card OCR plus explicitly synthetic UI transitions."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from huahua_assistant.brush_recording import (
    BrushEvidenceService, EvidenceStore, choice_at_time, match_card, read_card,
)
from huahua_assistant.game_log import GameLogEvent
from huahua_assistant.models import Rect
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.run_recorder import AutomaticRunRecorder


FIXTURE = Path(__file__).parent/'fixtures/brush_confirmation_remaining'


class RemainingConfirmationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = EvidenceStore(temporary.name)
        self.service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        self.tracker = self.service.tracker
        self.saved = json.loads((FIXTURE/'sequence.json').read_text(encoding='utf8'))
        self.rechecks = json.loads((FIXTURE/'ocr_recheck.json').read_text(encoding='utf8'))
        self.session = self.saved['records'][0]['session']
        self.service.session = self.session
        self.geometry = (1, 0, 0, 1922, 1030)
        self.board = Rect(50, 200, 600, 600)
        self.frame = np.full((1030, 1922, 3), 45, np.uint8)
        # Deliberately distinct tiles: a shifted crop fails the measured check.
        colors = np.random.default_rng(6).integers(20, 230, (6, 6, 3), dtype=np.uint8)
        self.frame[200:800, 50:650] = cv2.resize(colors, (600, 600), interpolation=cv2.INTER_NEAREST)

    def offer(self, number, *, reread=True, first_seen=None):
        self.record = self.saved['records'][number]
        for sample_index, sample in enumerate(self.record['samples']):
            self.cards = [cv2.imdecode(np.fromfile(str(FIXTURE/name), np.uint8), 1) for name in sample['images']]
            self.rects = tuple(Rect(1048, 420+i*140, c.shape[1], c.shape[0]) for i,c in enumerate(self.cards))
            key, _ = self.tracker.observe(self.cards, self.rects, None, geometry=self.geometry,
                                          session=self.session, ts=sample['captured_at'])
            if reread:
                cards = []
                for slot in (0, 1):
                    check = next(r for r in self.rechecks if (r['offer'],r['sample'],r['slot']) == (number,sample_index,slot))
                    # Native OCR was separately run on these exact retained crops.
                    with patch('huahua_assistant.brush_recording.windows_ocr.recognize_chinese_lines', side_effect=check['attempts']):
                        result, _ = read_card(self.cards[slot])
                    cards.append(result)
                self.tracker.reading(key, cards)
            else:
                self.tracker.reading(key, self.record['cards'])
        self.key = key
        at = self.record['selection_at']
        first = at-.15 if first_seen is None else first_seen
        # Selection frames weren't retained; their contents are not claimed real.
        with patch('huahua_assistant.brush_recording.selected_card', return_value=1):
            for ts in (first, at, self.record['visual_selection']['ts']):
                self.tracker.observe(self.cards, self.rects, None, geometry=self.geometry, session=self.session, ts=ts)
        self.tracker.observe_board(self.frame, self.board, self.geometry, self.tracker.last_seen)
        return key

    def event(self, *, ts=None):
        saved = self.record.get('game_log_confirmation')
        if saved:
            event_time, received = saved['ts'], saved['received_at']
        else:
            candidates = [(datetime.fromisoformat(e['game_time']).timestamp(),e) for e in self.saved['events']]
            event_time, event = min(candidates, key=lambda p:abs(p[0]-self.record['closed_at']))
            received = event['received_at']
        event_time = event_time if ts is None else ts
        event = GameLogEvent('S8_HZXY_DrawPaper_Brushwork_Click', 'brush_click', 0,
                             datetime.fromtimestamp(event_time).astimezone())
        with patch('huahua_assistant.brush_recording.time.time', return_value=received):
            self.service.game_events([event])
        return event_time

    def absent(self, *, board=None, frame=None, offset=0):
        board = self.board if board is None else board
        frame = self.frame if frame is None else frame
        with patch('huahua_assistant.brush_recording.detect_backpack', return_value=None):
            for ts in (self.record['closed_at']+offset, self.record['closed_at']+offset+.4):
                self.service._accept_sample(frame, None, self.geometry, ts, self.session, [], board=board)

    def test_three_global_cards_resolve_from_recorded_native_ocr(self):
        for number, expected in ((0, 2015), (2, 2014), (3, 2015)):
            with self.subTest(number=number):
                key = self.offer(number)
                self.assertEqual(self.tracker.records[key]['cards'][1]['brush_effect_id'], expected)
                self.event()
                self.absent()
                self.assertEqual(self.store.records()[key]['brush_effect_id'], expected)

    def test_missing_global_word_still_cannot_be_guessed_by_matcher(self):
        for number in (0, 2, 3):
            for sample in self.saved['records'][number]['samples']:
                for attempt in sample['ocr_lines'][1]:
                    self.assertIsNone(match_card(attempt)['name'])

    def test_confirmation_between_two_highlight_frames_is_accepted(self):
        key = self.offer(2)
        event_time = self.event()
        self.assertAlmostEqual(self.record['selection_at']-event_time, .0091268, places=5)
        self.assertIsNone(choice_at_time(self.tracker.records[key],event_time)['selected_index'])
        self.absent()
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 2014)

    def test_event_before_first_highlight_is_rejected(self):
        key = self.offer(2)
        self.event(ts=self.tracker.records[key]['visual_selection']['first_seen']-.2)
        self.absent()
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_continuous_highlight_validation_can_span_more_than_half_second(self):
        key = self.offer(2, first_seen=self.saved['records'][2]['selection_at']-.6)
        self.event()
        self.absent()
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 2014)

    def test_reselection_after_event_still_rejects_confirmation(self):
        key = self.offer(2)
        self.event()
        self.tracker.records[key]['selection_at'] += .1
        self.absent()
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_shifted_locator_compares_same_screen_region(self):
        key = self.offer(1)
        self.event()
        self.absent(board=Rect(150, 200, 600, 600))
        result = self.store.records()[key]
        self.assertEqual(result['status'], 'confirmed')
        self.assertEqual(result['brush_effect_ids'], [2004])
        self.assertLess(result['transition_evidence']['measured_cells'], 28)
        self.assertEqual(result['transition_evidence']['reference_cells'], 36)

    def test_changed_board_is_still_rejected_with_counts_and_rects(self):
        key = self.offer(1)
        self.event()
        self.absent(frame=np.full_like(self.frame, 250), board=Rect(150,200,600,600))
        record = self.store.records()[key]
        self.assertIsNone(record['selected'])
        check = record['confirmation_checks']['game_log']
        self.assertEqual(check['reason'], 'board_changed_or_unread')
        self.assertLess(check['matching_board_cells'], 28)
        self.assertEqual(check['reference_rect'], [50,200,600,600])

    def test_faraway_board_cannot_use_old_screen_region(self):
        key = self.offer(1)
        self.event()
        self.absent(board=Rect(700,200,600,600))
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_focus_gap_cannot_use_fixed_region(self):
        key = self.offer(1)
        self.event()
        self.tracker.suspend(self.record['closed_at']-.01)
        self.absent(board=Rect(150,200,600,600))
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_unread_choice_preserves_accepted_confirmation_until_ocr_arrives(self):
        key = self.offer(0, reread=False)
        self.event()
        self.absent()
        before = self.store.records()[key]
        self.assertEqual(before['status'], 'unread')
        self.absent(offset=6)
        after = self.store.records()[key]
        self.assertEqual(after['confirmation_checks']['game_log'],before['confirmation_checks']['game_log'])
        read = next(r for r in self.rechecks if (r['offer'],r['sample'],r['slot']) == (0,0,1))
        self.tracker.reading(key,[self.record['cards'][0],read['result']])
        self.assertEqual(self.store.records()[key]['brush_effect_id'],2015)

    def test_all_four_choices_write_final_ids_once_to_main_log(self):
        recorder = AutomaticRunRecorder(path=None,external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = self.session
        for number in range(4):
            self.offer(number)
            self.event()
            self.absent(board=Rect(150,200,600,600) if number==1 else None)
            recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        self.assertEqual([e['event'] for e in recorder._events], ['brush_choice_confirmed']*4)
        self.assertEqual([e['payload']['brush_effect_ids'] for e in recorder._events], [[2015],[2004],[2014],[2015]])

    def test_id_only_keeps_final_id_without_new_images(self):
        with patch.object(EvidenceStore,'audit',return_value={'eligible':True}):
            self.store = EvidenceStore(self.store.root/'ids',mode='id_only')
        self.service.store = self.tracker.store = self.store
        key = self.offer(2)
        self.event()
        self.absent()
        r=self.store.records()[key]
        self.assertEqual(r['brush_effect_id'],2014)
        self.assertNotIn('selected',r)
        self.assertEqual(r['samples'],[])
        self.assertFalse((self.store.root/'images').exists())


if __name__ == '__main__':
    unittest.main()
