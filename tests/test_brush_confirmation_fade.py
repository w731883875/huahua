"""Replay the 00:04 real card disappearance; board pixels are synthetic."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from huahua_assistant.brush_recording import (
    BrushEvidenceService, EvidenceStore, match_card, read_card, choice_at_time,
)
from huahua_assistant.game_log import GameLogEvent
from huahua_assistant.models import Rect
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.run_recorder import AutomaticRunRecorder


FIXTURE = Path(__file__).parent / 'fixtures/brush_confirmation_fade'


class ConfirmationFadeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = EvidenceStore(temporary.name)
        self.service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        self.tracker = self.service.tracker
        self.fixture = json.loads((FIXTURE/'sequence.json').read_text(encoding='utf8'))
        self.saved = self.fixture['records']
        self.session = self.saved[0]['session']
        self.service.session = self.session
        self.scale = 1.

    def capture(self, sample):
        frame = np.full((1030, 1922, 3), 90, np.uint8)
        rects = []
        for i, name in enumerate(sample['images']):
            card = cv2.imdecode(np.fromfile(str(FIXTURE/name), np.uint8), 1)
            rect = Rect(1048, 420+i*140, card.shape[1], card.shape[0])
            frame[rect.y:rect.bottom, rect.x:rect.right] = card
            rects.append(rect)
        scale_rect = lambda r: Rect(*(round(x*self.scale) for x in (r.x, r.y, r.w, r.h)))
        if self.scale != 1:
            frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
        board = scale_rect(Rect(20, 200, 600, 600))
        self.geometry = (1, 0, 0, frame.shape[1], frame.shape[0])
        self.board = board
        self.frame = frame
        return frame, (board, tuple(scale_rect(r) for r in rects), scale_rect(Rect(1400, 820, 240, 70)))

    def sample(self, number, index=0, *, ts=None, readings=None):
        sample = self.saved[number]['samples'][index]
        frame, found = self.capture(sample)
        ts = sample['captured_at'] if ts is None else ts
        self.service._accept_sample(frame, found, self.geometry, ts, self.session, [])
        key = self.tracker.active
        # Reuse the recorded OCR output, including its first truncated attempt.
        # No live screen or OCR engine is consulted by this replay.
        while not self.service.jobs.empty():
            job_key, _, _, _ = self.service.jobs.get_nowait()
            cards = readings if readings is not None else [match_card(v[0]) for v in sample['ocr_lines']]
            self.tracker.reading(job_key, cards)
        return key

    def offer(self, number):
        keys = [self.sample(number, i) for i in range(len(self.saved[number]['samples']))]
        visual = self.saved[number]['visual_selection']
        if visual and visual['ts'] > self.tracker.last_seen:
            keys.append(self.sample(number, len(self.saved[number]['samples'])-1, ts=visual['ts']))
        self.assertEqual(len(set(keys)), 1)
        return keys[0]

    def event(self, index=1):
        saved = self.fixture['events'][index]
        event = GameLogEvent(saved['name'], 'brush_click', 0, datetime.fromisoformat(saved['game_time']))
        with patch('huahua_assistant.brush_recording.time.time', return_value=saved['received_at']):
            self.service.game_events([event])

    def close(self, ts=None):
        ts = self.saved[3]['closed_at'] if ts is None else ts
        with patch('huahua_assistant.brush_recording.detect_backpack', return_value=None):
            for at in (ts, ts+.4):
                self.service._accept_sample(self.frame, None, self.geometry, at, self.session, [], board=self.board)

    def test_real_fade_keeps_selection_then_log_and_closure_save_id_at_all_scales(self):
        for scale in (.65, 1., 1.3):
            with self.subTest(scale=scale):
                self.scale = scale
                self.service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
                self.service.session = self.session
                self.tracker = self.service.tracker
                key = self.offer(2)
                last_seen = self.tracker.last_seen
                self.assertEqual(self.sample(3), key)
                self.assertEqual(self.tracker.last_seen, last_seen)
                self.assertEqual(self.tracker.records[key]['selected_index'], 1)
                self.event()
                self.assertIsNone(self.tracker.records[key]['selected'])
                self.close()
                record = self.store.records()[key]
                self.assertEqual(record['status'], 'confirmed')
                self.assertEqual(record['brush_effect_id'], 3012)
                self.assertEqual(record['source'], 'selected_card_and_game_log')
                self.assertEqual(len(self.tracker.records), 1)

    def test_two_stage_replay_writes_spread_and_3012_once_without_retraction(self):
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = self.session
        first = self.offer(0)
        self.event(0)
        self.offer(1)
        recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        self.close(self.saved[1]['closed_at'])
        second = self.offer(2)
        self.sample(3)
        self.event()
        self.close()
        for _ in range(2):
            recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        self.assertEqual([e['event'] for e in recorder._events], ['brush_choice_confirmed']*2)
        self.assertEqual([e['payload']['brush_code'] for e in recorder._events], ['3', None])
        self.assertEqual(recorder._events[-1]['payload']['brush_effect_id'], 3012)
        self.assertEqual(self.store.records()[first]['selected'], 'spread')
        record = self.store.records()[second]
        self.assertIsNone(choice_at_time(record, self.saved[3]['observed_at'])['brush_effect_id'])
        self.assertEqual(self.service.monitor.diagnostics()['hook'], 0)

    def test_fade_and_event_without_actual_close_cannot_confirm(self):
        key = self.offer(2)
        self.sample(3)
        self.event()
        self.sample(3, ts=self.saved[3]['observed_at']+.4)
        self.assertIsNone(self.store.records()[key]['selected'])
        self.assertIsNone(self.store.records()[key]['closed_at'])

    def test_fade_then_close_without_event_cannot_confirm(self):
        key = self.offer(2)
        self.sample(3)
        self.close()
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_fade_does_not_merge_a_real_next_page(self):
        old = self.offer(2)
        self.sample(3)
        new = self.sample(0, ts=self.saved[3]['observed_at']+.2)
        self.assertNotEqual(old, new)
        self.assertEqual(self.store.records()[old]['close_reason'], 'cards_changed')
        self.assertIsNone(self.store.records()[old]['selected'])

    def test_fade_cannot_recover_across_focus_loss(self):
        key = self.offer(2)
        self.tracker.suspend(self.saved[3]['observed_at']-.01)
        self.sample(3)
        self.event()
        self.close()
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_returning_text_cancels_pending_close_verification(self):
        key = self.offer(2)
        self.sample(3)
        self.event()
        self.sample(2, 1, ts=self.saved[3]['observed_at']+.4)
        self.assertEqual(self.tracker.active, key)
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_missing_direction_character_cannot_be_guessed_as_3005(self):
        damaged = self.saved[1]['samples'][0]['ocr_lines'][0][0]
        self.assertIsNone(match_card(damaged)['name'])
        complete = self.saved[1]['samples'][1]['ocr_lines'][0][0]
        self.assertEqual(match_card(complete)['brush_effect_id'], 3002)

    def test_unread_first_ocr_attempt_tries_next_image_variant(self):
        sample = self.saved[1]['samples'][0]
        card = cv2.imdecode(np.fromfile(str(FIXTURE/sample['images'][0]), np.uint8), 1)
        lines = [sample['ocr_lines'][0][0], self.saved[1]['samples'][1]['ocr_lines'][0][0]]
        with patch('huahua_assistant.brush_recording.windows_ocr.recognize_chinese_lines', side_effect=lines):
            result, attempts = read_card(card)
        self.assertEqual(result['brush_effect_id'], 3002)
        self.assertEqual(len(attempts), 2)

    def test_conflict_in_unselected_effect_does_not_revoke_stage1_or_selected_effect(self):
        first = self.offer(0)
        old_cards = [match_card(['将距离最近的1个阻挡地块转变为空白地块']), self.saved[1]['cards'][1]]
        second = self.sample(1, readings=old_cards)
        self.assertEqual(self.store.records()[first]['selected'], 'spread')
        self.sample(1, 1)
        record = self.store.records()[second]
        self.assertTrue(record['ocr_conflict'])
        self.assertEqual(record['ocr_conflict_slots'], [0])
        self.assertFalse(record['ocr_category_conflict'])
        self.assertEqual(self.store.records()[first]['selected'], 'spread')
        # Continue the same physical page to selection and confirmation.
        self.offer(2)
        self.assertEqual(self.tracker.active, second)
        self.sample(3)
        self.event()
        self.close()
        self.assertEqual(self.store.records()[second]['brush_effect_id'], 3012)

    def test_conflicting_selected_effect_stays_unknown_but_category_stays_confirmed(self):
        first = self.offer(0)
        second = self.offer(1)
        self.offer(2)
        self.tracker.reading(second, [self.saved[1]['cards'][0], match_card(['当前颜料可放置在阻挡地块'])])
        self.sample(3)
        self.event()
        self.close()
        self.assertEqual(self.store.records()[first]['selected'], 'spread')
        self.assertIsNone(self.store.records()[second]['selected'])
        self.assertEqual(self.store.records()[second]['ocr_conflict_slots'], [1])

    def test_conflict_between_categories_still_revokes_stage1(self):
        first = self.offer(0)
        second = self.offer(1)
        self.tracker.reading(second, [match_card(['使自身等级提升2级']), self.saved[1]['cards'][1]])
        self.assertIsNone(self.store.records()[first]['selected'])
        self.assertTrue(self.store.records()[second]['ocr_category_conflict'])

    def test_old_conflict_without_slot_detail_is_not_forgiven_by_later_ocr(self):
        key = self.offer(2)
        self.tracker.records[key]['ocr_conflict'] = True
        self.tracker.reading(key, [match_card(['将距离最近的1个阻挡地块转变为空白地块']), self.saved[2]['cards'][1]])
        self.sample(3)
        self.event()
        self.close()
        self.assertIsNone(self.store.records()[key]['selected'])
        self.assertEqual(self.store.records()[key]['ocr_conflict_slots'], [0, 1])

    def test_fade_confirmation_in_id_only_mode_keeps_id_without_images(self):
        with patch.object(EvidenceStore, 'audit', return_value={'eligible': True}):
            self.store = EvidenceStore(self.store.root/'ids', mode='id_only')
        self.service.store = self.tracker.store = self.store
        key = self.offer(2)
        self.sample(3)
        self.event()
        self.close()
        record = self.store.records()[key]
        self.assertEqual(record['brush_effect_id'], 3012)
        self.assertNotIn('selected', record)
        self.assertEqual(record['samples'], [])
        self.assertFalse((self.store.root/'images').exists())


if __name__ == '__main__':
    unittest.main()
