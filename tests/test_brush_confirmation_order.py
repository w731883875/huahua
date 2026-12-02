"""Dec 2 retained crops/times; boards and unretained closure frames are synthetic."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from huahua_assistant.brush_recording import BrushEvidenceService, EvidenceStore, choice_at_time, selected_card
from huahua_assistant.capture import CaptureResult
from huahua_assistant.frame_pump import FramePump
from huahua_assistant.models import Rect
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.run_recorder import AutomaticRunRecorder


FIXTURE = Path(__file__).parent/'fixtures/brush_confirmation_order'
EVENT = 'S8_HZXY_DrawPaper_Brushwork_Click'


class ConfirmationOrderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = EvidenceStore(temporary.name)
        self.service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        self.tracker = self.service.tracker
        self.saved = json.loads((FIXTURE/'sequence.json').read_text(encoding='utf8'))
        self.session = self.saved['records'][0]['session']
        self.service.session = self.session
        self.geometry = (1, 0, 0, 1922, 1030)
        self.board = Rect(50, 200, 600, 600)
        self.frame = np.full((1030, 1922, 3), 45, np.uint8)
        colors = np.random.default_rng(7).integers(20, 230, (6, 6, 3), dtype=np.uint8)
        self.frame[200:800, 50:650] = cv2.resize(colors, (600, 600), interpolation=cv2.INTER_NEAREST)

    def sample(self, sample, *, ts=None):
        cards = [cv2.imdecode(np.fromfile(str(FIXTURE/name), np.uint8), 1) for name in sample['images']]
        rects = tuple(Rect(1048, 420+i*140, c.shape[1], c.shape[0]) for i, c in enumerate(cards))
        ts = sample['captured_at'] if ts is None else ts
        key, _ = self.tracker.observe(cards, rects, None, geometry=self.geometry, session=self.session, ts=ts)
        self.tracker.observe_board(self.frame, self.board, self.geometry, ts)
        self.cards, self.rects, self.key = cards, rects, key
        return key

    def offer(self, number=0, *, only_first=False, ocr=True):
        self.record = self.saved['records'][number]
        self.closed = self.record['closed_at']
        samples = self.record['samples'][:1] if only_first else self.record['samples']
        for sample in samples:
            key = self.sample(sample)
        if number and not only_first:
            # Their actual highlight pixels weren't retained. Replay the saved
            # detector decisions at their original timestamps, explicitly mocked.
            visual = self.record['visual_selection']
            with patch('huahua_assistant.brush_recording.selected_card', return_value=visual['index']):
                for ts in sorted({visual['first_seen'], visual['validated_at'], visual['ts']}):
                    key = self.sample(samples[-1], ts=ts)
        if ocr:
            self.tracker.reading(key, self.record['cards'])
        self.key = key
        return key

    def event(self, *, at=None, received=None):
        saved = self.record.get('game_log_confirmation')
        if saved:
            event_ts, receipt = saved['ts'], saved['received_at']
        else:
            event_ts, item = min(((datetime.fromisoformat(e['payload']['game_time']).timestamp(), e)
                                 for e in self.saved['events']), key=lambda item: abs(item[0]-self.closed))
            receipt = item['ts']
        self.event_ts = event_ts if at is None else at
        self.received = receipt if received is None else received
        self.tracker.observe_game_log(self.session, self.event_ts, self.received, EVENT)

    def absent(self, ts, *, changed=False, geometry=None):
        with patch('huahua_assistant.brush_recording.detect_backpack', return_value=None):
            self.service._accept_sample(np.full_like(self.frame, 250) if changed else self.frame, None,
                                        self.geometry if geometry is None else geometry,
                                        ts, self.session, [], board=self.board)

    def close_pair(self):
        # Only the first absent timestamp is real; the second frame and all
        # board pixels are constructed to exercise the missing state-machine case.
        self.absent(self.closed)
        self.absent(self.closed+.4)

    def result(self):
        return self.store.records()[self.key]

    def test_real_quick_selection_has_exactly_one_retained_highlight(self):
        self.offer()
        self.assertEqual(selected_card(self.cards), 1)
        self.assertEqual(self.result()['selection_candidate']['frames'], 1)
        self.assertIsNone(self.result()['selected_index'])
        self.event()
        self.close_pair()
        result = self.result()
        self.assertEqual(result['brush_effect_id'], 3010)
        self.assertEqual(result['source'], 'selected_card_and_game_log')
        self.assertTrue(result['game_log_confirmation']['single_frame'])
        early = choice_at_time(result, self.closed+.1)
        self.assertIsNone(early['brush_effect_id'])
        self.assertIsNone(early['selected_index'])
        self.assertNotIn('panel_close_evidence', early)

    def test_fast_selection_without_confirmation_event_stays_unknown(self):
        self.offer()
        self.close_pair()
        self.assertIsNone(self.result()['brush_effect_id'])
        self.assertIsNone(self.result()['selected_index'])

    def test_log_alone_cannot_promote_single_frame(self):
        self.offer()
        self.event()
        self.assertIsNone(self.result()['selected_index'])
        self.assertIsNone(self.result()['confirmed_at'])

    def test_log_delivery_before_processing_pre_event_highlight(self):
        self.offer(only_first=True)
        self.event()
        self.assertEqual(self.result()['confirmation_checks']['game_log']['reason'], 'event_before_selection')
        self.sample(self.record['samples'][1])  # Captured before event, processed afterwards.
        self.close_pair()
        self.assertEqual(self.result()['brush_effect_id'], 3010)
        reasons = [item['reason'] for item in self.result()['confirmation_trace']]
        self.assertIn('event_before_selection', reasons)
        self.assertIn('accepted', reasons)

    def test_log_actually_before_highlight_stays_unknown(self):
        self.offer()
        self.event(at=self.record['samples'][1]['captured_at']-.02)
        self.close_pair()
        self.assertIsNone(self.result()['brush_effect_id'])

    def test_single_frame_highlight_at_multiple_scales(self):
        self.offer()
        for scale in (.5, .65, 1., 1.3, 1.5):
            with self.subTest(scale=scale):
                self.assertEqual(selected_card([cv2.resize(c, None, fx=scale, fy=scale) for c in self.cards]), 1)

    def test_old_single_frame_cannot_supply_a_later_event(self):
        self.offer()
        at = self.record['samples'][1]['captured_at']+1
        self.event(at=at, received=at+.1)
        self.close_pair()
        self.assertIsNone(self.result()['selected'])

    def test_event_delivered_too_late_cannot_use_cached_closure(self):
        self.offer(1)
        self.close_pair()
        self.event(received=self.record['game_log_confirmation']['ts']+3.1)
        self.assertIsNone(self.result()['selected'])
        self.assertEqual(self.result()['confirmation_checks']['game_log']['reason'], 'stale_game_event')

    def test_unselected_cards_cannot_be_selected_by_confirmation_log(self):
        self.offer(only_first=True)
        self.event()
        self.close_pair()
        self.assertIsNone(self.result()['brush_effect_id'])

    def test_delayed_event_uses_previously_verified_close(self):
        self.offer(1)
        self.close_pair()
        self.assertIsNone(self.result()['selected'])
        self.absent(self.closed+.5, changed=True)  # No good frame after log receipt.
        self.event()
        result = self.result()
        self.assertAlmostEqual(self.received-self.event_ts, .9378516, places=5)
        self.assertEqual(result['brush_effect_ids'], [2004, 4007])
        self.assertLess(result['transition_evidence']['verified_at'], self.received)
        self.assertEqual(result['resolved_at'], self.received)
        self.assertIsNone(choice_at_time(result, self.received-.01)['selected'])

    def test_each_event_delivery_position_produces_same_final_choice(self):
        for position in (0, 1, 2):
            with self.subTest(position=position):
                self.tracker.boundary(0)
                self.offer()
                if position == 0:
                    self.event(received=self.closed-.05)
                self.absent(self.closed)
                if position == 1:
                    self.event(received=self.closed+.1)
                self.absent(self.closed+.4)
                if position == 2:
                    self.event(received=self.closed+.6)
                self.assertEqual(self.result()['brush_effect_id'], 3010)

    def test_one_pre_event_closed_frame_cannot_survive_bad_second_frame(self):
        self.offer(1)
        self.absent(self.closed)
        self.absent(self.closed+.4, changed=True)
        self.event()
        self.assertIsNone(self.result()['selected'])
        self.assertNotIn('panel_close_evidence', self.result())
        self.assertIn('board_changed_or_unread', [i['reason'] for i in self.result()['confirmation_trace']])

    def test_focus_gap_invalidates_cached_closure(self):
        self.offer(1)
        self.close_pair()
        self.tracker.suspend(self.closed+.5)
        self.event()
        self.assertIsNone(self.result()['selected'])

    def test_session_boundary_invalidates_cached_closure(self):
        self.offer(1)
        self.close_pair()
        self.tracker.boundary(self.closed+.5)
        self.event()
        self.assertIsNone(self.result()['selected'])

    def test_different_geometry_cannot_supply_closure(self):
        self.offer()
        for ts in (self.closed, self.closed+.4):
            self.absent(ts, geometry=(1, 0, 0, 960, 515))
        self.event()
        self.assertIsNone(self.result()['selected'])

    def test_late_old_event_does_not_select_the_next_offer(self):
        self.offer(1)
        self.close_pair()
        old_key, old_record, old_close = self.key, self.record, self.closed
        # Construct another offer before the already-occurring event is delivered.
        new = self.sample(self.saved['records'][0]['samples'][0], ts=old_close+.5)
        self.tracker.reading(new, self.saved['records'][0]['cards'])
        self.record, self.closed = old_record, old_close
        self.event()
        records = self.store.records()
        self.assertEqual(records[old_key]['brush_effect_ids'], [2004, 4007])
        self.assertIsNone(records[new]['selected'])

    def test_reselection_after_event_cannot_confirm_old_slot(self):
        self.offer(1)
        self.event()
        with patch('huahua_assistant.brush_recording.selected_card', return_value=0):
            self.sample(self.record['samples'][-1], ts=self.event_ts+.05)
        self.close_pair()
        self.assertIsNone(self.result()['selected'])

    def test_reselection_before_event_uses_latest_single_frame(self):
        self.offer(1)
        with patch('huahua_assistant.brush_recording.selected_card', return_value=0):
            self.sample(self.record['samples'][-1], ts=self.record['game_log_confirmation']['ts']-.01)
        self.close_pair()
        self.event()
        self.assertEqual(self.result()['brush_effect_ids'], [2001, 4006])

    def test_late_ocr_resolves_already_verified_single_frame_choice(self):
        self.offer(ocr=False)
        self.close_pair()
        self.event()
        self.assertEqual(self.result()['status'], 'unread')
        self.tracker.reading(self.key, self.record['cards'])
        self.assertEqual(self.result()['brush_effect_id'], 3010)

    def test_selected_ocr_conflict_still_blocks_single_frame_confirmation(self):
        self.offer()
        self.tracker.reading(self.key, [self.record['cards'][0]]*2)
        self.close_pair()
        self.event()
        self.assertIsNone(self.result()['selected'])

    def test_main_log_writes_each_final_result_once(self):
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = self.session
        for number in range(3):
            self.offer(number)
            self.close_pair()
            self.event()
            recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        self.assertEqual([e['payload']['brush_effect_ids'] for e in recorder._events], [[3010], [2004, 4007], [1009, 4004]])

    def test_id_only_mode_preserves_evidence_without_new_images(self):
        with patch.object(EvidenceStore, 'audit', return_value={'eligible': True}):
            self.store = EvidenceStore(self.store.root/'ids', mode='id_only')
        self.service.store = self.tracker.store = self.store
        self.offer()
        self.close_pair()
        self.event()
        self.assertEqual(self.result()['brush_effect_id'], 3010)
        self.assertEqual(self.result()['samples'], [])
        self.assertFalse((self.store.root/'images').exists())

    def test_context_uses_acquisition_time_instead_of_ocr_completion(self):
        self.offer()
        capture = SimpleNamespace(image=self.frame, window=None, captured_wall_time=self.closed-1)
        with patch.object(self.tracker, 'observe_paint') as observe, patch('huahua_assistant.brush_recording.time.time', return_value=self.closed+2):
            self.service.context(self.session, None, capture=capture)
        self.assertEqual(observe.call_args.args[2], self.closed-1)

    def test_diagnostic_trace_is_bounded_and_keeps_initial_rejection(self):
        self.offer()
        record = self.tracker.records[self.key]
        for i in range(80):
            self.tracker._confirmation_check(record, 'test', f'reason_{i}', self.closed+i)
        trace = self.result()['confirmation_trace']
        self.assertEqual(len(trace), 32)
        self.assertEqual(trace[0]['reason'], 'reason_0')
        self.assertEqual(trace[-1]['reason'], 'reason_79')

    def test_stale_paint_frame_cannot_be_baseline_of_new_offer(self):
        self.offer()
        current = SimpleNamespace(brush_effect_text=None, category='monster', subtype='example',
                                  level=3, direction='adjacent', target_object='gameplay', match_required=3, icon_rect=None)
        snapshot = SimpleNamespace(current=current, current_anchor=None, brush=object())
        self.tracker.observe_paint(self.session, snapshot, self.record['observed_at']-.01,
                                   frame=self.frame, geometry=self.geometry)
        self.assertNotIn('paint_before_choice', self.result())

    def test_frame_pump_stamps_capture_before_slow_analysis(self):
        clock = [100.0]
        seen = []

        def analyze(_):
            clock[0] = 102.0

        pump = FramePump(capture_func=lambda: CaptureResult(self.frame, 'test'),
                         analyze_func=analyze, needs_full_refresh=lambda: False,
                         full_analyze_func=analyze,
                         record_func=lambda snapshot, capture: seen.append(capture.captured_wall_time))
        with patch('huahua_assistant.frame_pump.time.time', side_effect=lambda: clock[0]), patch('huahua_assistant.frame_pump.snapshot_from_scene', return_value=None):
            result = pump._capture_and_analyze()
        self.assertIsNone(result.error)
        self.assertEqual(seen, [100.0])
        self.assertEqual(result.capture.captured_wall_time, 100.0)
        self.assertEqual(clock[0], 102.0)


if __name__ == '__main__':
    unittest.main()
