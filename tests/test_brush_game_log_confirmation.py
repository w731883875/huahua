"""Replay the 23:40 retained card/log evidence; post-close pixels are synthetic."""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from huahua_assistant.brush_recording import (
    BrushEvidenceService, ChoiceTracker, EvidenceStore, choice_at_time, match_card,
    paint_icon_signature, same_paint_icon,
)
from huahua_assistant.game_log import GameLogEvent
from huahua_assistant.models import Rect
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.run_recorder import AutomaticRunRecorder


FIXTURE = Path(__file__).parent / 'fixtures/brush_confirmation_log'


class GameLogConfirmationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = EvidenceStore(temp.name)
        self.service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        self.tracker = self.service.tracker
        self.saved = json.loads((FIXTURE/'record.json').read_text(encoding='utf8'))
        self.session = self.saved['session']
        self.service.session = self.session
        self.geometry = (1, 0, 0, 1922, 1030)
        self.board = Rect(20, 200, 600, 600)
        self.frame = np.random.default_rng(1).integers(20, 210, (1030, 1922, 3), dtype=np.uint8)
        # These captures are real retained card crops, not drawn test cards.
        for entry in self.saved['frames']:
            cards = [cv2.imdecode(np.fromfile(str(FIXTURE/name), np.uint8), 1) for name in entry['images']]
            rects = tuple(Rect(1000, 420+i*140, c.shape[1], c.shape[0]) for i, c in enumerate(cards))
            key, _ = self.tracker.observe(cards, rects, Rect(1400, 820, 240, 70),
                                          geometry=self.geometry, session=self.session, ts=entry['ts'])
            self.tracker.reading(key, self.saved['cards'])
        self.key = key
        self.tracker.observe(cards, rects, None, geometry=self.geometry, session=self.session,
                             ts=self.saved['visual_selection']['ts'])
        self.tracker.observe_board(self.frame, self.board, self.geometry, self.tracker.last_seen)
        self.closed = self.saved['closed_at']
        self.event_ts = datetime.fromisoformat(self.saved['game_event']['game_time']).timestamp()

    def event(self, *, at=None, received=None, name=None):
        at = self.event_ts if at is None else at
        received = self.saved['game_event']['received_at'] if received is None else received
        event = GameLogEvent(name=name or self.saved['game_event']['name'], kind='brush_click', at=0,
                             game_time=datetime.fromtimestamp(at, timezone.utc))
        with patch('huahua_assistant.brush_recording.time.time', return_value=received):
            self.service.game_events([event])

    def absent(self, ts, *, frame=None, geometry=None):
        # Absence is determined by the capture service; no backpack is present.
        with patch('huahua_assistant.brush_recording.detect_backpack', return_value=None):
            self.service._accept_sample(self.frame if frame is None else frame, None,
                                        self.geometry if geometry is None else geometry,
                                        ts, self.session, [], board=self.board)

    def record(self):
        return self.store.records()[self.key]

    def test_retained_selection_and_game_event_confirm_without_category_or_backpack(self):
        self.assertEqual(self.record()['selected_index'], 1)
        self.absent(self.closed)
        self.event()  # The real game event arrived 97 ms after the first absent frame.
        self.absent(self.closed+.12)
        self.assertIsNone(self.record()['selected'])
        self.absent(self.closed+.42)
        record = self.record()
        self.assertEqual(record['brush_effect_id'], 3010)
        self.assertEqual(record['source'], 'selected_card_and_game_log')
        self.assertEqual(record['transition_evidence']['matching_board_cells'], 36)
        self.assertEqual(self.service.monitor.diagnostics()['hook'], 0)
        self.assertIsNone(choice_at_time(record, self.closed+.2)['brush_effect_id'])
        self.assertEqual(choice_at_time(record, self.closed+.5)['brush_effect_id'], 3010)
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = self.session
        recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        recorder.record_brush_choices(self.service.evidence(self.session)['choices'])
        self.assertEqual(len(recorder._events), 1)
        self.assertEqual(recorder._events[0]['payload']['brush_effect_id'], 3010)

    def test_click_event_without_panel_close_never_confirms(self):
        self.event()
        self.assertIsNone(self.record()['selected'])
        self.assertIsNone(self.record()['confirmed_at'])

    def test_panel_close_without_game_event_never_confirms(self):
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertIsNone(self.record()['selected'])

    def test_event_may_arrive_after_debounced_close(self):
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.event(received=self.closed+.5)
        self.absent(self.closed+.6)
        self.absent(self.closed+.9)
        self.assertEqual(self.record()['brush_effect_id'], 3010)

    def test_log_confirmation_waits_for_late_card_ocr(self):
        self.tracker.records[self.key]['cards'] = [None, None]
        self.tracker.records[self.key]['stage'] = 'unknown'
        self.event()
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertEqual(self.record()['status'], 'unread')
        self.tracker.reading(self.key, self.saved['cards'])
        self.assertEqual(self.record()['brush_effect_id'], 3010)

    def test_game_log_route_keeps_id_only_storage_without_images(self):
        with patch.object(EvidenceStore, 'audit', return_value={'eligible': True}):
            ids = EvidenceStore(self.store.root/'ids', mode='id_only')
        self.store = self.service.store = self.tracker.store = ids
        self.event()
        self.absent(self.closed)
        self.absent(self.closed+.4)
        record = self.record()
        self.assertEqual(record['brush_effect_id'], 3010)
        self.assertNotIn('selected', record)
        self.assertEqual(record['samples'], [])
        self.assertFalse((ids.root/'images').exists())

    def test_wrong_or_stale_event_is_rejected_with_reason(self):
        self.event(at=self.event_ts-10)
        self.assertEqual(self.record()['confirmation_checks']['game_log']['reason'], 'event_outside_choice')
        self.event(name='S8_HZXY_DrawPaper_Brushwork')
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertIsNone(self.record()['selected'])

    def test_event_before_selection_cannot_select_a_slot(self):
        self.tracker.records[self.key]['selected_index'] = None
        self.tracker.records[self.key]['selection_candidate'] = None
        self.event()
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertEqual(self.record()['confirmation_checks']['game_log']['reason'], 'event_before_selection')
        self.assertIsNone(self.record()['selected'])

    def test_changed_board_or_geometry_cannot_confirm(self):
        self.event()
        other = np.full_like(self.frame, 250)
        self.absent(self.closed, frame=other)
        self.absent(self.closed+.4, frame=other)
        self.assertIsNone(self.record()['selected'])
        self.assertEqual(self.record()['confirmation_checks']['game_log']['reason'], 'board_changed_or_unread')
        self.absent(self.closed+.6, geometry=(1, 0, 0, 960, 515))
        self.assertEqual(self.record()['confirmation_checks']['game_log']['reason'], 'geometry_changed')

    def test_focus_loss_invalidates_pending_event(self):
        self.event()
        self.tracker.suspend(self.closed-.05)
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertIsNone(self.record()['selected'])

    def test_different_slot_after_event_cannot_inherit_confirmation(self):
        self.event()
        self.tracker.records[self.key]['selected_index'] = 0
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertIsNone(self.record()['selected'])

    def test_close_too_long_after_event_does_not_confirm(self):
        self.event()
        # A known visible sample after confirmation contradicts a prompt close.
        self.tracker.records[self.key]['last_visible_at'] = self.event_ts+1.8
        self.absent(self.event_ts+2)
        self.absent(self.event_ts+2.4)
        self.assertIsNone(self.record()['selected'])
        self.assertEqual(self.record()['confirmation_checks']['game_log']['reason'], 'no_timely_panel_close')

    def test_stale_highlight_cannot_supply_log_selection(self):
        self.tracker.records[self.key]['visual_selection']['ts'] = self.event_ts-2
        self.tracker.records[self.key]['selection_candidate'] = None
        self.event()
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertIsNone(self.record()['selected'])
        self.assertEqual(self.record()['confirmation_checks']['game_log']['reason'], 'stale_selection_frame')

    def test_reselecting_same_slot_after_event_still_invalidates_it(self):
        self.event()
        self.tracker.records[self.key]['selection_at'] = self.event_ts+.1
        self.absent(self.closed)
        self.absent(self.closed+.4)
        self.assertIsNone(self.record()['selected'])

    def test_old_event_cannot_follow_a_new_offer_or_session(self):
        self.event()
        self.tracker.boundary(self.closed, 'session_changed')
        self.service.session = 'new'
        self.absent(self.closed+.1)
        self.assertIsNone(self.record()['selected'])

    def test_icon_comparison_scales_and_rejects_other_real_paint(self):
        root = Path(__file__).resolve().parents[1]
        # Committed real board tiles contain paint artwork; no live screen read.
        paths = sorted((root/'huahua_assistant/assets/paint_icons').glob('*.png'))
        self.assertGreater(len(paths), 1)
        a = cv2.imdecode(np.fromfile(str(paths[0]), np.uint8), 1)
        b = cv2.imdecode(np.fromfile(str(paths[-1]), np.uint8), 1)
        original = paint_icon_signature(a, Rect(0, 0, a.shape[1], a.shape[0]))
        self.assertIsNotNone(original)
        for scale in (.65, 1.3):
            scaled = cv2.resize(a, None, fx=scale, fy=scale)
            self.assertTrue(same_paint_icon(original, paint_icon_signature(scaled, Rect(0, 0, scaled.shape[1], scaled.shape[0]))))
        self.assertFalse(same_paint_icon(original, paint_icon_signature(b, Rect(0, 0, b.shape[1], b.shape[0]))))


if __name__ == '__main__':
    unittest.main()
