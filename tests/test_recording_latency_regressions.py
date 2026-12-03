"""Dec 2 diagnostics: real animation image; constructed card detector misses."""
import hashlib
import json
import tempfile
import unittest
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from huahua_assistant import app, learning, vision
from huahua_assistant.brush_recording import BrushEvidenceService, EvidenceStore
from huahua_assistant.capture import CaptureResult
from huahua_assistant.frame_pump import FramePump
from huahua_assistant.models import Rect
from huahua_assistant.mouse_monitor import MouseClickMonitor

FIXTURE = Path(__file__).parent/'fixtures/recording_latency_dec02'


def read(name):
    return cv2.imdecode(np.fromfile(str(FIXTURE/name), np.uint8), 1)


class RealtimeLatencyTests(unittest.TestCase):
    def test_real_success_animation_preserves_verified_grid(self):
        frame = read('success_animation.webp')
        tracker = vision.VisionTracker()
        # The previous clear frame wasn't retained. Seed a verified board at
        # its known bounds; do not claim a complete real sequence replay.
        rect = Rect(333, 254, 628, 629)
        tracker.board_rect = rect
        tracker.last_scene = vision._analyze_scene_from_board_rect(
            frame, rect, fast=True, quick=True, board_score=.8)
        tracker._grid = vision.geometry.refine_grid(frame, rect)
        with patch.object(vision, '_locate_board_rect', side_effect=AssertionError('exhaustive search')):
            scene = tracker.analyze_quick(frame)
        self.assertIsNotNone(scene)
        self.assertAlmostEqual(scene.board.rect.x, 333, delta=4)
        self.assertAlmostEqual(scene.board.rect.y, 254, delta=4)
        self.assertEqual(scene.layout['source'], 'image_grid')

    def test_unread_scene_returns_without_exhaustive_recovery(self):
        vision._RECOVER_ATTEMPTS.clear()
        try:
            with patch.object(vision, '_locate_board_rect', side_effect=AssertionError('exhaustive search')):
                self.assertIsNone(vision.VisionTracker().analyze_quick(read('success_animation.webp')))
        finally:
            vision._RECOVER_ATTEMPTS.clear()

    def test_missing_board_after_animation_cannot_reuse_old_geometry(self):
        tracker = vision.VisionTracker()
        frame = read('success_animation.webp')
        rect = Rect(333, 254, 628, 629)
        tracker.board_rect = rect
        tracker.last_scene = vision._analyze_scene_from_board_rect(frame, rect, fast=True, quick=True, board_score=.8)
        tracker._grid = vision.geometry.refine_grid(frame, rect)
        with patch.object(vision, '_locate_board_rect', side_effect=AssertionError('exhaustive search')):
            self.assertIsNone(tracker.analyze_quick(np.zeros_like(frame)))

    def test_menu_failure_does_not_delay_next_game_for_seconds(self):
        from tests.test_initial_paint_recognition import FIXTURE as paint_fixture

        frame = cv2.imread(str(paint_fixture))
        height, width = frame.shape[:2]
        vision._RECOVER_ATTEMPTS.clear()
        self.addCleanup(vision._RECOVER_ATTEMPTS.clear)
        with patch.object(vision.time, 'monotonic', return_value=10.):
            self.assertIsNone(vision._recover_board_rect(np.zeros_like(frame), None, width, height))
        with patch.object(vision.time, 'monotonic', return_value=10.3):
            rect = vision._recover_board_rect(frame, None, width, height)
        self.assertIsNotNone(rect)
        self.assertAlmostEqual(rect.x, 332, delta=4)
        self.assertAlmostEqual(rect.y, 248, delta=4)

    def test_replaced_pump_never_records_its_late_analysis(self):
        record = Mock()
        pump = FramePump(capture_func=lambda: CaptureResult(np.zeros((8, 8, 3), np.uint8), 'test'),
                         analyze_func=lambda _: pump.stop(), needs_full_refresh=lambda: False,
                         full_analyze_func=lambda _: None, record_func=record)
        result = pump._capture_and_analyze()
        record.assert_not_called()
        self.assertIsNone(result.snapshot)
        self.assertTrue(result.perf['cancelled'])

    def test_json_hash_preserves_legacy_canonicalization(self):
        class Kind(str, Enum):
            A = 'a'

        @dataclass
        class Item:
            name: str

        payload = {10: Item('x'), 2: [Path('some/file'), Kind.A, {1, 2}, None, True, 1.2]}
        normalized = learning._jsonable(payload)
        expected = hashlib.sha256(json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                                            separators=(',', ':')).encode('utf8')).hexdigest()
        self.assertEqual(learning._payload_hash(payload), expected)
        with patch.object(learning, '_jsonable', side_effect=AssertionError('redundant traversal')):
            self.assertEqual(learning._json_payload_hash(normalized), expected)


class TerminalRecordingOrderTests(unittest.TestCase):
    def test_both_capture_paths_record_current_board_before_finishing(self):
        from tests.test_new_run_detection import ENTRY_SCREEN_STATES, _scene

        scene = _scene(ENTRY_SCREEN_STATES)
        quality = {"ok": True, "score": .9, "reason": "test"}
        for full in (False, True):
            with self.subTest(full=full):
                fake = Mock()
                fake.pending_new_run = False
                fake.current_scene = fake.current_state = None
                fake.pending_tentative_step = None
                fake.board_reached_full = True
                fake.board_full_autosave_attempted = False
                fake.real_session_finished = False
                fake.last_finish_skip_reason = None
                fake.last_rule_anomalies = []
                fake.last_capture_quality = {"ok": False}
                fake.last_real_capture_step = {"board": {"states": "B" * 36}, "quality": quality}
                fake.real_trajectory_steps = [fake.last_real_capture_step]
                fake.quick_capture_record_count = 0
                fake._stabilize_scene.side_effect = lambda value: value
                fake._merge_detected_backpack.return_value = ()
                fake._detect_settlement_candidate.return_value = None
                fake._record_high_value_seen.return_value = None
                saved = []

                def record(*args, **kwargs):
                    self.assertFalse(fake.real_session_finished)
                    self.assertEqual(fake.last_capture_quality, quality)
                    step = {"board": app._compact_board_summary(args[0]), "quality": fake.last_capture_quality}
                    fake.last_real_capture_step = step
                    fake.real_trajectory_steps.append(step)
                    return False

                def finish(**kwargs):
                    saved.extend(fake.real_trajectory_steps)
                    fake.real_session_finished = True
                    return True, 100.

                fake._record_quick_capture_step.side_effect = record
                fake._auto_record_real_trajectory.side_effect = record
                fake._finish_real_session_internal.side_effect = finish
                fake._maybe_autosave_full_board.side_effect = lambda s: app.HuahuaApp._maybe_autosave_full_board(fake, s)
                with (patch.object(app, "recording_mode_enabled", return_value=True),
                      patch.object(app, "record_observation"),
                      patch.object(app, "_capture_quality_gate", return_value=quality),
                      patch.object(app, "_quick_capture_quality", return_value=quality),
                      patch.object(app, "_detect_capture_rule_anomalies", return_value=[])):
                    if full:
                        app.HuahuaApp._render_result(fake, scene, None, "test", .1, None, None)
                    else:
                        app.HuahuaApp._render_fast_scene_result(fake, scene, "test", .1, auto=True)
                self.assertEqual(len(saved), 2)
                self.assertEqual(saved[-1]["board"]["states"], ENTRY_SCREEN_STATES)
                self.assertEqual(saved[-1]["board"]["blank"], 0)
                fake._finish_real_session_internal.assert_called_once()


class CardPresenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = EvidenceStore(tmp.name)
        self.service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        self.service.session = 'session'
        self.geometry = (1, 0, 0, 1922, 1030)
        self.board = Rect(50, 100, 600, 600)
        self.frame = np.full((1030, 1922, 3), 45, np.uint8)
        self.cards = [read(f'card_{i}.webp') for i in (0, 1)]
        self.rects = tuple(Rect(1048, 420+i*150, c.shape[1], c.shape[0]) for i, c in enumerate(self.cards))
        for r, c in zip(self.rects, self.cards):
            self.frame[r.y:r.bottom, r.x:r.right] = c
        self.found = (self.board, self.rects, Rect(1410, 820, 240, 60))
        self.feed(10, found=self.found)
        self.key = self.service.tracker.active

    def feed(self, ts, *, found=None, frame=None, geometry=None):
        with patch('huahua_assistant.brush_recording.detect_backpack', return_value=None):
            self.service._accept_sample(self.frame if frame is None else frame, found,
                                        self.geometry if geometry is None else geometry,
                                        ts, 'session', [], board=self.board)

    def test_border_misses_cannot_close_still_readable_cards(self):
        for ts in (10.2, 10.6, 11.2, 12.):
            self.feed(ts)
        self.assertEqual(self.service.tracker.active, self.key)
        record = self.store.records()[self.key]
        self.assertIsNone(record['closed_at'])
        self.assertEqual(record['last_visible_at'], 12.)
        self.assertEqual(record['confirmation_checks']['panel']['reason'], 'text_verified_after_border_miss')

    def test_real_close_after_misses_uses_first_truly_absent_frame(self):
        for ts in (10.2, 10.6, 11.):
            self.feed(ts)
        empty = np.full_like(self.frame, 45)
        self.feed(11.3, frame=empty)
        self.feed(11.7, frame=empty)
        record = self.store.records()[self.key]
        self.assertAlmostEqual(record['closed_at'], 11.3)
        self.assertIsNone(record['confirmed_at'])

    def test_one_matching_card_cannot_keep_a_changed_offer_alive(self):
        frame = self.frame.copy()
        r = self.rects[1]
        frame[r.y:r.bottom, r.x:r.right] = 45
        self.assertIsNone(self.service.tracker.recover_visible_cards(frame, self.geometry, self.board))

    def test_existing_highlight_does_not_expand_cached_crops(self):
        with patch('huahua_assistant.brush_recording.selected_card', return_value=0):
            recovered = self.service.tracker.recover_visible_cards(self.frame, self.geometry, self.board)
        self.assertEqual(recovered[1], self.rects)

    def test_geometry_change_or_focus_gap_cannot_reuse_text(self):
        tracker = self.service.tracker
        self.assertIsNone(tracker.recover_visible_cards(self.frame, (1, 1, 0, 1922, 1030), self.board))
        tracker.suspend(10.1)
        self.assertIsNone(tracker.recover_visible_cards(self.frame, self.geometry, self.board))

    def test_missing_or_distant_board_cannot_reuse_text(self):
        tracker = self.service.tracker
        for board in (None, Rect(400, 100, 600, 600)):
            self.assertIsNone(tracker.recover_visible_cards(self.frame, self.geometry, board))


if __name__ == '__main__':
    unittest.main()
