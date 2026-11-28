"""Regression for the 19:47 run: selection-frame jitter must not lose ID 3010."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from huahua_assistant.brush_recording import (
    BrushEvidenceService, ChoiceTracker, EvidenceStore, detect_backpack, detect_cards, match_card, choice_at_time,
)
from huahua_assistant.models import Rect
from huahua_assistant.run_recorder import AutomaticRunRecorder
from tests.test_brush_choices_recorded import _blank_tile, _snapshot, _brush


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests/fixtures/brush_confirmation_jitter'


def image(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


class ConfirmationJitterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = EvidenceStore(temporary.name)
        self.tracker = ChoiceTracker(self.store)
        self.sequence = json.loads((FIXTURES / 'sequence.json').read_text(encoding='utf8'))
        self.frame = np.full((1030, 1922, 3), 90, np.uint8)
        self.board = Rect(0, 0, 60, 60)
        self.geometry = (1, 0, 0, 1922, 1030)
        self.snapshot = _snapshot([_blank_tile(i) for i in range(36)])
        icon = self.snapshot.current.icon_rect
        self.frame[icon.y:icon.bottom, icon.x:icon.right] = np.random.default_rng(42).integers(
            30, 230, (icon.h, icon.w, 3), dtype=np.uint8)

    def feed_cards(self, scale=1):
        keys = []
        # Feed the retained images themselves, including the 147px-high crop
        # that split the old choice, and the final short confirmation crop.
        for i, entry in enumerate(self.sequence['frames']):
            cards = [image(FIXTURES / name) for name in entry['images']]
            cards = [cv2.resize(card, None, fx=scale, fy=scale) for card in cards]
            rects = tuple(Rect(100, 100 + slot*180, c.shape[1], c.shape[0]) for slot, c in enumerate(cards))
            key, retain = self.tracker.observe(cards, rects, Rect(800, 700, 100, 50),
                                                geometry=self.geometry, session='s', ts=10+i*.2)
            keys.append(key)
            if retain:
                self.tracker.reading(key, [match_card([text]) for text in self.sequence['cards']])
            self.tracker.observe_board(self.frame, self.board, self.geometry, 10+i*.2)
        return keys

    def close_cards(self):
        self.tracker.absent(11)
        self.tracker.absent(11.4)

    def baseline(self, **current_changes):
        baseline = replace(self.snapshot, brush=_brush(stage2_options=tuple(self.sequence['cards'])))
        baseline = replace(baseline, current=replace(baseline.current, **current_changes))
        self.tracker.observe_paint('s', baseline, 10.85, frame=self.frame, geometry=self.geometry)

    def read_paint(self, ts, *, text='可放置于阻挡地块中', snapshot=None, frame=None, geometry=None):
        snapshot = snapshot or self.snapshot
        snapshot = replace(snapshot, current=replace(snapshot.current, brush_effect_text=text))
        self.tracker.observe_paint('s', snapshot, ts, frame=self.frame if frame is None else frame,
                                   geometry=self.geometry if geometry is None else geometry)

    def test_actual_selection_crops_keep_one_choice_across_sizes(self):
        for scale in (.65, 1., 1.3):
            with self.subTest(scale=scale):
                self.tracker = ChoiceTracker(self.store)
                keys = self.feed_cards(scale)
                self.assertEqual(len(set(keys)), 1)
                self.assertEqual(self.tracker.records[keys[0]]['selected_index'], 1)
                self.assertIsNone(self.tracker.records[keys[0]]['selected'])

    def test_jitter_then_small_backpack_records_one_final_id_in_main_log(self):
        key = self.feed_cards()[0]
        self.tracker.absent(11)
        for ts in (11, 11.3):
            self.tracker.observe_backpack({'slots': 5, 'dark85': .35, 'fp_mean': .55},
                                           self.frame, self.board, self.geometry, 's', ts)
        record = self.store.records()[key]
        self.assertEqual(record['status'], 'confirmed')
        self.assertEqual(record['brush_effect_id'], 3010)
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = 's'
        recorder.record_brush_choices(self.tracker.for_session('s'))
        recorder.record_brush_choices(self.tracker.for_session('s'))
        self.assertEqual(len(recorder._events), 1)
        self.assertEqual(recorder._events[0]['event'], 'brush_choice_confirmed')
        self.assertEqual(recorder._events[0]['payload']['brush_effect_id'], 3010)

    def test_new_current_paint_brush_section_confirms_without_backpack(self):
        key = self.feed_cards()[0]
        self.baseline()
        self.close_cards()
        self.read_paint(11.6)
        self.assertIsNone(self.store.records()[key]['selected'])
        self.read_paint(11.9)
        record = self.store.records()[key]
        self.assertEqual(record['brush_effect_id'], 3010)
        self.assertEqual(record['source'], 'selected_card_to_paint_text')
        self.assertIsNone(choice_at_time(record, 11.7)['brush_effect_id'])
        self.assertEqual(choice_at_time(record, 12)['brush_effect_id'], 3010)

    def test_paint_section_requires_selection_continuity_and_matching_new_text(self):
        for condition in ('no_selection', 'focus', 'board', 'geometry', 'stale', 'old_effect',
                          'different_effect', 'tooltip', 'cards_visible', 'no_baseline', 'different_paint'):
            with self.subTest(condition=condition):
                self.tracker = ChoiceTracker(self.store)
                key = self.feed_cards()[0]
                if condition != 'no_baseline':
                    self.baseline(brush_effect_text='可放置于阻挡地块中' if condition == 'old_effect' else None)
                self.close_cards()
                kwargs = {}
                if condition == 'no_selection':
                    self.tracker.records[key]['selected_index'] = None
                elif condition == 'focus':
                    self.tracker.suspend(11.5)
                elif condition == 'board':
                    kwargs['frame'] = np.full_like(self.frame, 230)
                elif condition == 'geometry':
                    kwargs['geometry'] = (1, 10, 10, 1922, 1030)
                elif condition == 'different_effect':
                    kwargs['text'] = self.sequence['cards'][0]
                elif condition == 'tooltip':
                    kwargs['snapshot'] = replace(self.snapshot, current_anchor=(0, 0),
                                                  current=replace(self.snapshot.current, level=3))
                    kwargs['frame'] = self.other_icon_frame()
                elif condition == 'cards_visible':
                    kwargs['snapshot'] = replace(self.snapshot, brush=_brush(stage2_options=('x',)))
                elif condition == 'different_paint':
                    kwargs['snapshot'] = replace(self.snapshot, current=replace(self.snapshot.current, category='monster'))
                    kwargs['frame'] = self.other_icon_frame()
                start = 20 if condition == 'stale' else 11.6
                self.read_paint(start, **kwargs)
                self.read_paint(start+.3, **kwargs)
                self.assertNotEqual(self.store.records()[key]['status'], 'confirmed')

    def other_icon_frame(self):
        frame = self.frame.copy()
        icon = self.snapshot.current.icon_rect
        frame[icon.y:icon.bottom, icon.x:icon.right] = np.random.default_rng(7).integers(
            30, 230, (icon.h, icon.w, 3), dtype=np.uint8)
        return frame

    def test_same_icon_survives_category_and_other_reader_errors(self):
        key = self.feed_cards()[0]
        self.baseline(category='gameplay', subtype='狩猎之神')
        self.close_cards()
        misread = replace(self.snapshot, reliable=False, reasons=('current_category_unknown',),
                          current_anchor=(2, 4), current=replace(self.snapshot.current,
                          category='monster', subtype=None, direction='unknown', target_object='unknown'))
        self.read_paint(11.6, snapshot=misread)
        self.read_paint(11.9, snapshot=misread)
        record = self.store.records()[key]
        self.assertEqual(record['brush_effect_id'], 3010)
        self.assertTrue(record['transition_evidence']['paint_icon_matches'])

    def test_blank_icon_cannot_prove_paint_identity(self):
        key = self.feed_cards()[0]
        self.frame[:] = 90
        self.baseline()
        self.close_cards()
        self.read_paint(11.6)
        self.read_paint(11.9)
        record = self.store.records()[key]
        self.assertIsNone(record['selected'])
        self.assertEqual(record['confirmation_checks']['paint_text']['reason'], 'paint_icon_changed_or_unread')

    def test_marker_on_matching_current_paint_does_not_block_confirmation(self):
        key = self.feed_cards()[0]
        self.baseline()
        self.close_cards()
        marked = replace(self.snapshot, current_anchor=(2, 4))
        self.read_paint(11.6, snapshot=marked)
        self.read_paint(11.9, snapshot=marked)
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 3010)

    def test_missing_current_paint_interrupts_confirmation(self):
        key = self.feed_cards()[0]
        self.baseline()
        self.close_cards()
        self.read_paint(11.6)
        self.tracker.observe_paint('s', replace(self.snapshot, current=None), 11.7)
        self.read_paint(11.9)
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_service_passes_capture_geometry_and_pixels_to_text_confirmation(self):
        service = BrushEvidenceService(SimpleNamespace(), store=self.store)
        service.tracker, service.session = self.tracker, 's'
        key = self.feed_cards()[0]
        capture = SimpleNamespace(image=self.frame, window=SimpleNamespace(
            hwnd=1, left=0, top=0, width=1922, height=1030))
        before = replace(self.snapshot, brush=_brush(stage2_options=tuple(self.sequence['cards'])))
        with patch('huahua_assistant.brush_recording.time.time', return_value=10.85):
            service.context('s', before, capture=capture)
        self.close_cards()
        after = replace(self.snapshot, current=replace(self.snapshot.current,
                        brush_effect_text='可放置于阻挡地块中'))
        for ts in (11.6, 11.9):
            with patch('huahua_assistant.brush_recording.time.time', return_value=ts):
                service.context('s', after, capture=capture)
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 3010)

    def test_paint_confirmation_cannot_cross_a_new_offer(self):
        key = self.feed_cards()[0]
        self.baseline()
        self.close_cards()
        self.read_paint(11.6)
        self.tracker.observe([np.full((100, 500, 3), 80, np.uint8)]*2,
                             (Rect(100, 100, 500, 100), Rect(100, 280, 500, 100)), None,
                             geometry=self.geometry, session='s', ts=11.7)
        self.read_paint(11.9)
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_one_missed_old_brush_read_cannot_make_it_a_new_effect(self):
        key = self.feed_cards()[0]
        self.baseline(brush_effect_text='可放置于阻挡地块中')
        self.baseline(brush_effect_text=None)
        self.close_cards()
        self.read_paint(11.6)
        self.read_paint(11.9)
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_five_icon_backpack_is_positive_at_multiple_sizes(self):
        from huahua_assistant.vision import _bounded_rect, _calibrated_backpack_slots
        original = image(ROOT / 'jietu/背包第一页.png')
        # Retain five real icons on the real panel, blank the remaining ten.
        hint, _ = detect_cards(original)
        factor = 420/hint.w * min(1., 1280/original.shape[1])
        reduced = cv2.resize(original, None, fx=factor, fy=factor)
        board = Rect(*(round(v*420/hint.w) for v in (hint.x, hint.y, hint.w, hint.h)))
        h, w = reduced.shape[:2]
        x = board.right-board.w*.06
        panel = _bounded_rect(x, board.y+board.h*.29, w-board.w*.06-x, board.h*.50, w, h)
        slots = _calibrated_backpack_slots(reduced, panel)
        self.assertEqual(len(slots), 15)
        for slot in slots[5:]:
            reduced[slot.y:slot.bottom, slot.x:slot.right] = (30, 30, 30)
        for scale in (.65, 1., 1.3):
            frame = cv2.resize(reduced, None, fx=scale, fy=scale)
            scaled = Rect(*(round(v*scale) for v in (board.x, board.y, board.w, board.h)))
            evidence = detect_backpack(frame, scaled)
            self.assertIsNotNone(evidence)
            self.assertEqual(evidence['slots'], 5)


if __name__ == '__main__':
    unittest.main()
