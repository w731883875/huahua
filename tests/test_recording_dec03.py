"""Dec 3 saved trace and card pixels; explicitly constructed closure boards."""
import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from huahua_assistant import app, codes
from huahua_assistant.brush_recording import ChoiceTracker, EvidenceStore, matching_board_cells, board_fingerprint, visible_board_grid
from huahua_assistant.models import BoardObservation, PaintCategory, Rect, SceneObservation, TileObservation, TileState
from huahua_assistant.run_recorder import AutomaticRunRecorder, _brush_effect_ids, _brush_effect_candidates
from huahua_assistant.game_model import PuzzleState

FIXTURE = Path(__file__).parent / 'fixtures/recording_dec03'
SAVED = json.loads((FIXTURE / 'record.json').read_text(encoding='utf8'))


class ClosureContinuityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = EvidenceStore(tmp.name)
        self.tracker = ChoiceTracker(self.store)
        self.geometry = (1, 0, 0, 1280, 900)
        self.board = Rect(20, 20, 600, 600)
        self.frame = np.full((900, 1280, 3), 30, np.uint8)
        self.frame = self.changed(0)
        cards = tuple(cv2.imdecode(np.fromfile(str(FIXTURE / f'card_{i}.webp'), np.uint8), 1) for i in (0, 1))
        self.rects = (Rect(700, 100, cards[0].shape[1], cards[0].shape[0]),
                      Rect(700, 300, cards[1].shape[1], cards[1].shape[0]))
        self.key, _ = self.tracker.observe(cards, self.rects, Rect(800, 700, 200, 80),
                                          geometry=self.geometry, session='test', ts=10.)
        self.tracker.reading(self.key, SAVED['choice']['cards'])
        # Selection and board frames below are constructed; only card crops and
        # the production trace are retained evidence from the actual game.
        self.tracker.click(10.1, 710, 310, self.geometry)
        self.tracker.observe_board(self.frame, self.board, self.geometry, 10.)

    def changed(self, count, *, grid=True):
        frame = self.frame.copy()
        for cell in range(count):
            r, c = divmod(cell, 6)
            frame[20+r*100:20+(r+1)*100, 20+c*100:20+(c+1)*100] = 150
        if grid:
            for offset in range(0, 601, 100):
                cv2.line(frame, (20+offset, 20), (20+offset, 620), (255, 255, 255), 3)
                cv2.line(frame, (20, 20+offset), (620, 20+offset), (255, 255, 255), 3)
        return frame

    def close(self, ts, frame, geometry=None):
        self.tracker.absent(ts)
        self.tracker.observe_logged_transition(frame, self.board, geometry or self.geometry, 'test', ts)

    def event(self):
        self.tracker.observe_game_log('test', 10.2, 10.25, 'S8_HZXY_DrawPaper_Brushwork_Click')

    def result(self):
        return self.store.records()[self.key]

    def test_first_verified_close_can_bridge_preview_change(self):
        self.event()
        first, second = self.changed(6), self.changed(10)
        self.assertEqual(matching_board_cells(board_fingerprint(self.frame, self.board), board_fingerprint(second, self.board)), 26)
        self.close(10.3, first)
        self.assertIsNone(self.result()['confirmed_at'])
        self.close(10.6, second)
        result = self.result()
        self.assertEqual(result['brush_effect_id'], 3003)
        self.assertEqual(result['transition_evidence']['board_identity_method'], 'current_grid')
        self.assertLess(result['transition_evidence']['matching_board_cells'], 28)
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = 'test'
        recorder.record_brush_choices([result])
        recorder.record_brush_choices([result])
        self.assertEqual([e['payload']['brush_effect_id'] for e in recorder._events], [3003])

    def test_late_log_uses_verified_continuity(self):
        self.close(10.3, self.changed(6))
        self.close(10.6, self.changed(10))
        self.assertIsNone(self.result()['confirmed_at'])
        self.event()
        self.assertEqual(self.result()['brush_effect_id'], 3003)

    def test_valid_grid_can_confirm_even_when_all_tile_colours_change(self):
        self.event()
        self.close(10.3, self.changed(36))
        self.assertIsNone(self.result()['confirmed_at'])
        self.close(10.6, self.changed(36))
        self.assertEqual(self.result()['brush_effect_id'], 3003)
        self.assertEqual(self.result()['transition_evidence']['matching_board_cells'], 0)

    def test_blank_page_or_no_grid_cannot_confirm(self):
        self.event()
        blank = np.full_like(self.frame, 150)
        self.close(10.3, blank)
        self.close(10.6, blank)
        self.assertIsNone(self.result()['confirmed_at'])

    def test_new_session_cannot_inherit_confirmation(self):
        self.event()
        self.close(10.3, self.changed(36))
        self.tracker.boundary(10.4)
        self.tracker.observe_logged_transition(self.changed(36), self.board, self.geometry, 'next', 10.6)
        self.assertIsNone(self.result()['confirmed_at'])

    def test_resize_and_focus_loss_reject_continuity(self):
        self.event()
        self.close(10.3, self.changed(6))
        self.close(10.6, self.changed(10), (2, 0, 0, 1280, 900))
        self.assertIsNone(self.result()['confirmed_at'])
        self.tracker.suspend(10.7)
        self.close(10.9, self.changed(6))
        self.assertIsNone(self.result()['confirmed_at'])

    def test_selection_without_game_confirm_stays_unconfirmed(self):
        self.close(10.3, self.changed(6))
        self.close(10.6, self.changed(10))
        self.assertIsNone(self.result()['confirmed_at'])


def prior_scene():
    step = SAVED['prior_step']
    states = {'V': TileState.VOID, 'K': TileState.BLOCKED, 'B': TileState.BLANK, 'P': TileState.PAINT}
    tiles = tuple(TileObservation(
        row=i//6, col=i%6, rect=Rect(i%6*100, i//6*100, 100, 100),
        state=states[t['state']], confidence=t['confidence'], features={},
        paint_category=PaintCategory(t['c']), paint_level=t['l'], paint_subtype=t['s'],
        paint_level_confidence=t['level_confidence'], paint_is_treasure=bool(t['t']),
    ) for i, t in enumerate(step['observed_tiles']))
    return SceneObservation(board=BoardObservation(Rect(333, 254, 630, 630), .836, tiles), regions=())


class TerminalWithoutPanelsTests(unittest.TestCase):
    def setUp(self):
        self.before = prior_scene()
        # Reconstruct the last placement; original rejected pixels weren't saved.
        self.after = replace(self.before, board=replace(self.before.board, tiles=tuple(
            replace(t, state=TileState.PAINT, paint_category=PaintCategory.MONSTER,
                    paint_level=3, paint_category_confidence=.9, paint_level_confidence=.9)
            if t.state == TileState.BLANK else t for t in self.before.board.tiles)))
        self.source = SAVED['prior_step']['quality']['capture_source']
        self.quality = {**SAVED['prior_step']['quality'], 'observed_at': 100.}

    def quality_for(self, scene=None, previous=None, quality=None, source=None, now=101.):
        with patch.object(app.time, 'time', return_value=now):
            return app._quick_capture_quality(scene or self.after, .5, capture_source=source or self.source,
                previous_scene=previous or self.before, previous_quality=quality or self.quality)

    def test_dec03_terminal_is_trusted_without_both_panels(self):
        self.assertIsNone(self.after.current_paint)
        self.assertIsNone(self.after.backpack)
        self.assertEqual(app._compact_board_summary(self.after)['states'], SAVED['rejected_terminal']['board']['states'])
        result = self.quality_for()
        self.assertTrue(result['ok'])
        self.assertEqual(result['reason'], 'terminal_board_continuity')
        self.assertEqual(result['terminal_evidence']['filled_cells'], 1)
        self.assertGreaterEqual(result['terminal_evidence']['same_paint_cells'], 12)

    def test_lone_full_board_and_stale_or_untrusted_predecessor_are_rejected(self):
        for quality in ({'ok': False}, {**self.quality, 'observed_at': 90.},
                        {**self.quality, 'capture_source': 'screen:fallback'}):
            with self.subTest(quality=quality):
                self.assertFalse(self.quality_for(quality=quality)['ok'])
        result = app._quick_capture_quality(self.after, .5, capture_source=self.source)
        self.assertFalse(result['ok'])

    def test_desktop_resize_wrong_terrain_and_unknown_cells_stay_rejected(self):
        tile = self.after.board.tiles[0]
        for scene, source in (
            (self.after, 'screen:fallback'),
            (replace(self.after, board=replace(self.after.board, rect=Rect(0, 0, 600, 600))), self.source),
            (replace(self.after, board=replace(self.after.board, tiles=(replace(tile, state=TileState.PAINT),)+self.after.board.tiles[1:])), self.source),
            (replace(self.after, board=replace(self.after.board, tiles=(replace(tile, state=TileState.UNKNOWN),)+self.after.board.tiles[1:])), self.source),
        ):
            self.assertFalse(self.quality_for(scene=scene, source=source)['ok'])

    def test_current_frame_remains_untrusted_if_one_blank_remains(self):
        self.assertFalse(self.quality_for(scene=self.before)['ok'])

    def test_terminal_quality_is_preserved_when_current_step_is_written(self):
        quality = self.quality_for()
        before = {'board': app._compact_board_summary(self.before), 'quality': self.quality}
        terminal = {'board': app._compact_board_summary(self.after), 'quality': quality}
        fake = SimpleNamespace(
            last_real_capture_step=before, recommendations=[], brush_scenario=None,
            _backpack_cache_details=lambda: [], _backpack_pages_payload=lambda: [],
            _resource_state=lambda: None, _intern_board=lambda _: 1,
            _persist_backpack_snapshot=lambda _: None, _handle_tentative_step=lambda *a, **k: None,
            last_quick_step_key=None, _stamp_real_step=lambda s: s, _ensure_initial_snapshot=lambda _: None,
            real_trajectory_steps=[before], quick_capture_record_count=0,
            board_reached_full=True, board_full_autosave_attempted=False,
            current_state=PuzzleState(tiles=()), last_capture_quality=quality,
            pending_tentative_step=None, last_rule_anomalies=[], real_session_id='test',
            last_finish_skip_reason=None, _set_notice=Mock(),
            _finish_real_session_internal=Mock(return_value=(True, 0.)),
        )
        with (patch.object(app, '_quick_capture_quality', side_effect=AssertionError('lost previous-frame evidence')),
              patch.object(app, '_compact_real_capture_step', return_value=copy.deepcopy(terminal)),
              patch.object(app, '_infer_real_capture_action', return_value={'type': 'install_paint'}),
              patch.object(app, 'record_observation')):
            self.assertTrue(app.HuahuaApp._record_quick_capture_step(
                fake, self.after, fake.current_state, .5, quality=quality))
            app.HuahuaApp._maybe_autosave_full_board(fake, self.after)
        self.assertEqual(fake.real_trajectory_steps[-1]['board']['blank'], 0)
        self.assertEqual(fake.real_trajectory_steps[-1]['quality']['terminal_evidence'], quality['terminal_evidence'])
        fake._finish_real_session_internal.assert_called_once()


class PreferredEffectIdTests(unittest.TestCase):
    def test_all_duplicate_catalog_rows_use_the_standard_id(self):
        from huahua_assistant.game_model import build_affix_catalog
        checked = 0
        for rule in build_affix_catalog():
            ids = sorted(set(rule.official_ids))
            if len(ids) <= 1:
                continue
            standard = [value for value in ids if 1000 <= value < 4000]
            self.assertEqual(len(standard), 1)
            result = codes.brush_effect_identity(rule)
            self.assertEqual(result['brush_effect_ids'], standard)
            self.assertEqual(result['brush_effect_id'], standard[0])
            self.assertEqual(result['brush_effect_candidate_ids'], ids)
            self.assertEqual(result['brush_effect_id_source'], 'catalog_prefer_standard_id')
            checked += 1
        self.assertGreater(checked, 0)

    def test_dec03_reroll_and_explicit_ids_keep_distinct_provenance(self):
        name = '重新获得一个随机初始颜料'
        result = codes.brush_effect_identity(name)
        self.assertEqual(result['brush_effect_id'], 1009)
        self.assertEqual(result['brush_effect_candidate_ids'], [1009, 4004])
        self.assertEqual(_brush_effect_ids(name), [1009])
        self.assertEqual(_brush_effect_candidates(name), [1009, 4004])
        self.assertEqual(codes.brush_effect_identity('4004')['brush_effect_id'], 4004)
        self.assertIsNone(codes.brush_effect_identity('unread')['brush_effect_id'])


class CurrentGridEvidenceTests(unittest.TestCase):
    def test_retained_animation_grid_is_measured_after_scaling(self):
        path = FIXTURE.parent/'recording_latency_dec02/success_animation.webp'
        original = cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
        for scale in (.65, 1., 1.25):
            with self.subTest(scale=scale):
                frame = cv2.resize(original, None, fx=scale, fy=scale)
                rect = Rect(*(round(v*scale) for v in (333, 254, 628, 629)))
                evidence = visible_board_grid(frame, rect, rect)
                self.assertIsNotNone(evidence)
                self.assertGreaterEqual(evidence['confidence'], .2)


if __name__ == '__main__':
    unittest.main()
