"""Replay retained structured evidence. No claim of recovering missing pixels."""
import copy
import json
import tempfile
import threading
import unittest
import cv2
import numpy as np
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from huahua_assistant import app
from huahua_assistant.brush_recording import ChoiceTracker, EvidenceStore, BrushEvidenceService
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.run_recorder import AutomaticRunRecorder
from huahua_assistant.brush_recording import detect_cards
from huahua_assistant.models import Rect
from huahua_assistant.models import SceneObservation, BoardObservation, TileObservation, TileState, PaintCategory
from test_run_recorder import _snapshot, _blank_tile, _paint_tile, _current
from test_recording_dec03 import TerminalWithoutPanelsTests

RECORDS = json.loads((Path(__file__).parent/'fixtures/recording_dec07/choices.json').read_text(encoding='utf8'))['records']


class Dec07Choices(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tracker = ChoiceTracker(EvidenceStore(directory.name))

    def test_real_delayed_closures_confirm_exact_ids(self):
        for saved, expected in zip(RECORDS[:2], (2015, 3010)):
            record = copy.deepcopy(saved)
            self.tracker.records = {record['choice_id']: record}
            self.tracker.observation_epoch = record['observation_epoch']
            self.tracker._reconcile_game_log(record, record['panel_close_evidence']['verified_at'])
            self.assertEqual(record['status'], 'confirmed')
            self.assertEqual(record['brush_effect_id'], expected)

    def test_late_close_without_closure_or_with_later_visible_cards_cannot_confirm(self):
        for change in ('closure', 'visible', 'epoch'):
            record = copy.deepcopy(RECORDS[0])
            self.tracker.records = {record['choice_id']: record}
            self.tracker.observation_epoch = record['observation_epoch']
            if change == 'closure': record.pop('panel_close_evidence')
            if change == 'visible': record['last_visible_at'] = record['closed_at']-.1
            if change == 'epoch': self.tracker.observation_epoch += 1
            self.tracker._reconcile_game_log(record, record['closed_at']+1)
            self.assertNotEqual(record['status'], 'confirmed')

    def test_first_stage_interruption_requires_log_and_two_matching_effect_cards(self):
        for mode in ('valid', 'missing_log', 'extra_log', 'different_session', 'one_card'):
            records = copy.deepcopy(RECORDS[2:])
            first, unknown, second = records
            log = first['game_log_observation']
            self.tracker.records = {r['choice_id']:r for r in records}
            self.tracker.game_logs = [(first['session'], log['ts'], log['received_at'], log['name'])]
            if mode == 'missing_log': self.tracker.game_logs = []
            if mode == 'extra_log': self.tracker.game_logs.append((first['session'], log['ts']+.1, log['received_at'], log['name']))
            if mode == 'different_session': second['session'] = 'another'
            if mode == 'one_card': second['cards'][1] = None
            self.tracker._resolve_previous(second)
            if mode == 'valid':
                self.assertEqual(first['selected'], 'stack')
                self.assertEqual(first['confirmation_source'], 'stage2_cards_and_game_log')
            else:
                self.assertNotEqual(first['status'], 'confirmed')

    def test_same_epoch_unknown_animation_does_not_break_stage_link(self):
        records = copy.deepcopy(RECORDS[2:])
        for r in records: r['observation_epoch'] = 4
        self.tracker.records = {r['choice_id']:r for r in records}
        self.tracker._resolve_previous(records[-1])
        self.assertEqual(records[0]['selected'], 'stack')


class CardSamplingTests(unittest.TestCase):
    def test_new_offer_uses_verified_card_edges_without_full_grid_search(self):
        root = Path(__file__).parent/'fixtures/brush_panel_layout'
        for stage in (1,2):
            image = cv2.imdecode(np.fromfile(str(root/f'brush_panel_user_stage{stage}.jpg'), np.uint8), 1)
            for factor in (.75,1.,1.25):
                frame=cv2.resize(image,None,fx=factor,fy=factor)
                scale=min(1.,1280/frame.shape[1])
                hint=Rect(*(round(v*factor*scale) for v in (173,128,639,650)))
                with (patch('huahua_assistant.geometry.locate_grid',side_effect=AssertionError('full scan')),
                      patch('huahua_assistant.geometry.refine_grid',side_effect=AssertionError('refit'))):
                    _,found=detect_cards(frame,hint,refresh_grid=False)
                self.assertIsNotNone(found)
                self.assertEqual(len(found[1]),2)

    def test_empty_frame_does_not_become_an_offer_at_cached_coordinates(self):
        _,found=detect_cards(np.zeros((900,1600,3),np.uint8),Rect(200,100,550,550),refresh_grid=False)
        self.assertIsNone(found)


class Dec07Boundaries(unittest.TestCase):
    def setUp(self):
        self.recorder = AutomaticRunRecorder(path=None, stable_frames=2)
        self.addCleanup(self.recorder.close)

    def test_into_immediately_arms_card_sampler_before_board_exists(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        service = BrushEvidenceService(MouseClickMonitor(), store=EvidenceStore(temp.name))
        obj = SimpleNamespace(_recording_lock=threading.RLock(), run_recorder=self.recorder, brush_evidence=service)
        with patch.object(app.time, 'time', return_value=100):
            app.HuahuaApp._route_recording_events(obj, [SimpleNamespace(kind='into')])
        session = self.recorder.session_id
        self.assertEqual(service.session, session)
        self.assertIsNotNone(session)
        self.assertIsNone(self.recorder.initial_board)
        self.recorder._emit('brush_choice_confirmed', {'choice_id':'early'}, 101)
        self.recorder.process(_snapshot([_blank_tile(i) for i in range(36)], current=_current()), observed_at=110)
        self.assertEqual(self.recorder.session_id, session)
        self.assertIn('early', json.dumps(self.recorder._events))
        self.assertIsNotNone(self.recorder.initial_board)

    def test_finish_does_not_discard_already_captured_last_placement(self):
        obj = SimpleNamespace(_recording_lock=threading.RLock(), run_recorder=self.recorder,
                              _recording_boundary_received_at=100)
        with patch.object(app.time, 'time', return_value=110):
            app.HuahuaApp._route_recording_events(obj, [SimpleNamespace(kind='finish')])
        self.assertEqual(obj._recording_boundary_received_at, 100)

    def test_terminal_candidate_overrides_old_stable_board_and_end_animation(self):
        old = [_paint_tile(i, 'monster', 2, subtype='鼠人') if i < 23 else
               _blank_tile(i, 'blocked' if i < 26 else 'void') for i in range(36)]
        old[22] = _blank_tile(22)
        first = list(old)
        for i in (18,19,20,21): first[i] = _blank_tile(i)
        self.recorder.process(_snapshot(first, current=_current()), observed_at=10)
        self.recorder.process(_snapshot(old, current=_current()), observed_at=30)
        full = list(old); full[22] = _paint_tile(22, 'monster', 1, subtype='鼠人')
        self.recorder.process(_snapshot(full), observed_at=33.06)
        self.assertIsNotNone(self.recorder._terminal_snapshot)
        animation = [replace(t, state='void') if t.state == 'blocked' else t for t in full]
        ended = []
        original = self.recorder._emit
        def emit(kind, payload, *args, **kwargs):
            if kind == 'run_finished': ended.append(payload)
            return original(kind, payload, *args, **kwargs)
        with patch.object(self.recorder, '_emit', side_effect=emit):
            self.recorder.process(_snapshot(animation), observed_at=34, run_boundary='finished')
        self.assertEqual(ended[0]['final_board']['terrain_counts']['blocked'], 3)
        self.assertEqual(ended[0]['final_board']['terrain_counts'].get('blank', 0), 0)

    def test_full_board_terrain_animation_never_starts_new_ui_run(self):
        case = TerminalWithoutPanelsTests(); case.setUp()
        self.assertFalse(app._looks_like_new_run(case.after, None))

    def test_terminal_continuity_allows_measured_three_second_analysis(self):
        saved=json.loads((Path(__file__).parent/'fixtures/recording_dec07/terminal.json').read_text(encoding='utf8'))
        prior, rejected=saved['prior_step'],saved['rejected_terminal']
        states={'V':TileState.VOID,'K':TileState.BLOCKED,'B':TileState.BLANK,'P':TileState.PAINT}
        tiles=tuple(TileObservation(row=i//6,col=i%6,rect=Rect(i%6*100,i//6*100,100,100),
            state=states[t['state']],confidence=t['confidence'],features={},
            paint_category=PaintCategory(t['c']),paint_level=t['l'],paint_subtype=t['s'],
            paint_level_confidence=t['level_confidence'],paint_is_treasure=bool(t['t']))
            for i,t in enumerate(prior['observed_tiles']))
        before=SceneObservation(board=BoardObservation(Rect(*prior['quality']['layout']['rect']),prior['board']['score'],tiles),regions=())
        after=replace(before,board=replace(before.board,score=rejected['board']['score'],tiles=tuple(
            replace(t,state=TileState.PAINT,paint_category=PaintCategory.MONSTER,paint_level=1)
            if t.state==TileState.BLANK else t for t in tiles)))
        self.assertEqual(app._compact_board_summary(after)['states'],rejected['board']['states'])
        with patch.object(app.time, 'time', return_value=rejected['quality']['observed_at']):
            quality = app._quick_capture_quality(after, rejected['quality']['elapsed'],
                capture_source=prior['quality']['capture_source'], previous_scene=before,previous_quality=prior['quality'])
        self.assertTrue(quality['ok'])
        self.assertEqual(quality['reason'], 'terminal_board_continuity')
