"""Dec 4 regressions: real retained choices/times, explicitly reconstructed closure evidence."""
import copy
import json
import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from huahua_assistant.app import HuahuaApp
from huahua_assistant.game_log import GameLogEvent
from huahua_assistant.brush_recording import BrushEvidenceService, ChoiceTracker, EvidenceStore, choice_at_time
from huahua_assistant.models import Rect
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.run_recorder import AutomaticRunRecorder
from test_run_recorder import _snapshot, _blank_tile, _paint_tile, _current

FIXTURE = Path(__file__).parent / 'fixtures/recording_dec04'
SAVED = json.loads((FIXTURE / 'record.json').read_text(encoding='utf8'))
EVENT = 'S8_HZXY_DrawPaper_Brushwork_Click'


class RedrawBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'runs.jsonl'
        self.recorder = AutomaticRunRecorder(self.path, stable_frames=1)
        self.addCleanup(self.recorder.close)
        self.tiles = [_blank_tile(i) for i in range(36)]
        self.tiles[0] = _paint_tile(0, 'monster', 1)
        self.snap = _snapshot(self.tiles, current=_current())

    def events(self):
        self.recorder.close()
        return [json.loads(s) for s in self.path.read_text(encoding='utf8').splitlines()]

    def test_three_games_end_independently_even_when_redraw_has_no_board(self):
        # Actual sequence: Into, redraw Into, Finish, Into, redraw Into.
        boundaries = [e for e in SAVED['events'] if e['kind'] in ('into', 'finish')]
        sessions = []
        for e in boundaries:
            ts = e['received_at']
            result = self.recorder.process(None, observed_at=ts,
                run_boundary='new_run' if e['kind'] == 'into' else 'finished')
            if e['kind'] == 'into':
                self.assertEqual(result.phase, 'waiting')
            else:
                full = _snapshot([_paint_tile(i, 'monster', 2) for i in range(36)])
                self.recorder.process(full, observed_at=ts+.1)
            if e['kind'] == 'into' and e is not boundaries[-1]:
                for delay in (.1, .2):
                    self.recorder.process(None, observed_at=ts+delay)
                sessions.append(self.recorder.process(self.snap, observed_at=ts+.5).session_id)
        finished = [e for e in self.events() if e['event'] == 'run_finished']
        self.assertEqual(len(sessions), 3)
        self.assertEqual([e['session'] for e in finished], sessions)
        self.assertEqual([e['payload']['reason'] for e in finished],
                         ['game_log_new_run', 'game_log_finish', 'game_log_new_run'])
        self.assertEqual(len(set(sessions)), 3)

    def test_new_session_has_no_old_brush_evidence(self):
        old = self.recorder.process(self.snap, observed_at=10)
        self.recorder._emit('brush_choice_confirmed', {'choice_id': 'old'}, 11)
        self.recorder.process(None, observed_at=12, run_boundary='new_run')
        new = self.recorder.process(self.snap, observed_at=13)
        self.assertNotEqual(old.session_id, new.session_id)
        self.assertNotIn('old', json.dumps(new.evidence))
        ended = next(e for e in self.events() if e['event'] == 'run_finished')
        self.assertIn('old', json.dumps(ended))

    def test_finish_survives_missing_frame_and_saves_fresh_terminal(self):
        self.recorder.process(self.snap, observed_at=10)
        self.recorder.process(None, observed_at=12, run_boundary='finished')
        self.recorder.process(None, observed_at=12.2)
        full = _snapshot([_paint_tile(i, 'monster', 2) for i in range(36)])
        self.recorder.process(full, observed_at=12.5)
        ended = next(e for e in self.events() if e['event'] == 'run_finished')
        self.assertEqual(ended['payload']['reason'], 'game_log_finish')
        self.assertEqual(ended['payload']['final_board']['terrain_counts'].get('blank', 0), 0)

    def test_boundary_is_dispatched_without_waiting_for_frame_and_in_batch_order(self):
        self.recorder.process(self.snap, observed_at=10)
        app = SimpleNamespace(_recording_lock=threading.RLock(), run_recorder=self.recorder)
        with patch('huahua_assistant.app.time.time', return_value=12):
            HuahuaApp._route_recording_events(app, [SimpleNamespace(kind='finish'), SimpleNamespace(kind='into')])
        self.assertIsNotNone(self.recorder._pending_log_new_run)
        self.recorder.process(self.snap, observed_at=13)
        events = self.events()
        self.assertEqual([e['payload']['reason'] for e in events if e['event'] == 'run_finished'], ['game_log_finish'])
        self.assertEqual(len([e for e in events if e['event'] == 'run_started']), 2)

    def test_frame_captured_before_boundary_cannot_seed_new_session(self):
        seen = []
        app = SimpleNamespace(_recording_lock=threading.RLock(), _recording_boundary_received_at=20,
            _record_auto_snapshot_locked=lambda snapshot, capture: seen.append(snapshot))
        HuahuaApp._record_auto_snapshot(app, self.snap, SimpleNamespace(captured_wall_time=19))
        HuahuaApp._record_auto_snapshot(app, self.snap, SimpleNamespace(captured_wall_time=21))
        self.assertEqual(seen, [None, self.snap])


class SavedChoiceReconciliationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tracker = ChoiceTracker(EvidenceStore(temp.name))

    def replay(self, prefix, *, delay=None, mutate=None):
        # Replay the saved detector decision and verified grid closure, not
        # invented highlight pixels. Only two early crops survived originally.
        r = copy.deepcopy(next(r for r in SAVED['records'] if r['choice_id'].startswith(prefix)))
        if mutate:
            mutate(r)
        self.tracker.records = {r['choice_id']: r}
        self.tracker.observation_epoch = r['observation_epoch']
        event = min((e for e in SAVED['events'] if e['kind'] == 'brush_click'),
                    key=lambda e: abs(datetime.fromisoformat(e['game_time']).timestamp()-r['closed_at']))
        ts = datetime.fromisoformat(event['game_time']).timestamp()
        received = event['received_at'] if delay is None else ts+delay
        r.pop('game_log_observation', None)
        self.tracker.observe_game_log(r['session'], ts, received, EVENT)
        return r, received

    def test_four_failed_choices_resolve_and_one_without_selection_stays_unknown(self):
        for prefix, expected in [('48424a', 3014), ('5f0b91', 1006), ('4021ad', 3014),
                                 ('39835', 2004), ('f08553', None)]:
            with self.subTest(prefix=prefix):
                r, resolved = self.replay(prefix)
                self.assertEqual(r.get('brush_effect_id'), expected)
                if expected:
                    self.assertEqual(r['status'], 'confirmed')
                    self.assertIsNone(choice_at_time(r, resolved-.001)['brush_effect_id'])

    def test_delivery_age_does_not_replace_occurrence_time(self):
        r, received = self.replay('4021ad', delay=15)
        self.assertEqual(r['brush_effect_id'], 3014)
        self.assertEqual(r['resolved_at'], received)

    def test_closing_highlight_needs_verified_closure(self):
        r, _ = self.replay('39835', mutate=lambda r: r.pop('panel_close_evidence'))
        self.assertIsNone(r.get('brush_effect_id'))

    def test_post_confirmation_reselection_cannot_supply_choice(self):
        r, _ = self.replay('39835', mutate=lambda r: r.update(selection_history=[
            {'index': 0, 'first_seen': r['observed_at'], 'last_seen': r['observed_at']}]))
        self.assertIsNone(r.get('brush_effect_id'))

    def test_new_session_epoch_rejects_delayed_event(self):
        r = copy.deepcopy(next(r for r in SAVED['records'] if r['choice_id'].startswith('4021ad')))
        self.tracker.records[r['choice_id']] = r
        self.tracker.observation_epoch = r['observation_epoch']
        self.tracker.boundary(r['closed_at']+1)
        self.tracker.observe_game_log(r['session'], 1796361126.01, r['closed_at']+5, EVENT)
        self.assertIsNone(r.get('brush_effect_id'))
        self.assertEqual(r['confirmation_checks']['game_log']['reason'], 'observation_interrupted')

    def test_second_closing_highlight_frame_does_not_revoke_valid_evidence(self):
        def second_frame(r):
            candidate = r['selection_candidate']
            first = candidate['first_seen']
            candidate.update(frames=2, ts=first+.12)
            r.update(selected_index=candidate['index'], selection_at=candidate['ts'], selection_source='selection_frame',
                     visual_selection={'index':candidate['index'], 'ts':candidate['ts'],
                                       'first_seen':first, 'validated_at':candidate['ts']})
        r, _ = self.replay('39835', mutate=second_frame)
        self.assertEqual(r['brush_effect_id'], 2004)

    def test_retain_selected_pixels_after_two_early_samples(self):
        r = next(r for r in SAVED['records'] if r['choice_id'].startswith('48424a'))
        sample = r['samples'][0]
        cards = [cv2.imdecode(np.fromfile(str(FIXTURE / n), np.uint8), 1) for n in sample['images']]
        rects = tuple(Rect(1000, 400+i*150, c.shape[1], c.shape[0]) for i,c in enumerate(cards))
        with patch('huahua_assistant.brush_recording.selected_card', return_value=None):
            key, _ = self.tracker.observe(cards, rects, None, geometry=(1,0,0,1922,1030), session='s', ts=10)
            self.tracker.observe(cards, rects, None, geometry=(1,0,0,1922,1030), session='s', ts=10.5)
        same, retain = self.tracker.observe(cards, rects, None, geometry=(1,0,0,1922,1030), session='s', ts=10.7)
        self.assertEqual(same, key)
        self.assertTrue(retain)
        self.assertEqual(self.tracker.records[key]['retained_selection_index'], 1)

    def test_verified_cached_text_prevents_false_split_on_bad_new_bounds(self):
        r = next(r for r in SAVED['records'] if r['choice_id'].startswith('492aa5'))
        cards = [cv2.imdecode(np.fromfile(str(FIXTURE / n), np.uint8), 1) for n in r['samples'][0]['images']]
        geometry = (1,0,0,1922,1030)
        board = Rect(333,255,628,628)
        rects = tuple(Rect(1050,400+i*150,c.shape[1],c.shape[0]) for i,c in enumerate(cards))
        frame = np.zeros((1030,1922,3), np.uint8)
        for rect, card in zip(rects,cards):
            frame[rect.y:rect.bottom,rect.x:rect.right] = card
        service = BrushEvidenceService(MouseClickMonitor(), store=self.tracker.store)
        service.tracker = self.tracker
        service.session = 's'
        service._accept_sample(frame,(board,rects,None),geometry,10,'s',[],board=board)
        key = self.tracker.active
        bad = tuple(Rect(r.x,r.y-25,r.w,r.h) for r in rects)
        service._accept_sample(frame,(board,bad,None),geometry,10.5,'s',[],board=board)
        self.assertEqual(self.tracker.active,key)

    def test_confirmation_arriving_before_offer_processing_is_retained(self):
        r = copy.deepcopy(next(r for r in SAVED['records'] if r['choice_id'].startswith('48424a')))
        event = r['game_log_observation']
        service = BrushEvidenceService(MouseClickMonitor(), store=self.tracker.store)
        service.tracker = self.tracker
        service.game_events([GameLogEvent(EVENT, 'brush_click', 0,
                            datetime.fromtimestamp(event['ts']).astimezone())])
        service.context(r['session'], None)
        self.assertEqual(len(self.tracker.game_logs), 1)
        self.assertFalse(service._pending_game_events)
        # The capture started before the event, but processing completed later.
        for sample in r['samples']:
            cards = [cv2.imdecode(np.fromfile(str(FIXTURE / n), np.uint8), 1) for n in sample['images']]
            rects = tuple(Rect(1000,400+i*150,c.shape[1],c.shape[0]) for i,c in enumerate(cards))
            key, _ = self.tracker.observe(cards,rects,None,geometry=(1,0,0,1922,1030),
                                          session=r['session'],ts=sample['captured_at'])
        self.assertEqual(self.tracker.records[key]['game_log_observation']['ts'],event['ts'])

    def test_second_redraw_discards_logs_queued_for_first_pending_run(self):
        service = BrushEvidenceService(MouseClickMonitor(), store=self.tracker.store)
        event = GameLogEvent(EVENT,'brush_click',0,datetime.now().astimezone())
        service.context(None,None,boundary=True)
        service.game_events([event])
        service.context(None,None,boundary=True)
        service.context('new',None)
        self.assertFalse(service.tracker.game_logs)


if __name__ == '__main__':
    unittest.main()
