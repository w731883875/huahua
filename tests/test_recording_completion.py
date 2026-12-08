"""Exercise delayed OCR through durable logs, session summaries and replay."""
import copy
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from huahua_assistant.brush_recording import BrushEvidenceService, EvidenceStore
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.run_recorder import AutomaticRunRecorder
from huahua_assistant.recording_integrity import brush_coverage
from scripts.replay_auto_run import load_records, split_runs, finished_runs, describe_brush_choices
from scripts.replay_recent_runs import make_run
from tests.test_recent_replay import archive, snapshot

FIXTURE = Path(__file__).parent/'fixtures/recording_dec07/choices.json'


class CompletionTests(unittest.TestCase):
    def test_late_ocr_persists_to_original_run_without_another_board_frame(self):
        originals = json.loads(FIXTURE.read_text('utf8'))['records'][:2]
        for original, expected in zip(originals, (2015, 3010)):
            with self.subTest(id=expected), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                recorder = AutomaticRunRecorder(path=root/'auto.jsonl', external_brush_choices=True)
                self.addCleanup(recorder.close)
                record = copy.deepcopy(original)
                recorder.process(None, observed_at=record['observed_at']-1, run_boundary='new_run')
                session = recorder.session_id
                service = BrushEvidenceService(MouseClickMonitor(), store=EvidenceStore(root/'brush'),
                                               on_choices=recorder.record_brush_choices)
                service.context(session, None)
                record['session'] = session
                record['observation_epoch'] = service.tracker.observation_epoch
                cards = record['cards']
                record['cards'] = [None, None]
                record['stage'] = 'unknown'
                event = record.pop('game_log_observation')
                record.pop('game_log_confirmation', None)
                service.tracker.records[record['choice_id']] = record
                with patch('huahua_assistant.brush_recording.time.time', return_value=event['received_at']):
                    service.game_events([SimpleNamespace(kind='brush_click', name=event['name'],
                                                        game_time=datetime.fromtimestamp(event['ts']))])
                self.assertEqual(record['status'], 'unread')
                recorder.process(None, observed_at=record['closed_at']+10, run_boundary='finished')
                service.context(None, None, boundary=True)
                saved_frame = snapshot(t=2)
                saved_frame['recording_evidence'] = {'session': session, 'brush_choices': service.evidence(session)}
                payload = archive(steps=[saved_frame])
                recorder.process(None, observed_at=record['closed_at']+11, run_boundary='new_run')
                new_session = recorder.session_id
                service.context(new_session, None)
                # Simulate the OCR worker returning retained card text after redraw.
                service.tracker.reading(record['choice_id'], cards)
                # Repeated publication cannot produce duplicate confirmed events.
                recorder.record_brush_choices(service.evidence(session)['choices'])
                recorder.close()
                runs = split_runs(load_records(root/'auto.jsonl'))
                self.assertEqual(len(runs), 2)
                self.assertEqual(len(finished_runs(runs)), 1)
                outcomes = [r for r in runs[0] if r['event'] == 'brush_choice_confirmed']
                self.assertEqual([r['payload']['brush_effect_id'] for r in outcomes], [expected])
                self.assertTrue(outcomes[0]['after_finish'])
                self.assertTrue(any(str(expected) in text for text in describe_brush_choices(runs[0])))
                self.assertEqual(runs[1][0]['session'], new_session)
                self.assertFalse(any(r['event'] == 'brush_choice_confirmed' for r in runs[1]))
                self.assertEqual(len({r['sequence'] for r in runs[0]}), len(runs[0]))
                summary = json.loads((root/'brush'/'sessions'/(session+'.json')).read_text('utf8'))
                self.assertEqual(summary['coverage']['effect_ids'], [expected])
                self.assertEqual(summary['coverage']['matched_confirmations'], 1)
                self.assertTrue(summary['coverage']['closed'])
                replay = make_run(payload, 1, {}, load_records(root/'auto.jsonl'),
                                  service.store.records(), {session: summary})
                self.assertEqual(replay['brush_sessions'][0]['coverage']['effect_ids'], [expected])
                self.assertIsNone(replay['steps'][0]['selection']['selected'])

    def test_missing_entire_offer_is_durable_and_cannot_be_called_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EvidenceStore(directory)
            service = BrushEvidenceService(MouseClickMonitor(), store=store)
            service.context('run-a', None)
            event = SimpleNamespace(kind='brush_click', name='S8_HZXY_DrawPaper_Brushwork_Click',
                                    game_time=datetime.fromtimestamp(1796619382.319))
            service.game_events([event, event])
            service.context(None, None, boundary=True)
            restarted = BrushEvidenceService(MouseClickMonitor(), store=store)
            summary = restarted.session_summary('run-a')
            self.assertEqual(summary['coverage']['logged_confirmations'], 1)
            self.assertEqual(summary['coverage']['status'], 'incomplete')
            self.assertEqual(summary['coverage']['unmatched'][0]['reason'], 'no_captured_choice')

    def test_repeated_stage_two_ocr_does_not_emit_temporary_retractions(self):
        with tempfile.TemporaryDirectory() as directory:
            changes = []
            service = BrushEvidenceService(MouseClickMonitor(), store=EvidenceStore(directory),
                on_choices=lambda records: changes.extend(copy.deepcopy(records)))
            records = copy.deepcopy(json.loads(FIXTURE.read_text('utf8'))['records'][2:])
            for record in records:
                record['observation_epoch'] = 4
                service.tracker.records[record['choice_id']] = record
            service.tracker._resolve_previous(records[-1])
            changes.clear()
            service.tracker.reading(records[-1]['choice_id'], records[-1]['cards'])
            parent_updates = [r for r in changes if r['choice_id'] == records[0]['choice_id']]
            self.assertTrue(parent_updates)
            self.assertTrue(all(r['status'] == 'confirmed' for r in parent_updates))

    def test_one_choice_cannot_cover_two_logged_confirmations(self):
        choice = {'choice_id': 'a', 'stage': 'effect', 'status': 'confirmed', 'brush_effect_id': 2005,
                  'observed_at': 10, 'closed_at': 12}
        coverage = brush_coverage([choice], [{'ts': 11}, {'ts': 11.5}])
        self.assertEqual(coverage['matched_confirmations'], 1)
        self.assertEqual(coverage['status'], 'incomplete')

    def test_late_retraction_does_not_leave_a_confirmed_final_id(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = AutomaticRunRecorder(path=Path(directory)/'auto.jsonl', external_brush_choices=True)
            self.addCleanup(recorder.close)
            recorder.process(None, observed_at=100, run_boundary='new_run')
            session = recorder.session_id
            choice = {'choice_id':'a', 'session':session, 'status':'confirmed', 'brush_effect_id':2005}
            recorder.record_brush_choices([choice])
            recorder.process(None, observed_at=110, run_boundary='finished')
            recorder.process(None, observed_at=111, run_boundary='new_run')
            recorder.record_brush_choices([{**choice, 'status':'unconfirmed', 'brush_effect_id':None}])
            recorder.close()
            runs = split_runs(load_records(Path(directory)/'auto.jsonl'))
            self.assertEqual(runs[0][-1]['event'], 'brush_choice_retracted')
            self.assertEqual(len(finished_runs(runs)), 1)


if __name__ == '__main__':
    unittest.main()
