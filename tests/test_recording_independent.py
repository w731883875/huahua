"""End-to-end contracts for the independent brush recorder."""
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from huahua_assistant import affix_stats, brush_recording, game_log, learning
from huahua_assistant.app import HuahuaApp
from huahua_assistant.brush_recording import BrushEvidenceService, EvidenceStore
from huahua_assistant.brush_review import write_report
from huahua_assistant.codes import resolve_affix
from huahua_assistant.models import Rect
from huahua_assistant.mouse_monitor import MouseClickMonitor
from huahua_assistant.recording_integrity import brush_coverage, choice_summary
from huahua_assistant.run_recorder import AutomaticRunRecorder
from scripts.replay_auto_run import load_records, split_runs
from test_auto_follow_log_trigger import _app
from test_run_recorder import _snapshot, _paint_tile, _blank_tile, _current


def effect(sid, key, value=2002):
    return dict(session=sid, stage="effect", status="confirmed", choice_id=key, brush_effect_id=value)


class IndependentRecorderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = EvidenceStore(self.root / "evidence", mode="auto")
        self.service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        self.log = self.root / "events.log"
        self.log.touch()
        self.recorder = AutomaticRunRecorder(path=self.root / "runs.jsonl", external_brush_choices=True)
        self.addCleanup(self.recorder.close)
        self.service.on_choices = self.recorder.record_brush_choices
        self.stub = _app(watcher=None, pump=None)
        self.stub._record_auto_snapshot_locked = HuahuaApp._record_auto_snapshot_locked.__get__(self.stub)
        self.stub.run_recorder = self.recorder
        self.stub.brush_evidence = self.service
        self.watcher = game_log.GameLogWatcher(self.log, recording_sink=self.stub._route_recording_events)
        self.stub.game_log_watcher = self.watcher
        self.watcher._attach()
        # Drive polls manually, but let the UI consume the live watcher's queue.
        self.watcher._thread = Mock()
        self.watcher._thread.is_alive.return_value = True

    def append(self, *names):
        with self.log.open("a", encoding="utf8") as f:
            for i, name in enumerate(names):
                f.write(f"[2026.12.07-04.53.4{i}:100][232]TLLua: Display: [Game] AudioMgr@PlayAudio  "
                        f"AudioEnum  == S8_HZXY_DrawPaper_{name}\n")
        self.watcher._poll_once()

    def test_into_and_confirmation_before_ui_drain_only_once(self):
        self.append("Into", "Brushwork", "Brushwork_Click")
        sid = self.service.session
        self.assertTrue(sid)
        self.assertTrue(self.service.wake_capture.is_set())
        self.assertGreater(self.service._burst_until, 0)
        self.assertEqual(self.service.session_summary(sid)["coverage"]["logged_confirmations"], 1)
        with patch("huahua_assistant.app.record_observation"), patch.object(self.stub, "_route_recording_events") as route:
            HuahuaApp._consume_game_log_events(self.stub)
        route.assert_not_called()
        self.assertEqual(self.service.session, sid)
        self.assertEqual(self.stub.game_log_event_count, 3)

    def test_failed_route_keeps_following_batch_in_order(self):
        with patch.object(self.watcher, "_recording_sink", side_effect=OSError):
            self.append("Into")
        self.append("Brushwork_Click")
        self.assertIsNone(self.service.session)
        with patch("huahua_assistant.app.record_observation"):
            HuahuaApp._consume_game_log_events(self.stub)
        self.assertEqual(len(self.service.tracker.game_logs), 1)
        self.assertFalse(self.watcher._recording_fallback)

    def test_paused_signal_stays_unmatched_even_after_resume(self):
        self.service.stop("window_overlap")
        self.service.game_events([SimpleNamespace(kind="brush_click", game_time=datetime.fromtimestamp(12, timezone.utc),
                                  name="S8_HZXY_DrawPaper_Brushwork_Click")])
        self.service.stop_event.clear()
        self.service.context("s", None)
        self.service.context(None, None, boundary=True)
        self.assertFalse(self.service.tracker.game_logs)
        saved = next(self.store.sessions())
        record = dict(effect("s", "x"), observed_at=10, closed_at=13)
        report = brush_coverage([record], saved["confirmations"])
        self.assertEqual(report["unmatched"][0]["reason"], "window_overlap")
        self.assertFalse(report["matched"])
        write_report(self.store, self.root / "report.html")
        self.assertIn("工具遮挡游戏", (self.root / "report.html").read_text("utf8"))

    def test_signal_does_not_steal_another_confirmed_card(self):
        record = dict(effect("s", "x"), observed_at=10, closed_at=13, game_log_confirmation={"ts": 12})
        report = brush_coverage([record], [{"ts": 11}, {"ts": 12}])
        self.assertEqual([r["ts"] for r in report["matched"]], [12])

    def test_only_verified_transition_links_round_ids(self):
        first = dict(session="s", choice_id="D", stage="direction", observed_at=10,
                     status="confirmed", next_choice_id="E")
        second = dict(effect("s", "E"), observed_at=11)
        def rounds():
            return [c["round_id"] for c in choice_summary("s", [second, first])["choices"]]
        self.assertEqual(rounds(), ["D", "D"])
        first["status"] = "unconfirmed"
        self.assertEqual(rounds(), ["D", "E"])
        self.assertNotIn("round_id", second)

    def test_two_late_results_stay_on_original_run_with_unique_sequences(self):
        rec = self.recorder
        board = [_paint_tile(i, "monster", 2, subtype="鼠人") for i in range(36)]
        rec.process(_snapshot(board[:-1]+[_blank_tile(35)], current=_current()), observed_at=10)
        sid = rec.session_id
        rec.process(_snapshot(board), observed_at=30, run_boundary="finished")
        rec.record_brush_choices([effect(sid, "A", 2001)])
        rec.process(None, observed_at=32, run_boundary="new_run")
        rec.record_brush_choices([effect(sid, "B")])
        rec.close()
        runs = split_runs(load_records(self.root / "runs.jsonl"))
        self.assertEqual(len(runs), 2)
        self.assertEqual([(r["sequence"], r["payload"]["brush_effect_id"]) for r in runs[0]
                          if r["event"] == "brush_choice_confirmed"], [(2, 2001), (3, 2002)])
        self.assertFalse(any(r["event"] == "brush_choice_confirmed" for r in runs[1]))

    def test_writer_retries_without_needing_a_new_card(self):
        rec = self.recorder
        rec.process(None, run_boundary="new_run")
        with patch.object(rec._writer, "submit", return_value=False):
            rec.record_brush_choices([effect(rec.session_id, "A")])
        rec.process(None)
        rec.close()
        rows = load_records(self.root / "runs.jsonl")
        self.assertEqual(sum(r["event"] == "brush_choice_confirmed" for r in rows), 1)

    def test_restart_reconciles_disk_error_once_and_preserves_retraction(self):
        rec = self.recorder
        rec.process(None, run_boundary="new_run")
        sid = rec.session_id
        path = self.root / "runs.jsonl"
        original = rec._writer._write_line

        def fail_choice(handle, row):
            if row["event"] == "brush_choice_confirmed":
                raise OSError("disk full")
            original(handle, row)

        with patch.object(rec._writer, "_write_line", side_effect=fail_choice):
            self.service.tracker._write(dict(effect(sid, "A"), closed_at=12))
            rec.close()
        self.assertFalse(rec.close_report()["settled"])
        self.store.write(effect(sid, "legacy"))
        self.store.write(dict(effect("unrelated", "X"), sync_run_log=True))
        for status in ("confirmed", "confirmed", "unconfirmed", "unconfirmed"):
            self.store.write(dict(effect(sid, "A"), status=status, sync_run_log=True))
            fresh = AutomaticRunRecorder(path=path, external_brush_choices=True)
            try:
                service = BrushEvidenceService(MouseClickMonitor(), store=self.store,
                                               on_recover=fresh.reconcile_brush_choices)
                service._recover_pending()
            finally:
                fresh.close()
        rows = load_records(path)
        self.assertEqual([r["event"] for r in rows],
                         ["run_started", "brush_choice_confirmed", "brush_choice_retracted"])
        self.assertEqual([r["sequence"] for r in rows], [0, 1, 2])
        self.assertTrue(all(r["session"] == sid for r in rows))
        self.assertEqual([r["payload"]["choice_id"] for r in rows[1:]], ["A", "A"])

    def test_unsubmitted_choice_is_reported_at_close(self):
        rec = self.recorder
        rec.process(None, run_boundary="new_run")
        with patch.object(rec._writer, "submit", return_value=False):
            rec.record_brush_choices([effect(rec.session_id, "A")])
            rec.close()
        self.assertFalse(rec.close_report()["settled"])
        self.assertEqual(rec.close_report()["pending"], 1)

    def test_board_pump_restart_does_not_pause_or_resubmit(self):
        self.append("Into")
        self.stub.auto_follow_pump = Mock()
        HuahuaApp._stop_auto_follow_pump(self.stub, wait=True, keep_brush=True)
        self.assertFalse(self.service.stop_event.is_set())
        self.stub.mouse_click_monitor = self.service.monitor
        with patch.object(self.recorder, "record_brush_choices") as submit:
            HuahuaApp._record_auto_snapshot_locked(self.stub, None, SimpleNamespace(window=None, image=None))
        submit.assert_not_called()

    def test_stale_board_does_not_drain_new_clicks_or_rearm_finished_session(self):
        self.append("Into")
        self.stub.mouse_click_monitor = Mock()
        self.stub.mouse_click_monitor.drain.return_value = []
        HuahuaApp._record_auto_snapshot(self.stub, None, SimpleNamespace(captured_wall_time=1))
        self.stub.mouse_click_monitor.drain.assert_not_called()
        self.stub._route_recording_events([SimpleNamespace(kind="finish")])
        HuahuaApp._record_auto_snapshot_locked(self.stub, None, SimpleNamespace(window=None, image=None))
        self.assertIsNone(self.service.session)

    def test_image_io_failure_still_reads_card_with_retry(self):
        service = self.service
        service.context("s", None)
        rects = (Rect(10, 10, 120, 40), Rect(10, 60, 120, 40))
        frame = np.zeros((180, 180, 3), dtype=np.uint8)
        with patch.object(self.store, "save_crop", side_effect=OSError):
            service._accept_sample(frame, (None, rects, None), (1, 0, 0, 180, 180), 10, "s", [])
        key = service.tracker.active
        name = resolve_affix("2002").display_name
        service.close_event.set()
        with patch.object(brush_recording.windows_ocr, "recognize_chinese_lines",
                          side_effect=[[]]*5 + [[name], [name]]):
            service._work()
        record = self.store.records()[key]
        self.assertEqual(record["cards"][0]["brush_effect_id"], 2002)
        self.assertEqual(record["samples"][0]["images"], [None, None])
        self.assertEqual(record["status"], "observed")

    def test_auto_mode_enforces_audit_and_removes_text_everywhere(self):
        crop = np.zeros((40, 100, 3), dtype=np.uint8)
        self.assertEqual(self.store.mode, "validation")
        self.assertTrue(self.store.save_crop(crop))
        with patch.object(EvidenceStore, "audit", return_value={"eligible": True}):
            store = EvidenceStore(self.root / "ids", mode="auto")
        self.assertEqual(store.mode, "id_only")
        self.assertIsNone(store.save_crop(crop))
        service = BrushEvidenceService(MouseClickMonitor(), store=store)
        record = dict(effect("s", "A"), selected="private", paint_observation={"brush_text": "private"},
                      cards=[{"stage": "effect", "name": "private", "brush_effect_id": 2002}],
                      samples=[{"ocr_lines": ["private"]}])
        store.write(record)
        self.assertNotIn("private", json.dumps(store.records()))
        self.assertNotIn("private", json.dumps(service._compact_choice(record)))

    def test_appearances_include_both_slots_and_refresh_without_selection(self):
        row = {"event": "run_started", "session": "s"}
        a = {"session": "s", "stage": "effect", "observed_at": 10, "closed_at": 11,
             "cards": [{"stage": "effect", "brush_effect_id": i} for i in (3010, 3014)]}
        b = dict(a, observed_at=11, closed_at=13)
        legacy = dict(row, event="affix_choice_observed", ts=10.5, payload={"options": ["a", "b"]})
        report = affix_stats.build_report([row, legacy], choices=[a, b, dict(a, session="other")])
        self.assertEqual((report.stage2.draws, report.stage2.cards_seen), (1, 2))
        self.assertEqual(report.stage2_by_brush["spread"].draws, 1)
        refresh = dict(row, event="affix_refresh_clicked", ts=10.9)
        self.assertEqual(affix_stats.build_report([row, refresh], choices=[a, b]).stage2.draws, 2)
        self.assertEqual(affix_stats.build_report([row], choices=[
            dict(a, confirmed_at=10.9), dict(b, confirmed_at=12)]).stage2.draws, 2)

    def test_learning_counts_two_distinct_confirmations_but_skips_candidate(self):
        choices = [effect("s", "A"), effect("s", "B"), dict(effect("s", "C"), status="unconfirmed")]
        step = {"quality": {"ok": True}, "affix": "legacy",
                "recording_evidence": {"session": "s", "brush_choices": {"choices": choices}}}
        payload = {"steps": [step, step]}
        stats = learning._build_stats([], trajectories=[{"source": "real_capture", "payload": payload}])
        self.assertEqual(stats["imitation_samples"]["affixes"], 2)
        with patch.object(learning, "TRAJECTORY_LOG", self.root / "high_score_trajectories.jsonl"):
            service = BrushEvidenceService(MouseClickMonitor(), store=EvidenceStore(self.root / "brush_evidence"))
            service.tracker.records["A"] = dict(choices[0], status="unconfirmed")
            service._publish_session("s")
            updated = learning._build_complete_stats([], trajectories=[{"source": "real_capture", "payload": payload}])
            self.assertEqual(updated["imitation_samples"]["affixes"], 1)

    def test_legacy_history_without_summary_links_to_choice_and_separates_scores(self):
        self.store.write(dict(effect("s", "A"), observed_at=1000, placement={"row": 1, "col": 2}))
        trajectory = {"payload": {"internal_score": 0.8, "observed_outcome": {"actual_score": 312},
                                  "steps": [{"recording_evidence": {"session": "s"}}]}}
        (self.root / "high_score_trajectories.jsonl").write_text(json.dumps(trajectory), encoding="utf8")
        write_report(self.store, self.root / "report.html")
        html = (self.root / "report.html").read_text("utf8")
        for expected in ("游戏得分 312", "内部评分 0.8", "无确认日志", "第2行第3列", 'href="#choice-A"', 'id="choice-A"'):
            self.assertIn(expected, html)

    def test_slow_board_does_not_duplicate_offers_but_can_fill_gaps(self):
        direction = dict(session="s", stage="direction", observed_at=10, closed_at=11,
                         cards=[dict(stage="direction", name=n) for n in ("stack", "spread")])
        offer = dict(session="s", stage="effect", observed_at=11.5, closed_at=14,
                     cards=[dict(stage="effect", brush_effect_id=i) for i in (3010, 3014)])
        def event(name, ts, cards):
            return dict(session="s", event=name, ts=ts, payload={"options": cards})
        rows = [event("brush_stage1_options_observed", 14.1, ["stack", "spread"]),
                event("affix_options_observed", 14.2, ["a", "b"]),
                event("affix_choice_observed", 17, ["a", "b"]),
                event("affix_choice_observed", 30, ["c", "d"])]
        report = affix_stats.build_report(rows, choices=[direction, offer])
        self.assertEqual((report.stage1.draws, report.stage2.draws), (1, 2))
        self.assertEqual((report.stage2.counts["a"], report.stage2.counts["d"]), (0, 1))

    def test_visual_placement_needs_unique_change_and_matching_anchor(self):
        tracker = self.service.tracker
        tracker.records["A"] = dict(effect("s", "A"), observed_at=9, closed_at=10)
        paint = replace(_current(), subtype="赛季")
        board = [_blank_tile(i) for i in range(36)]
        board[1] = _paint_tile(1, "monster", 1, subtype="鼠人")
        tracker.observe_paint("s", _snapshot(board, current=paint), 11)
        board[0] = _paint_tile(0, "gameplay", 2, subtype="赛季")
        board[1] = replace(board[1], paint_level=2)
        extra = board.copy()
        extra[2] = _paint_tile(2, "gameplay", 2, subtype="赛季")
        tracker.observe_paint("s", replace(_snapshot(extra, current=paint), current_anchor=(0, 0)), 12)
        self.assertNotIn("placement", tracker.records["A"])
        tracker.observe_paint("s", replace(_snapshot(board, current=paint), current_anchor=(0, 0)), 13)
        placement = self.store.records()["A"]["placement"]
        self.assertEqual(placement["source"], "board_change_and_anchor_and_paint")
        self.assertEqual(placement["scope_level_changes"], [{"row": 0, "col": 1, "before": 1, "after": 2}])
        self.assertFalse(placement["identity_proven"])
