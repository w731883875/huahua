import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import cv2

from huahua_assistant.paint_panel import parse_lines
from huahua_assistant.models import PaintDirection, PaintObject, Rect
from huahua_assistant.brush_recording import (
    EvidenceStore, ChoiceTracker, match_card, audit_report,
    detect_cards, selected_card, _same_card_text, detect_backpack,
    BrushEvidenceService, recognizer_revision, choice_at_time,
)
from huahua_assistant.replay_effects import selection_evidence
from huahua_assistant.mouse_monitor import MouseClickMonitor, MouseClick


class SeparateEffectsTest(unittest.TestCase):
    def test_wrapped_sections_do_not_mix_rules(self):
        reading = parse_lines([
            '怪物颜料·伊吉LV3', '笔触效果',
            '将纵向范围中最近1个阻挡地块', '转变为空白地块',
            '调色效果', '使相邻的怪物颜料提升2级', '颜料内容', '玩法提升7级',
        ])
        self.assertEqual(reading.brush_effect_text, '将纵向范围中最近1个阻挡地块转变为空白地块')
        self.assertEqual(reading.effect_text, '使相邻的怪物颜料提升2级')
        self.assertEqual(reading.direction, PaintDirection.ADJACENT)
        self.assertEqual(reading.target_object, PaintObject.MONSTER)
        self.assertEqual(reading.upgrade_amount, 2)

    def test_tint_is_not_a_selected_brush(self):
        reading = parse_lines(['调色效果:使相邻的怪物颜料提升2级'])
        self.assertIsNone(reading.brush_effect_text)

    def test_progress_effect_body_is_not_a_new_heading(self):
        reading = parse_lines(['笔触效果', '调色目标的进度要求减少2', '颜料内容', '内容'])
        self.assertEqual(reading.brush_effect_text, '调色目标的进度要求减少2')

    def test_real_tooltip_lines_keep_title_level_and_two_effects(self):
        reading = parse_lines(['怪物颜料·伊吉', 'LV4', '调色效果', '使相邻的怪物颜料提升2级',
                               '笔触效果', '将纵向范围中最近1个阻挡地块', '转变为空白地块',
                               '颜料内容', '雪原中出现伊吉怪物；', '调色目标',
                               '在相邻地块上放置怪物颜料', '(2/4)'])
        self.assertEqual(reading.subtype, '伊吉')
        self.assertEqual(reading.level, 4)
        self.assertEqual(reading.match_required, 4)
        self.assertEqual(match_card([reading.brush_effect_text])['brush_effect_id'], 3003)


class MatchTest(unittest.TestCase):
    def test_exact_official_randomize_sentence_is_not_rejected_by_similar_targets(self):
        for suffix, official in (('颜料', 2009), ('怪物颜料', 2010), ('玩法颜料', 2011)):
            with self.subTest(suffix=suffix):
                result = match_card(['将作用范围内的颜料转变为同等级的随机'+suffix])
                self.assertEqual(result['brush_effect_id'], official)
        # Exact OCR lines from the failed 19:13 recording, including a dropped 的.
        self.assertEqual(match_card(['将作用范围内颜料转变为同等级的', '随机颜料'])['brush_effect_id'], 2009)

    def test_backpack_transition_detector_scales_and_rejects_other_pages(self):
        root = Path(__file__).resolve().parents[1]
        cases = [('初始和背包宝箱.png', True), ('背包第一页.png', True),
                 ('堆砌后选择前.png', False), ('结束--地块全部无空白和入画按钮.png', False),
                 ('重新获取随机调色颜料之后.png', False)]
        for name, expected in cases:
            path = root/'jietu'/name
            if not path.exists():
                self.skipTest('local game fixtures unavailable')
            original = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            for scale in (.65, 1., 1.3):
                with self.subTest(name=name, scale=scale):
                    frame = cv2.resize(original, None, fx=scale, fy=scale)
                    board, _ = detect_cards(frame)
                    s = min(1., 1280/frame.shape[1])
                    board = Rect(*(round(v/s) for v in (board.x, board.y, board.w, board.h)))
                    self.assertEqual(bool(detect_backpack(frame, board)), expected)

    def test_card_crop_height_jitter_keeps_text_but_not_a_second_line(self):
        rng = np.random.default_rng(42)
        text = rng.integers(0, 200, (22, 320), dtype=np.uint8)
        small = np.pad(text, ((5, 5), (0, 0)))
        tall = np.pad(small, ((10, 10), (0, 0)))
        self.assertTrue(_same_card_text(small, tall))
        extra = tall.copy()
        extra[:10] = rng.integers(0, 255, (10, 320), dtype=np.uint8)
        self.assertFalse(_same_card_text(small, extra))

    def test_unknown_and_duplicate_slots(self):
        self.assertIsNone(match_card([])['name'])
        result = match_card(['当前颜料可放置在阻挡地块'])
        self.assertEqual(result['brush_effect_id'], 3010)
        diagonal = match_card(['作用方向改为斜对角'])
        self.assertEqual(diagonal['brush_effect_id'], 1005)
        self.assertEqual(diagonal['brush_effect_ids'], [1005])
        self.assertEqual(diagonal['brush_effect_candidate_ids'], [1005, 4003])

    def test_partial_numbers_are_not_guessed(self):
        self.assertIsNone(match_card(['将纵向范围中最近个阻挡地块转变为空白地块'])['name'])

    def test_real_geometry_scales_without_calibration(self):
        root = Path(__file__).resolve().parents[1]
        path = root / 'jietu/扩散后选择前.png'
        if not path.exists():
            self.skipTest('local real screenshot unavailable')
        original = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        for scale in (.65, .75, 1, 1.2):
            with self.subTest(scale=scale):
                frame = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                _, found = detect_cards(frame)
                self.assertIsNotNone(found)
                board, cards, confirm = found
                self.assertLess(abs(board.y/scale-222), 8)
                self.assertEqual(len(cards), 2)
                self.assertIsNotNone(confirm)
                self.assertGreater(confirm.y, cards[-1].bottom)

    def test_resize_keeps_real_choice_identity(self):
        root = Path(__file__).resolve().parents[1]
        path = root / 'jietu/扩散后选择前.png'
        if not path.exists():
            self.skipTest('local real screenshot unavailable')
        original = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        with tempfile.TemporaryDirectory() as folder:
            tracker = ChoiceTracker(EvidenceStore(folder))
            identities = []
            for i, scale in enumerate((1., .75, 1.2, .65, 1.)):
                frame = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                _, (_, rects, confirm) = detect_cards(frame)
                cards = [frame[r.y:r.bottom, r.x:r.right] for r in rects]
                identity, _ = tracker.observe(cards, rects, confirm, geometry=(1, 0, 0, frame.shape[1], frame.shape[0]),
                                               session='s', ts=10+i)
                identities.append(identity)
            self.assertEqual(len(set(identities)), 1)


class RecordingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = EvidenceStore(Path(self.temp.name), max_bytes=100_000)
        self.tracker = ChoiceTracker(self.store)
        self.cards = (np.full((40, 160, 3), 80, np.uint8), np.full((40, 160, 3), 100, np.uint8))
        self.rects = (Rect(10, 10, 160, 40), Rect(10, 65, 160, 40))
        self.confirm = Rect(110, 130, 60, 20)

    def show(self, ts=10, session='s1', geometry=(1, 0, 0, 200, 200)):
        return self.tracker.observe(self.cards, self.rects, self.confirm,
                                    geometry=geometry, session=session, ts=ts)

    def highlighted(self, index):
        cards = [card.copy() for card in self.cards]
        cv2.rectangle(cards[index], (0, 0), (159, 39), (250, 240, 210), 2)
        return tuple(cards)

    def show_selected(self, index=1, ts=10, geometry=(1, 0, 0, 200, 200)):
        cards = self.highlighted(index)
        key, _ = self.tracker.observe(cards, self.rects, self.confirm,
                                      geometry=geometry, session='s1', ts=ts)
        self.tracker.observe(cards, self.rects, self.confirm,
                             geometry=geometry, session='s1', ts=ts+.15)
        self.tracker.reading(key, [match_card(['作用方向改为横向']), match_card(['调色目标的进度要求减少3'])])
        return key

    def visual_transition(self, *, ts=10.3, frame=None, geometry=(1, 0, 0, 200, 200),
                          session='s1', present=True):
        frame = frame if frame is not None else np.full((200, 200, 3), 90, np.uint8)
        evidence = {'slots': 15, 'dark85': .35, 'fp_mean': .55} if present else None
        self.tracker.absent(ts)
        self.tracker.observe_backpack(evidence, frame, Rect(0, 0, 60, 60), geometry, session, ts)

    def remember_board(self):
        frame = np.full((200, 200, 3), 90, np.uint8)
        self.tracker.observe_board(frame, Rect(0, 0, 60, 60), (1, 0, 0, 200, 200), 10.15)

    def test_low_input_permissions_do_not_prevent_visual_confirmation_and_selected_id(self):
        key = self.show_selected(index=0)
        # Actual chosen effect in this failed run; the other slot being unread
        # cannot prevent recording the selected slot.
        self.tracker.records[key]['cards'] = [match_card(['使自身等级提升2级']), match_card([])]
        self.remember_board()
        self.visual_transition(ts=10.3)
        self.assertIsNone(self.store.records()[key]['selected'])
        self.visual_transition(ts=10.6)
        record = self.store.records()[key]
        self.assertEqual(record['status'], 'confirmed')
        self.assertEqual(record['selected'], '自身提升2级')
        self.assertEqual(record['brush_effect_id'], 2002)
        self.assertEqual(record['source'], 'selected_card_to_backpack')
        self.assertIsNone(record['clicked_at'])
        self.assertEqual(record['transition_evidence']['matching_board_cells'], 36)
        self.assertIsNone(choice_at_time(record, 10.4)['brush_effect_id'])
        self.assertEqual(choice_at_time(record, 10.7)['brush_effect_id'], 2002)

    def test_visual_confirmation_can_finish_after_close_debounce(self):
        key = self.show_selected()
        self.remember_board()
        self.tracker.absent(10.2)
        self.tracker.absent(10.6)
        self.assertIsNone(self.tracker.active)
        self.visual_transition(ts=10.7)
        self.visual_transition(ts=11)
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 1012)

    def test_visual_confirmation_waits_for_late_ocr(self):
        cards = self.highlighted(0)
        key, _ = self.tracker.observe(cards, self.rects, self.confirm,
                                      geometry=(1, 0, 0, 200, 200), session='s1', ts=10)
        self.tracker.observe(cards, self.rects, self.confirm,
                             geometry=(1, 0, 0, 200, 200), session='s1', ts=10.15)
        self.remember_board()
        self.visual_transition(ts=10.3)
        self.visual_transition(ts=10.6)
        self.assertEqual(self.store.records()[key]['status'], 'unread')
        self.tracker.reading(key, [match_card(['使自身等级提升2级']), match_card([])])
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 2002)
        self.tracker.reading(key, [match_card(['作用方向改为横向']), match_card([])])
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')
        self.assertIsNone(self.store.records()[key]['brush_effect_id'])

    def test_missing_selection_or_backpack_cannot_confirm(self):
        key, _ = self.show()
        self.tracker.reading(key, [match_card(['使自身等级提升2级'])]*2)
        self.remember_board()
        self.visual_transition(ts=10.3)
        self.visual_transition(ts=10.6)
        self.visual_transition(ts=10.8)
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')
        key = self.show_selected(ts=12)
        self.remember_board()
        self.visual_transition(ts=12.3, present=False)
        self.visual_transition(ts=12.6, present=False)
        self.visual_transition(ts=12.8, present=False)
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')

    def test_focus_loss_resize_new_session_and_different_board_cannot_confirm(self):
        for condition in ('focus', 'resize', 'session', 'board', 'stale'):
            with self.subTest(condition=condition):
                self.tracker = ChoiceTracker(self.store)
                key = self.show_selected()
                self.remember_board()
                kwargs = {}
                if condition == 'focus':
                    self.tracker.suspend(10.2)
                elif condition == 'resize':
                    kwargs['geometry'] = (1, 10, 10, 200, 200)
                elif condition == 'session':
                    kwargs['session'] = 'other'
                elif condition == 'board':
                    kwargs['frame'] = np.full((200, 200, 3), 230, np.uint8)
                start = 14 if condition == 'stale' else 10.3
                self.visual_transition(ts=start, **kwargs)
                self.visual_transition(ts=start+.4, **kwargs)
                self.assertNotEqual(self.store.records()[key]['status'], 'confirmed')

    def test_backpack_must_be_continuous_and_never_confirms_a_category(self):
        key = self.show_selected()
        self.remember_board()
        self.visual_transition(ts=10.3)
        self.visual_transition(ts=10.5, present=False)
        self.visual_transition(ts=10.6)
        self.assertNotEqual(self.store.records()[key]['status'], 'confirmed')
        self.tracker.records[key]['stage'] = 'direction'
        self.tracker.records[key]['cards'] = [match_card(['转变调色目标和效果']), match_card(['附加额外的调色效果'])]
        self.visual_transition(ts=11)
        self.assertNotEqual(self.store.records()[key]['status'], 'confirmed')

    def test_stage1_highlight_plus_one_known_second_stage_card_is_sufficient(self):
        key, _ = self.show()
        self.tracker.click(10.1, 20, 75, (1, 0, 0, 200, 200))
        self.tracker.reading(key, [match_card(['转变调色目标和效果']), match_card(['附加额外的调色效果'])])
        changed = tuple(np.random.default_rng(i).integers(0, 255, (40, 160, 3), dtype=np.uint8) for i in range(2))
        next_key, _ = self.tracker.observe(changed, self.rects, self.confirm,
                                           geometry=(1, 0, 0, 200, 200), session='s1', ts=12)
        self.tracker.reading(next_key, [match_card(['使自身等级提升2级']), match_card([])])
        self.assertEqual(self.store.records()[key]['selected'], 'stack')
        self.assertEqual(self.store.records()[key]['brush_code'], '2')
        self.assertEqual(self.store.records()[key]['source'], 'stage2_cards')

    def test_single_second_stage_card_without_prior_selection_cannot_guess_category(self):
        key, _ = self.show()
        self.tracker.reading(key, [match_card(['转变调色目标和效果']), match_card(['附加额外的调色效果'])])
        changed = tuple(np.random.default_rng(i).integers(0, 255, (40, 160, 3), dtype=np.uint8) for i in range(2))
        next_key, _ = self.tracker.observe(changed, self.rects, self.confirm,
                                           geometry=(1, 0, 0, 200, 200), session='s1', ts=12)
        self.tracker.reading(next_key, [match_card(['使自身等级提升2级']), match_card([])])
        self.assertIsNone(self.store.records()[key]['selected'])

    def test_service_saves_live_diagnostics_without_images(self):
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service.session = 's1'
        service.monitor.integrity = {'rid': 4096, 'name': 'LOW'}
        service._publish_status(10)
        status = json.loads((self.store.root/'status.json').read_text(encoding='utf8'))
        self.assertEqual(status['input']['warning'], 'input_low_integrity')
        self.assertEqual(status['session'], 's1')
        self.assertFalse((self.store.root/'images').exists())

    def test_service_with_zero_clicks_records_both_confirmed_stages_and_effect_id(self):
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service.session = 's1'
        tracker = service.tracker
        geometry = (1, 0, 0, 200, 200)
        board = Rect(0, 0, 60, 60)
        rects = (Rect(70, 10, 120, 40), Rect(70, 65, 120, 40))
        frame = np.full((200, 200, 3), 90, np.uint8)
        direction_frame = frame.copy()
        cv2.rectangle(direction_frame, (70, 65), (189, 104), (250, 240, 210), 2)
        service._accept_sample(direction_frame, (board, rects, self.confirm), geometry, 10, 's1', [])
        service._accept_sample(direction_frame, (board, rects, self.confirm), geometry, 10.15, 's1', [])
        category = tracker.active
        tracker.reading(category, [match_card(['转变调色目标和效果']), match_card(['附加额外的调色效果'])])
        # Distinct effect text ensures an actual stage transition, not a manual
        # state edit. There are no mouse events in either feed.
        effect_frame = frame.copy()
        for rect in rects:
            cv2.putText(effect_frame, 'SELF +2', (rect.x+30, rect.y+26), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
        cv2.rectangle(effect_frame, (70, 10), (189, 49), (250, 240, 210), 2)
        service._accept_sample(effect_frame, (board, rects, self.confirm), geometry, 11, 's1', [])
        service._accept_sample(effect_frame, (board, rects, self.confirm), geometry, 11.15, 's1', [])
        effect = tracker.active
        self.assertNotEqual(category, effect)
        tracker.reading(effect, [match_card(['使自身等级提升2级']), match_card(['将作用范围内的颜料转变为同等级的随机颜料'])])
        self.assertEqual(self.store.records()[category]['selected'], 'stack')
        self.assertIsNone(self.store.records()[effect]['selected'])
        with patch('huahua_assistant.brush_recording.detect_backpack', return_value={'slots':15,'dark85':.35,'fp_mean':.55}):
            service._accept_sample(frame, None, geometry, 11.3, 's1', [], board=board)
            service._accept_sample(frame, None, geometry, 11.6, 's1', [], board=board)
        self.assertEqual(self.store.records()[effect]['brush_effect_id'], 2002)
        self.assertEqual(service.monitor.diagnostics()['hook'], 0)
        from huahua_assistant.run_recorder import AutomaticRunRecorder
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = 's1'
        recorder.record_brush_choices(service.evidence('s1')['choices'])
        self.assertEqual([r['payload']['selected'] for r in recorder._events], ['stack', '自身提升2级'])

    def test_real_frame_border_requires_three_edges_and_unique_slot(self):
        self.assertIsNone(selected_card(self.cards))
        self.assertEqual(selected_card(self.highlighted(1)), 1)
        art = [c.copy() for c in self.cards]
        art[0][10:30, 10:140] = 255  # Bright artwork/text is not a border.
        self.assertIsNone(selected_card(art))
        self.assertIsNone(selected_card([self.highlighted(0)[0], self.highlighted(1)[1]]))

    def test_highlight_is_provisional_until_confirmed(self):
        key = self.show_selected()
        record = self.store.records()[key]
        self.assertEqual(record['selected_index'], 1)
        self.assertIsNone(record['clicked_at'])
        self.assertIsNone(record['selected'])
        self.assertIsNone(record['brush_effect_id'])
        self.tracker.absent(10.5)
        self.tracker.absent(11)
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')

    def test_highlight_survives_focus_loss_and_confirm_saves_selected_id(self):
        key = self.show_selected()
        self.tracker.absent(11, reason='foreground_lost')
        self.tracker.absent(100, reason='foreground_lost')
        self.assertEqual(self.tracker.active, key)
        resumed = self.show_selected(ts=101)
        self.assertEqual(resumed, key)
        self.tracker.click(101.3, 130, 140, (1, 0, 0, 200, 200))
        self.tracker.absent(101.4)
        self.tracker.absent(102)
        record = self.store.records()[key]
        self.assertEqual(record['status'], 'confirmed')
        self.assertEqual(record['brush_effect_id'], 1012)
        self.assertEqual(record['canonical_affix_id'], 'transform.match_required.minus_3')
        self.assertEqual(record['source'], 'selection_frame_and_confirm')
        self.assertEqual(record['cards'][0]['brush_effect_ids'], [1002])
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service.tracker = self.tracker
        self.assertEqual(service.evidence('s1')['choices'][0]['brush_effect_id'], 1012)

    def test_confirm_on_focus_return_before_first_new_sample(self):
        key = self.show_selected()
        self.tracker.suspend(11)
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service.tracker, service.session = self.tracker, 's1'
        frame = np.zeros((200, 200, 3), np.uint8)
        for rect, card in zip(self.rects, self.highlighted(1)):
            frame[rect.y:rect.bottom, rect.x:rect.right] = card
        service._accept_sample(frame, (Rect(0, 0, 5, 5), self.rects, self.confirm),
                               (1, 0, 0, 200, 200), 100, 's1',
                               [MouseClick(99.9, 130, 140, (1, 0, 0, 200, 200))])
        self.tracker.absent(100.2)
        self.tracker.absent(100.6)
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 1012)

    def test_confirm_after_normal_capture_delay_is_not_dropped(self):
        key = self.show_selected()
        self.assertEqual(self.tracker.click(11, 130, 140, (1, 0, 0, 200, 200)), 'confirm')
        self.tracker.absent(11.1)
        self.tracker.absent(11.6)
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 1012)

    def test_highlight_and_confirm_after_resize(self):
        key = self.show_selected()
        self.show_selected(ts=12, geometry=(1, 50, 60, 200, 200))
        self.tracker.click(12.2, 130, 140, (1, 0, 0, 200, 200))
        self.assertIsNone(self.store.records()[key]['confirmed_at'])
        self.tracker.click(12.3, 130, 140, (1, 50, 60, 200, 200))
        self.tracker.absent(12.4)
        self.tracker.absent(13)
        self.assertEqual(self.store.records()[key]['brush_effect_id'], 1012)

    def test_stage1_is_confirmed_by_actual_stage2_even_with_late_ocr(self):
        key, _ = self.show()
        changed = tuple(np.random.default_rng(i).integers(0, 255, (40, 160, 3), dtype=np.uint8) for i in range(2))
        effect, _ = self.tracker.observe(changed, self.rects, self.confirm,
                                         geometry=(1, 0, 0, 200, 200), session='s1', ts=12)
        self.assertNotEqual(key, effect)
        self.tracker.reading(effect, [match_card(['作用方向改为横向']), match_card(['调色目标的进度要求减少3'])])
        self.tracker.reading(key, [match_card(['附加额外的调色效果']), match_card(['转变调色目标和效果'])])
        record = self.store.records()[key]
        self.assertEqual(record['selected_index'], 1)
        self.assertEqual(record['selected'], 'transform')
        self.assertEqual(record['brush_code'], '1')
        self.assertEqual(record['source'], 'stage2_cards')
        self.assertEqual(record['status'], 'confirmed')
        self.assertEqual(record['next_choice_id'], effect)
        self.assertIsNone(self.store.records()[effect]['selected'])
        # Conflicting later OCR must revoke the fallback, not keep a guessed type.
        self.tracker.reading(effect, [match_card(['当前颜料可放置在阻挡地块'])]*2)
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')

    def test_focus_loss_or_shutdown_cannot_confirm(self):
        key = self.show_selected()
        self.tracker.suspend(11)
        self.tracker.boundary(12, 'capture_stopped')
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')
        self.assertIsNone(self.store.records()[key]['brush_effect_id'])

    def test_interior_card_edge_does_not_split_offer_or_lose_selected_slot(self):
        key = self.show_selected()
        clipped_rects = tuple(Rect(r.x+45, r.y, r.w-45, r.h) for r in self.rects)
        clipped_cards = tuple(c[:,45:] for c in self.highlighted(1))
        next_key, retain = self.tracker.observe(clipped_cards, clipped_rects, self.confirm,
                                               geometry=(1,0,0,200,200), session='s1', ts=10.3)
        self.assertEqual(next_key, key)
        self.assertFalse(retain)
        self.assertEqual(self.tracker.rects, self.rects)
        self.assertEqual(self.store.records()[key]['selected_index'], 1)
        self.assertEqual(self.show_selected(ts=10.4), key)

    def test_visual_selection_replay_masks_future_choice(self):
        key = self.show_selected()
        self.tracker.click(11, 130, 140, (1, 0, 0, 200, 200))
        self.tracker.absent(11.2)
        self.tracker.absent(11.6)
        record = self.store.records()[key]
        self.assertIsNone(choice_at_time(record, 10)['selected_index'])
        self.assertEqual(choice_at_time(record, 10.5)['selected_index'], 1)
        self.assertIsNone(choice_at_time(record, 10.5)['brush_effect_id'])
        self.assertEqual(choice_at_time(record, 12)['brush_effect_id'], 1012)

    def test_hook_and_poll_deduplicate_without_losing_double_clicks(self):
        monitor = MouseClickMonitor()
        geometry = (1, 0, 0, 200, 200)
        for ts, source in ((10, 'hook'), (10.008, 'poll'), (10.03, 'hook'), (10.038, 'poll')):
            monitor._record(MouseClick(ts, 20, 30, geometry, source))
        self.assertEqual(len(monitor.since(0)), 2)
        self.assertEqual(monitor.diagnostics()['duplicate'], 2)

    def test_low_integrity_is_visible_even_if_hook_install_succeeds(self):
        monitor = MouseClickMonitor()
        monitor.integrity = {'rid': 0x1000, 'name': 'LOW'}
        monitor._hook = 123
        self.assertEqual(monitor.diagnostics()['warning'], 'input_low_integrity')
        monitor.integrity = {'rid': 0x2000, 'name': 'MEDIUM'}
        self.assertIsNone(monitor.warning)
        monitor.last_error = 5
        self.assertEqual(monitor.warning, 'input_hook_failed')

    def test_only_id_mode_still_records_selected_slot_and_id(self):
        with patch.object(EvidenceStore, 'audit', return_value={'eligible': True}):
            store = EvidenceStore(Path(self.temp.name)/'ids', mode='id_only')
        self.store, self.tracker = store, ChoiceTracker(store)
        key = self.show_selected()
        self.tracker.click(10.3, 130, 140, (1, 0, 0, 200, 200))
        self.tracker.absent(10.4)
        self.tracker.absent(11)
        record = store.records()[key]
        self.assertEqual(record['brush_effect_id'], 1012)
        self.assertEqual(record['selected_index'], 1)
        self.assertNotIn('selected', record)
        self.assertEqual(record['samples'], [])

    def test_late_ocr_keeps_slots_and_original_session(self):
        choice, _ = self.show()
        self.tracker.click(10.1, 20, 75, (1, 0, 0, 200, 200))
        self.tracker.click(10.2, 130, 140, (1, 0, 0, 200, 200))
        self.tracker.absent(13)
        self.tracker.absent(14)
        next_choice, _ = self.show(15, 's2')
        self.tracker.reading(choice, [match_card([]), match_card(['当前颜料可放置在阻挡地块'])])
        record = self.store.records()[choice]
        self.assertEqual(record['session'], 's1')
        self.assertEqual(record['selected_index'], 1)
        self.assertEqual(record['brush_effect_id'], 3010)
        self.assertEqual(record['status'], 'confirmed')
        self.assertNotEqual(choice, next_choice)
        self.assertIsNone(self.store.records()[next_choice].get('brush_effect_id'))

    def test_disappearance_is_not_confirmation(self):
        choice, _ = self.show()
        self.tracker.reading(choice, [match_card(['当前颜料可放置在阻挡地块'])] * 2)
        self.tracker.click(10.1, 20, 20, (1, 0, 0, 200, 200))
        self.tracker.absent(12)
        self.tracker.absent(13)
        record = self.store.records()[choice]
        self.assertEqual(record['status'], 'unconfirmed')
        self.assertIsNone(record.get('brush_effect_id'))

    def test_resize_rejects_old_geometry_click_and_gap(self):
        choice, _ = self.show()
        self.show(11, geometry=(1, 10, 10, 200, 200))
        self.tracker.click(12, 20, 20, (1, 0, 0, 200, 200))
        self.tracker.click(12, 20, 58, (1, 10, 10, 200, 200))
        self.assertIsNone(self.store.records()[choice]['selected_index'])

    def test_cap_dedupe_and_gate(self):
        image = self.cards[0]
        first = self.store.save_crop(image)
        self.assertEqual(first, self.store.save_crop(image))
        self.assertEqual(len(list((Path(self.temp.name) / 'images').glob('*'))), 1)
        tiny = EvidenceStore(Path(self.temp.name) / 'tiny', max_bytes=1, mode='id_only')
        self.assertEqual(tiny.mode, 'validation')
        self.assertIsNone(tiny.save_crop(image))
        self.assertEqual(tiny.image_bytes, 0)

    def test_same_effect_in_two_choices_not_deduplicated(self):
        first, _ = self.show()
        self.tracker.absent(11)
        self.tracker.absent(12)
        second, _ = self.show(13)
        self.assertNotEqual(first, second)

    def test_audit_counts_unknown_and_missing_as_errors(self):
        records = {'x': {'choice_id': 'x', 'session': 's', 'status': 'unconfirmed'}}
        reviews = [{'choice_id': 'x', 'expected_canonical_id': 'x', 'reviewer': 'human'},
                   {'choice_id': 'missed-1', 'expected_canonical_id': 'x', 'reviewer': 'human'}]
        report = audit_report(records, reviews)
        self.assertEqual(report['reviewed'], 2)
        self.assertEqual(report['correct'], 0)
        self.assertFalse(report['eligible'])

    def test_confirm_timeout_cannot_validate_later_disappearance(self):
        key, _ = self.show()
        self.tracker.reading(key, [match_card(['当前颜料可放置在阻挡地块'])]*2)
        self.tracker.click(10.1, 20, 20, (1, 0, 0, 200, 200))
        self.tracker.click(10.2, 130, 140, (1, 0, 0, 200, 200))
        self.show(20)
        self.tracker.absent(21)
        self.tracker.absent(22)
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')

    def test_late_ocr_conflict_revokes_confirmation(self):
        key, _ = self.show()
        self.tracker.click(10.1, 20, 20, (1, 0, 0, 200, 200))
        self.tracker.click(10.2, 130, 140, (1, 0, 0, 200, 200))
        self.tracker.absent(10.3)
        self.tracker.absent(10.7)
        self.tracker.reading(key, [match_card(['当前颜料可放置在阻挡地块'])]*2)
        self.assertEqual(self.store.records()[key]['status'], 'confirmed')
        self.tracker.reading(key, [match_card(['作用方向改为横向'])]*2)
        self.assertEqual(self.store.records()[key]['status'], 'unconfirmed')
        self.assertIsNone(self.store.records()[key]['brush_effect_id'])

    def test_interrupted_ocr_recovers_from_original_choice(self):
        key, _ = self.show()
        paths = [self.store.save_crop(card) for card in self.cards]
        self.tracker.reading(key, [], {'captured_at': 10, 'images': paths, 'ocr_pending': True})
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service._recover_pending()
        job = service.jobs.get_nowait()
        self.assertEqual(job[0], key)
        self.assertEqual(job[2], 10)
        self.assertEqual(len(job[1]), 2)

    def test_id_only_stores_no_images_or_ocr_and_replays_name_from_id(self):
        with patch.object(EvidenceStore, 'audit', return_value={'eligible': True}):
            store = EvidenceStore(Path(self.temp.name)/'ids', mode='id_only')
        record = {'choice_id': 'c', 'session': 's', 'stage': 'effect', 'status': 'confirmed',
                  'selected_index': 0, 'selected': '当前颜料可放置在阻挡地块',
                  'cards': [match_card(['当前颜料可放置在阻挡地块'])],
                  'samples': [{'ocr_lines': ['large text']}],
                  **match_card(['当前颜料可放置在阻挡地块'])}
        store.write(record)
        self.assertIsNone(store.save_crop(self.cards[0]))
        saved = store.records()['c']
        self.assertNotIn('selected', saved)
        self.assertEqual(saved['samples'], [])
        self.assertNotIn('name', saved['cards'][0])
        step = {'recording_evidence': {'brush_choices': {'schema': 'brush-evidence-v1', 'choices': [saved]}}}
        self.assertEqual(selection_evidence(step)['selected'], '当前颜料可放置在阻挡地块')
        from huahua_assistant.brush_review import write_report
        output = Path(self.temp.name)/'review.html'
        write_report(store, output)
        self.assertIn('当前颜料可放置在阻挡地块', output.read_text(encoding='utf8'))
        self.assertIn('尚无样本', output.read_text(encoding='utf8'))

    def test_replay_never_uses_future_clicks_or_placement(self):
        record = {'choice_id': 'c', 'stage': 'effect', 'status': 'confirmed',
                  'observed_at': 10, 'clicked_at': 11, 'selected_index': 1,
                  'confirmed_at': 12, 'closed_at': 13, 'selected': 'effect',
                  'canonical_affix_id': 'effect', 'brush_effect_ids': [3010],
                  'placement': {'ts': 14}, 'paint_observation': {'ts': 15}}
        early = choice_at_time(record, 10.5)
        self.assertIsNone(early['selected_index'])
        self.assertIsNone(early['selected'])
        self.assertIsNone(early.get('brush_effect_id'))
        after = choice_at_time(record, 13.5)
        self.assertEqual(after['selected'], 'effect')
        self.assertIsNone(after['placement'])
        self.assertIsNone(after['paint_observation'])
        self.assertEqual(record['placement']['ts'], 14)

    def test_resize_in_flight_clicks_never_use_previous_bounds(self):
        key, _ = self.show()
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service.tracker, service.session = self.tracker, 's1'
        service._accept_sample(None, (), (1, 10, 10, 100, 100), 11, 's1',
                               [MouseClick(10.8, 25, 25, (1, 10, 10, 100, 100))])
        self.assertIsNone(self.store.records()[key]['selected_index'])

    def test_frame_from_previous_session_is_discarded(self):
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service.session = 'new'
        service._accept_sample(np.zeros((200, 200, 3), np.uint8),
                               (Rect(0, 0, 80, 80), self.rects, self.confirm),
                               (1, 0, 0, 200, 200), 10, 'old', [])
        self.assertFalse(self.store.records())

    def test_fast_placement_during_panel_close_is_retained(self):
        key, _ = self.show()
        geometry = (1, 0, 0, 200, 200)
        self.tracker.click(10.1, 20, 20, geometry)
        self.tracker.click(10.2, 130, 140, geometry)
        service = BrushEvidenceService(MouseClickMonitor(), store=self.store)
        service.tracker, service.session = self.tracker, 's1'
        board = Rect(0, 0, 60, 60)
        service._accept_sample(None, None, geometry, 10.5, 's1',
                               [MouseClick(10.4, 25, 35, geometry)], board=board)
        self.tracker.reading(key, [match_card(['当前颜料可放置在阻挡地块'])]*2)
        record = self.store.records()[key]
        self.assertEqual(record['status'], 'confirmed')
        self.assertEqual((record['placement_click']['row'], record['placement_click']['col']), (3, 2))

    def test_click_feeds_are_independent(self):
        monitor = MouseClickMonitor()
        click = MouseClick(10, 1, 2, (1, 0, 0, 100, 100))
        monitor._clicks.append(click)
        monitor._history.append(click)
        with patch('huahua_assistant.mouse_monitor.time.time', return_value=10):
            self.assertEqual(monitor.drain(), (click,))
        self.assertEqual(monitor.since(9), (click,))

    def test_mouse_hook_uses_same_visible_bounds_as_capture(self):
        from huahua_assistant.mouse_monitor import _click_window_geometry
        from ctypes import wintypes
        def get_rect(hwnd, pointer):
            rect = pointer._obj
            rect.left, rect.top, rect.right, rect.bottom = (91, 91, 509, 509)
            return 1
        user32 = SimpleNamespace(GetForegroundWindow=lambda: 1, GetWindowRect=get_rect)
        with patch('huahua_assistant.capture._visible_bounds', return_value=wintypes.RECT(100, 100, 500, 500)):
            self.assertEqual(_click_window_geometry(user32), (1, 100, 100, 400, 400))

    def test_recording_does_not_promote_legacy_inference(self):
        from huahua_assistant.run_recorder import AutomaticRunRecorder
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder._emit('affix_choice_resolved', {'selected': '当前颜料可放置在阻挡地块',
                                               'source': 'effect_inference'}, 10)
        event = recorder._events[-1]
        self.assertEqual(event['event'], 'affix_choice_legacy_candidate')
        self.assertNotIn('selected', event['payload'])
        self.assertNotIn('brush_effect_id', event['payload'])
        recorder._emit('brush_stage1_selected', {'selected': 'stack', 'source': 'card_highlight'}, 11)
        self.assertEqual(recorder._events[-1]['event'], 'brush_stage1_legacy_candidate')
        self.assertNotIn('selected', recorder._events[-1]['payload'])

    def test_confirmed_choices_are_in_main_log_once_and_retractions_are_saved(self):
        from huahua_assistant.run_recorder import AutomaticRunRecorder
        recorder = AutomaticRunRecorder(path=None, external_brush_choices=True)
        self.addCleanup(recorder.close)
        recorder.session_id = 's1'
        key = self.show_selected()
        recorder.record_brush_choices(self.tracker.for_session('s1'))
        self.assertFalse(recorder._events)
        self.tracker.click(10.3, 130, 140, (1, 0, 0, 200, 200))
        self.tracker.absent(10.4)
        self.tracker.absent(11)
        for _ in range(2):
            recorder.record_brush_choices(self.tracker.for_session('s1'))
        self.assertEqual(len(recorder._events), 1)
        self.assertEqual(recorder._events[-1]['event'], 'brush_choice_confirmed')
        self.assertEqual(recorder._events[-1]['payload']['brush_effect_id'], 1012)
        self.tracker.reading(key, [match_card(['当前颜料可放置在阻挡地块'])]*2)
        recorder.record_brush_choices(self.tracker.for_session('s1'))
        self.assertEqual(recorder._events[-1]['event'], 'brush_choice_retracted')

    def test_audit_requires_coverage_and_does_not_double_count_labels(self):
        revision = recognizer_revision()
        records, reviews = {}, []
        for i in range(400):
            key = str(i)
            records[key] = {'choice_id': key, 'session': str(i%10), 'frame_size': [100+i%3, 100],
                            'stage': 'effect', 'status': 'confirmed', 'selected_index': 0,
                            'canonical_affix_id': 'x', 'brush_effect_ids': [3010], 'recognizer_revision': revision}
            reviews.append({'choice_id': key, 'expected_index': 0, 'expected_canonical_id': 'x',
                            'expected_official_ids': [3010], 'reviewer': 'test-human', 'recognizer_revision': revision})
        report = audit_report(records, reviews*2)
        self.assertEqual(report['reviewed'], 400)
        self.assertTrue(report['eligible'])
        records['unreviewed'] = {**records['0'], 'choice_id': 'unreviewed', 'status': 'unconfirmed'}
        self.assertFalse(audit_report(records, reviews)['eligible'])


if __name__ == '__main__':
    unittest.main()
