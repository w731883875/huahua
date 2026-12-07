"""Widget integration checks; no game interaction or production files."""
import tkinter as tk
import unittest
from types import SimpleNamespace

from huahua_assistant import game_model as gm
from huahua_assistant.creative_ui import CreativeWindow
from unittest.mock import patch


class CreativeWindowTests(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tk(); self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.window=CreativeWindow(self.root)
        self.errors=[]
        self.root.report_callback_exception=lambda *args:self.errors.append(args)
        self.root.update()

    def test_select_search_configure_place_history_and_undo(self):
        w=self.window
        w.query.set('1005'); self.root.update()
        self.assertEqual(len(w.affixes),1)
        w._configure(); self.root.update()
        self.assertEqual(w.session.phase,'anchor')
        self.assertEqual(w.session.state.current_rule.direction,gm.PaintDirection.DIAGONAL)
        index=next(i for i,t in enumerate(w.session.state.tiles) if t.state==gm.TileState.BLANK)
        row,col=divmod(index,6)
        w._click(SimpleNamespace(x=24+(col+.5)*w._cell_size,y=24+(row+.5)*w._cell_size))
        self.root.update()
        self.assertIsNone(w.session.state.current_anchor)
        self.assertEqual(w.pending_anchor,(row,col))
        w.confirm_button.invoke(); self.root.update()
        self.assertEqual(w.session.state.current_anchor,(row,col))
        self.assertEqual(w.notebook.select(),str(w.bag_tab))
        w.history_list.selection_clear(0,'end'); w.history_list.selection_set(0)
        w._history_selected(); self.root.update()
        self.assertIsNotNone(w.preview)
        w._live(); w._undo(); self.root.update()
        self.assertEqual(w.session.phase,'anchor')
        self.assertIsNone(w.session.state.current_anchor)
        self.assertFalse(self.errors)

    def click(self,row,col):
        w=self.window
        w._click(SimpleNamespace(x=24+(col+.5)*w._cell_size,y=24+(row+.5)*w._cell_size))
        self.root.update()

    def mouse_press(self, row, col, when, dx=0):
        """Dispatch through Tk bindings, including preview redraw between clicks."""
        w=self.window
        x,y=round(24+(col+.5)*w._cell_size)+dx,round(24+(row+.5)*w._cell_size)
        w.canvas.event_generate('<Motion>',x=x,y=y,time=when-1)
        w.canvas.event_generate('<ButtonPress-1>',x=x,y=y,time=when)
        w.canvas.event_generate('<ButtonRelease-1>',x=x,y=y,time=when+30)
        self.root.update()

    def test_default_level_ranges_and_explicit_experiment_override(self):
        from huahua_assistant.creative import PAINT_ITEMS
        w=self.window
        self.assertEqual({PAINT_ITEMS[int(v.split()[0])].level for v in w.paint_combo['values']},{3,4,5})
        self.assertEqual({PAINT_ITEMS[int(v.split()[0])].level for v in w.bag_combo['values']},{1,2,3,4,5})
        w.paint_all_levels.set(True); w.bag_all_levels.set(True)
        self.assertEqual(len(w.paint_combo['values']),len(PAINT_ITEMS))
        self.assertEqual(len(w.bag_combo['values']),len(PAINT_ITEMS))

    def test_preview_retarget_cancel_and_double_click_do_not_consume_rng(self):
        w=self.window
        w._configure(); self.root.update()
        before=w.session._snapshot(); history=len(w.session.history)
        self.click(0,0); self.click(1,1)
        self.assertEqual(w.pending_anchor,(1,1))
        self.assertEqual(w.session._snapshot(),before)
        self.assertEqual(len(w.session.history),history)
        self.assertTrue(w.canvas.find_withtag('pending_anchor'))
        w._cancel_anchor(); self.root.update()
        self.assertIsNone(w.pending_anchor)
        self.assertTrue(w.confirm_button.instate(['disabled']))
        self.mouse_press(1,1,10000)
        self.assertEqual(w.session._snapshot(),before)
        # Eight pixels is enough for Tk to reject a native double-click even
        # though both presses hit the same tile. Preview must not absorb it.
        self.mouse_press(1,1,10200,dx=8)
        self.assertEqual(w.session.state.current_anchor,(1,1))
        self.assertEqual(len(w.session.history),history+1)
        self.assertEqual(w.notebook.select(),str(w.bag_tab))
        self.assertFalse(self.errors)

    def test_slow_clicks_different_cells_and_cancel_do_not_confirm(self):
        w=self.window
        w._configure();self.root.update()
        before=w.session._snapshot()
        self.mouse_press(0,0,10000)
        self.mouse_press(0,0,11000)
        self.mouse_press(1,1,11100)
        self.assertEqual(w.session._snapshot(),before)
        self.assertEqual(w.pending_anchor,(1,1))
        w._cancel_anchor();self.root.update()
        self.mouse_press(1,1,11200)
        self.assertEqual(w.session._snapshot(),before)
        w.mode.set('查看格子');w.mode.set('按规则落子');self.root.update()
        self.mouse_press(1,1,11300)
        self.assertEqual(w.session._snapshot(),before)
        self.mouse_press(1,1,11400)
        self.assertEqual(w.session.state.current_anchor,(1,1))
        self.assertFalse(self.errors)

    def test_same_pixel_native_double_click_installs_once(self):
        w=self.window
        w._configure();self.root.update()
        history=len(w.session.history)
        self.mouse_press(2,2,10000)
        self.mouse_press(2,2,10100)
        self.mouse_press(2,2,10200)
        self.assertEqual(w.session.state.current_anchor,(2,2))
        self.assertEqual(len(w.session.history),history+1)
        self.assertFalse(self.errors)

    def test_mismatching_backpack_warning_can_cancel_or_continue(self):
        from huahua_assistant.creative import PAINT_ITEMS
        w=self.window
        w.target.set('玩法'); w.no_affix.set(True)
        w.session.add_backpack(next(i.id for i in PAINT_ITEMS.values() if i.category=='MONSTER' and i.level==1))
        w._configure(); self.root.update(); self.click(0,0)
        w._confirm_anchor(); self.root.update()
        before=w.session._snapshot()
        self.assertIn('类型不匹配',w.bag_hint.get())
        with patch('huahua_assistant.creative_ui.messagebox.askyesno',return_value=False) as ask:
            self.click(0,1)
            ask.assert_called_once()
        self.assertEqual(w.session._snapshot(),before)
        with patch('huahua_assistant.creative_ui.messagebox.askyesno',return_value=True):
            self.click(0,1)
        self.assertEqual(w.session.state.tile(0,1).paint.category,gm.PaintCategory.MONSTER)
        self.assertEqual(w.session.state.current_rule.match_current,0)
        self.assertEqual(len(w.session.state.backpack),0)
        self.assertFalse(self.errors)

    def test_click_completed_initial_shows_saved_goal_effect_and_consumed_brush(self):
        from huahua_assistant.creative import PAINT_ITEMS
        w=self.window
        paint=next(i.id for i in PAINT_ITEMS.values() if i.category=='MONSTER' and i.level==1)
        for col in range(3): w.session.edit_tile(0,col,gm.TileState.PAINT,paint)
        w.session.edit_tile(0,3,gm.TileState.VOID)
        w.brush.set(gm.BrushType.SPREAD.value); w.query.set('3012'); self.root.update()
        w._configure(); self.root.update(); self.click(0,3); w._confirm_anchor(); self.root.update()
        self.assertEqual(w.session.phase,'configure')
        self.assertEqual(w.notebook.select(),str(w.config_tab))
        self.assertIn('3/3',w.rule_text.get())
        self.assertIn('3012',w.rule_text.get())
        self.assertIn('调色效果',w.rule_text.get())
        self.assertTrue(w.canvas.find_withtag('retained_aura'))
        self.assertTrue(w.canvas.find_withtag('initial_goal'))
        self.assertEqual(len(w.canvas.find_withtag('initial_completed')),1)
        self.assertFalse(w.canvas.find_withtag('initial_pending'))
        self.assertTrue(w.canvas.find_withtag('selected_scope'))
        w._configure(); self.root.update(); self.click(5,5); w._confirm_anchor(); self.root.update()
        self.assertEqual(len(w.canvas.find_withtag('initial_completed')),1)
        self.assertEqual(len(w.canvas.find_withtag('initial_pending')),1)
        before=w.session._snapshot()
        self.click(0,3)
        self.assertEqual(w.session._snapshot(),before)
        self.assertIn('3012',w.rule_text.get())
        self.assertIn('3/3',w.rule_text.get())
        w._undo(); self.root.update()
        self.assertEqual(len(w.canvas.find_withtag('initial_completed')),1)
        self.assertFalse(w.canvas.find_withtag('initial_pending'))
        self.assertFalse(self.errors)

    def test_configuration_controls_fit_minimum_window(self):
        w=self.window
        w.geometry('960x700'); self.root.update()
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        apply=next(child for child in descendants(w) if 'text' in child.keys()
                   and str(child['text']).startswith('应用配置'))
        self.assertTrue(apply.winfo_ismapped())
        self.assertLessEqual(apply.winfo_rooty()+apply.winfo_height(),w.winfo_rooty()+w.winfo_height())
        self.assertGreater(w.affix_list.winfo_height(),45)
        self.assertFalse(self.errors)

    def test_terrain_palette_paints_restores_and_undoes_custom_map(self):
        w=self.window
        self.assertTrue(all(t.state==gm.TileState.BLANK for t in w.session.state.tiles))
        click=SimpleNamespace(x=24+w._cell_size/2,y=24+w._cell_size/2)
        for kind in (gm.TileState.VOID,gm.TileState.BLOCKED,gm.TileState.BLANK):
            w.terrain_buttons[kind].invoke()
            w._click(click);self.root.update()
            self.assertEqual(w.session.state.tile(0,0).state,kind)
        w._undo();self.root.update()
        self.assertEqual(w.session.state.tile(0,0).state,gm.TileState.BLOCKED)
        with patch('huahua_assistant.creative_ui.messagebox.askyesno',return_value=True):
            w._new(blank=True)
        self.assertTrue(all(t.state==gm.TileState.BLANK for t in w.session.state.tiles))
        self.assertFalse(self.errors)
