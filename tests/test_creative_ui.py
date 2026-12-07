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
        self.assertEqual(w.session.state.current_anchor,(row,col))
        w.history_list.selection_clear(0,'end'); w.history_list.selection_set(0)
        w._history_selected(); self.root.update()
        self.assertIsNotNone(w.preview)
        w._live(); w._undo(); self.root.update()
        self.assertEqual(w.session.phase,'anchor')
        self.assertIsNone(w.session.state.current_anchor)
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
