import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from huahua_assistant import game_model as gm
from huahua_assistant.creative import CreativeSession, PAINT_ITEMS, paint_from_id, affix_options, affix_label
from huahua_assistant.practice import serialize_state, deserialize_state


def item_id(subtype='鼠人', level=1):
    return next(i.id for i in PAINT_ITEMS.values() if i.name.endswith('-'+subtype) and i.level==level)


class CreativeTests(unittest.TestCase):
    def new(self, seed=123):
        s=CreativeSession(seed)
        return s

    def test_seeded_random_terrain_is_repeatable(self):
        a,b,c=(CreativeSession(seed, random_map=True) for seed in (12,12,13))
        self.assertEqual(a.state,b.state)
        self.assertNotEqual(a.state,c.state)
        self.assertEqual(len(a.state.tiles),36)
        self.assertTrue(20<=sum(t.state==gm.TileState.BLANK for t in a.state.tiles)<=27)

    def test_custom_map_defaults_blank_and_survives_save_load_and_undo(self):
        s=CreativeSession(12)
        self.assertTrue(all(t.state==gm.TileState.BLANK for t in s.state.tiles))
        s.edit_tile(0,0,gm.TileState.VOID)
        s.edit_tile(5,5,gm.TileState.BLOCKED)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'custom.json'; s.save(path)
            loaded=CreativeSession.load(path)
        self.assertEqual(loaded.state,s.state)
        loaded.edit_tile(0,0,gm.TileState.BLANK)
        self.assertEqual(loaded.state.tile(0,0).state,gm.TileState.BLANK)
        loaded.undo()
        self.assertEqual(loaded.state,s.state)

    def test_exact_official_paint_content_level(self):
        for i in PAINT_ITEMS.values():
            paint=paint_from_id(i.id)
            self.assertEqual(paint.subtype,i.name.split('-',1)[-1])
            self.assertEqual(paint.level,i.level)
        with self.assertRaises(KeyError): paint_from_id(-1)

    def test_full_catalog_and_search_id_or_text(self):
        catalog=gm.build_affix_catalog()
        options=[a for b in gm.BrushType for a in affix_options(b)]
        self.assertEqual(set(options),set(catalog))
        found=affix_options(gm.BrushType.TRANSFORM,'1005')
        self.assertEqual(len(found),1)
        self.assertIn('对角',affix_label(found[0]))
        self.assertTrue(affix_options(gm.BrushType.SPREAD,'阻挡'))
        self.assertFalse(affix_options(gm.BrushType.STACK,'not a real effect'))

    def test_custom_rule_only_upgrades_targets_in_direction(self):
        s=self.new()
        monster=item_id(); gameplay=next(i.id for i in PAINT_ITEMS.values() if i.category=='GAMEPLAY' and i.level==1)
        s.edit_tile(2,0,gm.TileState.PAINT,monster)
        s.edit_tile(2,4,gm.TileState.PAINT,gameplay)
        s.edit_tile(1,2,gm.TileState.PAINT,monster)
        s.configure(monster,gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,2)
        s.place(2,2)
        self.assertEqual(gm.tile_final_level(s.state.tile(2,0)),3)
        self.assertEqual(gm.tile_final_level(s.state.tile(2,4)),1)
        self.assertEqual(gm.tile_final_level(s.state.tile(1,2)),1)
        upgraded=[c for c in s.history[-1]['changes'] if c['row']==3 and c['col']==1][0]
        self.assertEqual((upgraded['level_before'],upgraded['level_after']),(1,3))

    def test_special_affix_allows_blocked_anchor_and_records_standard_id(self):
        s=self.new(); s.edit_tile(2,2,gm.TileState.BLOCKED)
        a=next(a for a in affix_options(gm.BrushType.SPREAD) if a.effect==gm.AffixEffect.ALLOW_PLACE_ON_BLOCKED)
        s.configure(item_id(),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,1,a)
        self.assertTrue(1000<=s.history[-1]['parameters']['brush']['brush_effect_id']<4000)
        s.place(2,2)
        self.assertEqual(s.state.tile(2,2).state,gm.TileState.PAINT)

    def test_complete_round_requires_next_manual_configuration(self):
        s=self.new(); s.add_backpack(item_id(),2)
        s.configure(item_id(),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,1,1)
        s.place(0,0); s.place(0,1,0)
        self.assertEqual(s.phase,'configure')
        with self.assertRaises(ValueError): s.place(1,1)
        s.configure(item_id(),gm.PaintDirection.VERTICAL,gm.PaintObject.GAMEPLAY,4,2)
        self.assertEqual(s.state.current_rule.target_object,gm.PaintObject.GAMEPLAY)

    def test_reconfigure_cannot_double_apply_effect(self):
        s=self.new(); args=(item_id(),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,1)
        s.configure(*args)
        before=s._snapshot()
        with self.assertRaises(ValueError): s.configure(*args)
        self.assertEqual(s._snapshot(),before)

    def test_invalid_move_preserves_state_and_rng(self):
        s=self.new(); s.configure(item_id(),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,1)
        before=s._snapshot()
        with self.assertRaises(ValueError): s.place(-1,0)
        self.assertEqual(s._snapshot(),before)

    def test_save_load_and_undo_repeat_random_effect(self):
        s=self.new()
        a=next(a for a in affix_options(gm.BrushType.TRANSFORM) if a.effect==gm.AffixEffect.RANDOMIZE_CURRENT_LEVEL)
        args=(item_id(),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,1,a)
        s.configure(*args); after=s._snapshot()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'experiment.json'; s.save(path)
            loaded=CreativeSession.load(path)
            self.assertEqual(loaded._snapshot(),after)
            loaded.undo(); loaded.configure(*args)
            self.assertEqual(loaded._snapshot(),after)

    def test_all_affix_parameters_survive_serialization(self):
        for a in gm.build_affix_catalog():
            s=self.new().state
            s=replace(s, active_affix=a,self_upgrade_pending=2)
            restored=deserialize_state(serialize_state(s))
            self.assertEqual(restored,s)
            self.assertEqual(restored.active_affix.official_ids,a.official_ids)

    def test_single_explicit_effect_and_retained_effects_survive(self):
        s=self.new().state
        effect=gm.PaintEffect(gm.PaintDirection.VERTICAL,gm.PaintObject.GAMEPLAY,2)
        rule=gm.CurrentPaintRule(paint_from_id(item_id()),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,1,effects=(effect,))
        tile=gm.Tile(gm.TileState.FADED,retained_effects=(effect,),retained_aura=.8,retained_aura_level=4)
        s=replace(s,current_rule=rule,tiles=(tile,)+s.tiles[1:])
        self.assertEqual(deserialize_state(serialize_state(s)),s)

    def test_seed_2109755238_anchor_already_satisfies_goal_then_next_anchor(self):
        s=CreativeSession(2109755238, random_map=True)
        # Build the reported 3/3 condition on this seeded map: three existing
        # targets in a row; the next anchor must not inherit that row's scope.
        for col in range(3):
            s.edit_tile(0,col,gm.TileState.PAINT,item_id())
        s.edit_tile(0,3,gm.TileState.BLANK)
        s.edit_tile(5,5,gm.TileState.BLANK)
        s.configure(item_id(level=3),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,1)
        s.place(0,3)
        self.assertEqual(s.phase,'configure')
        self.assertIsNone(s.state.current_rule)
        self.assertIsNone(s.state.current_anchor)
        self.assertEqual(gm.current_scope_cells(s.state),())
        info=s.initial_paints()[(0,3)]
        self.assertTrue(info.completed)
        self.assertEqual(info.rule.match_current,3)
        self.assertEqual([gm.tile_final_level(s.state.tile(0,c)) for c in range(3)],[2,2,2])
        s.configure(item_id(level=4),gm.PaintDirection.VERTICAL,gm.PaintObject.GAMEPLAY,3,1)
        s.place(5,5)
        self.assertEqual(s.state.current_anchor,(5,5))
        self.assertEqual(s.phase,'install')

    def test_anchor_cover_effect_can_complete_goal_after_settlement(self):
        s=self.new()
        gameplay=next(i.id for i in PAINT_ITEMS.values() if i.category=='GAMEPLAY' and i.level==1)
        for col in range(3): s.edit_tile(0,col,gm.TileState.PAINT,gameplay)
        affix=next(a for a in gm.build_affix_catalog() if a.effect==gm.AffixEffect.COPY_SELF_TO_SCOPE)
        s.configure(item_id(level=3),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,3,1,affix)
        s.place(0,3)
        self.assertEqual(s.phase,'configure')
        self.assertTrue(s.initial_paints()[(0,3)].completed)

    def test_void_anchor_keeps_terrain_ring_effect_and_history_after_next_round(self):
        s=self.new(); s.edit_tile(0,0,gm.TileState.VOID)
        s.add_backpack(item_id())
        affix=next(a for a in gm.build_affix_catalog() if a.effect==gm.AffixEffect.ALLOW_PLACE_ON_VOID_LOSE_SELF)
        s.configure(item_id(level=4),gm.PaintDirection.HORIZONTAL,gm.PaintObject.MONSTER,1,1,affix)
        s.place(0,0)
        anchor_step=len(s.history)-1
        tile=s.state.tile(0,0)
        self.assertEqual(tile.state,gm.TileState.VOID)
        self.assertIsNone(tile.paint)
        self.assertEqual(gm.tile_final_level(tile),0)
        self.assertEqual(tile.retained_aura_level,4)
        self.assertEqual(tile.retained_effects,s.state.current_rule.effects)
        self.assertEqual(s.initial_paints()[(0,0)].affixes,(affix,))
        s.place(0,1,0)
        s.configure(item_id(level=3),gm.PaintDirection.VERTICAL,gm.PaintObject.MONSTER,3,1)
        s.place(5,5)
        self.assertTrue(s.initial_paints()[(0,0)].completed)
        self.assertFalse(s.initial_paints(anchor_step)[(0,0)].completed)
        self.assertNotIn((5,5),s.initial_paints(anchor_step))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'void.json'; s.save(path)
            loaded=CreativeSession.load(path)
        self.assertEqual(loaded.initial_paints(),s.initial_paints())
        self.assertEqual(loaded.state.tile(0,0),s.state.tile(0,0))
        loaded.undo()
        self.assertNotIn((5,5),loaded.initial_paints())

    def test_backpack_type_changed_by_brush_completes_on_settled_board(self):
        s=self.new()
        gameplay=next(i.id for i in PAINT_ITEMS.values() if i.category=='GAMEPLAY' and i.level==3)
        for col in range(2): s.edit_tile(0,col,gm.TileState.PAINT,gameplay)
        s.add_backpack(item_id())
        affix=next(a for a in gm.build_affix_catalog() if a.effect==gm.AffixEffect.COPY_SELF_TO_SCOPE)
        s.configure(gameplay,gm.PaintDirection.HORIZONTAL,gm.PaintObject.GAMEPLAY,3,1,affix)
        s.place(0,3)
        self.assertEqual(s.state.current_rule.match_current,2)
        s.place(0,4,0)
        self.assertEqual(s.state.tile(0,4).paint.category,gm.PaintCategory.GAMEPLAY)
        self.assertEqual(s.phase,'configure')
        self.assertTrue(s.initial_paints()[(0,3)].completed)
