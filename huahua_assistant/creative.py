"""Deterministic rule experiments, separate from captured games and training data."""
from __future__ import annotations

import json
import hashlib
import os
import random
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from . import game_model as gm
from .codes import brush_effect_identity
from .practice import serialize_state, deserialize_state, _rule_to_dict, _rule_from_dict, _affix_to_dict, _affix_from_dict
from .s8_official_data import S8_PLOT_ITEMS
from .s8_plot_effect import PLOT_EFFECTS

FORMAT = "huahua-creative-v1"
PAINT_ITEMS = {item.id: item for item in S8_PLOT_ITEMS}
BRUSH_LABELS = {gm.BrushType.TRANSFORM: "转锋", gm.BrushType.STACK: "堆砌", gm.BrushType.SPREAD: "扩散"}
DIRECTIONS = {"横向": gm.PaintDirection.HORIZONTAL, "纵向": gm.PaintDirection.VERTICAL,
              "斜对角": gm.PaintDirection.DIAGONAL, "相邻": gm.PaintDirection.ADJACENT,
              "全图": gm.PaintDirection.GLOBAL}
TARGETS = {"怪物": gm.PaintObject.MONSTER, "玩法": gm.PaintObject.GAMEPLAY, "所有颜料": gm.PaintObject.ALL}


def paint_from_id(item_id: int) -> gm.Paint:
    item = PAINT_ITEMS[int(item_id)]
    subtype = item.name.split("-", 1)[-1]
    return gm.Paint(gm.PaintCategory(item.category.lower()), item.level,
                    subtype=subtype, is_treasure=subtype == "宝箱")


def paint_label(paint: gm.Paint) -> str:
    category = "怪物" if paint.category == gm.PaintCategory.MONSTER else "玩法"
    return f"{category}·{paint.subtype or '未知'} Lv{paint.level}"


def affix_label(affix: gm.AffixRule) -> str:
    identity = brush_effect_identity(affix)
    code = identity.get("brush_effect_id") or affix.canonical_affix_id
    return f"{code}  {affix.official_text or affix.name}" + ("（待验证）" if not affix.verified else "")


def affix_options(brush: gm.BrushType, query: str = "") -> list[gm.AffixRule]:
    words = query.strip().casefold().split()
    return [a for a in gm.build_affix_catalog() if a.brush_type == brush and
            all(word in (affix_label(a) + ' ' + a.name + ' ' + ' '.join(a.aliases) +
                         ' ' + ' '.join(map(str, a.official_ids))).casefold() for word in words)]


def tile_label(tile: gm.Tile) -> str:
    if tile.paint is None:
        label = {gm.TileState.BLANK: "空白", gm.TileState.BLOCKED: "阻挡",
                gm.TileState.VOID: "虚空", gm.TileState.FADED: "失色"}.get(tile.state, "未知")
        if tile.retained_aura_level:
            label += f" · 等级光环 Lv{tile.retained_aura_level}（无颜料内容）"
        return label
    return (f"{paint_label(tile.paint)} → 实际 Lv{gm.tile_final_level(tile)}"
            f"（加成{tile.paint.bonus_level:+} / 光环{tile.aura_level:+}）")


def board_changes(before: gm.PuzzleState, after: gm.PuzzleState) -> list[dict]:
    return [{"row": i//6+1, "col": i%6+1, "before": tile_label(old), "after": tile_label(new),
             "level_before": gm.tile_final_level(old), "level_after": gm.tile_final_level(new),
             "bonus_sources": dict(new.paint.bonus_parts) if new.paint else {}}
            for i, (old, new) in enumerate(zip(before.tiles, after.tiles)) if old != new]


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


@dataclass(frozen=True)
class InitialPaintInfo:
    rule: gm.CurrentPaintRule
    affixes: tuple[gm.AffixRule, ...] = ()
    completed: bool = False
    forced: bool = False


class CreativeSession:
    def __init__(self, seed: int = 0, *, random_map: bool = False):
        self.seed = int(seed)
        try:
            self.created_engine_revision = hashlib.sha256(Path(gm.__file__).read_bytes()).hexdigest()[:16]
        except OSError:
            self.created_engine_revision = "unavailable"
        self.rng = random.Random(self.seed)
        terrain = [gm.TileState.BLANK]*36
        if random_map:
            blank = self.rng.randint(20, 27)
            blocked = self.rng.randint(2, min(8, 36-blank))
            terrain = ([gm.TileState.BLANK]*blank + [gm.TileState.BLOCKED]*blocked
                       + [gm.TileState.VOID]*(36-blank-blocked))
            self.rng.shuffle(terrain)
        self.state = gm.PuzzleState(tuple(gm.Tile(s) for s in terrain))
        self.phase = "configure"
        self.force_used = 0
        self.history: list[dict] = []
        self.notes = ""

    def _snapshot(self):
        return {"state": serialize_state(self.state), "rng": self.rng.getstate(),
                "phase": self.phase, "force_used": self.force_used}

    def _restore(self, snapshot):
        self.state = deserialize_state(snapshot["state"])
        if len(self.state.tiles) != 36:
            raise ValueError("实验棋盘必须有 36 格")
        self.rng.setstate(_tuples(snapshot["rng"]))
        self.phase = snapshot["phase"]
        self.force_used = snapshot["force_used"]

    def _record(self, before, action, message, **parameters):
        after = self._snapshot()
        entry = {"action": action, "parameters": parameters, "message": message,
                 "before": before, "after": after,
                 "changes": board_changes(deserialize_state(before["state"]), self.state),
                 "expected": "", "actual_game": ""}
        self.history.append(entry)
        return message

    def configure(self, item_id: int, direction: gm.PaintDirection, target: gm.PaintObject,
                  required: int, upgrade: int, affix: gm.AffixRule | None = None):
        if self.phase != "configure":
            raise ValueError("当前颜料已配置；请先撤销，或完成本轮后再配置下一枚")
        if not 1 <= int(required) <= 35:
            raise ValueError("调色目标数量需为 1–35")
        if direction not in DIRECTIONS.values() or target not in TARGETS.values() or upgrade not in (1, 2):
            raise ValueError("请选择有效的调色目标与提升等级")
        if affix is not None and affix not in gm.build_affix_catalog():
            raise ValueError("未知笔触效果")
        before = self._snapshot()
        rule = gm.CurrentPaintRule(paint_from_id(item_id), direction, target, int(required), int(upgrade))
        self.state = replace(self.state, current_rule=rule, current_anchor=None,
                             current_rule_pending=True, active_affix=None, extra_affixes=(),
                             current_buff_id=self.state.current_buff_id+1,
                             observed_scope_cells=(), self_upgrade_pending=0)
        if affix:
            result = gm.apply_affix_to_state(self.state, affix, seed=self.rng.getrandbits(64))
            if not result.success:
                self._restore(before)
                raise ValueError(result.message)
            self.state = result.state
        self.phase = "anchor"
        return self._record(before, "configure", "已配置初始颜料和笔触，单击预放，再确认或双击安装。",
                            paint_item_id=int(item_id), direction=direction.value, target=target.value,
                            required=int(required), upgrade=int(upgrade),
                            plot_effect_ids=[e.id for e in PLOT_EFFECTS if
                                (e.direction, e.target, e.amount) == (direction, target, upgrade)],
                            brush=brush_effect_identity(affix), selected_affix=_affix_to_dict(affix))

    def add_backpack(self, item_id: int, count: int = 1):
        if not 1 <= count <= 100:
            raise ValueError("一次添加数量需为 1–100")
        before = self._snapshot()
        self.state = replace(self.state, backpack=self.state.backpack+(paint_from_id(item_id),)*count)
        return self._record(before, "add_backpack", f"背包已加入 {count} 枚指定颜料。",
                            paint_item_id=int(item_id), count=count)

    def remove_backpack(self, index: int):
        if not 0 <= index < len(self.state.backpack):
            raise ValueError("请先选择背包颜料")
        before = self._snapshot()
        self.state = replace(self.state, backpack=self.state.backpack[:index]+self.state.backpack[index+1:])
        return self._record(before, "remove_backpack", "已移除背包颜料。", index=index)

    def edit_tile(self, row: int, col: int, terrain: gm.TileState, item_id: int | None = None):
        if self.phase != "configure":
            raise ValueError("编辑地图请在配置初始颜料之前进行，或先撤销配置")
        if not 0 <= row < 6 or not 0 <= col < 6:
            raise ValueError("地图格子越界")
        if terrain not in {gm.TileState.BLANK, gm.TileState.BLOCKED, gm.TileState.VOID,
                           gm.TileState.FADED, gm.TileState.PAINT}:
            raise ValueError("未知地形")
        paint = paint_from_id(item_id) if terrain == gm.TileState.PAINT else None
        before = self._snapshot()
        tiles = list(self.state.tiles)
        tiles[row*6+col] = gm.Tile(terrain, paint)
        self.state = gm._recompute_auras(replace(self.state, tiles=tuple(tiles)))
        return self._record(before, "edit_tile", f"已设置第 {row+1} 行第 {col+1} 列（场景编辑）。",
                            row=row, col=col, terrain=terrain.value, paint_item_id=item_id)

    def place(self, row: int, col: int, backpack_index: int = -1):
        if self.phase == "configure":
            raise ValueError("请先配置并应用初始颜料与笔触")
        before = self._snapshot()
        anchor = self.phase == "anchor"
        result = (gm.place_current_rule_anchor(self.state, row, col, rng=self.rng) if anchor else
                  gm.install_backpack_paint(self.state, backpack_index, row, col, rng=self.rng))
        if not result.success:
            self._restore(before)
            raise ValueError(result.message)
        self.state = result.state
        # Anchor placement has no completed_match result field. Existing paints
        # (or a cover effect) may already satisfy the goal on that first move.
        placed_rule = self.state.current_rule if anchor else None
        completed = getattr(result, "completed_match", False)
        if anchor and placed_rule:
            count = gm._current_match_count(self.state, placed_rule)
            placed_rule = replace(placed_rule, match_current=min(count, placed_rule.match_required))
            self.state = replace(self.state, current_rule=placed_rule)
            completed = count >= placed_rule.match_required
        self.phase = "configure" if completed else "install"
        message = result.message
        if self.phase == "configure":
            self._clear_current_rule()
            message = "调色目标已完成，请手动配置下一枚初始颜料。"
        return self._record(before, "anchor" if anchor else "install", message,
                            row=row, col=col, backpack_index=backpack_index,
                            anchor_rule=_rule_to_dict(placed_rule), completed=completed)

    def _clear_current_rule(self):
        self.state = replace(self.state, current_rule=None, current_anchor=None,
                             current_rule_pending=False, active_affix=None, extra_affixes=(),
                             observed_scope_cells=(), self_upgrade_pending=0)

    def selected_affixes(self, step: int | None = None) -> tuple[gm.AffixRule, ...]:
        history = self.history if step is None else self.history[:step+1]
        for entry in reversed(history):
            if entry['action'] == 'configure':
                params = entry['parameters']
                if 'selected_affix' in params:
                    affix = _affix_from_dict(params['selected_affix'])
                    return (affix,) if affix else ()
                # v1 experiments recorded identity even when the effect was consumed.
                identity = params.get('brush') or {}
                return tuple(a for a in gm.build_affix_catalog() if
                             brush_effect_identity(a) == identity)
        return ()

    def initial_paints(self, step: int | None = None) -> dict[tuple[int, int], InitialPaintInfo]:
        """Read placed rules from the experiment, including consumed brush effects.

        The history cutoff prevents future placements leaking into a replay.
        These are display records; reading them never reapplies an effect.
        """
        records = {}
        history = self.history if step is None else self.history[:step+1]
        for index, entry in enumerate(history):
            action, params = entry['action'], entry['parameters']
            after = entry['after']['state']
            if action == 'edit_tile':
                records.pop((params['row'], params['col']), None)
            elif action == 'anchor':
                cell = (params['row'], params['col'])
                rule = _rule_from_dict(params.get('anchor_rule') or after.get('current_rule'))
                if rule is not None:
                    affixes = self.selected_affixes(index)
                    prior = records.get(cell)
                    if prior and len(rule.effects) > 1:
                        affixes = prior.affixes + affixes
                    records[cell] = InitialPaintInfo(rule, affixes,
                        completed=bool(params.get('completed') or entry['after']['phase'] == 'configure'))
            elif action in ('install', 'force_complete'):
                anchor = entry['before']['state'].get('current_anchor')
                cell = tuple(anchor) if anchor else None
                if cell in records:
                    info = records[cell]
                    done = entry['after']['phase'] == 'configure'
                    rule = replace(info.rule, match_current=info.rule.match_required) if done else (
                        _rule_from_dict(after.get('current_rule')) or info.rule)
                    records[cell] = replace(info, rule=rule, completed=done, forced=action == 'force_complete')
        return records

    def can_force_complete(self):
        if self.phase != "install" or self.force_used >= gm.MAX_FORCE_TIMES:
            return False
        # Existing scene paints and previous rounds do not count as an install
        # in this round. The experiment history supplies this exact information.
        for entry in reversed(self.history):
            if entry['action'] == 'install':
                return True
            if entry['action'] == 'configure':
                break
        return False

    def force_complete(self):
        if self.force_used >= gm.MAX_FORCE_TIMES:
            raise ValueError("本局强制调色已用满 3 次")
        if not self.can_force_complete():
            raise ValueError("请先安装初始颜料，并在本轮放入至少 1 枚背包颜料")
        before = self._snapshot()
        result = gm.force_complete_current_rule(self.state, self.force_used, rng=self.rng)
        if not result.success:
            self._restore(before)
            raise ValueError(result.message)
        self.state = result.state
        self._clear_current_rule()
        self.force_used += 1
        self.phase = "configure"
        count = len(result.destroyed_cells)
        shortfall = f"（应摧毁 {self.force_used} 个，当前颜料不足）" if count < self.force_used else ""
        return self._record(before, "force_complete",
            f"第 {self.force_used}/3 次强制调色，摧毁 {count} 个颜料{shortfall}；请配置下一枚初始颜料。",
            force_used=self.force_used, destroyed_cells=list(result.destroyed_cells))

    def undo(self):
        if not self.history:
            raise ValueError("没有可以撤销的操作")
        entry = self.history.pop()
        self._restore(entry["before"])
        return f"已撤销：{entry['message']}"

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"format": FORMAT, "seed": self.seed, "snapshot": self._snapshot(),
                "history": self.history, "notes": self.notes,
                "created_engine_revision": self.created_engine_revision,
                "rules": "本项目规则模拟；结果需与实机核对，不代表游戏回包"}
        fd, name = tempfile.mkstemp(prefix=".creative-", suffix=".json", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError("这不是创造模式实验文件")
        session = cls(data["seed"])
        session.created_engine_revision = data.get("created_engine_revision", "unavailable")
        session._restore(data["snapshot"])
        session.history = data["history"]
        session.notes = data.get("notes", "")
        return session
