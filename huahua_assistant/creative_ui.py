"""Tk rule laboratory. No live capture, recommendation, or training writes."""
from __future__ import annotations

import random
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from PIL import ImageTk

from . import game_model as gm
from .creative import (CreativeSession, PAINT_ITEMS, BRUSH_LABELS, DIRECTIONS, TARGETS,
                       affix_label, affix_options, paint_label, tile_label)
from .practice import deserialize_state
from .terrain_art import terrain_icon, initial_marker
from .tile_art import compose_icon


class CreativeWindow(tk.Toplevel):
    ANCHOR_DOUBLE_CLICK_MS = 500

    def __init__(self, master):
        super().__init__(master)
        self.title("训练 · 创造模式 / 规则实验室")
        self.geometry(f"{min(1180, self.winfo_screenwidth()-80)}x{min(820, self.winfo_screenheight()-100)}")
        self.minsize(960, 700)
        self.session = CreativeSession(random.randrange(2**31))
        self.preview = None
        self.pending_anchor = None
        self._anchor_press = None
        self.selected_initial = None
        self._records_cache_key = None
        self._records_cache = {}
        self._detail_window = None
        self._selected_step = None
        self.seed = tk.StringVar(value=str(self.session.seed))
        self.status = tk.StringVar(value="默认 36 格全空白。勾选虚空或阻挡，再点击棋盘绘制；选空白可恢复地块。")
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="全空白地图", command=lambda: self._new(blank=True)).pack(side="left", padx=(0, 6))
        ttk.Label(top, text="种子").pack(side="left")
        ttk.Entry(top, textvariable=self.seed, width=11).pack(side="left", padx=6)
        ttk.Button(top, text="按种子重建", command=lambda: self._new(False)).pack(side="left")
        ttk.Button(top, text="随机新地图", command=lambda: self._new(True)).pack(side="left", padx=6)
        actions = ttk.Frame(self, padding=(8, 0, 8, 6))
        actions.pack(fill="x")
        for text, command in (("撤销一步", self._undo), ("返回当前", self._live),
                              ("保存实验", self._save), ("打开实验", self._load)):
            ttk.Button(actions, text=text, command=command).pack(side="left", padx=3)
        self._readout(self, self.status, 2).pack(fill="x", padx=10, pady=(0, 4))
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        left, right = ttk.Frame(body), ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=1)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        self.rule_text = tk.StringVar()
        self._readout(left, self.rule_text, 2).grid(row=0, column=0, sticky="ew", pady=5)
        self.canvas = tk.Canvas(left, width=1, height=1, background="#182330", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self._draw())
        self.canvas.bind("<Button-1>", self._click)
        # Tk's native double-click requires nearly identical pixel coordinates.
        # For a board, two quick presses anywhere in the same cell mean confirm.
        self.cell_text = tk.StringVar(value="金框：当前落子范围；浅蓝框：点击查看的初始颜料范围。")
        self._readout(left, self.cell_text, 1).grid(row=2, column=0, sticky="ew", pady=4)
        placement = ttk.Frame(left)
        placement.grid(row=3, column=0, sticky="ew", pady=(0, 5))
        self.confirm_button = ttk.Button(placement, text="确认安装初始颜料", command=self._confirm_anchor, state="disabled")
        self.confirm_button.pack(side="left")
        ttk.Button(placement, text="取消预放", command=self._cancel_anchor).pack(side="left", padx=5)
        self.mode = tk.StringVar(value="绘制地形")
        self.terrain = tk.StringVar(value=gm.TileState.BLANK.value)
        self._terrain_photos = {}
        self._board_photos = {}
        palette = ttk.LabelFrame(left, text="自定义地图 · 选一种地块后点击棋盘", padding=5)
        palette.grid(row=4, column=0, sticky="ew", pady=(0, 6))
        self.terrain_buttons = {}
        for state, label in ((gm.TileState.BLANK, "空白"), (gm.TileState.VOID, "虚空"), (gm.TileState.BLOCKED, "阻挡")):
            photo = ImageTk.PhotoImage(terrain_icon(state, 30), master=self)
            self._terrain_photos[state] = photo
            button = ttk.Radiobutton(palette, text=label, image=photo, compound="left",
                variable=self.terrain, value=state.value, command=lambda: self.mode.set("绘制地形"))
            button.pack(side="left", expand=True, padx=4)
            self.terrain_buttons[state] = button
        tools = ttk.Frame(left)
        tools.grid(row=5, column=0, sticky="ew")
        ttk.Label(tools, text="点击棋盘").pack(side="left")
        ttk.Combobox(tools, textvariable=self.mode, state="readonly", width=17,
                     values=("绘制地形", "按规则落子", "查看格子", "编辑为失色", "放置指定场景颜料")).pack(side="left", padx=6)
        self.force_button = ttk.Button(tools, text="强制调色 0/3", command=self._force)
        self.force_button.pack(side="left")
        ttk.Label(left, text="场景编辑仅在配置初始颜料前可用；规则实验结果需与实机核对。",
                  wraplength=400).grid(row=6, column=0, sticky="ew", pady=6)
        notebook = ttk.Notebook(right)
        self.notebook = notebook
        notebook.pack(fill="both", expand=True)
        config, bag, history = (ttk.Frame(notebook, padding=10) for _ in range(3))
        self.config_tab, self.bag_tab = config, bag
        for tab, label in ((config, "初始颜料与笔触"), (bag, "背包与场景颜料"), (history, "逐步复盘与核对")):
            notebook.add(tab, text=label)
        self.paint_search = tk.StringVar()
        self.paint = tk.StringVar()
        self.paint_all_levels = tk.BooleanVar(value=False)
        self.paint_combo = self._paint_picker(config, self.paint_search, self.paint,
            "初始颜料（默认 3–5 级）", range(3, 6), self.paint_all_levels)
        self.direction, self.target = tk.StringVar(value="横向"), tk.StringVar(value="怪物")
        self.required, self.upgrade = tk.StringVar(value="3"), tk.StringVar(value="1")
        rule_row = ttk.Frame(config)
        rule_row.pack(fill="x", pady=8)
        for label, var, values, width in (("目标方向", self.direction, tuple(DIRECTIONS), 7),
                                           ("目标类型", self.target, tuple(TARGETS), 9)):
            ttk.Label(rule_row, text=label).pack(side="left")
            ttk.Combobox(rule_row, textvariable=var, values=values, state="readonly", width=width).pack(side="left", padx=(4, 10))
        counts = ttk.Frame(config)
        counts.pack(fill="x")
        ttk.Label(counts, text="目标数量").pack(side="left")
        ttk.Spinbox(counts, from_=1, to=35, textvariable=self.required, width=5).pack(side="left", padx=6)
        ttk.Label(counts, text="调色效果：目标范围内提升").pack(side="left")
        ttk.Combobox(counts, textvariable=self.upgrade, values=("1", "2"), state="readonly", width=3).pack(side="left", padx=4)
        ttk.Label(counts, text="级").pack(side="left")
        ttk.Label(config, text="按官方表，调色目标与调色效果共用方向、目标类型；数量可手动指定。",
                  wraplength=500).pack(fill="x", pady=6)
        self.brush = tk.StringVar(value=gm.BrushType.TRANSFORM.value)
        row = ttk.LabelFrame(config, text="第一阶段 · 全部笔触", padding=6)
        row.pack(fill="x", pady=(6, 8))
        for kind, label in BRUSH_LABELS.items():
            ttk.Radiobutton(row, text=label, variable=self.brush, value=kind.value,
                            command=self._filter_affixes).pack(side="left", expand=True)
        self.query = tk.StringVar()
        ttk.Label(config, text="第二阶段 · 全部效果（名称 / 官方 ID 搜索）").pack(anchor="w")
        ttk.Entry(config, textvariable=self.query).pack(fill="x", pady=5)
        self.affixes = []
        # Fixed actions are reserved before the list takes remaining space.
        # On a small/DPI-scaled window the list scrolls, the Apply action stays.
        footer = ttk.Frame(config)
        footer.pack(side="bottom", fill="x")
        self.affix_list = self._listbox(config, height=3)
        self.affix_count = tk.StringVar()
        ttk.Label(footer, textvariable=self.affix_count).pack(anchor="w", pady=3)
        self.query.trace_add("write", lambda *args: self._filter_affixes())
        self.no_affix = tk.BooleanVar(value=False)
        ttk.Checkbutton(footer, text="无笔触（用于对照实验）", variable=self.no_affix).pack(anchor="w")
        ttk.Button(footer, text="应用配置 → 单击预放 / 确认或双击安装", command=self._configure).pack(fill="x", pady=6)
        self._filter_affixes()

        self.bag_search, self.bag_paint = tk.StringVar(), tk.StringVar()
        self.bag_all_levels = tk.BooleanVar(value=False)
        self.bag_combo = self._paint_picker(bag, self.bag_search, self.bag_paint,
            "指定背包 / 场景颜料（默认 1–5 级）", range(1, 6), self.bag_all_levels)
        row = ttk.Frame(bag)
        row.pack(fill="x", pady=8)
        self.count = tk.StringVar(value="1")
        ttk.Spinbox(row, from_=1, to=100, textvariable=self.count, width=5).pack(side="left")
        ttk.Button(row, text="加入背包", command=self._add).pack(side="left", padx=6)
        ttk.Button(row, text="移除选中", command=self._remove).pack(side="left")
        ttk.Label(bag, text="选中下方背包颜料，再点击金框内的空白格安装。场景编辑使用上方指定的颜料。",
                  wraplength=500).pack(fill="x", pady=5)
        self.bag_list = self._listbox(bag, height=18)
        self.bag_hint = tk.StringVar()
        ttk.Label(bag, textvariable=self.bag_hint, wraplength=480, foreground="#995500").pack(fill="x", pady=5)
        self.bag_list.bind("<<ListboxSelect>>", lambda e: self._update_bag_hint())

        ttk.Label(history, text="选择步骤可看当时棋盘与每格变化；返回当前后继续实验。").pack(anchor="w")
        self.history_list = self._listbox(history, height=8)
        self.history_list.bind("<<ListboxSelect>>", self._history_selected)
        self.details = tk.Text(history, height=9, wrap="word", state="disabled")
        self.details.pack(fill="both", expand=True, pady=6)
        ttk.Label(history, text="该步预期 / 实机结果 / 差异备注（保存到实验文件）").pack(anchor="w")
        self.notes = tk.Text(history, height=5, wrap="word")
        self.notes.pack(fill="x", pady=5)
        ttk.Button(history, text="记录本步核对备注", command=self._note).pack(anchor="e")
        self.mode.trace_add("write", self._mode_changed)
        self._refresh()
        def size_initial_panes(event):
            if event.width >= 900:
                body.sashpos(0, round(event.width*.45))
                body.unbind('<Configure>', pane_binding)
        pane_binding = body.bind('<Configure>', size_initial_panes)

    def _readout(self, parent, variable, lines):
        """A fixed number of lines: changing selection must never move the board."""
        frame = ttk.Frame(parent)
        text = tk.Text(frame, height=lines, width=1, wrap="word", borderwidth=0,
                       font=("Microsoft YaHei UI", 9), cursor="arrow", takefocus=False)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        def update(*args):
            text.configure(state="normal")
            text.delete("1.0", "end")
            text.insert("1.0", variable.get())
            text.configure(state="disabled")
            text.yview_moveto(0)
        variable.trace_add("write", update)
        update()
        return frame

    def _listbox(self, parent, height):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        box = tk.Listbox(frame, height=height, exportselection=False, font=("Microsoft YaHei UI", 10))
        sy, sx = ttk.Scrollbar(frame, orient="vertical", command=box.yview), ttk.Scrollbar(frame, orient="horizontal", command=box.xview)
        box.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right", fill="y")
        sx.pack(side="bottom", fill="x")
        box.pack(fill="both", expand=True)
        return box

    def _paint_picker(self, parent, search, value, title, levels, show_all):
        header = ttk.Frame(parent)
        header.pack(fill="x")
        ttk.Label(header, text=title).pack(side="left")
        ttk.Checkbutton(header, text="全部等级", variable=show_all).pack(side="right")
        ttk.Entry(parent, textvariable=search).pack(fill="x", pady=4)
        combo = ttk.Combobox(parent, textvariable=value, state="readonly", height=18)
        combo.pack(fill="x")
        def update(*args):
            words = search.get().casefold().split()
            values = [f"{i.id}  {i.name} Lv{i.level}" for i in PAINT_ITEMS.values()
                      if (show_all.get() or i.level in levels)
                      and all(w in f"{i.id} {i.name} Lv{i.level}".casefold() for w in words)]
            combo.configure(values=values)
            if value.get() not in values:
                value.set(values[0] if values else "")
        search.trace_add("write", update)
        show_all.trace_add("write", update)
        update()
        return combo

    def _filter_affixes(self):
        self.affixes = affix_options(gm.BrushType(self.brush.get()), self.query.get())
        self.affix_list.delete(0, "end")
        for a in self.affixes:
            self.affix_list.insert("end", affix_label(a))
        if self.affixes:
            self.affix_list.selection_set(0)
        total = len(affix_options(gm.BrushType(self.brush.get())))
        self.affix_count.set(f"当前显示 {len(self.affixes)} / {total} 个效果；同义 ID 合并为一个效果。")

    def _run(self, operation):
        if self.preview is not None:
            self.status.set("正在查看历史步骤，请先点“返回当前”继续操作。")
            return
        try:
            message = operation()
        except (ValueError, KeyError, IndexError, OSError, TypeError) as exc:
            self.status.set(str(exc))
            return
        self.status.set(message)
        self._refresh()
        return True

    def _configure(self):
        def action():
            selected = self.affix_list.curselection()
            if not selected and not self.no_affix.get():
                raise ValueError("请选择第二阶段效果")
            return self.session.configure(int(self.paint.get().split()[0]), DIRECTIONS[self.direction.get()],
                TARGETS[self.target.get()], int(self.required.get()), int(self.upgrade.get()),
                None if self.no_affix.get() else self.affixes[selected[0]])
        if self._run(action):
            self.mode.set("按规则落子")
            self._cancel_anchor()
            self.selected_initial = None
            self._draw()

    def _add(self):
        self._run(lambda: self.session.add_backpack(int(self.bag_paint.get().split()[0]), int(self.count.get())))

    def _remove(self):
        selected = self.bag_list.curselection()
        self._run(lambda: self.session.remove_backpack(selected[0] if selected else -1))

    def _undo(self):
        self._cancel_anchor()
        self.selected_initial = None
        if self._run(self.session.undo):
            self.mode.set("绘制地形" if self.session.phase == "configure" else "按规则落子")
            self._select_phase_tab()

    def _force(self):
        if self._run(self.session.force_complete):
            self._select_phase_tab()

    def _new(self, randomize=False, *, blank=False):
        if self.session.history and not messagebox.askyesno("新实验", "新建地图将清空当前实验；需要保留请先保存。继续？", parent=self):
            return
        try:
            seed = random.randrange(2**31) if randomize else int(self.seed.get())
            self.session = CreativeSession(seed, random_map=not blank)
        except ValueError:
            self.status.set("地图种子请输入整数。")
            return
        self.seed.set(str(seed))
        self.mode.set("绘制地形")
        self.terrain.set(gm.TileState.BLANK.value)
        self._live()
        self.status.set("已生成全空白地图，勾选虚空或阻挡后点击格子绘制。" if blank else
                        "已生成随机地形，可继续勾选地形自定义地图。")

    def _live(self):
        self.preview = None
        self.pending_anchor = None
        self._anchor_press = None
        self.selected_initial = None
        self._refresh()

    def _refresh(self):
        self._close_initial_details()
        selected = self.bag_list.curselection()
        self.bag_list.delete(0, "end")
        for i, paint in enumerate(self.session.state.backpack):
            self.bag_list.insert("end", f"{i+1}. {paint_label(paint)}")
        if self.session.state.backpack:
            self.bag_list.selection_set(min(selected[0] if selected else 0, len(self.session.state.backpack)-1))
        self.history_list.delete(0, "end")
        for i, entry in enumerate(self.session.history):
            self.history_list.insert("end", f"{i+1}. {entry['message']}")
        if self.session.history:
            self._selected_step = len(self.session.history)-1
            self.history_list.selection_set(self._selected_step)
            self.history_list.see(self._selected_step)
            self._show_detail(self._selected_step)
        else:
            self._selected_step = None
            self.details.configure(state="normal")
            self.details.delete("1.0", "end")
            self.details.configure(state="disabled")
            self.notes.delete("1.0", "end")
        self._draw()
        self._update_bag_hint()

    def _show_detail(self, index):
        entry = self.session.history[index]
        lines = [entry['message'], "", *[f"第 {c['row']} 行 {c['col']} 列：{c['before']}\n  → {c['after']}"
                                         + (f"；来源 {c['bonus_sources']}" if c['bonus_sources'] else "")
                                         for c in entry['changes']]]
        if not entry['changes']:
            lines.append("该步没有改变棋盘格子。")
        if entry['action'] == 'configure':
            lines.append(f"配置证据：{entry['parameters']}")
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", "\n".join(lines))
        self.details.configure(state="disabled")
        self.notes.delete("1.0", "end")
        self.notes.insert("1.0", entry.get("actual_game", ""))

    def _history_selected(self, event=None):
        self._close_initial_details()
        selected = self.history_list.curselection()
        if not selected:
            return
        self._selected_step = selected[0]
        self.pending_anchor = None
        self._anchor_press = None
        self.selected_initial = None
        entry = self.session.history[self._selected_step]
        self.preview = deserialize_state(entry['after']['state'])
        self._show_detail(self._selected_step)
        self.status.set(f"历史预览：第 {self._selected_step+1} 步；点击“返回当前”可继续。")
        self._draw()

    def _note(self):
        if self._selected_step is not None:
            self.session.history[self._selected_step]['actual_game'] = self.notes.get("1.0", "end-1c")
            self.status.set("本步核对备注已记录；点击“保存实验”写入文件。")

    def _initial_records(self):
        step = self._selected_step if self.preview is not None else len(self.session.history)-1
        last = self.session.history[step] if step is not None and step >= 0 else None
        key = (id(self.session), step, id(last))
        if key != self._records_cache_key:
            self._records_cache = self.session.initial_paints(step)
            self._records_cache_key = key
        return self._records_cache

    def _close_initial_details(self):
        if self._detail_window is not None and self._detail_window.winfo_exists():
            self._detail_window.destroy()
        self._detail_window = None

    def _show_initial_details(self, cell):
        info = self._initial_records().get(cell)
        if info is None:
            return
        self._close_initial_details()
        state = self.preview or self.session.state
        tile = state.tile(*cell)
        dialog = self._detail_window = tk.Toplevel(self)
        dialog.title(f"初始颜料 · 第 {cell[0]+1} 行 {cell[1]+1} 列")
        dialog.transient(self)
        dialog.configure(bg="#33425d")
        dialog.geometry(f"380x480+{min(self.winfo_rootx()+self.winfo_width()-390, self.winfo_screenwidth()-400)}"
                        f"+{max(30, min(self.canvas.winfo_rooty(), self.winfo_screenheight()-530))}")
        dialog.minsize(300, 260)
        dialog.bind('<Escape>', lambda e: self._close_initial_details())
        dialog.protocol('WM_DELETE_WINDOW', self._close_initial_details)
        header = tk.Frame(dialog, bg="#48638e", padx=10, pady=10)
        header.pack(fill='x')
        dialog.marker = ImageTk.PhotoImage(initial_marker(info.completed, 36), master=dialog)
        tk.Label(header, image=dialog.marker, bg="#48638e").pack(side='left')
        title = paint_label(tile.paint) if tile.paint else tile_label(tile)
        tk.Label(header, text=title, bg="#48638e", fg='white', wraplength=290,
                 font=('Microsoft YaHei UI', 11, 'bold')).pack(side='left', padx=8)
        ttk.Button(dialog, text="关闭（Esc）", command=self._close_initial_details).pack(side='bottom', pady=8)
        body = tk.Frame(dialog, bg="#33425d")
        body.pack(fill='both', expand=True, padx=12, pady=10)
        text = tk.Text(body, wrap='word', width=1, height=1, bg="#28364d", fg="#d7e6ef",
                       borderwidth=0, padx=10, pady=8, font=('Microsoft YaHei UI', 10))
        scroll = ttk.Scrollbar(body, orient='vertical', command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y'); text.pack(fill='both', expand=True)
        text.tag_configure('heading', foreground='#aebedb', spacing1=8)
        text.tag_configure('brush', foreground='#65c8ef')
        directions, targets = {v:k for k,v in DIRECTIONS.items()}, {v:k for k,v in TARGETS.items()}
        targets[gm.PaintObject.ALL] = '所有'
        rule = info.rule
        text.insert('end', '调色目标\n', 'heading')
        status = '强制完成' if info.forced else '已完成' if info.completed else '未完成'
        text.insert('end', f"{directions.get(rule.direction, rule.direction.value)} · "
                    f"{targets.get(rule.target_object, rule.target_object.value)} "
                    f"{rule.match_current}/{rule.match_required}（{status}）\n")
        for effect in rule.effects:
            text.insert('end', '调色效果\n', 'heading')
            text.insert('end', f"使{directions.get(effect.direction, effect.direction.value)}的"
                        f"{targets.get(effect.target_object, effect.target_object.value)}颜料提升{effect.upgrade_amount}级\n")
        for affix in info.affixes:
            applied = affix.brush_type == gm.BrushType.TRANSFORM or affix.effect in {
                gm.AffixEffect.ADD_RANDOM_SCOPE, gm.AffixEffect.UPGRADE_SELF}
            text.insert('end', '笔触选择记录（已应用）\n' if applied else '笔触效果\n', 'heading')
            text.insert('end', affix_label(affix)+'\n', 'brush')
        if tile.paint:
            text.insert('end', '当前颜料\n', 'heading')
            text.insert('end', tile_label(tile))
        text.configure(state='disabled')
        self._detail_text = text
        dialog.focus_set()

    def _select_phase_tab(self):
        self.notebook.select(self.bag_tab if self.session.phase == "install" else self.config_tab)

    def _cancel_anchor(self):
        self.pending_anchor = None
        self._anchor_press = None
        self._draw()

    def _mode_changed(self, *args):
        if self.mode.get() != "按规则落子":
            self._cancel_anchor()

    def _confirm_anchor(self):
        if self.pending_anchor is None or self.session.phase != "anchor" or self.preview is not None:
            return
        self._anchor_press = None
        cell = self.pending_anchor
        if self._run(lambda: self.session.place(*cell)):
            self.pending_anchor = None
            self.selected_initial = cell
            self._select_phase_tab()
            self._draw()

    def _preview_anchor(self, event, cell):
        if not gm._is_current_anchor_placeable(self.session.state.tile(*cell), self.session.state.active_affix):
            self.pending_anchor = None
            self._anchor_press = None
            self.status.set("此处不能安装初始颜料；特殊地块需要对应的扩散笔触。")
            self._draw()
            return
        # Event timestamps preserve the user's timing even when redraw queues
        # mouse events. Mask the delta to handle the Windows timestamp wrap.
        stamp = getattr(event, "time", None)
        stamp = int(stamp) if isinstance(stamp, (int, float)) else int(time.monotonic()*1000)
        previous = self._anchor_press
        if (previous is not None and self.pending_anchor == cell == previous[0]
                and 0 < ((stamp-previous[1]) & 0xffffffff) <= self.ANCHOR_DOUBLE_CLICK_MS):
            self._confirm_anchor()
            return
        self.pending_anchor = cell
        self._anchor_press = (cell, stamp)
        row, col = cell
        self.status.set(f"预放在第 {row+1} 行 {col+1} 列；可换格，点“确认安装初始颜料”或在该格快速点击两次安装。")
        self._draw()

    def _bag_mismatch(self):
        rule = self.session.state.current_rule
        selected = self.bag_list.curselection()
        if self.session.phase != "install" or rule is None or not selected:
            return ""
        paint = self.session.state.backpack[selected[0]]
        if gm._paint_matches_target(paint, rule.target_object):
            return ""
        target = next((label for label, kind in TARGETS.items() if kind == rule.target_object), "未知")
        return f"调色目标是{target}，选中的是{paint_label(paint)}，类型不匹配；仍可安装，最终进度按笔触结算后的棋盘计算。"

    def _update_bag_hint(self):
        self.bag_hint.set(self._bag_mismatch())

    def _event_cell(self, event):
        row, col = int((event.y-24)//self._cell_size), int((event.x-24)//self._cell_size)
        return (row, col) if 0 <= row < 6 and 0 <= col < 6 else None

    def _draw(self):
        state = self.preview or self.session.state
        rule = state.current_rule
        records = self._initial_records()
        info = records.get(self.selected_initial)
        pending = self.pending_anchor if self.session.phase == "anchor" and self.preview is None else None
        self.confirm_button.configure(state="normal" if pending else "disabled")
        self.force_button.configure(text=f"强制调色 {self.session.force_used}/{gm.MAX_FORCE_TIMES}",
            state="normal" if self.preview is None and self.session.can_force_complete() else "disabled")
        selected_scope = set()
        if info and pending is None:
            rule = info.rule
            selected_scope = set(gm._rule_scope_cells_for_anchor(*self.selected_initial, rule)) - {self.selected_initial}
        labels = {"configure": "配置下一枚初始颜料", "anchor": "放置初始颜料", "install": "安装背包颜料"}
        if rule:
            directions = {v: k for k, v in DIRECTIONS.items()}
            targets = {v: k for k, v in TARGETS.items()}
            effects = "；".join(f"{directions.get(e.direction, e.direction.value)}"
                f"{targets.get(e.target_object, e.target_object.value)} +{e.upgrade_amount}级" for e in rule.effects)
            affixes = info.affixes if info and pending is None else self.session.selected_affixes(
                self._selected_step if self.preview is not None else None)
            title = "历史预览" if self.preview else labels[self.session.phase]
            if info and pending is None:
                title += f"｜第 {self.selected_initial[0]+1} 行 {self.selected_initial[1]+1} 列" + (
                    "（强制完成）" if info.forced else "（已完成）" if info.completed else "")
            self.rule_text.set(f"{title}｜{paint_label(rule.paint)}\n"
                f"目标：{directions.get(rule.direction, rule.direction.value)} / {targets.get(rule.target_object, rule.target_object.value)} "
                f"{rule.match_current}/{rule.match_required}；调色效果：{effects}\n"
                f"笔触：{'；'.join(affix_label(a) for a in affixes) or '无'}")
        else:
            self.rule_text.set("配置场景：选择具体颜料、调色目标和笔触后应用。")
        self.canvas.delete("all")
        size = max(6, min(self.canvas.winfo_width()-32, self.canvas.winfo_height()-32))
        self._cell_size = size/6
        scope = set(gm.current_scope_cells(state, include_anchor=False))
        if pending:
            scope = set(gm._rule_scope_cells_for_anchor(*pending, state.current_rule)) - {pending}
        side = max(1, round(self._cell_size)-1)
        if getattr(self, "_art_size", None) != side:
            self._board_photos = {}
            self._art_size = side
        for state_kind in gm.TileState:
            if state_kind not in self._board_photos:
                self._board_photos[state_kind] = ImageTk.PhotoImage(terrain_icon(state_kind, side), master=self)
        for i, tile in enumerate(state.tiles):
            row, col = divmod(i, 6)
            x, y, cell = 24+col*self._cell_size, 24+row*self._cell_size, self._cell_size
            self.canvas.create_image(x+cell/2, y+cell/2, image=self._board_photos[tile.state])
            self.canvas.create_rectangle(x, y, x+cell, y+cell, outline="#404d59", width=1)
            if tile.paint:
                level = gm.tile_final_level(tile)
                key = (tile.paint.category.value, tile.paint.subtype, level)
                if key not in self._board_photos:
                    art = compose_icon(*key, size=max(8, side-3))
                    if art:
                        self._board_photos[key] = ImageTk.PhotoImage(art, master=self)
                if key in self._board_photos:
                    self.canvas.create_image(x+cell/2, y+cell/2, image=self._board_photos[key])
                else:
                    self.canvas.create_text(x+cell/2, y+cell/2, text=tile.paint.subtype or "颜料", width=cell-8)
                self.canvas.create_text(x+cell-4, y+cell-4, text=f"Lv{level}", anchor="se",
                    fill="white", font=("Microsoft YaHei UI", 10, "bold"))
            elif tile.retained_aura_level:
                record = records.get((row, col))
                category = record.rule.paint.category.value if record else "gameplay"
                key = ("voided", category, tile.retained_aura_level)
                if key not in self._board_photos:
                    art = compose_icon(category, None, tile.retained_aura_level, size=max(8, side-3), voided=True)
                    if art:
                        self._board_photos[key] = ImageTk.PhotoImage(art, master=self)
                if key in self._board_photos:
                    self.canvas.create_image(x+cell/2, y+cell/2, image=self._board_photos[key], tags="retained_aura")
            if (row, col) in scope:
                self.canvas.create_rectangle(x+2, y+2, x+cell-2, y+cell-2, outline="#f9c74f", width=3, tags="active_scope")
            if (row, col) in selected_scope:
                self.canvas.create_rectangle(x+5, y+5, x+cell-5, y+cell-5, outline="#66ddff", width=2, tags="selected_scope")
            record = records.get((row, col))
            if record:
                target = {gm.PaintObject.MONSTER: "怪", gm.PaintObject.GAMEPLAY: "玩", gm.PaintObject.ALL: "全"}.get(record.rule.target_object, "?")
                marker_side = max(18, round(cell*.46))
                key = ("initial_marker", record.completed)
                if key not in self._board_photos:
                    self._board_photos[key] = ImageTk.PhotoImage(initial_marker(record.completed, marker_side), master=self)
                self.canvas.create_image(x+2, y+2, anchor="nw", image=self._board_photos[key],
                    tags=("initial_marker", "initial_completed" if record.completed else "initial_pending"))
                progress = f"{target}{record.rule.match_current}/{record.rule.match_required}"
                self.canvas.create_text(x+cell-3, y+3, anchor="ne", text=progress,
                    fill="white" if record.completed else "#f9c74f", font=("Microsoft YaHei UI", 8), tags="initial_goal")
            if pending == (row, col):
                paint = state.current_rule.paint
                key = ("pending", paint.category.value, paint.subtype, paint.level)
                if key not in self._board_photos:
                    art = compose_icon(paint.category.value, paint.subtype, paint.level, size=max(8, side-3))
                    if art:
                        self._board_photos[key] = ImageTk.PhotoImage(art, master=self)
                if key in self._board_photos:
                    self.canvas.create_image(x+cell/2, y+cell/2, image=self._board_photos[key], tags="pending_anchor")
                self.canvas.create_rectangle(x+3, y+3, x+cell-3, y+cell-3, outline="#66ddff", width=3, dash=(4, 3))
                self.canvas.create_text(x+cell/2, y+cell-12, text="预放", fill="#66ddff", tags="pending_anchor")
        for i in range(6):
            self.canvas.create_text(24+(i+.5)*self._cell_size, 10, text=str(i+1), fill="#e0e8ef")
            self.canvas.create_text(10, 24+(i+.5)*self._cell_size, text=str(i+1), fill="#e0e8ef")

    def _click(self, event):
        cell = self._event_cell(event)
        if cell is None:
            return
        row, col = cell
        state = self.preview or self.session.state
        self.cell_text.set(f"第 {row+1} 行第 {col+1} 列：{tile_label(state.tile(row, col))}")
        mode = self.mode.get()
        records = self._initial_records()
        self.selected_initial = cell if cell in records else None
        if mode == "查看格子" or self.preview:
            self._draw()
            self._show_initial_details(cell)
            return
        if mode == "绘制地形":
            terrain = gm.TileState(self.terrain.get())
            if state.tile(row, col).state != terrain:
                self._run(lambda: self.session.edit_tile(row, col, terrain))
        elif mode == "按规则落子":
            if self.session.phase == "anchor":
                if cell in records and not gm._is_current_anchor_placeable(state.tile(*cell), state.active_affix):
                    self.pending_anchor = None
                    self._anchor_press = None
                    self._draw()
                    self._show_initial_details(cell)
                    return
                self._preview_anchor(event, cell)
                return
            if cell in records and not gm._is_placeable(state.tile(*cell), state.active_affix):
                self._draw()
                self._show_initial_details(cell)
                return
            selected = self.bag_list.curselection()
            warning = self._bag_mismatch()
            if warning and not messagebox.askyesno("颜料类型与目标不同", warning + "\n\n仍要安装吗？", parent=self):
                self.status.set("已取消本次背包安装，可以另选颜料。")
                return
            if self._run(lambda: self.session.place(row, col, selected[0] if selected else -1)):
                self._select_phase_tab()
        elif mode == "放置指定场景颜料":
            self._run(lambda: self.session.edit_tile(row, col, gm.TileState.PAINT, int(self.bag_paint.get().split()[0])))
        else:
            terrain = {"编辑为空白": gm.TileState.BLANK, "编辑为阻挡": gm.TileState.BLOCKED,
                       "编辑为虚空": gm.TileState.VOID, "编辑为失色": gm.TileState.FADED}[mode]
            self._run(lambda: self.session.edit_tile(row, col, terrain))
        self.cell_text.set(f"第 {row+1} 行第 {col+1} 列：{tile_label(self.session.state.tile(row, col))}")

    def _save(self):
        self._note()
        root = Path("runtime/creative_sessions")
        root.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(parent=self, initialdir=str(root.resolve()),
            initialfile=f"experiment-{datetime.now():%Y%m%d-%H%M%S}.json", defaultextension=".json",
            filetypes=[("创造模式实验", "*.json")])
        if path:
            try:
                self.session.save(path)
                self.status.set(f"实验已保存：{path}")
            except OSError as exc:
                self.status.set(f"保存失败：{exc}")

    def _load(self):
        path = filedialog.askopenfilename(parent=self, initialdir=str(Path("runtime/creative_sessions").resolve()),
                                          filetypes=[("创造模式实验", "*.json")])
        if not path:
            return
        try:
            session = CreativeSession.load(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.set(f"打开失败：{exc}")
            return
        if self.session.history and not messagebox.askyesno("打开实验", "打开文件将替换当前实验；尚未保存的修改会丢失。继续？", parent=self):
            return
        self.session = session
        self.seed.set(str(session.seed))
        self.mode.set("绘制地形" if session.phase == "configure" else "按规则落子")
        self._live()
        self.status.set("实验已还原，可以查看步骤、继续操作或撤销。")
