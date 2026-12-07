"""Tk rule laboratory. No live capture, recommendation, or training writes."""
from __future__ import annotations

import random
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from PIL import ImageTk

from . import game_model as gm
from .creative import (CreativeSession, PAINT_ITEMS, BRUSH_LABELS, DIRECTIONS, TARGETS,
                       affix_label, affix_options, paint_label, tile_label)
from .practice import deserialize_state
from .terrain_art import terrain_icon
from .tile_art import compose_icon


class CreativeWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("训练 · 创造模式 / 规则实验室")
        self.geometry("1180x820")
        self.minsize(960, 700)
        self.session = CreativeSession(random.randrange(2**31))
        self.preview = None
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
        ttk.Label(self, textvariable=self.status, wraplength=1120, padding=(10, 0, 10, 6)).pack(fill="x")
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        left, right = ttk.Frame(body), ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=1)
        self.rule_text = tk.StringVar()
        ttk.Label(left, textvariable=self.rule_text, wraplength=490).pack(fill="x", pady=5)
        self.canvas = tk.Canvas(left, width=450, height=450, background="#182330", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._draw())
        self.canvas.bind("<Button-1>", self._click)
        self.cell_text = tk.StringVar(value="格子坐标为 行 / 列；金框表示当前作用范围。")
        ttk.Label(left, textvariable=self.cell_text, wraplength=490).pack(fill="x", pady=6)
        self.mode = tk.StringVar(value="绘制地形")
        self.terrain = tk.StringVar(value=gm.TileState.BLANK.value)
        self._terrain_photos = {}
        self._board_photos = {}
        palette = ttk.LabelFrame(left, text="自定义地图 · 选一种地块后点击棋盘", padding=5)
        palette.pack(fill="x", pady=(0, 6))
        self.terrain_buttons = {}
        for state, label in ((gm.TileState.BLANK, "空白"), (gm.TileState.VOID, "虚空"), (gm.TileState.BLOCKED, "阻挡")):
            photo = ImageTk.PhotoImage(terrain_icon(state, 30), master=self)
            self._terrain_photos[state] = photo
            button = ttk.Radiobutton(palette, text=label, image=photo, compound="left",
                variable=self.terrain, value=state.value, command=lambda: self.mode.set("绘制地形"))
            button.pack(side="left", expand=True, padx=4)
            self.terrain_buttons[state] = button
        tools = ttk.Frame(left)
        tools.pack(fill="x")
        ttk.Label(tools, text="点击棋盘").pack(side="left")
        ttk.Combobox(tools, textvariable=self.mode, state="readonly", width=17,
                     values=("绘制地形", "按规则落子", "查看格子", "编辑为失色", "放置指定场景颜料")).pack(side="left", padx=6)
        ttk.Button(tools, text="强制调色", command=self._force).pack(side="left")
        ttk.Label(left, text="场景编辑仅在配置初始颜料前可用；规则实验结果需与实机核对。",
                  wraplength=490).pack(fill="x", pady=6)
        notebook = ttk.Notebook(right)
        notebook.pack(fill="both", expand=True)
        config, bag, history = (ttk.Frame(notebook, padding=10) for _ in range(3))
        for tab, label in ((config, "初始颜料与笔触"), (bag, "背包与场景颜料"), (history, "逐步复盘与核对")):
            notebook.add(tab, text=label)
        self.paint_search = tk.StringVar()
        self.paint = tk.StringVar()
        self.paint_combo = self._paint_picker(config, self.paint_search, self.paint, "初始颜料（具体内容、等级）")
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
        ttk.Button(footer, text="应用配置 → 点击棋盘放置初始颜料", command=self._configure).pack(fill="x", pady=6)
        self._filter_affixes()

        self.bag_search, self.bag_paint = tk.StringVar(), tk.StringVar()
        self.bag_combo = self._paint_picker(bag, self.bag_search, self.bag_paint, "指定背包 / 场景颜料")
        row = ttk.Frame(bag)
        row.pack(fill="x", pady=8)
        self.count = tk.StringVar(value="1")
        ttk.Spinbox(row, from_=1, to=100, textvariable=self.count, width=5).pack(side="left")
        ttk.Button(row, text="加入背包", command=self._add).pack(side="left", padx=6)
        ttk.Button(row, text="移除选中", command=self._remove).pack(side="left")
        ttk.Label(bag, text="选中下方背包颜料，再点击金框内的空白格安装。场景编辑使用上方指定的颜料。",
                  wraplength=500).pack(fill="x", pady=5)
        self.bag_list = self._listbox(bag, height=18)

        ttk.Label(history, text="选择步骤可看当时棋盘与每格变化；返回当前后继续实验。").pack(anchor="w")
        self.history_list = self._listbox(history, height=8)
        self.history_list.bind("<<ListboxSelect>>", self._history_selected)
        self.details = tk.Text(history, height=9, wrap="word", state="disabled")
        self.details.pack(fill="both", expand=True, pady=6)
        ttk.Label(history, text="该步预期 / 实机结果 / 差异备注（保存到实验文件）").pack(anchor="w")
        self.notes = tk.Text(history, height=5, wrap="word")
        self.notes.pack(fill="x", pady=5)
        ttk.Button(history, text="记录本步核对备注", command=self._note).pack(anchor="e")
        self._refresh()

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

    def _paint_picker(self, parent, search, value, title):
        ttk.Label(parent, text=title).pack(anchor="w")
        ttk.Entry(parent, textvariable=search).pack(fill="x", pady=4)
        combo = ttk.Combobox(parent, textvariable=value, state="readonly", height=18)
        combo.pack(fill="x")
        def update(*args):
            words = search.get().casefold().split()
            values = [f"{i.id}  {i.name} Lv{i.level}" for i in PAINT_ITEMS.values()
                      if all(w in f"{i.id} {i.name} Lv{i.level}".casefold() for w in words)]
            combo.configure(values=values)
            if value.get() not in values:
                value.set(values[0] if values else "")
        search.trace_add("write", update)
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

    def _add(self):
        self._run(lambda: self.session.add_backpack(int(self.bag_paint.get().split()[0]), int(self.count.get())))

    def _remove(self):
        selected = self.bag_list.curselection()
        self._run(lambda: self.session.remove_backpack(selected[0] if selected else -1))

    def _undo(self):
        self._run(self.session.undo)

    def _force(self):
        self._run(self.session.force_complete)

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
        self._refresh()

    def _refresh(self):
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
        selected = self.history_list.curselection()
        if not selected:
            return
        self._selected_step = selected[0]
        entry = self.session.history[self._selected_step]
        self.preview = deserialize_state(entry['after']['state'])
        self._show_detail(self._selected_step)
        self.status.set(f"历史预览：第 {self._selected_step+1} 步；点击“返回当前”可继续。")
        self._draw()

    def _note(self):
        if self._selected_step is not None:
            self.session.history[self._selected_step]['actual_game'] = self.notes.get("1.0", "end-1c")
            self.status.set("本步核对备注已记录；点击“保存实验”写入文件。")

    def _draw(self):
        state = self.preview or self.session.state
        rule = state.current_rule
        labels = {"configure": "配置下一枚初始颜料", "anchor": "放置初始颜料", "install": "安装背包颜料"}
        if rule:
            directions = {v: k for k, v in DIRECTIONS.items()}
            targets = {v: k for k, v in TARGETS.items()}
            effects = "；".join(f"{directions.get(e.direction, e.direction.value)}"
                f"{targets.get(e.target_object, e.target_object.value)} +{e.upgrade_amount}级" for e in rule.effects)
            self.rule_text.set(f"{'历史预览' if self.preview else labels[self.session.phase]}｜{paint_label(rule.paint)}\n"
                f"目标：{directions.get(rule.direction, rule.direction.value)} / {targets.get(rule.target_object, rule.target_object.value)} "
                f"{rule.match_current}/{rule.match_required}；调色效果：{effects}\n"
                f"笔触：{'；'.join(a.name for a in state.affixes) or '无'}")
        else:
            self.rule_text.set("配置场景：选择具体颜料、调色目标和笔触后应用。")
        self.canvas.delete("all")
        size = max(120, min(self.canvas.winfo_width()-32, self.canvas.winfo_height()-32))
        self._cell_size = size/6
        scope = set(gm.current_scope_cells(state, include_anchor=False))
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
            if (row, col) in scope:
                self.canvas.create_rectangle(x+2, y+2, x+cell-2, y+cell-2, outline="#f9c74f", width=3)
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
            if state.current_anchor == (row, col):
                self.canvas.create_text(x+8, y+10, text="★", fill="#f9c74f")
        for i in range(6):
            self.canvas.create_text(24+(i+.5)*self._cell_size, 10, text=str(i+1), fill="#e0e8ef")
            self.canvas.create_text(10, 24+(i+.5)*self._cell_size, text=str(i+1), fill="#e0e8ef")

    def _click(self, event):
        row, col = int((event.y-24)//self._cell_size), int((event.x-24)//self._cell_size)
        if not 0 <= row < 6 or not 0 <= col < 6:
            return
        state = self.preview or self.session.state
        self.cell_text.set(f"第 {row+1} 行第 {col+1} 列：{tile_label(state.tile(row, col))}")
        mode = self.mode.get()
        if mode == "查看格子" or self.preview:
            return
        if mode == "绘制地形":
            terrain = gm.TileState(self.terrain.get())
            if state.tile(row, col).state != terrain:
                self._run(lambda: self.session.edit_tile(row, col, terrain))
        elif mode == "按规则落子":
            selected = self.bag_list.curselection()
            self._run(lambda: self.session.place(row, col, selected[0] if selected else -1))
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
