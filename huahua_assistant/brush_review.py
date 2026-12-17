"""Generate the local, read-only brush evidence review page."""
import html
import json
from collections import defaultdict
from datetime import datetime
from .codes import resolve_affix, BRUSH_NAMES
from .recording_integrity import choice_summary


def _history_rows(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", errors="replace") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and isinstance(row.get("payload"), dict):
                    yield row


def _history(root):
    from .learning import expand_trajectory_payload
    history = defaultdict(dict)
    for event in _history_rows(root / "auto_run_records.jsonl"):
        sid = event.get("session")
        if not sid or event.get("event") not in {"run_started", "board_transition", "run_finished"}:
            continue
        row = history[sid]
        if event["event"] == "board_transition":
            row["last_board"] = event["payload"].get("after_signature")
        if event["event"] == "run_finished":
            payload = event["payload"]
            board = payload.get("final_board") or {}
            row["board"] = "有终盘" if board.get("terrain_counts") else "缺终盘"
            if board.get("signature") and row.get("last_board") and board["signature"] != row["last_board"]:
                row["board"] = "终盘与最后一次棋盘变化不一致"
            if (blanks := (board.get("terrain_counts") or {}).get("blank")):
                row["board"] += f" · 剩余 {blanks} 个空白格"
            if payload.get("reason") == "game_log_new_run":
                row["board"] += " · 重绘"
    for event in _history_rows(root / "high_score_trajectories.jsonl"):
        payload = expand_trajectory_payload(event["payload"])
        sessions = set(payload.get("recorder_sessions") or ())
        sessions.update((step.get("recording_evidence") or {}).get("session") for step in payload.get("steps", []))
        for sid in sessions - {None, ""}:
            outcome = payload.get("observed_outcome") or {}
            history[sid].update(steps=len(payload.get("steps", [])), score=outcome.get("actual_score"),
                                internal=payload.get("internal_score"))
    return history


def _placement_label(choice):
    p = choice.get("placement")
    if not p:
        return "未关联"
    label = "图像" if p.get("source") == "board_change_and_anchor_and_paint" else "点击"
    return f'{p.get("subtype") or "颜料"} · 第{p["row"]+1}行第{p["col"]+1}列（{label}）'


def _session_rows(store, records):
    reasons = {"window_overlap": "工具遮挡游戏", "window_unavailable": "窗口不可见或失焦",
               "capture_stopped": "采集已暂停", "no_captured_choice": "未采到卡片",
               "unconfirmed_choice": "卡片缺少确认依据", "conflicting_choices": "多组证据冲突"}
    history = _history(store.root.parent)
    summaries = {s["session"]: s for s in store.sessions()}
    groups = defaultdict(dict)
    for sid, summary in summaries.items():
        groups[sid].update({c["choice_id"]: c for c in summary.get("choices", [])})
    for record in records:
        if record.get("session"):
            groups[record["session"]][record["choice_id"]] = record
    for sid in sorted(set(history) | set(groups) | set(summaries), reverse=True):
        summary = summaries.get(sid, {})
        merged = choice_summary(sid, groups[sid].values(), summary.get("confirmations", []))
        coverage = merged["coverage"]
        run = history.get(sid, {})
        board = run.get("board", "缺结束记录" if sid in history else "未找到棋盘记录")
        archive = f'高分轨迹 {run["steps"]} 步' if "steps" in run else "未找到高分轨迹"
        for key, title in (("score", "游戏得分"), ("internal", "内部评分")):
            if run.get(key) is not None:
                archive += f' · {title} {run[key]}'
        sampling = summary.get("sampling") or {}
        gaps = []
        for item in coverage.get("unmatched", []):
            stamp = datetime.fromtimestamp(item["ts"]).strftime("%H:%M:%S.%f")[:-3]
            gaps.append(f'{stamp} {reasons.get(item["reason"], item["reason"])}')
        count = coverage.get("logged_confirmations", 0)
        fraction = f'{coverage.get("matched_confirmations", 0)} / {count}' if count else "无确认日志"
        details = (f'采样 {sampling["samples"]} 次，未见双卡 {sampling["no_cards"]} 次，'
                   f'未定位棋盘 {sampling["grid_missing"]} 次，暂停 {sampling["paused"]} 次，'
                   f'最长间隔 {sampling["max_gap"]} 秒' if sampling else "")
        ids = "、".join(str(i) for i in coverage.get("effect_ids", []) if i is not None)
        effects = [c for c in merged["choices"] if c.get("stage") == "effect" and c.get("status") == "confirmed"]
        linked = sum(bool(c.get("placement")) for c in effects)
        links, rounds = [], {}
        for c in merged["choices"]:
            if c.get("stage") not in {"direction", "effect"}:
                continue
            number = rounds.setdefault(c["round_id"], len(rounds) + 1)
            stage = "类别" if c["stage"] == "direction" else "效果"
            stamp = datetime.fromtimestamp(c.get("observed_at") or 0).strftime("%H:%M:%S")
            value = BRUSH_NAMES.get(c.get("brush_type")) or c.get("brush_effect_id") or "待核对"
            if c.get("status") != "confirmed":
                value = "待核对"
            place = _placement_label(c) if c["stage"] == "effect" else ""
            links.append(f'<tr><td><a href="#choice-{html.escape(c["choice_id"])}">{number} · {stamp} {stage}</a></td>'
                         f'<td>{html.escape(" / ".join(_card_label(card) for card in c.get("cards", [])))}</td>'
                         f'<td>{html.escape(str(value))}</td><td>{html.escape(place)}</td></tr>')
        table = ('<details><summary>按时间核对卡片</summary><table><tr><th>阶段</th><th>候选</th>'
                 '<th>已选</th><th>落点</th></tr>' + "".join(links) + '</table></details>') if links else ""
        yield (f'<article><h2>{html.escape(sid)} · 已核对确认 {fraction}</h2>'
               f'<p>{html.escape(board)} · {html.escape(archive)} · 已关联落点 {linked}/{len(effects)}</p>'
               f'<p>已确认效果 ID　{html.escape(ids or "暂无")}</p><p class="gap">{html.escape("　".join(gaps))}</p>'
               f'<small>{html.escape(details)}</small>{table}</article>')


def _card_label(card):
    if not card:
        return "未识别"
    if card.get("stage") == "direction":
        return BRUSH_NAMES.get(card.get("name"), "未识别")
    rule = resolve_affix(card.get("canonical_affix_id") or card.get("brush_effect_id") or card.get("name"))
    return f'{rule.display_name}（{card.get("brush_effect_id") or "ID 待核对"}）' if rule else "未识别"


def write_report(store, output):
    records = sorted(store.records().values(), key=lambda r:r.get("observed_at", 0))
    report = store.audit()
    accuracy = f'{report["accuracy"]:.2%}' if report["accuracy"] is not None else "尚无样本"
    e = lambda value:html.escape(str(value))
    rows = []
    for record in reversed(records):
        if not record.get("selected") and record.get("canonical_affix_id"):
            rule = resolve_affix(record["canonical_affix_id"])
            if rule is not None:
                record["selected"] = rule.display_name
        images = []
        for sample in record.get("samples", []):
            for index, relative in enumerate(sample.get("images", [])):
                if relative:
                    path = store.root / relative
                    if path.is_file():
                        images.append(f'<figure><img loading="lazy" src="{e(path.resolve().as_uri())}"><figcaption>卡片 {index+1}</figcaption></figure>')
        status = {'confirmed': '已确认', 'observed': '等待选择或识别', 'unconfirmed': '证据不足', 'unread': '文字未读全'}
        stage = {'effect': '第二阶段·笔触效果', 'direction': '第一阶段·笔触类别', 'unknown': '阶段待核对'}
        selected = BRUSH_NAMES.get(record.get('brush_type'), record.get('selected'))
        options = "　".join(f"卡片 {i}　{_card_label(c)}" for i, c in enumerate(record.get("cards", []), 1))
        stamp = datetime.fromtimestamp(record.get('observed_at', 0)).strftime('%m-%d %H:%M:%S')
        rows.append(f'<article id="choice-{e(record["choice_id"])}"><h2>{e(stamp)} · {e(stage.get(record.get("stage"), "未知"))}</h2>'
                    f'<p>{e(options)}</p>'
                    f'<p>局：{e(record.get("session"))} · '
                    f'状态：{e(status.get(record.get("status"), "未知"))} · 选择：{e(selected or "未知")} · '
                    f'效果 ID：{e(record.get("canonical_affix_id") or "未确认")} · '
                    f'官方 ID：{e(record.get("brush_effect_id") or "待唯一确定")} · '
                    f'官方 ID 候选：{e(record.get("brush_effect_ids") or "未知")}</p>'
                    f'<div class="images">{"".join(images)}</div>'
                    f'<details><summary>点击、OCR 与独立核对证据</summary><pre>{e(json.dumps(record, ensure_ascii=False, indent=2))}</pre></details></article>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>笔触记录核对</title>'
                      '<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;background:#f4f6f8;color:#172332}'
                      'article{background:white;padding:16px;margin:12px 0;border-radius:6px;overflow-wrap:anywhere}h2{font-size:18px}'
                      'summary,a{cursor:pointer;color:#12685d}summary{padding:8px 0}.gap{color:#9a3b15}'
                      'table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;padding:8px;border-bottom:1px solid #dde3e9}'
                      '.images{display:flex;flex-wrap:wrap}figure{margin:8px;min-width:0}img{max-width:min(100%,520px)}pre{white-space:pre-wrap}</style>'
                      '<h1>笔触记录核对</h1><p>第二阶段可由选中卡片、游戏笔触确认事件及同棋盘的卡片关闭共同核实；'
                      '也保留确认点击、背包界面及同图标颜料新增笔触正文的核实方式。'
                      '第一阶段可由选中类别与随后第二阶段卡片交叉核实。选中未确认时结果保持空值。'
                      'OCR 相似分不代表准确率；未知和漏记必须纳入人工核对。官方 ID 可能有多个候选。</p>'
                      f'<p>图片空间：{store.image_bytes/1024/1024:.1f} / {store.max_bytes/1024/1024:.0f} MiB。'
                      f'当前模式：{"仅保存 ID" if store.mode == "id_only" else "保存 ID，并附局部图供核对"}。'
                      '到达上限后继续记录文字与 ID，停止新增图片。</p>'
                      f'<p>人工核对 {report["reviewed"]} 次，正确 {report["correct"]} 次；'
                      f'准确率：{accuracy}。'
                      f'仅存 ID 条件：{"已满足" if report["eligible"] else "尚未满足"}。</p>'
                      f'<details><summary>核对样本与准确率门槛</summary><pre>{e(json.dumps(report, ensure_ascii=False, indent=2))}</pre></details>'
                      + '<h2>逐局核对</h2>' + ''.join(_session_rows(store, records))
                      + '<h2>每轮卡片</h2>' + ''.join(rows), encoding='utf-8')
    return report
