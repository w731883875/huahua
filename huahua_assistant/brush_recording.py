"""Bounded, asynchronous visual evidence for actual brush choices.

The sampler does no board recognition/OCR. It retains card pixels first; a
single worker reads those exact pixels later. Each result belongs to a durable
choice UUID, never to whichever game happens to be open when OCR finishes.
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import math
import queue
import re
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import windows_ocr
from .brush_panel import BRUSH_DESCRIPTIONS, _affix_catalog_index, dice_similarity, lcs_ratio
from .codes import brush_effect_identity, brush_code, resolve_affix, preferred_brush_effect_ids
from .models import Rect

ROOT = Path("runtime/brush_evidence")
VERSION = "brush-evidence-v1"
DEFAULT_MAX_BYTES = 128 * 1024 * 1024
SAMPLE_INTERVAL = .12


def _clean(text):
    return re.sub(r"[^\w]", "", str(text)).replace("斜对角", "对角斜向")


@lru_cache(maxsize=1)
def recognizer_revision():
    # A changed matcher/catalog needs a new audit, even with the same schema.
    try:
        source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    except OSError:  # Frozen executable has no loose source file.
        import marshal
        source = marshal.dumps((_match.__wrapped__.__code__, read_card.__code__, detect_cards.__code__,
                                selected_card.__code__, detect_backpack.__code__, _card_ocr_variants.__code__,
                                _selection_precedes_event.__code__, ChoiceTracker._board_comparison.__code__,
                                _same_card_text.__code__, _faded_card_text.__code__,
                                _selection_conflicts.__code__, _card_brush_type.__code__,
                                ChoiceTracker.observe.__code__, ChoiceTracker.reading.__code__,
                                ChoiceTracker._resolve_previous.__code__, ChoiceTracker._resolve.__code__,
                                ChoiceTracker.observe_backpack.__code__, ChoiceTracker._confirm_from_paint.__code__,
                                ChoiceTracker.observe_game_log.__code__, ChoiceTracker.observe_logged_transition.__code__,
                                ChoiceTracker._log_selection.__code__, ChoiceTracker._reconcile_game_log.__code__,
                                ChoiceTracker._timely_close.__code__,
                                ChoiceTracker.recover_visible_cards.__code__,
                                paint_icon_signature.__code__, same_paint_icon.__code__, visible_board_grid.__code__))
    try:
        source += Path(brush_effect_identity.__code__.co_filename).read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        import marshal
        source += marshal.dumps((brush_effect_identity.__code__, preferred_brush_effect_ids.__code__))
    return hashlib.sha256(source + repr(_affix_catalog_index()).encode()).hexdigest()[:16]


@lru_cache(maxsize=512)
def _match(text):
    text = _clean(text)
    empty = {"name": None, "stage": "unknown", "score": 0.0, "margin": 0.0,
             **brush_effect_identity(None)}
    if not text:
        return empty
    for brush, description in BRUSH_DESCRIPTIONS:
        if lcs_ratio(description, text) >= .88:
            return {**empty, "name": brush.value, "stage": "direction",
                    "score": round(lcs_ratio(description, text), 4)}
    ranks = {}
    exact = {name for name, alias in _affix_catalog_index() if _clean(alias) == text}
    if len(exact) == 1:
        # An exact official sentence is not ambiguous merely because another
        # sentence differs by one target word (随机颜料 / 随机怪物颜料).
        name = next(iter(exact))
        return {"name": name, "stage": "effect", "score": 1.0, "margin": None, "match_method": "exact_alias",
                **brush_effect_identity(name)}
    for name, alias in _affix_catalog_index():
        alias = _clean(alias)
        # Do not infer a missing number/direction from a near-identical effect.
        # Keep an orphan 向 too: a clipped 横向/纵向 must not become the
        # otherwise similar, direction-free nearest-block effect (3005).
        tokens = r"\d+|横向|纵向|相邻|全图|斜对角|对角斜向|阻挡|虚空|随机|最近|怪物|玩法|向"
        if sorted(re.findall(tokens, alias)) != sorted(re.findall(tokens, text)):
            continue
        ranks[name] = max(ranks.get(name, 0.0), dice_similarity(alias, text))
    ordered = sorted(ranks.items(), key=lambda pair: pair[1], reverse=True)
    if not ordered:
        return empty
    name, score = ordered[0]
    margin = score - (ordered[1][1] if len(ordered) > 1 else 0)
    accepted = score >= .90 and margin >= .08
    return {"name": name if accepted else None, "stage": "effect" if accepted else "unknown",
            "score": round(score, 4), "margin": round(margin, 4),
            **brush_effect_identity(name if accepted else None)}


def match_card(lines):
    """Preserve one result per physical slot, including unread and duplicate cards."""
    return dict(_match("".join(lines or ())))


def _card_ocr_variants(card):
    crop = card[:, round(card.shape[1]*.14):round(card.shape[1]*.98)]
    scale = min(4., 2200/max(crop.shape[:2]))
    value = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2], cv2.COLOR_GRAY2BGR)
    yield from ((crop, scale), (value, scale), (value, min(3., scale)))
    # The cyan icon/background crosses the first characters of long effects.
    # Remove broad background detail only after the normal variants fail. Work
    # at a normalized text width so the kernel does not depend on window size.
    crop = card[:, round(card.shape[1]*.155):round(card.shape[1]*.98)]
    crop = cv2.resize(crop, (480, max(1, round(crop.shape[0]*480/crop.shape[1]))))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    detail = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
    detail = cv2.convertScaleAbs(detail, alpha=2)
    detail = cv2.cvtColor(detail, cv2.COLOR_GRAY2BGR)
    yield from ((detail, 3.), (detail, 3.5))


def read_card(card, *, retry_scale=False):
    attempts = []
    for scale in ((1., 1.2) if retry_scale else (1.,)):
        sample = card if scale == 1 else cv2.resize(card, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for index, (variant, factor) in enumerate(_card_ocr_variants(sample)):
            if scale != 1 and index >= 2:
                break
            lines = windows_ocr.recognize_chinese_lines(cv2.resize(
                variant, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC))
            result = match_card(lines)
            attempts.append(list(lines))
            if result.get("name"):
                return result, attempts
    return result, attempts


def audit_report(records, reviews):
    """Human-labelled choices, including missed/unresolved choices in denominator."""
    revision = recognizer_revision()
    # Editing a label replaces its previous value; repeated labels cannot inflate n.
    labels = {r.get("choice_id"): r for r in reviews if r.get("choice_id") and r.get("reviewer")
              and r.get("recognizer_revision", revision) == revision}
    exclusions = {key for key, label in labels.items() if label.get("expected_kind") == "not_effect"}
    correct = 0
    sessions, sizes = set(), set()
    for key, label in labels.items():
        if key in exclusions:
            continue
        record = records.get(key, {})
        if record.get("session"):
            sessions.add(record["session"])
        if record.get("frame_size"):
            sizes.add(tuple(record["frame_size"]))
        ok = (record.get("recognizer_revision") == revision
              and label.get("recognizer_revision") == revision
              and record.get("status") == "confirmed"
              and bool(label.get("expected_canonical_id"))
              and record.get("canonical_affix_id") == label.get("expected_canonical_id")
              and record.get("selected_index") == label.get("expected_index")
              and record.get("brush_effect_ids") == label.get("expected_official_ids"))
        correct += bool(ok)
    n = len(labels)-len(exclusions)
    rate = correct / n if n else None
    z = 1.96
    lower = ((rate + z*z/(2*n) - z*math.sqrt(rate*(1-rate)/n + z*z/(4*n*n)))
             / (1 + z*z/n)) if n else 0.0
    # Whole recorded sessions must be reviewed: cherry-picking only successful
    # predictions would conceal unread choices. Truly missed choices are labelled
    # explicitly as missed-<unique> by the reviewer.
    unreviewed = sum(1 for key, r in records.items() if r.get("session") in sessions
                     and r.get("stage") != "direction" and key not in labels
                     and r.get("recognizer_revision") == revision)
    return {"reviewed": n, "correct": correct, "accuracy": rate, "excluded_non_choices": len(exclusions),
            "unreviewed_in_sampled_sessions": unreviewed,
            "wilson_lower_95": lower, "sessions": len(sessions), "window_sizes": len(sizes),
            "recognizer_revision": revision,
            "eligible": bool(n >= 300 and lower >= .99 and len(sessions) >= 10 and len(sizes) >= 3
                             and unreviewed == 0)}


def choice_at_time(record, timestamp):
    """Late OCR may fill the observed cards, but future actions cannot fill old frames."""
    result = json.loads(json.dumps(record))
    if (result.get("selection_at", result.get("clicked_at")) or float("inf")) > timestamp:
        result.update(selected_index=None, selection_at=None, selection_source=None)
    if (result.get("clicked_at") or float("inf")) > timestamp:
        result["clicked_at"] = None
    if (result.get("confirmed_at") or float("inf")) > timestamp:
        result["confirmed_at"] = None
    if (result.get("closed_at") or float("inf")) > timestamp:
        result.update(status="observed", selected=None, closed_at=None)
        result.update(brush_effect_identity(None))
        result.update(brush_type=None, brush_code=None)
    if (result.get("resolved_at") or result.get("closed_at") or float("inf")) > timestamp:
        result.update(status="observed", selected=None, brush_type=None, brush_code=None)
        result.update(brush_effect_identity(None))
        result.pop("transition_evidence", None)
    for key in ("placement", "placement_click", "paint_observation", "game_log_confirmation",
                "game_log_observation", "selection_candidate"):
        value = result.get(key)
        if value and max(value.get("ts", float("inf")), value.get("received_at", 0)) > timestamp:
            result[key] = None
    closure = result.get("panel_close_evidence")
    if closure and (closure.get("verified_at") or closure["first_seen"]) > timestamp:
        result.pop("panel_close_evidence", None)
    if "confirmation_trace" in result:
        result["confirmation_trace"] = [item for item in result["confirmation_trace"] if item["ts"] <= timestamp]
    if "confirmation_checks" in result:
        result["confirmation_checks"] = {k: v for k, v in result["confirmation_checks"].items()
                                         if v.get("ts", float("inf")) <= timestamp}
    return result


def _id_only(record):
    result = dict(record)
    result.pop("selected", None)
    result.pop("name", None)
    if "samples" in result:
        result["samples"] = []
    if "cards" in result:
        result["cards"] = [
            {k: v for k, v in c.items() if k != "name"} if c and c.get("stage") == "effect" else c
            for c in result["cards"]]
    if result.get("paint_observation"):
        result["paint_observation"] = {k: v for k, v in result["paint_observation"].items()
                                       if k != "brush_text"}
    return result


class EvidenceStore:
    def __init__(self, root=ROOT, *, max_bytes=DEFAULT_MAX_BYTES, mode="validation"):
        self.root = Path(root)
        self.max_bytes = max(0, int(max_bytes))
        self.lock = threading.RLock()
        self.image_bytes = sum(p.stat().st_size for p in (self.root / "images").glob("*.webp"))
        self.last_error = None
        self.requested_mode = mode
        self.mode = "validation"
        if mode in {"auto", "id_only"} and self.audit()["eligible"]:
            self.mode = "id_only"
        elif mode == "id_only":
            self.last_error = "id_only_requires_verified_accuracy"

    def records(self):
        result = {}
        for path in (self.root / "choices").glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                result[record["choice_id"]] = record
            except (OSError, ValueError, KeyError):
                continue
        return result

    def sessions(self):
        for path in (self.root / "sessions").glob("*.json"):
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(summary, dict) and summary.get("session") == path.stem:
                    yield summary
            except (OSError, ValueError):
                continue

    def audit(self):
        path = self.root / "reviews.json"
        try:
            reviews = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            reviews = []
        reviews = reviews if isinstance(reviews, list) else []
        records = self.records() if reviews else {}
        report = audit_report(records, reviews)
        if report["eligible"]:
            reviewed = {records[r["choice_id"]]["session"] for r in reviews
                        if r.get("choice_id") in records and records[r["choice_id"]].get("session")
                        and r.get("recognizer_revision") == report["recognizer_revision"]}
            gaps = sum(len((s.get("coverage") or {}).get("unmatched", []))
                       for s in self.sessions() if s["session"] in reviewed)
            report["unmatched_confirmations"] = gaps
            report["eligible"] = not gaps
        return report

    def write(self, record):
        with self.lock:
            directory = self.root / "choices"
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / (record["choice_id"] + ".json")
            temp = target.with_suffix(".tmp")
            persisted = _id_only(record) if self.mode == "id_only" else record
            temp.write_text(json.dumps(persisted, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(target)

    def save_crop(self, image):
        if self.mode == "id_only":
            return None
        ok, data = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 90])
        if not ok:
            self.last_error = "image_encode_failed"
            return None
        blob = data.tobytes()
        name = hashlib.sha256(blob).hexdigest()[:24] + ".webp"
        with self.lock:
            target = self.root / "images" / name
            if target.exists():
                return "images/" + name
            if self.image_bytes + len(blob) > self.max_bytes:
                self.last_error = "image_budget_exhausted"
                return None
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
            self.image_bytes += len(blob)
        return "images/" + name


def _inside(rect, x, y):
    return rect is not None and rect.x <= x < rect.right and rect.y <= y < rect.bottom


def _rect(rect):
    return [rect.x, rect.y, rect.w, rect.h] if rect is not None else None


def _signatures(cards):
    # Ignore the icon and selection border; only text distinguishes the episodes.
    return tuple(windows_ocr.text_signature(c[round(c.shape[0]*.23):round(c.shape[0]*.77),
                                            round(c.shape[1]*.22):round(c.shape[1]*.94)],
                                          light_on_dark=True) for c in cards)


def selected_card(cards):
    """Recognize the continuous bright selection frame, not the blue artwork.

    Require three separated edges; text, ice decoration and a bright icon alone
    cannot select a card. Ratios are measured in each freshly located rectangle.
    """
    hits = []
    for index, card in enumerate(cards):
        h, w = card.shape[:2]
        if h < 20 or w < 60:
            continue
        b, g, r = cv2.split(card)
        bright = (b > 205) & (g > 205) & (r > 145)
        top = bright[:round(h*.16), round(w*.2):round(w*.95)].any(axis=0).mean()
        bottom = bright[round(h*.8):, round(w*.2):round(w*.95)].any(axis=0).mean()
        right = bright[round(h*.15):round(h*.8), round(w*.97):].any(axis=1).mean()
        if top >= .72 and bottom >= .35 and right >= .4:
            hits.append(index)
    return hits[0] if len(hits) == 1 else None


def _same_card_text(left, right):
    # A taller selection crop can include a thin glowing border at its edge.
    # Remove only dense edge rows, not another line of actual card text.
    def without_frame(signature):
        signature = signature.copy()
        for edge in (slice(0, 3), slice(-3, None)):
            if ((signature[edge] > 75).mean(axis=1) > .4).any():
                signature[edge] = 0
        return signature

    left, right = without_frame(left), without_frame(right)
    if windows_ocr.same_text(left, right):
        return True
    # Selected cards grow vertically to include the glowing frame. A changed
    # crop height alone must not split the offer. Allow the extra blank rows,
    # but reject an unmatched second text line (a genuinely different card).
    if left.shape[0] < right.shape[0]:
        left, right = right, left
    if left.shape[0] - right.shape[0] > 30 or min(left.std(), right.std()) < 1:
        return False
    padded = cv2.copyMakeBorder(left, 12, 12, 14, 14, cv2.BORDER_CONSTANT, value=0)
    energy = padded.astype(np.float32) ** 2
    # A 9-pixel locator wobble on a 572-pixel card changes the normalized text
    # size by 1.5%. Align it before comparing, without weakening text identity.
    for scale in (1., .985, 1.015):
        candidate = cv2.resize(right, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(padded, candidate, cv2.TM_CCOEFF_NORMED))
        covered = energy[y:y+candidate.shape[0], x:x+candidate.shape[1]].sum()
        if score >= .90 and covered >= .8 * energy.sum():
            return True
    return False


def _faded_card_text(before, after):
    """Both text regions vanished; surviving card borders are not a new offer."""
    return (before is not None and len(before) == len(after) == 2
            and all(float((old > 75).mean()) >= .015
                    and float((new > 75).mean()) < .005
                    and float(new.std()) < max(8., float(old.std())*.25)
                    for old, new in zip(before, after)))


def _card_brush_type(card):
    if not card or not card.get("name"):
        return None
    if card.get("stage") == "direction":
        return card["name"]
    rule = resolve_affix(card["name"])
    return rule.brush_type.value if rule is not None else None


def _selection_conflicts(record):
    # Legacy records only have the global flag; keep their conservative meaning.
    slots = record.get("ocr_conflict_slots")
    return (bool(record.get("ocr_conflict")) if slots is None
            else record.get("selected_index") in slots)


def _selection_precedes_event(record, event_ts):
    if record.get("selected_index") is None:
        return False
    selected_at = record.get("selection_at")
    if selected_at is None:
        return False
    if selected_at <= event_ts:
        return True
    visual = record.get("visual_selection") or {}
    # A click between the first and validating highlight frames is legitimate.
    # Keep selection_at as the validation time for replay; do not backdate it.
    return (record.get("selection_source") == "selection_frame"
            and visual.get("index") == record["selected_index"]
            and visual.get("validated_at") == selected_at
            and visual.get("first_seen", float("inf")) <= event_ts
            and visual.get("ts", 0) >= event_ts)


class ChoiceTracker:
    """Selection state machine; independent of OCR latency and board stabilization."""
    def __init__(self, store, *, on_record=None):
        self.store = store
        self.on_record = on_record
        self.lock = threading.RLock()
        self.active = None
        self.records = {}
        self.signature = None
        self.missing_at = None
        self.geometry = None
        self.rects = ()
        self.confirm = None
        self.last_seen = 0.0
        self.geometry_since = 0.0
        self.suspended = False
        self.visual_candidate = None
        self.visual_count = 0
        self.visual_first_seen = None
        self.visual_validated_at = None
        self.visual_last_seen = 0.0
        self.click_diagnostics = {}
        self.board_signature = None
        self.board_rect = None
        self.post_choice_candidate = None
        self.paint_confirmation_candidate = None
        self.paint_visual = None
        self.observation_epoch = 0
        self.game_logs = []

    def observe(self, cards, rects, confirm, *, geometry, session, ts):
        """Return (choice_id, should_retain_sample). Called before any OCR."""
        signature = _signatures(cards)
        with self.lock:
            previous = self.records.get(self.active)
            if (previous and previous["session"] == session and geometry == self.geometry
                    and not self.suspended and len(rects) == len(self.rects) == 2
                    and all(abs(r.x-old.x) <= old.w*.05 and abs(r.y-old.y) <= old.h*.4
                            and .9 <= r.w/max(1, old.w) <= 1.1 for r, old in zip(rects, self.rects))
                    and _faded_card_text(self.signature, signature)):
                # Confirmation first removes the words, then the card frames.
                # Preserve the last readable selection until actual closure or
                # genuinely new text; fading alone never confirms anything.
                self._confirmation_check(previous, "panel", "text_faded_waiting_for_close", ts)
                return self.active, False
            # A texture edge inside the card can occasionally replace its left
            # border, clipping 1/4 of both cards while the right border stays put.
            # Do not create a new offer or overwrite its text with that fragment.
            if (previous and previous["session"] == session and geometry == self.geometry
                    and len(rects) == len(self.rects) == 2
                    and all(r.w < old.w*.85 and abs(r.right-old.right) <= old.w*.03
                            for r, old in zip(rects, self.rects))):
                return self.active, False
            same = (previous is not None and previous["session"] == session and self.signature is not None
                    and len(signature) == len(self.signature)
                    and all(_same_card_text(a, b) for a, b in zip(signature, self.signature)))
            if previous is not None and not same:
                self._finish(ts, "cards_changed")
            if not same:
                self.post_choice_candidate = None
                self.paint_confirmation_candidate = None
                self.paint_visual = None
                key = uuid.uuid4().hex
                self.active = key
                self.records[key] = {
                    "schema": VERSION, "recognizer_revision": recognizer_revision(),
                    "choice_id": key, "session": session, "observed_at": ts,
                    "frame_size": list(geometry[-2:]), "card_rects": [_rect(r) for r in rects],
                    "stage": "unknown", "status": "observed", "selected_index": None,
                    "clicked_at": None, "confirmed_at": None, "closed_at": None,
                    "selection_at": None, "selection_source": None,
                    "previous_choice_id": previous["choice_id"] if previous and previous["session"] == session else None,
                    "source": "retained_card_ocr", "samples": [], "cards": [None, None],
                    "placement": None, "paint_observation": None, "samples_queued": 0,
                }
                self.signature = signature
                self.visual_candidate, self.visual_count = None, 0
                # Old worker results remain durable on disk; only retain a small active set.
                if len(self.records) > 128:
                    oldest = next(iter(self.records))
                    del self.records[oldest]
            if self.geometry != geometry:
                self.geometry_since = ts
                self.visual_candidate, self.visual_count = None, 0
                self.observation_epoch += 1
            self.geometry, self.rects, self.confirm = geometry, rects, confirm
            self.last_seen, self.missing_at = ts, None
            self.suspended = False
            record = self.records[self.active]
            if record.get("observation_epoch") != self.observation_epoch:
                for field in ("selection_candidate", "panel_close_evidence", "game_log_observation", "game_log_confirmation"):
                    record.pop(field, None)
                record["evidence_since"] = ts
            record["observation_epoch"] = self.observation_epoch
            record["last_visible_at"] = ts
            record.pop("panel_close_evidence", None)
            record["card_rects"] = [_rect(r) for r in rects]
            record["frame_size"] = list(geometry[-2:])
            record["confirm_rect"] = _rect(confirm)
            self._visual_selection(record, cards, ts)
            # A captured offer may be processed after its confirmation log.
            # Replay unmatched events by occurrence time once the offer exists.
            for logged in list(self.game_logs):
                if logged[0] == session and record["observed_at"] <= logged[1] <= ts+1.5:
                    self.observe_game_log(*logged)
            self._reconcile_game_log(record, ts)
            selected = (record.get("selection_candidate") or {}).get("index")
            retain_selection = (selected is not None and selected != record.get("retained_selection_index")
                                and record["samples_queued"] < 4)
            retain = retain_selection or record["samples_queued"] == 0 or (
                record["samples_queued"] < 2 and ts - record["observed_at"] >= .4)
            if retain:
                if selected is not None:
                    record["retained_selection_index"] = selected
                record["samples_queued"] += 1
                self._write(record)
            return self.active, retain

    def _visual_selection(self, record, cards, ts):
        index = selected_card(cards)
        continuous = (index is not None and index == self.visual_candidate
                      and self.visual_count > 0 and 0 <= ts-self.visual_last_seen <= .75)
        self.visual_count = self.visual_count + 1 if continuous else 1
        if not continuous:
            self.visual_first_seen, self.visual_validated_at = ts, None
        self.visual_candidate = index
        self.visual_last_seen = ts
        if index is not None:
            history = record.setdefault("selection_history", [])
            if history and history[-1]["index"] == index:
                history[-1]["last_seen"] = ts
            else:
                history.append({"index": index, "first_seen": ts, "last_seen": ts})
                del history[:-16]
        if record.get("confirmed_at") is None:
            # One unique three-edge frame is evidence, but is not a confirmed
            # selection. Preserve it for independent log + closure reconciliation.
            prior = (record.get("selection_candidate") or {}).get("index")
            record["selection_candidate"] = ({"index": index, "ts": ts,
                                              "first_seen": self.visual_first_seen,
                                              "frames": self.visual_count}
                                             if index is not None else None)
            if (prior != index or (index is not None and self.visual_count == 2)
                    or ts - getattr(self, "_last_visible_write", ts - 1) >= .5):
                self._last_visible_write = ts
                self._write(record)
        if index is None or self.visual_count < 2 or record.get("confirmed_at") is not None:
            return
        if self.visual_validated_at is None:
            self.visual_validated_at = ts
        record["visual_selection"] = {"index": index, "ts": ts, "source": "three_edge_selection_frame",
                                      "first_seen": self.visual_first_seen,
                                      "validated_at": self.visual_validated_at}
        if index != record["selected_index"]:
            record.update(selected_index=index, selection_at=ts, selection_source="selection_frame",
                          clicked_at=None)
            self._write(record)

    def recover_visible_cards(self, frame, geometry, board):
        """A missed decorative border is not evidence that readable cards closed."""
        if (self.active is None or self.suspended or geometry != self.geometry
                or board is None or self.board_rect is None or self.signature is None
                or len(self.rects) != 2
                or abs(board.x-self.board_rect.x) > self.board_rect.w*.18
                or abs(board.y-self.board_rect.y) > self.board_rect.h*.18
                or not .9 <= board.w/max(1, self.board_rect.w) <= 1.1):
            return None
        # Match BOTH original text regions at their observed positions. Never
        # reuse rectangles merely because the window stayed the same size.
        h, w = frame.shape[:2]
        fallback = None
        for padding in (0., .08, .16):
            rects = tuple(Rect(r.x, r.y-round(r.h*padding), r.w,
                               r.h+2*round(r.h*padding)) for r in self.rects)
            if any(r.x < 0 or r.y < 0 or r.right > w or r.bottom > h for r in rects):
                continue
            cards = tuple(frame[r.y:r.bottom, r.x:r.right] for r in rects)
            signatures = _signatures(cards)
            if all(_same_card_text(old, new) for old, new in zip(self.signature, signatures)):
                # Prefer an already visible highlight at the exact bounds, so
                # repeated border misses cannot keep expanding the same crop.
                if selected_card(cards) is None:
                    if not padding:
                        fallback = (board, rects, self.confirm)
                    continue
                return board, rects, self.confirm
        return fallback

    def suspend(self, ts):
        # Losing foreground is not a cancellation or panel transition. Preserve
        # the provisional slot; verify the same cards when sampling resumes.
        with self.lock:
            if not self.suspended:
                self.observation_epoch += 1
            self.suspended = True
            self.missing_at = None
            self.visual_candidate, self.visual_count = None, 0
            # A gap in observation cannot establish a continuous UI transition.
            self.post_choice_candidate = None
            self.board_signature = None
            self.paint_confirmation_candidate = None
            self.paint_visual = None

    def _click_result(self, reason):
        self.click_diagnostics[reason] = self.click_diagnostics.get(reason, 0) + 1
        return reason

    def click(self, ts, x, y, geometry):
        with self.lock:
            if (self.active is None or geometry != self.geometry or ts < self.geometry_since
                    or ts < self.records[self.active]["observed_at"]):
                return self._click_result("wrong_episode_or_geometry")
            if not self.suspended and ts - self.last_seen > 3:
                return self._click_result("stale_frame")
            record = self.records[self.active]
            hits = [i for i, rect in enumerate(self.rects) if _inside(rect, x, y)]
            if len(hits) == 1:
                if record["confirmed_at"] is not None:
                    return
                record.update(selected_index=hits[0], clicked_at=ts, confirmed_at=None,
                              selection_at=ts, selection_source="card_click")
                outcome = "card"
            elif _inside(self.confirm, x, y) and record["selected_index"] is not None:
                record.update(confirmed_at=ts, confirmation_source="confirm_click")
                outcome = "confirm"
            else:
                return self._click_result("outside_controls_or_no_selection")
            self._write(record)
            return self._click_result(outcome)

    def absent(self, ts, *, reason="panel_closed"):
        with self.lock:
            if reason == "foreground_lost":
                self.suspend(ts)
                return
            if self.active is None:
                return
            if self.missing_at is None:
                self.missing_at = ts
            elif ts - self.missing_at >= .35:
                self._finish(ts, reason)

    def boundary(self, ts, reason="session_changed"):
        with self.lock:
            self.observation_epoch += 1
            self._finish(ts, reason)
            self.post_choice_candidate = None
            self.board_signature = None
            self.paint_confirmation_candidate = None
            self.paint_visual = None

    def _finish(self, ts, reason):
        if self.active is None:
            return
        record = self.records[self.active]
        record.update(closed_at=ts, close_reason=reason)
        # Timestamp the first absent frame, not the delayed debounce decision.
        if reason == "panel_closed" and self.missing_at is not None:
            record["closed_at"] = min(ts, self.missing_at)
        self._resolve(record)
        self._write(record)
        self.active, self.signature, self.missing_at = None, None, None

    def reading(self, key, cards, sample=None):
        with self.lock:
            record = self.records.get(key)
            if record is None:
                path = self.store.root / "choices" / (key + ".json")
                if not path.exists():
                    return
                record = json.loads(path.read_text(encoding="utf-8"))
                self.records[key] = record
            for index, card in enumerate(cards):
                previous = record["cards"][index]
                if previous and previous.get("name") and card.get("name") != previous["name"]:
                    if card.get("name"):
                        slots = record.get("ocr_conflict_slots", range(len(record["cards"]))
                                           if record.get("ocr_conflict") else [])
                        record["ocr_conflict_slots"] = sorted(set(slots) | {index})
                        record["ocr_category_conflict"] = bool(record.get("ocr_category_conflict", record.get("ocr_conflict", False))
                            or previous.get("stage") != card.get("stage")
                            or _card_brush_type(previous) != _card_brush_type(card))
                        record["ocr_conflict"] = True
                if card.get("name") or previous is None:
                    record["cards"][index] = card
            known = {c["stage"] for c in record["cards"] if c and c.get("name")}
            record["stage"] = next(iter(known)) if len(known) == 1 else "unknown"
            if sample:
                record["samples"] = [s for s in record["samples"] if s["captured_at"] != sample["captured_at"]]
                record["samples"].append(sample)
            self._resolve(record)
            self._write(record)
            self._resolve_previous(record)
            for child in self.records.values():
                if child.get("previous_choice_id") == key:
                    self._resolve_previous(child)

    def _resolve_previous(self, next_record):
        """A recognized effect page proves the preceding category was accepted.

        Known slots must agree with the observed category selection, or both
        slots must identify a unique category. Generic disappearance and focus
        changes can never satisfy it.
        """
        previous = self.records.get(next_record.get("previous_choice_id"))
        # A brief unreadable animation between stages is not another offer.
        # Traverse only short, same-session, same-epoch unread fragments.
        for _ in range(3):
            if (not previous or previous.get("stage") != "unknown"
                    or previous.get("session") != next_record.get("session")
                    or previous.get("observation_epoch") != next_record.get("observation_epoch")
                    or previous.get("close_reason") != "cards_changed"
                    or previous.get("closed_at", 0)-previous["observed_at"] > .75):
                break
            previous = self.records.get(previous.get("previous_choice_id"))
        if previous is None:
            return
        # Revalidate atomically: observers must see the final outcome, not the
        # temporary reset used while checking another OCR sample of stage two.
        self._resolve_previous_candidate(previous, next_record)
        self._write(previous)

    def _resolve_previous_candidate(self, previous, next_record):
        if previous and previous.get("confirmation_source") in {"stage2_cards", "stage2_cards_and_game_log"}:
            previous.update(confirmed_at=None, confirmation_source=None)
            self._resolve(previous)
        if (not previous or previous.get("stage") != "direction"
                or previous.get("session") != next_record.get("session")
                or next_record.get("stage") != "effect"
                or next_record.get("ocr_category_conflict", next_record.get("ocr_conflict", False))
                or previous.get("close_reason") != "cards_changed"):
            return
        rules = [resolve_affix(c.get("name")) for c in next_record["cards"] if c and c.get("name")]
        if not rules or any(r is None for r in rules):
            return
        kinds = {r.brush_type.value for r in rules}
        indices = [i for i, c in enumerate(previous["cards"]) if c and c.get("name") in kinds]
        if len(kinds) != 1 or len(indices) != 1:
            return
        index = indices[0]
        interrupted = previous.get("observation_epoch") != next_record.get("observation_epoch")
        if interrupted:
            # An interruption alone cannot prove acceptance. Two recognized
            # effects of the selected category plus exactly one logged Confirm
            # across this short transition can corroborate it independently.
            event = previous.get("game_log_observation") or {}
            event_ts = event.get("ts", 0)
            start, end = previous.get("last_visible_at", 0), next_record["observed_at"]
            confirmations = {e[1] for e in self.game_logs if e[0] == previous["session"] and start <= e[1] <= end}
            if (len(rules) != 2 or previous.get("selected_index") != index
                    or previous.get("frame_size") != next_record.get("frame_size")
                    or not 0 <= end-start <= 5 or not start <= event_ts <= previous["closed_at"]
                    or confirmations != {event_ts} or _selection_conflicts(previous)):
                return
        # One recognized next-stage card suffices only when it agrees with an
        # independently observed selection. Without that, require both slots.
        if len(rules) < 2 and previous.get("selected_index") != index:
            return
        if previous.get("selected_index") != index:
            previous.update(selection_at=previous["closed_at"], selection_source="stage2_cards", clicked_at=None)
        previous.update(selected_index=index, confirmed_at=previous["closed_at"],
                        confirmation_source=("stage2_cards_and_game_log" if interrupted else "stage2_cards"),
                        next_choice_id=next_record["choice_id"])
        if previous.get("selection_at") is None:
            previous.update(selection_at=previous["closed_at"], selection_source="stage2_cards")
        self._resolve(previous)

    def observe_board(self, frame, board, geometry, ts):
        """Retain a small board fingerprint while the offered cards are visible."""
        with self.lock:
            if self.active is None or board is None:
                return
            self.board_signature = board_fingerprint(frame, board)
            self.board_rect = board
            self.board_geometry = geometry

    def _confirmation_check(self, record, route, reason, ts, **details):
        checks = record.setdefault("confirmation_checks", {})
        value = {"reason": reason, **details}
        previous = {k: v for k, v in checks.get(route, {}).items() if k != "ts"}
        if previous != value:
            checks[route] = {**value, "ts": ts}
            trace = record.setdefault("confirmation_trace", [])
            trace.append({"route": route, **value, "ts": ts})
            # Keep the beginning and recent transitions, with no extra images.
            if len(trace) > 32:
                del trace[8:-24]
            self._write(record)

    def _board_comparison(self, frame, board):
        measured = matching_board_cells(self.board_signature, board_fingerprint(frame, board))
        fixed = 0
        reference = self.board_rect
        # With unchanged window geometry, a jittering grid locator must not
        # compare different screen regions. Still require a nearby detected
        # board and the same 28/36 appearance threshold; no match is invented.
        if (reference is not None and board is not None
                and .9 <= board.w/max(1, reference.w) <= 1.1
                and .9 <= board.h/max(1, reference.h) <= 1.1
                and abs(board.x-reference.x) <= reference.w*.18
                and abs(board.y-reference.y) <= reference.h*.18):
            fixed = matching_board_cells(self.board_signature, board_fingerprint(frame, reference))
        return {"matching_board_cells": max(measured, fixed), "measured_cells": measured,
                "reference_cells": fixed, "reference_rect": _rect(reference), "measured_rect": _rect(board)}

    def observe_game_log(self, session, event_ts, received_at, name):
        """Associate by occurrence time, independently of delivery/frame order."""
        if name != "S8_HZXY_DrawPaper_Brushwork_Click":
            return
        with self.lock:
            logged = (session, event_ts, received_at, name)
            if logged not in self.game_logs:
                self.game_logs.append(logged)
                del self.game_logs[:-64]
            record = next((r for r in reversed(list(self.records.values()))
                           if r["session"] == session and r["observed_at"] <= event_ts), None)
            if record is None:
                record = next((r for r in reversed(list(self.records.values())) if r["session"] == session), None)
            if not record or record.get("status") == "confirmed":
                return
            # Delivery can be delayed by the UI/OCR. The occurrence timestamp
            # must match this offer and its retained closure, not wall-clock age.
            if received_at < event_ts:
                self._confirmation_check(record, "game_log", "future_game_event", received_at,
                                         game_event_at=event_ts)
                return
            previous = record.get("game_log_observation")
            if previous and previous["ts"] == event_ts:
                return
            record["game_log_observation"] = {"name": name, "ts": event_ts, "received_at": received_at}
            record.pop("game_log_confirmation", None)
            self._reconcile_game_log(record, received_at)
            self._write(record)
            if record.get("stage") == "direction":
                for following in list(self.records.values()):
                    if following["session"] == session and following.get("stage") == "effect" and following["observed_at"] >= event_ts:
                        self._resolve_previous(following)

    def _log_selection(self, record, event_ts):
        """Return selection evidence without promoting a one-frame candidate."""
        candidate = record.get("selection_candidate") or {}
        visual = record.get("visual_selection") or {}
        selected_at = record.get("selection_at")
        # A newly observed different slot supersedes an older stable highlight.
        # A real click newer than that frame remains authoritative.
        single = (candidate.get("frames") == 1
                  and candidate["ts"] > visual.get("ts", -1)
                  and (selected_at is None or candidate["ts"] >= selected_at))
        if single:
            if not candidate["first_seen"] <= event_ts:
                # The last selected card can still be rendered immediately
                # after the game's confirmation log. Bind only that closing
                # transition (one sampling interval), with no conflicting slot.
                return self._closing_highlight_selection(record, candidate, event_ts)
            if event_ts-candidate["ts"] > .75:
                return None, "stale_selection_frame"
            return {"index": candidate["index"], "selection_at": candidate["ts"],
                    "first_seen": candidate["first_seen"], "single_frame": True}, None
        if not _selection_precedes_event(record, event_ts):
            if (record.get("selection_source") == "selection_frame"
                    and candidate.get("index") == record.get("selected_index")
                    and selected_at == visual.get("validated_at")
                    and candidate.get("first_seen", 0) > event_ts):
                return self._closing_highlight_selection(record, candidate, event_ts)
            return None, "event_before_selection"
        if (record.get("selection_source") == "selection_frame"
                and abs(event_ts-visual.get("ts", 0)) > .75):
            return None, "stale_selection_frame"
        return {"index": record["selected_index"], "selection_at": selected_at,
                "first_seen": visual.get("first_seen"), "single_frame": False}, None

    @staticmethod
    def _closing_highlight_selection(record, candidate, event_ts):
        history = record.get("selection_history", [])
        if (not 0 < candidate["first_seen"]-event_ts <= SAMPLE_INTERVAL
                or not 0 <= candidate["ts"]-event_ts <= .75
                or any(h["index"] != candidate["index"] for h in history)
                or (record.get("selected_index") is not None
                    and record["selected_index"] != candidate["index"])):
            return None, "event_before_selection"
        return {"index": candidate["index"], "selection_at": candidate["ts"],
                "first_seen": candidate["first_seen"], "single_frame": candidate["frames"] == 1,
                "closing_highlight": True}, None

    def _reconcile_game_log(self, record, ts):
        event = record.get("game_log_observation")
        if (not event or record.get("status") == "confirmed"
                or record.get("confirmation_source") == "selected_card_and_game_log"):
            return
        event_ts = event["ts"]
        closed = record.get("closed_at")
        if closed is None and record["choice_id"] == self.active:
            closed = self.missing_at
        selection, reason = self._log_selection(record, event_ts)
        if self.suspended or record.get("observation_epoch") != self.observation_epoch:
            reason = "observation_interrupted"
        elif not max(record["observed_at"], record.get("evidence_since", 0)) <= event_ts <= record.get("last_visible_at", 0)+1.5:
            reason = "event_outside_choice"
        elif record.get("close_reason") not in (None, "panel_closed"):
            reason = "event_outside_close"
        elif closed is not None and not self._timely_close(record, closed, event_ts):
            reason = "no_timely_panel_close"
        if reason:
            self._confirmation_check(record, "game_log", reason, ts, game_event_at=event_ts)
            return
        pending = record.get("game_log_confirmation")
        if pending and pending["selected_index"] != selection["index"]:
            self._confirmation_check(record, "game_log", "selection_missing_or_conflicting", ts)
            return
        # Evaluate conflicts against the candidate slot without changing the record.
        if _selection_conflicts({**record, "selected_index": selection["index"]}):
            self._confirmation_check(record, "game_log", "selection_missing_or_conflicting", ts)
            return
        record["game_log_confirmation"] = {**event, "selected_index": selection["index"],
                                            "selection_first_seen": selection["first_seen"],
                                            "selection_validated_at": None if selection["single_frame"] else selection["selection_at"],
                                            "single_frame": selection["single_frame"],
                                            "closing_highlight": bool(selection.get("closing_highlight"))}
        closure = record.get("panel_close_evidence") or {}
        if record.get("stage") == "direction":
            self._confirmation_check(record, "game_log", "different_choice_or_stage", ts)
            return
        if not closure.get("verified_at"):
            self._confirmation_check(record, "game_log", "awaiting_panel_transition", ts)
            return
        if closed is None or not self._timely_close(record, closed, event_ts):
            self._confirmation_check(record, "game_log", "no_timely_panel_close", ts)
            return
        if selection.get("closing_highlight") and not event_ts <= selection["selection_at"] <= closed:
            self._confirmation_check(record, "game_log", "highlight_outside_closing_transition", ts)
            return
        if selection["single_frame"] or selection.get("closing_highlight"):
            record.update(selected_index=selection["index"], selection_observed_at=selection["selection_at"],
                          selection_at=max(ts, event["received_at"], closure["verified_at"]),
                          selection_source=("closing_highlight_and_game_log" if selection.get("closing_highlight")
                                            else "single_selection_frame_and_game_log"), clicked_at=None)
        if self.active == record["choice_id"]:
            self._finish(closure["verified_at"], "panel_closed")
        record.update(confirmed_at=record["closed_at"], resolved_at=max(ts, event["received_at"], closure["verified_at"]),
                      confirmation_source="selected_card_and_game_log",
                      transition_evidence={**closure, "kind": "game_log_and_panel_close", "game_event_at": event_ts})
        self._resolve(record)
        self._confirmation_check(record, "game_log", "accepted", ts)
        self._write(record)

    @staticmethod
    def _timely_close(record, closed, event_ts):
        if -.15 <= closed-event_ts <= 1.5:
            return True
        # Closure time is the first *sampled* absent frame, not when the game
        # removed the cards. A slow sample brackets the transition. Reject if
        # readable cards persisted well after confirmation, or the gap is huge.
        last_visible = record.get("last_visible_at", 0)
        return (event_ts-.75 <= last_visible <= event_ts+SAMPLE_INTERVAL*2
                and 0 < closed-last_visible <= 5
                and record.get("close_reason") in (None, "panel_closed"))

    def observe_logged_transition(self, frame, board, geometry, session, ts):
        """Retain two same-board absent frames even before the log is delivered."""
        with self.lock:
            record = self.records.get(self.active)
            if record is None:
                record = next((r for r in reversed(list(self.records.values())) if r["session"] == session), None)
            if (record is None or record.get("status") == "confirmed"
                    or record.get("confirmation_source") == "selected_card_and_game_log"):
                return
            closed = record.get("closed_at") or self.missing_at
            closure = record.get("panel_close_evidence") or {}
            # A later hover/placement cannot erase a completed earlier transition.
            if closure.get("verified_at"):
                self._reconcile_game_log(record, ts)
                return
            comparison = self._board_comparison(frame, board)
            same_cells = comparison["matching_board_cells"]
            reason = None
            if (self.suspended or record["session"] != session
                    or record.get("observation_epoch") != self.observation_epoch):
                reason = "observation_interrupted"
            elif geometry != getattr(self, "board_geometry", None):
                reason = "geometry_changed"
            elif self.active not in (None, record["choice_id"]) or record.get("stage") == "direction":
                reason = "different_choice_or_stage"
            elif (closed is None or not 0 <= ts-record.get("last_visible_at", 0) <= 5
                  or record.get("close_reason") not in (None, "panel_closed")):
                reason = "no_timely_panel_close"
            if reason is None:
                # A brush can legitimately recolour many/all cells. The game
                # log establishes confirmation; current grid edges establish
                # that the card closure stayed on the game board. Do this only
                # inside a valid transition, never for expired/foreign records.
                grid = visible_board_grid(frame, board, self.board_rect) if same_cells < 28 else None
                comparison["board_identity_method"] = "current_grid" if grid else "appearance"
                if grid:
                    comparison["grid"] = grid
                elif same_cells < 28:
                    reason = "board_changed_or_unread"
            if reason:
                record.pop("panel_close_evidence", None)
                self._confirmation_check(record, "panel_close", reason, ts,
                                         **(comparison if reason == "board_changed_or_unread" else {}))
                if record.get("game_log_observation"):
                    self._confirmation_check(record, "game_log", reason, ts,
                                             **(comparison if reason == "board_changed_or_unread" else {}))
                return
            if not closure:
                record["panel_close_evidence"] = {"first_seen": ts, "closed_at": closed, **comparison}
                self._confirmation_check(record, "panel_close", "awaiting_second_board_frame", ts)
                return
            if ts-closure["first_seen"] < .25:
                return
            record["panel_close_evidence"] = {**closure, "verified_at": ts, **comparison}
            self._confirmation_check(record, "panel_close", "verified", ts, **comparison)
            self._reconcile_game_log(record, ts)
            self._write(record)

    def observe_backpack(self, evidence, frame, board, geometry, session, ts):
        """Corroborate acceptance by a continuous cards -> backpack transition.

        No input permissions are needed. Generic disappearance, scene exits,
        focus loss, new games and unread selections cannot confirm a choice.
        """
        with self.lock:
            record = self.records.get(self.active)
            if record is None:
                record = next((r for r in reversed(list(self.records.values()))
                               if r["session"] == session), None)
            if (record and record.get("status") != "confirmed" and record.get("selected_index") is not None
                    and 0 <= ts-self.last_seen <= 5 and not evidence):
                self._confirmation_check(record, "backpack", "backpack_not_detected", ts)
            if (not evidence or self.suspended or self.board_signature is None
                    or geometry != getattr(self, "board_geometry", None)):
                self.post_choice_candidate = None
                return
            if (not record or record["session"] != session or record.get("stage") == "direction"
                    or record.get("selected_index") is None or record.get("status") == "confirmed"
                    or record.get("close_reason") not in (None, "panel_closed")
                    or not 0 <= ts-self.last_seen <= 3):
                self.post_choice_candidate = None
                return
            visual = record.get("visual_selection") or {}
            if (record.get("selection_source") == "selection_frame"
                    and (visual.get("index") != record["selected_index"]
                         or self.last_seen-visual.get("ts", 0) > .75)):
                self.post_choice_candidate = None
                return
            # Most terrain must be the same board. Allow local level/frame
            # animations and affected cells, without accepting an unrelated page.
            current = board_fingerprint(frame, board)
            same_cells = matching_board_cells(self.board_signature, current)
            if same_cells < 28:
                self.post_choice_candidate = None
                self._confirmation_check(record, "backpack", "board_changed_or_unread", ts)
                return
            candidate = self.post_choice_candidate
            if candidate is None or candidate[0] != record["choice_id"]:
                self.post_choice_candidate = (record["choice_id"], ts)
                return
            if ts-candidate[1] < .25:
                return
            if self.active is not None:
                self._finish(ts, "panel_closed")
            record.update(confirmed_at=record["closed_at"], resolved_at=ts,
                          confirmation_source="selected_card_to_backpack",
                          transition_evidence={"kind": "backpack", "first_seen": candidate[1],
                                               "verified_at": ts, "matching_board_cells": same_cells,
                                               **evidence})
            self._resolve(record)
            self._confirmation_check(record, "backpack", "accepted", ts)
            self.post_choice_candidate = None

    def _resolve(self, record):
        record.update(brush_effect_identity(None))
        record["selected"] = None
        record.update(brush_type=None, brush_code=None)
        if record["closed_at"] is None:
            return
        record["status"] = "unconfirmed"
        index = record["selected_index"]
        if (index is None or record["confirmed_at"] is None
                or not 0 <= record["closed_at"] - record["confirmed_at"] <= 5
                or _selection_conflicts(record)
                or record.get("close_reason") not in {"panel_closed", "cards_changed"}):
            return
        card = record["cards"][index]
        if not card or not card.get("name"):
            record["status"] = "unread"
            return
        if record.get("confirmation_source") in {"selected_card_to_backpack", "selected_card_to_paint_text", "selected_card_and_game_log"} and card["stage"] != "effect":
            return
        source = record.get("confirmation_source") or "confirm_click"
        record.update(status="confirmed", selected=card["name"],
                      source=("card_click_and_confirm" if source == "confirm_click" and record.get("clicked_at")
                              else "selection_frame_and_confirm" if source == "confirm_click" else source),
                      resolved_at=record.get("resolved_at") or record["closed_at"])
        if card["stage"] == "effect":
            record.update(brush_effect_identity(card["name"]))
        elif card["stage"] == "direction":
            record.update(brush_type=card["name"], brush_code=brush_code(card["name"]))

    def _write(self, record):
        record["storage_mode"] = self.store.mode
        record["storage_warning"] = self.store.last_error
        if self.on_record is not None:
            record["sync_run_log"] = True
        self.store.write(record)
        if self.on_record is not None:
            self.on_record(record)

    def for_session(self, session):
        with self.lock:
            return json.loads(json.dumps([r for r in self.records.values() if r["session"] == session]))

    def board_click(self, session, board, ts, x, y):
        with self.lock:
            if not _inside(board, x, y):
                return
            # A fast placement can happen while the panel-close debounce is
            # pending. The board click after a confirmed card closes that episode.
            if self.active is not None:
                active = self.records[self.active]
                if self.missing_at is None or active["confirmed_at"] is None:
                    return
                self._finish(ts, "panel_closed")
            candidates = [r for r in self.records.values() if r["session"] == session
                          and r.get("confirmed_at") is not None and r.get("closed_at") is not None
                          and 0 <= ts-r["closed_at"] <= 30 and r["stage"] != "direction"]
            if not candidates:
                return
            record = candidates[-1]
            if record.get("placement") is not None or record.get("placement_click") is not None:
                return
            record["placement_click"] = {
                "row": min(5, int((y-board.y)*6/board.h)),
                "col": min(5, int((x-board.x)*6/board.w)), "ts": ts,
                "source": "board_click", "status": "unverified"}
            self._write(record)

    def _observe_placement(self, record, snapshot, ts):
        if record.get("placement") or self.suspended or self.active is not None:
            return
        current = snapshot.current
        if not current.subtype or current.category == "unknown":
            return
        anchor = snapshot.current_anchor
        if anchor is None:
            if len(snapshot.tiles) == 36 and record.get("status") == "confirmed":
                self._preplacement = (record["choice_id"], ts, current, snapshot.tiles, self.observation_epoch)
            return
        click = record.get("placement_click")
        if click and (ts < click["ts"] or anchor != (click["row"], click["col"])):
            return
        tiles = {(t.row, t.col): t for t in snapshot.tiles}
        tile = tiles.get(anchor)
        if not tile or tile.paint_category != current.category or tile.paint_subtype != current.subtype:
            return
        baseline = getattr(self, "_preplacement", None)
        before = {}
        if (baseline and baseline[0] == record["choice_id"] and 0 < ts - baseline[1] <= 5
                and baseline[2].subtype == current.subtype and baseline[2].category == current.category
                and baseline[4] == self.observation_epoch):
            before = {(t.row, t.col): t for t in baseline[3]}
        if not click:
            if (record.get("status") != "confirmed" or len(before) != 36 or before.keys() != tiles.keys()
                    or before[anchor].state not in {"blank", "blocked", "void", "faded"}
                    or any(t.state == "unknown" or t.confidence < .7 for t in (*before.values(), *tiles.values()))
                    or {p for p, t in tiles.items() if t.state == "paint" and before[p].state != "paint"} != {anchor}):
                return
        placement = {"row": anchor[0], "col": anchor[1], "ts": ts, "status": "associated",
                     "source": "board_click_and_anchor_and_paint" if click else "board_change_and_anchor_and_paint",
                     "category": current.category, "subtype": current.subtype, "level": tile.paint_level,
                     "direction": current.direction, "identity_proven": False}
        if before:
            from .game_model import _scope_cells
            placement["before_ts"] = baseline[1]
            placement["scope_level_changes"] = [
                {"row": p[0], "col": p[1], "before": before[p].paint_level, "after": tiles[p].paint_level}
                for p in _scope_cells(*anchor, current.direction)
                if p in before and p in tiles and p != anchor
                and before[p].paint_subtype and before[p].paint_subtype == tiles[p].paint_subtype
                and before[p].paint_category == tiles[p].paint_category
                and None not in (before[p].paint_level, tiles[p].paint_level)
                and before[p].paint_level != tiles[p].paint_level]
        record["placement"] = placement
        self._write(record)

    def observe_paint(self, session, snapshot, ts, *, frame=None, geometry=None):
        """Independent text corroboration, explicitly not proof of paint identity."""
        current = snapshot.current if snapshot is not None else None
        if current is None:
            with self.lock:
                self.paint_confirmation_candidate = None
            return
        reading = match_card([current.brush_effect_text]) if current.brush_effect_text else match_card([])
        with self.lock:
            active = self.records.get(self.active)
            if (active and active["session"] == session and snapshot.current_anchor is None
                    and snapshot.brush is not None and self.missing_at is None
                    and active["observed_at"] <= ts <= self.last_seen+.5
                    and geometry == self.geometry
                    and not self.suspended):
                # Keep the last readable state while cards are still present.
                # A newly appearing matching brush section can then corroborate
                # acceptance; an already installed identical effect cannot.
                active["paint_before_choice"] = {
                    "ts": ts, "category": current.category, "subtype": current.subtype,
                    "has_brush_effect": (bool(current.brush_effect_text)
                                         or bool((active.get("paint_before_choice") or {}).get("has_brush_effect"))),
                    "level": current.level, "direction": current.direction,
                    "target_object": current.target_object, "match_required": current.match_required,
                }
                icon = paint_icon_signature(frame, current.icon_rect)
                if icon is not None:
                    self.paint_visual = (active["choice_id"], geometry, icon)
            matches = [r for r in self.records.values() if r["session"] == session
                       and r["stage"] == "effect" and r["closed_at"] is not None
                       and 0 <= ts - r["closed_at"] <= 30]
            if not matches:
                return
            record = matches[-1]
            # A later offer starts a different paint/decision episode.
            if any(r["session"] == session and r["observed_at"] > record["observed_at"]
                   for r in self.records.values()):
                return
            self._confirm_from_paint(record, snapshot, reading, ts, frame, geometry)
            self._observe_placement(record, snapshot, ts)
            if not current.brush_effect_text:
                return
            observation = {"subtype": current.subtype, "category": current.category,
                           "level": current.level, "anchor": snapshot.current_anchor,
                           "canonical_affix_id": reading.get("canonical_affix_id"),
                           "agreement": (reading["name"] == record.get("selected"))
                           if reading["name"] and record.get("selected") else None,
                           "source": "independent_brush_section", "identity_proven": False}
            if self.store.mode == "validation":
                observation["brush_text"] = current.brush_effect_text
            if observation != record.get("paint_observation"):
                # Compare content without timestamp to avoid writing every frame.
                previous = dict(record.get("paint_observation") or {})
                previous.pop("ts", None)
                if observation == previous:
                    return
                record["paint_observation"] = {**observation, "ts": ts}
                self._write(record)

    def _confirm_from_paint(self, record, snapshot, reading, ts, frame, geometry):
        """Require a fresh, matching brush section on the current paint twice."""
        if record.get("status") == "confirmed":
            return
        before = record.get("paint_before_choice") or {}
        current = snapshot.current
        index = record.get("selected_index")
        card = record["cards"][index] if index is not None else None
        visual = record.get("visual_selection") or {}
        brush = snapshot.brush
        # Classification may flip during the confirmation animation. Compare
        # the actual icon, not OCR category/level/direction, to retain identity.
        reference = self.paint_visual
        icon_matches = (reference is not None and reference[:2] == (record["choice_id"], geometry)
                        and same_paint_icon(reference[2], paint_icon_signature(frame, current.icon_rect)))
        same_cells = matching_board_cells(self.board_signature, board_fingerprint(frame, snapshot.board_rect))
        valid = (
            self.active is None and not self.suspended and record.get("status") != "confirmed"
            and record.get("close_reason") == "panel_closed" and not _selection_conflicts(record)
            and 0 <= ts-record["closed_at"] <= 5 and 0 <= ts-self.last_seen <= 5
            and geometry is not None and geometry == getattr(self, "board_geometry", None)
            and same_cells >= 28 and icon_matches
            and (brush is None or not (brush.stage1_options or brush.stage2_options or brush.reading_pending))
            and before and before["ts"] <= record["closed_at"]
            and not before.get("has_brush_effect")
            and card and card.get("name") and reading.get("name") == card["name"]
            and (record.get("selection_source") != "selection_frame"
                 or (visual.get("index") == index and self.last_seen-visual.get("ts", 0) <= .75))
        )
        if not valid:
            self.paint_confirmation_candidate = None
            reason = ("observation_interrupted" if self.suspended else
                      "paint_icon_changed_or_unread" if not icon_matches else
                      "board_changed_or_unread" if same_cells < 28 else
                      "brush_text_missing_or_different" if not card or reading.get("name") != card.get("name") else
                      "choice_transition_not_verified")
            self._confirmation_check(record, "paint_text", reason, ts)
            return
        candidate = self.paint_confirmation_candidate
        identity = (record["choice_id"], reading["name"])
        if candidate is None or candidate[:2] != identity:
            self.paint_confirmation_candidate = (*identity, ts)
            return
        if ts-candidate[2] < .25:
            return
        record.update(confirmed_at=record["closed_at"], resolved_at=ts,
                      confirmation_source="selected_card_to_paint_text",
                      transition_evidence={"kind": "current_paint_brush_section",
                                           "first_seen": candidate[2], "verified_at": ts,
                                           "matching_board_cells": same_cells,
                                           "paint_icon_matches": bool(icon_matches),
                                           "canonical_affix_id": reading["canonical_affix_id"]})
        self._resolve(record)
        self._write(record)
        self._confirmation_check(record, "paint_text", "accepted", ts)
        self.paint_confirmation_candidate = None


def _foreground_matches(window):
    try:
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        return int(user32.GetForegroundWindow() or 0) == int(window.hwnd)
    except (AttributeError, OSError):
        return False


def _confirm_rect(image, board, panel):
    # Locate the blue confirmation button below both cards. Geometry is a search
    # hint only: a click in empty space must never count as confirmation.
    x0, y0 = panel.x + round(panel.w * .40), board.y + round(board.h * .88)
    x1, y1 = min(image.shape[1], panel.right), min(image.shape[0], board.bottom + round(board.h*.015))
    roi = image[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (80, 110, 180), (120, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= board.w*.20 and h >= board.h*.045 and 2.2 < w/max(1,h) < 7:
            candidates.append(Rect(x+x0, y+y0, w, h))
    return max(candidates, key=lambda r:r.w*r.h) if candidates else None


def detect_cards(frame, hint=None, *, refresh_grid=True):
    """Measure edges at a consistent scale, then map to original capture pixels."""
    from .geometry import locate_grid, refine_grid, locate_brush_panel
    scale = min(1., 1280 / frame.shape[1])
    small = cv2.resize(frame, (round(frame.shape[1]*scale), round(frame.shape[0]*scale)),
                       interpolation=cv2.INTER_AREA)
    project = lambda r:Rect(*(round(v/scale) for v in (r.x, r.y, r.w, r.h))) if r else None
    if hint is not None:
        # A new offer often exists for less time than a complete grid fit.
        # Re-measure both card borders beside the previous board first. The
        # caller invalidates this hint whenever window geometry changes.
        nearby = locate_brush_panel(small, hint)
        if nearby is not None:
            panel, cards = nearby
            return hint, (project(hint), tuple(project(r) for r in cards),
                          project(_confirm_rect(small, hint, panel)))
        if not refresh_grid:
            return hint, None
    fitted = refine_grid(small, hint) if hint is not None else None
    if fitted is None:
        fitted = locate_grid(small)
    if fitted is None:
        return None, None
    # A six-line partial grid can fit one cell above/below the real seven-line
    # board. Check adjacent lattice origins when an outer boundary is missing.
    support = fitted.line_support
    if min(support[0], support[6], support[7], support[13]) < .08:
        candidates = [fitted]
        r = fitted.rect
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            other = refine_grid(small, Rect(round(r.x+dx*r.w/6), round(r.y+dy*r.h/6), r.w, r.h))
            if other is not None:
                candidates.append(other)
        fitted = max(candidates, key=lambda g:(min(g.line_support[0], g.line_support[6],
                                                  g.line_support[7], g.line_support[13]) >= .08,
                                              g.confidence))
    found = locate_brush_panel(small, fitted.rect)
    if found is None:
        return fitted.rect, None
    panel, cards = found
    confirm = _confirm_rect(small, fitted.rect, panel)
    return fitted.rect, (project(fitted.rect), tuple(project(r) for r in cards), project(confirm))


def visible_board_grid(frame, board, reference):
    """Measure the current lattice near the tracked game board, not tile colour."""
    from .geometry import refine_grid

    if (frame is None or board is None or reference is None
            or not .9 <= board.w/max(1, reference.w) <= 1.1
            or not .9 <= board.h/max(1, reference.h) <= 1.1
            or abs(board.x-reference.x) > reference.w*.18
            or abs(board.y-reference.y) > reference.h*.18):
        return None
    grid = refine_grid(frame, reference)
    if (grid is None or grid.confidence < .20
            or min(grid.line_support[i] for i in (0, 6, 7, 13)) < .08
            or max(abs(getattr(grid.rect, k)-getattr(reference, k)) for k in ("x", "y", "w", "h"))
               > min(reference.w, reference.h)*.03):
        return None
    return {"rect": _rect(grid.rect), "confidence": round(grid.confidence, 4),
            "outer_support": [round(grid.line_support[i], 4) for i in (0, 6, 7, 13)]}


def board_fingerprint(frame, board):
    if frame is None or board is None:
        return None
    crop = frame[max(0, board.y):board.bottom, max(0, board.x):board.right]
    if not crop.size:
        return None
    return cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)


def matching_board_cells(before, after):
    if before is None or after is None:
        return 0
    difference = np.abs(before-after).reshape(6, 4, 6, 4, 3).mean(axis=(1, 3, 4))
    return int(np.count_nonzero(difference <= 25))


def paint_icon_signature(frame, rect):
    """Small in-memory appearance sample, independent of the category reader."""
    if frame is None or rect is None or rect.w < 12 or rect.h < 12:
        return None
    if rect.x < 0 or rect.y < 0 or rect.right > frame.shape[1] or rect.bottom > frame.shape[0]:
        return None
    # Remove the outer level/selection frame and retain the paint artwork.
    dx, dy = round(rect.w*.15), round(rect.h*.15)
    crop = frame[rect.y+dy:rect.bottom-dy, rect.x+dx:rect.right-dx]
    sample = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    if float(sample.std(axis=(0, 1)).mean()) < 8:
        return None  # An empty/smooth patch cannot establish identity.
    return sample


def same_paint_icon(before, after):
    if before is None or after is None:
        return False
    a, b = before.ravel(), after.ravel()
    a, b = a-a.mean(), b-b.mean()
    norm = float(np.linalg.norm(a)*np.linalg.norm(b))
    return bool(norm > 0 and float(np.dot(a, b)/norm) >= .88
                and float(np.abs(before-after).mean()) <= 22)


def detect_backpack(frame, board):
    """Positive backpack evidence, independent of card absence and input hooks."""
    if frame is None or board is None:
        return None
    from .vision import (_bounded_rect, _calibrated_backpack_slots, backpack_panel_evidence,
                         BACKPACK_PANEL_MIN_DARK85, BACKPACK_PANEL_MIN_FP_MEAN, BACKPACK_PANEL_MIN_SLOTS)
    # Normalize using the measured board; fixed screen/window dimensions do not
    # participate. Slot detection uses the same tested evidence as board vision.
    scale = 420/max(1, board.w)
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b = Rect(*(round(v*scale) for v in (board.x, board.y, board.w, board.h)))
    h, w = small.shape[:2]
    x = b.right-b.w*.06
    panel = _bounded_rect(x, b.y+b.h*.29, w-b.w*.06-x, b.h*.50, w, h)
    slots = _calibrated_backpack_slots(small, panel)
    evidence = backpack_panel_evidence(small, panel, slots)
    if (len(slots) < BACKPACK_PANEL_MIN_SLOTS or evidence["dark85"] < BACKPACK_PANEL_MIN_DARK85
            or evidence["fp_mean"] < BACKPACK_PANEL_MIN_FP_MEAN):
        return None
    return {"slots": len(slots), "dark85": round(evidence["dark85"], 4),
            "fp_mean": round(evidence["fp_mean"], 4)}


class BrushEvidenceService:
    def __init__(self, monitor, *, store=None, on_choices=None, on_recover=None):
        self.store = store or EvidenceStore()
        self.on_choices = on_choices
        self.on_recover = on_recover
        self._confirmations = {}
        self._closed_sessions = set()
        self._session_json = {}
        self._saved_summaries = {}
        self.tracker = ChoiceTracker(self.store, on_record=self._choice_updated)
        self.monitor = monitor
        self.session = None
        self.stop_event = threading.Event()
        self.wake_capture = threading.Event()
        self.sample_health = {}
        self._burst_until = 0.
        self._pause_reason = None
        self.close_event = threading.Event()
        self.jobs = queue.Queue(maxsize=16)
        self.thread = None
        self.worker = None
        self.last_error = None
        self.last_click = 0.0
        self._board = None
        self._board_geometry = None
        self._recovered_samples = set()
        self._recovery_pending = True
        self._status_written_at = 0.0
        self._pending_game_events = []

    def start(self):
        self._pause_reason = None
        if self.thread is not None and self.thread.is_alive():
            self.stop_event.clear()
            return
        self.stop_event.clear()
        self.close_event.clear()
        if self.worker is None or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._work, name="BrushEvidenceOCR", daemon=True)
            self.worker.start()
        self.thread = threading.Thread(target=self._sample, name="BrushEvidenceCapture", daemon=True)
        self.thread.start()

    def stop(self, reason="capture_stopped"):
        self._pause_reason = reason
        self.stop_event.set()
        self.wake_capture.set()
        if self.thread is not None:
            self.thread.join(timeout=.6)
        try:
            self.tracker.boundary(time.time(), "capture_stopped")
        except OSError as exc:
            self.last_error = f"storage:{type(exc).__name__}:{exc}"

    def close(self):
        self.stop()
        self.close_event.set()
        if self.worker is not None:
            self.worker.join(timeout=5)

    def context(self, session, snapshot, *, capture=None, boundary=False):
        with self.tracker.lock:
            try:
                if boundary or self.session != session:
                    self.tracker.boundary(time.time())
                    if self.session is not None:
                        self._closed_sessions.add(self.session)
                        self._publish_session(self.session)
                    self.session = session
                    self._burst_until = 0.
                    self.wake_capture.set()
                    if session is None:
                        self._pending_game_events.clear()
                    else:
                        for event, received_at, pause_reason in self._pending_game_events:
                            self._remember_confirmation(session, event.game_time.timestamp(), received_at,
                                                        event.name, pause_reason)
                        self._pending_game_events.clear()
                        self._publish_session(session)
                window = capture.window if capture is not None else None
                geometry = ((window.hwnd, window.left, window.top, window.width, window.height)
                            if window is not None else None)
                captured_at = getattr(capture, "captured_wall_time", None)
                self.tracker.observe_paint(session, snapshot, captured_at if captured_at is not None else time.time(),
                                           frame=capture.image if capture is not None else None,
                                           geometry=geometry)
            except OSError as exc:
                self.last_error = f"storage:{type(exc).__name__}:{exc}"
                # A full/unwritable evidence disk cannot stall the board recorder
                # or leave future frames attached to the previous session.
                self.session = session
                self.tracker.active, self.tracker.signature = None, None

    def game_events(self, events):
        with self.tracker.lock:
            for event in events:
                paused = self.stop_event.is_set()
                if not paused and event.kind in {"brush", "brush_click"}:
                    self._burst_until = time.monotonic() + 1.5
                    self.wake_capture.set()
                if event.kind != "brush_click" or event.game_time is None:
                    continue
                reason = ((self._pause_reason or "capture_stopped") if paused else
                          "window_unavailable" if self.tracker.suspended else None)
                if self.session is None:
                    self._pending_game_events.append((event, time.time(), reason))
                    del self._pending_game_events[:-16]
                    continue
                try:
                    received_at = time.time()
                    self._remember_confirmation(self.session, event.game_time.timestamp(), received_at, event.name, reason)
                    self._publish_session(self.session)
                except OSError as exc:
                    self.last_error = f"storage:{type(exc).__name__}:{exc}"

    def _remember_confirmation(self, session, ts, received_at, name, pause_reason=None):
        if name == "S8_HZXY_DrawPaper_Brushwork_Click":
            item = {"ts": ts, "received_at": received_at, "name": name}
            if pause_reason:
                item["paused"] = pause_reason
            saved = self._confirmations.setdefault(session, {}).setdefault(ts, item)
            if not saved.get("paused"):
                self.tracker.observe_game_log(session, ts, received_at, name)

    def _choice_updated(self, record):
        # Runs after the sidecar is durable, including on the OCR thread.
        # Delivery must not depend on another successful board capture.
        if self.on_choices is not None:
            self.on_choices([self._compact_choice(record)])
        # Detailed observation changes are already durable in the choice file.
        # Publish the aggregate for state transitions, not every highlight frame.
        if record.get("closed_at") is not None:
            self._publish_session(record["session"])

    def session_summary(self, session):
        from .recording_integrity import choice_summary
        with self.tracker.lock:
            if session not in self._saved_summaries:
                try:
                    saved = json.loads((self.store.root / "sessions" / (str(session) + ".json")).read_text("utf-8"))
                except (OSError, ValueError):
                    saved = {}
                self._saved_summaries[session] = saved
            saved = self._saved_summaries[session]
            choices = {r['choice_id']: r for r in saved.get('choices', [])}
            choices.update({r['choice_id']: self._compact_choice(r) for r in self.tracker.records.values()
                            if r["session"] == session})
            logs = {e['ts']: e for e in saved.get('confirmations', [])}
            logs.update(self._confirmations.get(session, {}))
            summary = choice_summary(session, choices.values(), logs.values(),
                                  closed=session in self._closed_sessions or
                                  bool((saved.get('coverage') or {}).get('closed')))
            sampling = self.sample_health.get(session) or saved.get("sampling")
            if sampling:
                summary["sampling"] = dict(sampling)
            return summary

    def _publish_session(self, session):
        if not session:
            return
        summary = self.session_summary(session)
        value = json.dumps(summary, ensure_ascii=False, sort_keys=True)
        if self._session_json.get(session) == value:
            return
        with self.store.lock:
            directory = self.store.root / "sessions"
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / (session + ".json")
            temp = target.with_suffix(".tmp")
            temp.write_text(value, encoding="utf-8")
            temp.replace(target)
        self._session_json[session] = value

    def _compact_choice(self, record):
        # Crops/raw OCR stay in the sidecar once; do not copy them to every frame.
        fields = ("choice_id", "session", "stage", "status", "source", "observed_at", "closed_at",
                  "selected_index", "selected", "canonical_affix_id", "brush_effect_id", "brush_effect_ids",
                  "brush_effect_candidate_ids",
                  "clicked_at", "confirmed_at",
                  "selection_at", "selection_source", "confirmation_source", "resolved_at",
                  "brush_type", "brush_code", "cards", "next_choice_id", "previous_choice_id",
                  "transition_evidence", "game_log_confirmation", "game_log_observation", "confirmation_checks",
                  "ocr_conflict", "ocr_conflict_slots", "ocr_category_conflict",
                  "brush_effect_id_status", "brush_effect_id_source", "brush_effect_table",
                  "paint_observation", "placement", "placement_click")
        result = {k:v for k,v in record.items() if k in fields}
        return copy.deepcopy(_id_only(result) if self.store.mode == "id_only" else result)

    def evidence(self, session):
        summary = self.session_summary(session)
        choices = summary["choices"]
        return {"schema": VERSION, "choices": choices,
                "coverage": summary["coverage"],
                "sidecar": str(self.store.root / "choices"),
                "mode": self.store.mode, "requested_mode": self.store.requested_mode,
                "image_bytes": self.store.image_bytes, "max_image_bytes": self.store.max_bytes,
                "input": self.monitor.diagnostics(),
                "click_handling": dict(self.tracker.click_diagnostics),
                "error": self.last_error or self.store.last_error}

    def _publish_status(self, ts):
        if ts-self._status_written_at < 2:
            return
        with self.tracker.lock:
            latest = next((r for r in reversed(list(self.tracker.records.values()))
                           if r["session"] == self.session), None)
            status = {"ts": ts, "session": self.session, "error": self.last_error,
                      "input": self.monitor.diagnostics(),
                      "click_handling": dict(self.tracker.click_diagnostics),
                      "active_choice_id": self.tracker.active,
                      "window_geometry": self.tracker.geometry,
                      "confirm_rect": _rect(self.tracker.confirm),
                      "suspended": self.tracker.suspended,
                      "latest_choice_id": latest["choice_id"] if latest else None,
                      "confirmation_checks": latest.get("confirmation_checks", {}) if latest else {}}
        with self.store.lock:
            self.store.root.mkdir(parents=True, exist_ok=True)
            temp = self.store.root / "status.tmp"
            temp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf8")
            temp.replace(self.store.root / "status.json")
        self._status_written_at = ts

    def _sample(self):
        from .capture import find_capture_window, capture_screen, physical_pixel_coordinates
        from .frame_pump import same_window_geometry
        hint = None
        board = None
        last_geometry = None
        last_grid_probe = 0.0
        while not self.stop_event.is_set():
            started = time.monotonic()
            self.wake_capture.clear()
            try:
                if self.session is None:
                    self.wake_capture.wait(.2)
                    continue
                session = self.session
                health = self.sample_health.setdefault(session, {"samples": 0, "no_cards": 0,
                    "grid_missing": 0, "paused": 0, "last": None, "max_gap": 0})
                window = find_capture_window()
                if window is None or not window.captureable or not _foreground_matches(window):
                    health["paused"] += 1
                    self.tracker.suspend(time.time())
                    self.wake_capture.wait(.2)
                    continue
                geometry = (window.hwnd, window.left, window.top, window.width, window.height)
                # Independent MSS context, no concurrent access to WGC/DXCam sessions.
                with physical_pixel_coordinates():
                    frame = capture_screen({"left": window.left, "top": window.top,
                                            "width": window.width, "height": window.height})
                ts = time.time()
                if not _foreground_matches(window) or not same_window_geometry(window, find_capture_window()):
                    self.tracker.suspend(ts)
                    continue
                if geometry != last_geometry:
                    hint, board = None, None
                last_geometry = geometry
                # Both card texts prove the cached location on this frame.
                # Avoid re-fitting the entire board while the same offer is up;
                # a short selection highlight otherwise falls between captures.
                with self.tracker.lock:
                    found = self.tracker.recover_visible_cards(frame, geometry, board)
                if found is None:
                    refresh = hint is None or time.monotonic()-last_grid_probe >= 1.
                    if refresh:
                        last_grid_probe = time.monotonic()
                    hint, found = detect_cards(frame, hint, refresh_grid=refresh)
                    if hint is not None:
                        scale = min(1., 1280/frame.shape[1])
                        board = Rect(*(round(v/scale) for v in (hint.x, hint.y, hint.w, hint.h)))
                    else:
                        board = None
                # Non-consuming click feed; board recorder keeps its own queue.
                clicks = [c for c in self.monitor.since(self.last_click) if c.ts <= ts]
                health["samples"] += 1
                health["no_cards"] += int(found is None)
                health["grid_missing"] += int(board is None)
                if health["last"] is not None:
                    health["max_gap"] = max(health["max_gap"], round(ts-health["last"], 3))
                health["last"] = ts
                self._accept_sample(frame, found, geometry, ts, session, clicks, board=board, checked=True)
            except Exception as exc:
                self.last_error = f"capture:{type(exc).__name__}:{exc}"
            finally:
                try:
                    self._publish_status(time.time())
                except OSError as exc:
                    self.last_error = f"status:{type(exc).__name__}:{exc}"
            interval = SAMPLE_INTERVAL / 2 if time.monotonic() < self._burst_until else SAMPLE_INTERVAL
            self.wake_capture.wait(max(.01, interval-(time.monotonic()-started)))

    def _accept_sample(self, frame, found, geometry, ts, session, clicks, *, board=None, checked=False):
        """Process a capture only under its original session and window geometry."""
        with self.tracker.lock:
            if session != self.session or session is None or self.stop_event.is_set():
                return
            if not checked and self.tracker.active is not None:
                recovered = self.tracker.recover_visible_cards(frame, geometry, board)
                if recovered:
                    found = recovered
                    record = self.tracker.records[self.tracker.active]
                    self.tracker._confirmation_check(record, "panel", "text_verified_after_border_miss", ts)
            if found:
                board = found[0]
            if board is not None:
                self._board, self._board_geometry = board, geometry
            else:
                self._board, self._board_geometry = None, None
            if not found and self.tracker.active is not None and self.tracker.missing_at is None:
                self.tracker.absent(ts)
            # Re-establish the card identity after returning to the game before
            # accepting a click that happened between focus gain and this frame.
            preobserved = None
            cards = None
            if found and self.tracker.suspended:
                _, rects, confirm = found
                cards = tuple(frame[r.y:r.bottom, r.x:r.right].copy() for r in rects)
                preobserved = self.tracker.observe(cards, rects, confirm, geometry=geometry, session=session, ts=ts)
            for click in clicks:
                self.last_click = max(self.last_click, click.ts)
                if click.window_geometry != geometry:
                    self.tracker._click_result("capture_geometry_mismatch")
                    continue
                x, y = click.x-geometry[1], click.y-geometry[2]
                # click() also compares against the geometry of the last seen
                # cards. Resize-period clicks never reuse old rectangles.
                self.tracker.click(click.ts, x, y, geometry)
                if self._board_geometry == geometry:
                    self.tracker.board_click(session, self._board, click.ts, x, y)
            if not found:
                self.tracker.absent(ts)
                self.tracker.observe_logged_transition(frame, board, geometry, session, ts)
                if 0 <= ts-self.tracker.last_seen <= 3 and self.tracker.board_signature is not None:
                    self.tracker.observe_backpack(detect_backpack(frame, board), frame, board, geometry, session, ts)
                return
            _, rects, confirm = found
            if cards is None:
                cards = tuple(frame[r.y:r.bottom, r.x:r.right].copy() for r in rects)
            key, retain = preobserved or self.tracker.observe(cards, rects, confirm, geometry=geometry, session=session, ts=ts)
            if self.tracker.last_seen == ts:
                self.tracker.observe_board(frame, board, geometry, ts)
            if retain:
                images = []
                for card in cards:
                    try:
                        images.append(self.store.save_crop(card))
                    except (OSError, cv2.error) as exc:
                        self.store.last_error = f"crop:{type(exc).__name__}"
                        images.append(None)
                self.tracker.reading(key, [], {"captured_at": ts, "images": images, "ocr_pending": True})
                try:
                    self.jobs.put_nowait((key, cards, ts, images))
                except queue.Full:
                    self.last_error = "ocr_queue_full"
                    self._recovery_pending = True

    def _work(self):
        while not self.close_event.is_set() or not self.jobs.empty():
            try:
                key, cards, ts, images = self.jobs.get(timeout=.2)
            except queue.Empty:
                if not self.close_event.is_set() and self._recovery_pending:
                    self._recover_pending()
                continue
            try:
                results, texts = [], []
                for card in cards:
                    result, attempts = read_card(card, retry_scale=True)
                    results.append(result)
                    texts.append(attempts)
                sample = {"captured_at": ts, "images": images}
                if self.store.mode == "validation":
                    sample["ocr_lines"] = texts
                self.tracker.reading(key, results, sample)
            except Exception as exc:
                self.last_error = f"ocr:{type(exc).__name__}:{exc}"
                self._recovery_pending = True
            finally:
                self.jobs.task_done()

    def _recover_pending(self):
        self._recovery_pending = False
        records = self.store.records()
        if self.on_recover is not None:
            try:
                self.on_recover([self._compact_choice(r) for r in records.values()
                                 if r.get("sync_run_log") and r.get("session")])
            except (OSError, ValueError) as exc:
                self.last_error = f"run_log_recovery:{type(exc).__name__}:{exc}"
            else:
                self.on_recover = None
        for record in records.values():
            if record.get("recognizer_revision") != recognizer_revision():
                continue
            for sample in record.get("samples", []):
                images = sample.get("images") or []
                sample_key = (record["choice_id"], sample.get("captured_at"))
                if not sample.get("ocr_pending") or len(images) != 2 or not all(images):
                    continue
                if sample_key in self._recovered_samples:
                    continue
                try:
                    cards = tuple(cv2.imdecode(np.fromfile(str(self.store.root / name), np.uint8),
                                               cv2.IMREAD_COLOR) for name in images)
                    if any(card is None for card in cards):
                        continue
                    with self.tracker.lock:
                        previous = record
                        for _ in range(4):
                            previous = records.get(previous.get("previous_choice_id"))
                            if not previous or previous.get("session") != record.get("session"):
                                break
                            self.tracker.records.setdefault(previous["choice_id"], previous)
                            if previous.get("stage") != "unknown":
                                break
                    self.jobs.put_nowait((record["choice_id"], cards, sample["captured_at"], images))
                    self._recovered_samples.add(sample_key)
                except queue.Full:
                    self.last_error = "pending_recovery_queue_full"
                    self._recovery_pending = True
                    return
                except (OSError, ValueError, cv2.error):
                    self.last_error = "pending_crop_unreadable"
