"""Apply human adjudication decisions (decisions.json from adjudication.html) to a draft GT.

CLI: python -X utf8 -m scripts.apply_adjudication DRAFT_GT.jsonl DECISIONS.json OUT.jsonl
     [--entries can_phan_xu.json]
Refuses an OUT inside data/baigiai_gt_v2/ (frozen) or equal to an input. Inputs are
never mutated. Writes OUT and OUT + ".adjudication_log.json"; prints a summary.

decisions.json: [{sample_id, cell, decision, text?, note?, blind?}]. `cell` indexes
page["cau"]; sample_id = stem of page["file"]. `blind` (exported by the page for each
card) is the blind reading; if absent it is looked up in --entries (default:
can_phan_xu.json next to DRAFT_GT).

Decisions
  keep_gt    no change.
  (use_blind / edit first drop khong_chac spans that no longer match the new noi_dung,
   logged under `dropped_khong_chac`.)
  use_blind  noi_dung := blind with every `[?a|b]` resolved to its first reading; a
             group with other readings adds a khong_chac entry (doan = first reading,
             phuong_an_khac = the others, ly_do "đọc mù lần 2: ...", nguon_phuong_an
             {alt: "blind_read_2"}). review_state "corrected". A malformed blind
             (unclosed/nested/empty reading) is refused (no change; use `edit`).
  both       noi_dung kept. Word diff (normalize_text tokens) GT vs resolved blind: each
             differing GT span becomes a khong_chac entry (doan = GT words, phuong_an_khac
             = [blind words]); a pure insert/delete is widened by a neighbouring token; a
             span occurring more than once gets `lan_xuat_hien` (the evaluator's char-level
             n-th occurrence). Cell ghi_chu gets an ambiguity note; review_state
             "ambiguous". Only if widened spans would overlap are NO span entries added
             and the whole resolved blind text appended to cell `phuong_an_ca_o`.
  R18 merge: a new span that overlaps existing khong_chac branch(es) is NOT added separately;
             it is merged with them into one union span (doan = union GT text, old
             alternatives re-wrapped with the extra context, blind reading of the union
             added, ly_do joined with "; "); > 16 alternatives -> whole-cell fallback.
             An alternative containing "[không đọc được]" is skipped (log
             `unreadable_only_skipped`).
  edit       noi_dung := text, review_state "corrected", ghi_chu += "phân xử thủ công".
             Empty text or text identical to GT is refused (listed under refused).
  skip / missing / "" -> no change; listed in the summary as skipped / undecided.

NEW FIELD `phuong_an_ca_o` (cell level, list[str]): alternative WHOLE-CELL readings that
could not be anchored to a span. Not read by scripts/evaluate_gt_v2.py yet (follow-up).
"""
import argparse
import copy
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_gt_v2 import UNREADABLE, nth_occurrence  # noqa: E402
from src.metrics import normalize_text  # noqa: E402

FROZEN = ROOT / "data" / "baigiai_gt_v2"
SOURCE = "blind_read_2"
MAX_ALTS = 16
DECISIONS = {"keep_gt", "use_blind", "both", "edit", "skip"}
BOTH_NOTE = "ảnh mơ hồ: thêm bản đọc mù làm phương án (phân xử)"
EDIT_NOTE = "phân xử thủ công"


_BAD_BRACKET = re.compile(r"\[[^\[\]]*\|[^\[\]]*\]")  # `[b|y]` without `?`: never a literal alternative


def _close(blind, start):
    """Index of the `]` matching the `[` at start, or -1 (nested brackets counted)."""
    depth = 0
    for i in range(start, len(blind)):
        depth += (blind[i] == "[") - (blind[i] == "]")
        if depth == 0:
            return i
    return -1


def resolve_blind(blind):
    """-> (text with each `[?a|b]` -> first reading, [(first, [others])], error|None).

    Other `[`/`]` (`[0,1]`) and bare `|` (`|x|`) are literal; refused: unclosed `[?`,
    nested `[?`, empty reading, or a `[..|..]` group without `?`.
    """
    blind, out, groups, pos = blind or "", [], [], 0
    while (start := blind.find("[?", pos)) >= 0:
        end = _close(blind, start)
        body = blind[start + 2:end] if end >= 0 else ""
        readings = [r.strip() for r in body.split("|")]
        if end < 0 or "[?" in body or not all(readings):
            return None, [], "malformed_uncertainty"
        out += [blind[pos:start], readings[0]]
        groups.append((readings[0], readings[1:]))
        pos = end + 1
    text = "".join(out) + blind[pos:]
    if "[?" in text or _BAD_BRACKET.search(text):
        return None, [], "malformed_uncertainty"
    return text, groups, None


def _append_note(cell, note):
    old = cell.get("ghi_chu") or ""
    if note not in old:
        cell["ghi_chu"] = f"{old}; {note}" if old else note


def _add_span(cell, doan, alts, ly_do, lan=None):
    for it in cell.setdefault("khong_chac", []):
        if normalize_text(it.get("doan", "")) == normalize_text(doan) and it.get("lan_xuat_hien") == lan and \
                {normalize_text(a) for a in alts} <= {normalize_text(a) for a in it.get("phuong_an_khac", [])}:
            return
    item = {"doan": doan, "phuong_an_khac": list(alts)}
    if lan:
        item["lan_xuat_hien"] = lan
    item.update(ly_do=ly_do, nguon_phuong_an={a: SOURCE for a in alts})
    cell["khong_chac"].append(item)


def _drop_stale(cell):
    """Remove noi_dung khong_chac spans that no longer match noi_dung (evaluator's rule)."""
    canon = normalize_text(cell.get("noi_dung") or "")
    keep, dropped = [], []
    for it in cell.get("khong_chac") or []:
        span = normalize_text(it.get("doan") or "")
        ok = it.get("truong", "noi_dung") != "noi_dung" or (
            bool(span) and canon.count(span) > 0
            and ("lan_xuat_hien" not in it or nth_occurrence(canon, span, it["lan_xuat_hien"]) >= 0))
        (keep if ok else dropped).append(it)
    cell["khong_chac"] = keep
    return dropped


def _set_text(cell, text):
    cell["noi_dung"] = text
    return _drop_stale(cell)


def _widen(i1, i2, j1, j2, gt_tok, bl_tok, used):
    """Span for a diff op as (a, b, doan, alt); pure insert/delete (or empty side) is
    widened by the left neighbour token, else the right one. None if neither is free."""
    d, a_ = gt_tok[i1:i2], bl_tok[j1:j2]
    if normalize_text(" ".join(d)) and normalize_text(" ".join(a_)):
        return i1, i2, " ".join(d), " ".join(a_)
    cands = []
    if i1 > 0:
        cands.append((i1 - 1, i2, gt_tok[i1 - 1:i2], [gt_tok[i1 - 1]] + a_))
    if i2 < len(gt_tok):
        cands.append((i1, i2 + 1, gt_tok[i1:i2 + 1], a_ + [gt_tok[i2]]))
    for a, b, doan, alt in cands:
        if not any(max(a, t) < min(b, u) for t, u in used):
            return a, b, " ".join(doan), " ".join(alt)
    return None


def _lan(canon, span, start):
    """lan_xuat_hien for the span at char `start` (evaluator's n-th occurrence), None if unique."""
    if canon.count(span) <= 1:
        return None
    pos, lan = -1, 0
    while pos < start:
        pos, lan = canon.find(span, pos + 1), lan + 1
    return lan


def _located_branches(cell, canon):
    """[(index, start, end)] of khong_chac items the evaluator locates as real branches."""
    out = []
    for k, it in enumerate(cell.get("khong_chac") or []):
        span = normalize_text(it.get("doan") or "")
        alts = {normalize_text(a) for a in it.get("phuong_an_khac", []) if UNREADABLE not in a}
        if it.get("truong", "noi_dung") != "noi_dung" or not span or not (alts - {span}):
            continue
        n = canon.count(span)
        if "lan_xuat_hien" in it:
            pos = nth_occurrence(canon, span, it["lan_xuat_hien"])
        else:
            pos = canon.find(span) if n == 1 else -1
        if pos >= 0:
            out.append((k, pos, pos + len(span)))
    return out


def _merge_plan(cell, spans, gt_tok, gn, orig, canon):
    """R18: group new spans with the existing branches they overlap (char overlap, transitive).
    Returns (standalone spans, merges, ok); merge = (existing indexes, new item) or ok False."""
    ts, pos = [], 0
    for t in gn:
        ts.append((pos, pos + len(t)))
        pos += len(t) + 1
    new = [(ts[a][0], ts[b - 1][1], alt) for a, b, _, alt in spans]
    ex = _located_branches(cell, canon)
    nodes = [(cs, ce) for cs, ce, _ in new] + [(s_, e_) for _, s_, e_ in ex]
    root = list(range(len(nodes)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    for i, (s1, e1) in enumerate(nodes):
        for j in range(i):
            if max(s1, nodes[j][0]) < min(e1, nodes[j][1]):
                root[find(i)] = find(j)
    groups = {}
    for i in range(len(nodes)):
        groups.setdefault(find(i), []).append(i)
    standalone, merges = [], []
    for members in groups.values():
        news = sorted(i for i in members if i < len(new))
        exs = sorted(i - len(new) for i in members if i >= len(new))
        if not news:
            continue
        if not exs:
            standalone += [spans[i] for i in news]
            continue
        if len(orig) != len(canon):
            return None, None, False
        lo = min(nodes[i][0] for i in members)
        hi = max(nodes[i][1] for i in members)
        lo = max(t[0] for t in ts if t[0] <= lo)
        hi = min(t[1] for t in ts if t[1] >= hi)
        alts, src = [], {}
        for x in exs:
            k, s_, e_ = ex[x]
            it = cell["khong_chac"][k]
            for alt in it.get("phuong_an_khac", []):
                w = orig[lo:s_] + alt + orig[e_:hi]
                alts.append(w)
                if (it.get("nguon_phuong_an") or {}).get(alt):
                    src[w] = it["nguon_phuong_an"][alt]
        blind, cur = [], lo
        for i in news:
            blind += [orig[cur:new[i][0]], new[i][2]]
            cur = new[i][1]
        blind = "".join(blind) + orig[cur:hi]
        alts.append(blind)
        src[blind] = SOURCE
        doan_key, seen, uniq = normalize_text(orig[lo:hi]), set(), []
        for w in alts:
            if normalize_text(w) not in seen | {doan_key}:
                seen.add(normalize_text(w))
                uniq.append(w)
        if len(uniq) > MAX_ALTS:
            return None, None, False
        olds = [cell["khong_chac"][ex[x][0]] for x in exs]
        item = {k_: v for k_, v in olds[0].items() if k_ not in ("lan_xuat_hien", "nguon_phuong_an")}
        item["doan"], item["phuong_an_khac"] = orig[lo:hi], uniq
        lan = _lan(canon, doan_key, lo)
        if lan:
            item["lan_xuat_hien"] = lan
        ly = list(dict.fromkeys(o["ly_do"] for o in olds if o.get("ly_do")))
        item["ly_do"] = "; ".join(ly) or "đọc mù lần 2 (phân xử): ảnh mơ hồ"
        item["nguon_phuong_an"] = {w: src[w] for w in uniq if w in src}
        merges.append(([ex[x][0] for x in exs], item))
    return standalone, merges, True


def _both(cell, text):
    """Returns (mode, n, extra); mode in span|whole_cell|no_diff|unreadable_only."""
    gt_tok, bl_tok = (cell.get("noi_dung") or "").split(), text.split()
    gn, bn = [normalize_text(t) for t in gt_tok], [normalize_text(t) for t in bl_tok]
    ops = [o for o in difflib.SequenceMatcher(None, gn, bn, autojunk=False).get_opcodes() if o[0] != "equal"]
    if not ops:
        return "no_diff", 0, {}
    canon, orig, spans, used = " ".join(gn), " ".join(gt_tok), [], []
    for _, i1, i2, j1, j2 in ops:
        w = _widen(i1, i2, j1, j2, gt_tok, bl_tok, used)
        if w is None:
            spans = None
            break
        used.append(w[:2])
        spans.append(w)
    extra = {}
    if spans is not None:  # a placeholder-only alternative is dropped by the evaluator: skip + log
        skipped = [w[3] for w in spans if UNREADABLE in w[3]]
        spans = [w for w in spans if UNREADABLE not in w[3]]
        if skipped:
            extra["unreadable_only_skipped"] = skipped
        if not spans:
            return "unreadable_only", 0, extra
    merges = None
    if spans is not None:
        standalone, merges, ok = _merge_plan(cell, spans, gt_tok, gn, orig, canon)
        if not ok:
            spans, extra["whole_cell_reason"] = None, "merge_exceeds_16_alternatives_or_length_mismatch"
    if spans is None:  # ponytail: overlapping widened ops -> whole cell; split the cell if it ever matters
        lst = cell.setdefault("phuong_an_ca_o", [])
        if normalize_text(text) not in {normalize_text(a) for a in lst}:
            lst.append(text)
        return "whole_cell", 1, extra
    drop = {k for ks, _ in merges for k in ks}
    first = {ks[0]: item for ks, item in merges}
    cell["khong_chac"] = [first.get(k, it) for k, it in enumerate(cell.get("khong_chac") or []) if k not in drop or k in first]
    for a, b, doan, alt in standalone:
        span = " ".join(gn[a:b])
        start = len(" ".join(gn[:a])) + (a > 0)
        _add_span(cell, doan, [alt], "đọc mù lần 2 (phân xử): ảnh mơ hồ", _lan(canon, span, start))
    extra["merged"] = len(merges)
    return "span", len(spans), extra


def _apply_one(page, idx, d, blind):
    """Mutates page (a private copy). Returns (state_or_None, warnings, detail)."""
    cell, kind, warn, detail = page["cau"][idx], d["decision"], [], {}
    if kind == "edit":
        text = d.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, ["edit thiếu text; không đổi"], detail
        if text == cell.get("noi_dung"):
            return None, ["edit trùng GT; không đổi"], detail
        detail["dropped_khong_chac"] = _set_text(cell, text)
        _append_note(cell, EDIT_NOTE)
        state = "corrected"
    elif kind in ("use_blind", "both"):
        if not blind:
            return None, ["thiếu bản đọc mù; không đổi"], detail
        text, groups, err = resolve_blind(blind)
        if err:
            return None, [f"{err}: dùng `edit`; không đổi"], detail
        if kind == "use_blind":
            detail["dropped_khong_chac"] = _set_text(cell, text)
            for first, others in groups:
                if others:
                    _add_span(cell, first, others, "đọc mù lần 2: " + " | ".join([first] + others))
            state = "corrected"
        else:
            mode, n, extra = _both(cell, text)
            detail.update(extra, mode=mode, n=n)
            if mode in ("no_diff", "unreadable_only"):
                return None, ["không còn khác biệt từ (hoặc chỉ [không đọc được]); không đổi"], detail
            _append_note(cell, BOTH_NOTE)
            state = "ambiguous"
    else:
        return None, [], detail
    return state, warn, detail


def apply_adjudication(pages, decisions, blind_by_cell=None):
    """-> (new_pages, log). `pages`/`decisions` are not mutated."""
    new = copy.deepcopy(pages)
    by_id = {Path(p["file"]).stem: p for p in new}
    blind_by_cell = blind_by_cell or {}
    last = {}
    for d in decisions:  # duplicate (sample_id, cell): last wins
        last[(d["sample_id"], int(d["cell"]))] = d
    entries, counts = [], Counter()
    for (sid, idx), d in last.items():
        kind = d.get("decision") or ""
        if kind and kind not in DECISIONS:
            raise ValueError(f"unknown decision {kind!r} for {sid}/{idx}")
        page = by_id.get(sid)
        if page is None or not 0 <= idx < len(page["cau"]):
            raise ValueError(f"decision for unknown cell {sid}/{idx}")
        rec = {"sample_id": sid, "cell": idx, "decision": kind or "undecided", "applied": False}
        if d.get("note"):
            rec["note"] = d["note"]
        counts[rec["decision"]] += 1
        if kind in ("use_blind", "both", "edit"):
            state, warn, detail = _apply_one(page, idx, dict(d, decision=kind),
                                             d.get("blind") or blind_by_cell.get((sid, idx)))
            rec.update(detail)
            if warn:
                rec["warnings"] = warn
            if state:
                states = page.setdefault("_gt_revision", {}).setdefault("review_states", [])
                if idx < len(states):
                    states[idx] = state
                rec["applied"], rec["review_state"] = True, state
        entries.append(rec)
    log = {"counts": dict(counts),
           "unreadable_only_skipped": [{"sample_id": e["sample_id"], "cell": e["cell"], "alternatives": e["unreadable_only_skipped"]}
                                       for e in entries if e.get("unreadable_only_skipped")],
           "dropped_khong_chac": [{"sample_id": e["sample_id"], "cell": e["cell"], "entry": it}
                                  for e in entries for it in e.get("dropped_khong_chac", [])],
           "undecided": [f'{e["sample_id"]}/{e["cell"]}' for e in entries if e["decision"] == "undecided"],
           "skipped": [f'{e["sample_id"]}/{e["cell"]}' for e in entries if e["decision"] == "skip"],
           "refused": [f'{e["sample_id"]}/{e["cell"]}' for e in entries
                       if e["decision"] in ("use_blind", "both", "edit") and not e["applied"]],
           "entries": entries}
    return new, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("draft_gt")
    ap.add_argument("decisions")
    ap.add_argument("out")
    ap.add_argument("--entries")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.resolve().is_relative_to(FROZEN.resolve()):
        raise SystemExit(f"refusing to write inside frozen {FROZEN}")
    if out.resolve() in (Path(a.draft_gt).resolve(), Path(a.decisions).resolve()):
        raise SystemExit("refusing to overwrite an input")
    pages = [json.loads(l) for l in Path(a.draft_gt).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    decisions = json.loads(Path(a.decisions).read_text(encoding="utf-8-sig"))
    ent = Path(a.entries) if a.entries else Path(a.draft_gt).with_name("can_phan_xu.json")
    blind = {}
    if ent.exists():
        blind = {(e["sample_id"], e["cell"]): e["blind"] for e in json.loads(ent.read_text(encoding="utf-8"))}
    new, log = apply_adjudication(pages, decisions, blind)
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in new), encoding="utf-8")
    log_path = out.with_name(out.name + ".adjudication_log.json")
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    applied = sum(e["applied"] for e in log["entries"])
    print(f"counts: {log['counts']}; applied {applied}; undecided {len(log['undecided'])}; "
          f"skipped {len(log['skipped'])}; refused {len(log['refused'])} -> {out}")
    return log


if __name__ == "__main__":
    main()
