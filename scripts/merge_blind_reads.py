"""Merge blind second readings into GT uncertainty annotations.

A word-level diff (difflib on normalize_text'ed tokens) between a cell's GT and
its blind reading is accepted only if it lies inside ONE located `khong_chac`
span; the span with the blind words substituted is appended to that
annotation's `phuong_an_khac` and tagged in `nguon_phuong_an`
({alternative: "blind_read_2"}, created only when something is added).
Any diff outside a span sends the whole cell to report["can_phan_xu"] and the
cell is left unchanged.
`[?a|b]` groups in the blind text are expanded into variants (<= 16, cartesian);
every variant is merged and the results unioned; if any variant needs
adjudication nothing is accepted for the cell. can_phan_xu entries carry a
`reason`: outside_span | malformed_uncertainty | too_many_variants |
empty_alternative (an alternative that normalizes to empty is never added).

CLI: python -X utf8 -m scripts.merge_blind_reads GT.jsonl BLIND_DIR OUT.jsonl
  BLIND_DIR holds <sample_id>.json = {"<cell>": "<blind text>"}.
"""
import copy
import difflib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import normalize_text  # noqa: E402

SOURCE = "blind_read_2"
FROZEN = ROOT / "data" / "baigiai_gt_v2"
MAX_VARIANTS = 16


def _norm_tokens(tokens):
    return [normalize_text(t) for t in tokens]


def _locate(item, gt_norm):
    """(start, end) token range of the annotation's doan, or None.

    ponytail: token-level match only; a doan that starts/ends mid-token, is
    non-unique without `lan_xuat_hien`, or is not a noi_dung span is not
    located, so diffs there go to human adjudication.
    """
    if item.get("truong", "noi_dung") != "noi_dung":
        return None
    span = normalize_text(item.get("doan") or "").split()
    n = len(span)
    hits = [i for i in range(len(gt_norm) - n + 1) if n and gt_norm[i:i + n] == span]
    if "lan_xuat_hien" in item:
        k = item["lan_xuat_hien"]
        ok = isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= len(hits)
        return (hits[k - 1], hits[k - 1] + n) if ok else None
    return (hits[0], hits[0] + n) if len(hits) == 1 else None


def _variants(blind):
    """Expand `[?a|b|..]` groups into plain-text variants.

    Returns (variants, None) or (None, reason); reason is malformed_uncertainty
    or too_many_variants (more than MAX_VARIANTS combinations).
    """
    blind, parts, pos = blind or "", [], 0
    while (start := blind.find("[?", pos)) >= 0:
        end = blind.find("]", start)
        body = blind[start + 2:end] if end >= 0 else ""
        readings = [r.strip() for r in body.split("|")]
        if end < 0 or "[?" in body or not all(readings):
            return None, "malformed_uncertainty"
        parts += [[blind[pos:start]], readings]
        pos = end + 1
    parts.append([blind[pos:]])
    total = 1
    for p in parts:
        total *= len(p)
    if total > MAX_VARIANTS:
        return None, "too_many_variants"
    variants = ["".join(c) for c in itertools.product(*parts)]
    if any(ch in v for v in variants for ch in "[]|"):  # `[b|y]`, bare `a|b`, stray bracket: never a literal alternative
        return None, "malformed_uncertainty"
    return variants, None


def _merge_cell(cell, blind):
    """Return (list of (annotation_index, alternative), None) or (None, reason)."""
    gt_tok, bl_tok = (cell.get("noi_dung") or "").split(), (blind or "").split()
    gt_norm, bl_norm = _norm_tokens(gt_tok), _norm_tokens(bl_tok)
    ops = [op for op in difflib.SequenceMatcher(None, gt_norm, bl_norm, autojunk=False)
           .get_opcodes() if op[0] != "equal"]
    if not ops:
        return [], None
    spans = [(k, _locate(it, gt_norm)) for k, it in enumerate(cell.get("khong_chac") or [])]
    spans = [(k, r) for k, r in spans if r]
    per_ann = {}
    for _, i1, i2, j1, j2 in ops:
        # inserts (i1 == i2) must be strictly inside a span, not on its edge
        owner = next((k for k, (s, e) in spans
                      if (s < i1 < e if i1 == i2 else s <= i1 and i2 <= e)), None)
        if owner is None:
            return None, "outside_span"
        per_ann.setdefault(owner, []).append((i1, i2, j1, j2))
    out = []
    for k, edits in per_ann.items():
        s, e = dict(spans)[k]
        words, pos = [], s
        for i1, i2, j1, j2 in sorted(edits):
            words += gt_tok[pos:i1] + bl_tok[j1:j2]
            pos = i2
        alt = " ".join(words + gt_tok[pos:e])
        if not normalize_text(alt):
            return None, "empty_alternative"
        out.append((k, alt))
    return out, None


def merge_blind_reads(gt_page, blind_text_by_cell):
    new = copy.deepcopy(gt_page)
    report = {"added": [], "can_phan_xu": []}
    for idx, blind in sorted(blind_text_by_cell.items()):
        cell = new["cau"][idx]
        variants, err = _variants(blind)
        additions = {}
        for text in variants or []:
            found, err = _merge_cell(cell, text)
            if err:
                break
            for k, alt in found:  # union over variants, deduped
                additions.setdefault((k, normalize_text(alt)), (k, alt))
        if err:  # any variant needing adjudication -> accept nothing for the cell
            report["can_phan_xu"].append({"cell": idx, "gt": cell.get("noi_dung") or "",
                                          "blind": blind, "reason": err})
            continue
        additions = list(additions.values())
        for k, alt in additions:
            ann = cell["khong_chac"][k]
            known = {normalize_text(a) for a in [ann.get("doan", "")] + ann.get("phuong_an_khac", [])}
            if normalize_text(alt) in known:
                continue
            ann.setdefault("phuong_an_khac", []).append(alt)
            ann.setdefault("nguon_phuong_an", {})[alt] = SOURCE
            report["added"].append({"cell": idx, "doan": ann["doan"], "phuong_an": alt})
    return new, report


def main(argv):
    gt_path, blind_dir, out_path = map(Path, argv)
    if out_path.resolve().is_relative_to(FROZEN.resolve()):
        raise SystemExit(f"refusing to write inside frozen {FROZEN}")
    pages, adjudicate = [], []
    for line in gt_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        page = json.loads(line)
        f = blind_dir / f"{Path(page['file']).stem}.json"
        if f.exists():
            reads = {int(k): v for k, v in json.loads(f.read_text(encoding="utf-8")).items()}
            page, rep = merge_blind_reads(page, reads)
            adjudicate += [dict(r, sample_id=Path(page["file"]).stem) for r in rep["can_phan_xu"]]
        pages.append(page)
    out_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages),
                        encoding="utf-8")
    (out_path.parent / "can_phan_xu.json").write_text(
        json.dumps(adjudicate, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(pages)} pages -> {out_path}; {len(adjudicate)} cells to adjudicate")


if __name__ == "__main__":
    main(sys.argv[1:])
