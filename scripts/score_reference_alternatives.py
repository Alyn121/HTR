"""Diagnostic multi-reference scoring using existing annotation alternatives.

No predictions are changed. Canonical-label CER remains the primary archived
metric; alternative scoring uses only explicitly recorded plausible readings.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt
from src.metrics import equivalence_key


def variants(text, uncertain, cap=64):
    spans, flags = [], []
    for item in uncertain:
        if not isinstance(item, dict):
            flags.append("unstructured_uncertainty")
            continue
        if item.get('truong', 'noi_dung') != 'noi_dung':
            # Header/OMR ambiguity must never alter the answer, even when its
            # digits happen to occur in the handwritten content as well.
            flags.append('non_content_uncertainty_skipped')
            continue
        fragment = item.get("doan") or ""
        choices = [fragment] + [s for s in item.get("phuong_an_khac", []) if isinstance(s, str)]
        if not fragment or text.count(fragment) != 1:
            flags.append("span_not_unique_or_absent")
            continue
        start = text.index(fragment)
        end = start + len(fragment)
        if any(start < b and a < end for a, b, _ in spans):
            flags.append("overlapping_uncertainty")
            continue
        spans.append((start, end, list(dict.fromkeys(choices))))
    spans.sort()
    combinations = 1
    for _, _, choices in spans:
        combinations *= len(choices)
    if combinations > cap:
        return [text], flags + ["variant_cap_exceeded_no_expansion"]
    output = []
    for choices in itertools.product(*(s[2] for s in spans)):
        parts, cursor = [], 0
        for (start, end, _), choice in zip(spans, choices):
            parts += [text[cursor:start], choice]
            cursor = end
        output.append("".join(parts) + text[cursor:])
    return output or [text], flags


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_audit_20261015"
    cells = pd.read_csv(out / "cells.csv", keep_default_na=False)
    gt = load_gt()
    cache, details = {}, []
    for r in cells[cells.kind == "matched"].to_dict("records"):
        key = r["sample_id"], int(float(r["cell"])), r["gt"]
        if key not in cache:
            annotation = gt[key[0]]["cau"][key[1]]
            refs, flags = variants(r["gt"], annotation.get("khong_chac") or [])
            cache[key] = sorted(set(map(equivalence_key, refs))), flags
        refs, flags = cache[key]
        prediction = equivalence_key(r["pred"])
        best_distance = min(Levenshtein.distance(ref, prediction) for ref in refs)
        details.append({"run": r["run"], "sample_id": key[0], "cell": key[1],
                        "legacy_dist": int(float(r["dist"])), "multiref_dist": best_distance,
                        "canonical_ref_chars": int(float(r["len"])), "reference_variants": len(refs),
                        "uncertain": bool(r["unsure"]), "flags": "|".join(flags)})
    df = pd.DataFrame(details)
    df.to_csv(out / "reference_alternatives_cells.csv", index=False, encoding="utf-8-sig")
    summary = []
    for run, group in df.groupby("run"):
        uncertain = group[group.uncertain]
        summary.append({"run": run, "matched_cells": len(group),
                        "legacy_matched_cer_pct": group.legacy_dist.sum() / max(group.canonical_ref_chars.sum(), 1) * 100,
                        "multiref_matched_cer_pct": group.multiref_dist.sum() / max(group.canonical_ref_chars.sum(), 1) * 100,
                        "edits_explained_by_recorded_alternatives": int((group.legacy_dist - group.multiref_dist).sum()),
                        "uncertain_matched_cells": len(uncertain),
                        "expanded_cells": int((group.reference_variants > 1).sum())})
    pd.DataFrame(summary).to_csv(out / "reference_alternatives_comparison.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
