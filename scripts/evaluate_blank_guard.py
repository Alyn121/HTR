"""Evaluate a candidate image blank guard on all 721 pages and saved v5 text."""
from __future__ import annotations

import hashlib
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, load_runs, score_records
from scripts.audit_all_errors import stats
from src.blank_guard import page_evidence, apply_blank_evidence
from src.metrics import equivalence_key


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_blank_guard_20261015")
    ap.add_argument("--reuse-evidence", action="store_true")
    ap.add_argument("--coherent-limit", type=int, default=24)
    ap.add_argument("--ink-limit", type=int, default=60)
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    gt = load_gt()
    by_page, rows = {}, []
    source_hash = hashlib.sha256((ROOT / "src/blank_guard.py").read_bytes()).hexdigest()
    evidence_cache = ROOT / "results_blank_guard_20261015"
    if args.reuse_evidence:
        previous = json.loads((evidence_cache / "evaluation.json").read_text(encoding="utf-8"))
        if previous["source_sha256"] != source_hash:
            raise ValueError("Evidence source changed; recompute image evidence")
        by_page = json.loads((evidence_cache / "evidence.json").read_text(encoding="utf-8"))
    for ix, (sid, g) in enumerate(sorted(gt.items())):
        evidence = by_page[sid] if args.reuse_evidence else page_evidence(ROOT / "data/baigiai/images/test" / f"{sid}.png", g["loai_phieu"])
        for e in evidence:
            e["blank_candidate"] = e["coherent_strokes"] <= args.coherent_limit and e["residual_ink"] <= args.ink_limit
        by_page[sid] = evidence
        for i, c in enumerate(g["cau"]):
            rows.append({"sample_id": sid, "cell": i, "phieu": g["loai_phieu"],
                         "gt_blank": not equivalence_key(c.get("noi_dung") or ""),
                         "evidence_available": bool(evidence),
                         **(evidence[i] if evidence else {"blank_candidate": False})})
        if (ix + 1) % 100 == 0:
            print(f"blank evidence {ix + 1}/{len(gt)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "image_evidence.csv", index=False, encoding="utf-8-sig")
    (out / "evidence.json").write_text(json.dumps(by_page), encoding="utf-8")
    diagnostics = {"image_count": len(gt), "cells": len(frame),
                   "blank_candidates": int(frame.blank_candidate.sum()),
                   "correct_blank_candidates": int((frame.blank_candidate & frame.gt_blank).sum()),
                   "nonblank_mistaken_for_blank": int((frame.blank_candidate & ~frame.gt_blank).sum()),
                   "unavailable_layout_pages": sum(not e for e in by_page.values()),
                   "thresholds": {"coherent_limit": args.coherent_limit, "ink_limit": args.ink_limit},
                   "threshold_selection": "Exploratory thresholds; relaxed values were examined after seeing all-image diagnostics. Must validate on new data before enabling a hard skip.",
                   "note": "Exploratory image guard; evaluated after seeing v5 blank hallucinations. Not an independent test. Not enabled in the frozen v5 API run.",
                   "source_sha256": source_hash}
    fresh = ROOT / "results_baigiai_v5_full/predictions.jsonl"
    if fresh.exists():
        records = load_runs([f"fresh={fresh}"])["fresh"]
        before, after, changes = [], [], []
        for sid, record in sorted(records.items()):
            if record.get("error"):
                continue
            r = dict(record)
            r["ground_truth"] = (ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8")
            before.append(r)
            text, changed = apply_blank_evidence(r["prediction"], by_page[sid])
            after.append({**r, "prediction": text, "blank_guard_changed_cells": changed})
            changes += [{"sample_id": sid, "cell": i} for i in changed]
        (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in after), encoding="utf-8")
        diagnostics.update(fresh_success_pages=len(before), before=stats(pd.DataFrame(score_records(before, gt))),
                           after=stats(pd.DataFrame(score_records(after, gt))), changed_cells=changes)
    (out / "evaluation.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
