"""Compare fresh v5 predictions to historical baselines on identical IDs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, load_runs, score_records
from scripts.audit_all_errors import stats, edits, MATH
from src.metrics import normalize_text, equivalence_key
from src.metric_checks import equivalence_key_tex_boundary
from src.postprocess import postprocess


def paired_interval(before, after):
    # Include missing/extra cells; sample whole pages to preserve correlations.
    def vector(d):
        return d.groupby("sample_id")[["dist", "len"]].sum()
    a, b = vector(before), vector(after)
    ids = sorted(set(a.index) & set(b.index))
    aa, bb = a.loc[ids].to_numpy(), b.loc[ids].to_numpy()
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(3000):
        ii = rng.integers(0, len(ids), len(ids))
        x, y = aa[ii].sum(axis=0), bb[ii].sum(axis=0)
        delta.append((y[0] / max(y[1], 1) - x[0] / max(x[1], 1)) * 100)
    return np.quantile(delta, [.025, .975]).tolist()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results_baigiai_v5")
    args = ap.parse_args()
    out = ROOT / args.run
    gt = load_gt()
    specs = {"v5": out / "predictions.jsonl",
             "v1_31": ROOT / "results_baigiai/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl",
             "v2_31": ROOT / "results_baigiai_v2/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl",
             "v4_31": ROOT / "results_baigiai_v4/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl"}
    runs = load_runs([f"{k}={p}" for k, p in specs.items()])
    v5 = runs["v5"]
    history = [json.loads(s) for s in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    receipts = [a for r in history for a in r.get("attempt_receipts", [])]
    ids = {s for s, r in v5.items() if s in gt and not r.get("error")}
    if not ids:
        print("No successful v5 predictions yet.")
        return
    summary, allcells, comparisons = [], [], []
    clean_edits, clean_confusions = Counter(), Counter()
    def score(name, chosen):
        records = []
        for sid in sorted(chosen):
            r = dict(runs[name][sid])
            r["ground_truth"] = (ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8")
            if name != "v5":
                r["prediction"] = postprocess(r.get("prediction") or "", "phieu_" + gt[sid]["loai_phieu"])
            records.append(r)
        df = pd.DataFrame(score_records(records, gt))
        clean = df[(df.kind == "matched") & ~df.unsure.astype(bool)]
        tex_refs = [equivalence_key_tex_boundary(str(t or "")) for t in clean["gt"]]
        tex_preds = [equivalence_key_tex_boundary(str(t or "")) for t in clean.pred]
        tex_cer = sum(Levenshtein.distance(a, b) for a, b in zip(tex_refs, tex_preds)) / max(sum(map(len, tex_refs)), 1) * 100
        strict_dist = sum(Levenshtein.distance(normalize_text(r["ground_truth"]), normalize_text(r["prediction"])) for r in records)
        strict_ref = sum(len(normalize_text(r["ground_truth"])) for r in records)
        return df, {"run": name, "pages": len(records), "strict_page_cer_pct": strict_dist / max(strict_ref, 1) * 100,
                    "tex_boundary_clean_cer_pct": tex_cer,
                    **stats(df)}
    frame, s = score("v5", ids)
    summary.append(s)
    for row in frame.to_dict("records"):
        counts, pairs = edits(equivalence_key(str(row.get("gt") or "")), equivalence_key(str(row.get("pred") or "")))
        if row["kind"] == "matched" and not row.get("unsure"):
            clean_edits.update(counts)
            clean_confusions.update(pairs)
        flags = []
        if row["kind"] != "matched":
            flags.append(row["kind"])
        else:
            if not row["head_ok"]:
                flags.append("wrong_question_number")
            if row["gt_empty"] and not row["pred_empty"]:
                flags.append("blank_filled")
            if not row["gt_empty"] and row["pred_empty"]:
                flags.append("content_omitted")
            if row["dist"]:
                flags.append("content_error")
                if equivalence_key_tex_boundary(str(row.get("gt") or "")) == equivalence_key_tex_boundary(str(row.get("pred") or "")):
                    flags.append("tex_spacing_only_review")
        if row.get("unsure"):
            flags.append("uncertain_label")
        if MATH.search(str(row.get("gt") or "")):
            flags.append("contains_math")
        if "cell" in row and pd.notna(row["cell"]):
            annotation = gt[row["sample_id"]]["cau"][int(row["cell"])]
            if annotation.get("gach_xoa"):
                flags.append("crossout_present_in_label")
        allcells.append({**row, "flags": "|".join(flags), **{f"edit_{k}": v for k, v in counts.items()}})
    for name in specs:
        if name == "v5":
            continue
        common = {s for s in ids if s in runs[name] and not runs[name][s].get("error")}
        if not common:
            continue
        a, sa = score(name, common)
        b, sb = score("v5", common)
        summary += [{**sa, "comparison": name + "_paired"}, {**sb, "comparison": name + "_paired"}]
        comparisons.append({"baseline": name, "pages": len(common), "before": sa, "after": sb,
                            "cer_all_delta_95ci_percentage_points": paired_interval(a, b)})
    pd.DataFrame(summary).to_csv(out / "evaluation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(allcells).to_csv(out / "cells.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(allcells).query("dist > 0").sort_values("dist", ascending=False).to_csv(out / "remaining_errors.csv", index=False, encoding="utf-8-sig")
    classified = pd.DataFrame(allcells)
    categories = Counter(f for row in allcells for f in row["flags"].split("|") if f)
    pd.DataFrame([{"category": k, "cells": n} for k, n in categories.most_common()]).to_csv(out / "error_categories.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"reference": a, "prediction": b, "operation": op, "count": n}
                  for (a, b, op), n in clean_confusions.most_common()]).to_csv(out / "clean_confusions.csv", index=False, encoding="utf-8-sig")
    slices = []
    matched = classified[classified.kind == "matched"].copy()
    matched["crossout_context"] = matched["flags"].str.contains("crossout_present_in_label")
    matched["math_context"] = matched["flags"].str.contains("contains_math")
    for dimension in ["phieu", "unsure", "crossout_context", "math_context"]:
        for value, group in matched.groupby(dimension):
            slices.append({"dimension": dimension, "value": value, "cells": len(group),
                           "error_cells": int((group.dist > 0).sum()), "edit_chars": int(group.dist.sum()),
                           "ref_chars": int(group.len.sum()), "cer_pct": group.dist.sum() / max(group.len.sum(), 1) * 100})
    pd.DataFrame(slices).to_csv(out / "error_slices.csv", index=False, encoding="utf-8-sig")
    report = {"expected_dataset": len(gt), "successful_pages": len(ids),
              "evaluation_source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in ["scripts/evaluate_pipeline_v5.py", "scripts/eval_preds.py", "scripts/audit_all_errors.py", "src/metrics.py", "src/metric_checks.py", "src/postprocess.py"]},
              "evaluated_ids": sorted(ids),
              "error_categories": dict(categories), "clean_edit_categories": dict(clean_edits),
              "failed_pages": sum(bool(r.get("error")) for r in v5.values()),
              "not_recorded": len(set(gt) - set(v5)), "comparisons": comparisons,
              "latency_p50_s": float(np.median([v5[s].get("latency_ms", 0) for s in ids]) / 1000),
              "wall_p50_s": float(np.median([v5[s].get("wall_ms", 0) for s in ids]) / 1000),
              "latency_p95_s": float(np.quantile([v5[s].get("latency_ms", 0) for s in ids], .95) / 1000),
              "wall_p95_s": float(np.quantile([v5[s].get("wall_ms", 0) for s in ids], .95) / 1000),
              "prompt_tokens_success_records": sum(v5[s].get("prompt_tokens", 0) for s in ids),
              "output_tokens_success_records": sum(v5[s].get("output_tokens", 0) for s in ids),
              "recorded_attempts_all_history": len(receipts),
              "attempt_status_counts": pd.Series([str(a.get("status") or a.get("error_type") or "unknown") for a in receipts]).value_counts().to_dict(),
              "known_prompt_tokens_all_history": sum(a.get("prompt_tokens", 0) for a in receipts),
              "known_output_tokens_all_history": sum(a.get("output_tokens", 0) for a in receipts),
              "attempts_without_usage": sum("prompt_tokens" not in a for a in receipts),
              "flags": pd.Series([f for s in ids for f in v5[s].get("structure_flags", [])], dtype=object).value_counts().to_dict(),
              "note": "Historical baseline versus new run; paired exploratory comparison, not isolated causal ablation or unseen test."}
    (out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in report.items() if k not in ["comparisons", "evaluated_ids"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
