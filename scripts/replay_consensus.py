"""Leakage-free offline consensus on saved predictions, with explicit coverage.

No ground-truth alignment or content is used to select/merge candidates.
Historical model calls are not new API calls and retain their provenance.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, load_runs, score_records
from scripts.audit_all_errors import stats, bootstrap
from scripts.ensemble_runs import medoid
from src.postprocess import postprocess
from src.structure import split_answers, validate_structure


def choose(primary, candidates, expected):
    """Merge only when 3 candidates agree on slot count and question identity."""
    cells = [split_answers(p)[0] for p in candidates]
    if not expected or len(cells) < 3 or any(len(c) != expected for c in cells):
        return primary, "fallback_insufficient_structure_or_models"
    output = []
    for i in range(expected):
        choices = [c[i] for c in cells]
        heads = collections.Counter(h for h, _ in choices)
        if heads.most_common(1)[0][1] < 2:
            return primary, "fallback_question_disagreement"
        head = heads.most_common(1)[0][0]
        # All bodies used only from predictions; ties prioritize primary ordering.
        output.append(f"Câu {head}: {medoid([t for _, t in choices])}".rstrip())
    return "\n".join(output), "medoid_3models"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_consensus_20261015"
    out.mkdir(exist_ok=True)
    paths = {"31": ROOT / "results_baigiai/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl",
             "35": ROOT / "results_baigiai/raw/gemini-3.5-flash-lite+tiling_predictions.jsonl",
             "gemma": ROOT / "results_baigiai/raw/gemma-4-31b-it+tiling_predictions.jsonl"}
    runs = load_runs([f"{name}={p}" for name, p in paths.items()])
    metadata = pd.read_csv(ROOT / "data/baigiai/metadata.csv").set_index("sample_id").content_type.to_dict()
    layout = pd.read_csv(ROOT / "results_audit_20261015/images.csv").set_index("sample_id").crop_count.to_dict()
    records, primary_records = [], []
    for sid in sorted(runs["31"]):
        rr = runs["31"][sid]
        if rr.get("error"):
            continue
        candidates, components = [], []
        for name in ["31", "35", "gemma"]:
            r = runs[name].get(sid)
            if r and not r.get("error"):
                text = postprocess(r.get("prediction") or "", metadata[sid])
                text = validate_structure(text, layout[sid] or None).text
                candidates.append(text)
                components.append({"run": name, "model": r.get("model_name"),
                                   "prompt_tokens": r.get("prompt_tokens"), "output_tokens": r.get("output_tokens"),
                                   "latency_ms": r.get("latency_ms")})
        primary = candidates[0]
        text, strategy = choose(primary, candidates, layout[sid] or None)
        label = (ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8")
        records.append({"sample_id": sid, "model_name": "consensus_historical_v1", "prediction": text,
                        "ground_truth": label, "strategy": strategy, "components": components,
                        "error": None, "variant": "offline_consensus"})
        primary_records.append({"sample_id": sid, "prediction": primary, "ground_truth": label})
    (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    gt = load_gt()
    baseline = pd.DataFrame(score_records(primary_records, gt))
    merged = pd.DataFrame(score_records(records, gt))
    merged.to_csv(out / "cells.csv", index=False, encoding="utf-8-sig")
    report = {"pages": len(records), "baseline": stats(baseline), "consensus": stats(merged),
              "clean_cer_delta_95ci_percentage_points": bootstrap(baseline, merged, n=3000),
              "strategies": dict(collections.Counter(r["strategy"] for r in records)),
              "provenance": {name: {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for name, p in paths.items()},
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "interpretation": "Historical replay, not fresh inference; no label alignment in merge; costs/latency not zero and require component accounting."}
    (out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
