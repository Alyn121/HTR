"""Fixed-snapshot ablations: layout, fresh OCR, image guard, consensus.

All transformations select predictions before the reference text is read.
The blank thresholds are exploratory, not approved deployment thresholds.
"""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, load_runs, score_records
from scripts.audit_all_errors import stats, bootstrap
from scripts.evaluate_pipeline_v5 import paired_interval
from src.blank_guard import apply_blank_evidence
from src.consensus import merge_answers
from src.metrics import normalize_text
from src.postprocess import postprocess
from src.structure import validate_structure


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default="results_baigiai_v5_full")
    ap.add_argument("--out", default="results_quality_variants_20261015")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    paths = {"fresh": ROOT / args.fresh / "predictions.jsonl",
             **{k: ROOT / f"results_baigiai/raw/{m}+tiling_predictions.jsonl" for k, m in
                [("v1_31", "gemini-3.1-flash-lite"), ("v1_35", "gemini-3.5-flash-lite"), ("gemma", "gemma-4-31b-it")]}}
    provenance = {}
    for name, path in paths.items():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            data = data[:data.rfind(b"\n") + 1]
        snapshot = out / f"input_{name}.jsonl"
        snapshot.write_bytes(data)
        provenance[name] = {"source": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(data).hexdigest()}
    runs = load_runs([f"{name}={out / f'input_{name}.jsonl'}" for name in paths])
    layout = pd.read_csv(ROOT / "results_audit_20261015/images.csv").set_index("sample_id")
    metadata = pd.read_csv(ROOT / "data/baigiai/metadata.csv").set_index("sample_id").content_type.to_dict()
    evidence_path = ROOT / "results_blank_guard_20261015/evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    guard_report = json.loads((evidence_path.parent / "evaluation.json").read_text(encoding="utf-8"))
    if guard_report["source_sha256"] != hashlib.sha256((ROOT / "src/blank_guard.py").read_bytes()).hexdigest():
        raise ValueError("Recompute image evidence before replay")
    for page in evidence.values():
        for e in page:
            e["blank_candidate"] = e["coherent_strokes"] <= 250 and e["residual_ink"] <= 500
    variants = {k: [] for k in ["v1_baseline", "v1_layout", "v1_consensus", "v5_fresh", "v5_blank_guard", "v5_consensus", "v5_guard_consensus"]}
    for sid, r in sorted(runs["fresh"].items()):
        if r.get("error") or runs["v1_31"].get(sid, {}).get("error", True):
            continue
        image = ROOT / "data/baigiai/images/test" / f"{sid}.png"
        if hashlib.sha256(image.read_bytes()).hexdigest() != layout.loc[sid, "sha256"]:
            raise ValueError(f"Stale layout: {sid}")
        expected = int(layout.loc[sid, "crop_count"]) or None
        originals = {}
        cleaned = {}
        for name, records in runs.items():
            row = records.get(sid)
            if row is None or row.get("error"):
                continue
            text = row.get("prediction") or ""
            if name != "fresh":
                text = postprocess(text, metadata[sid])
            originals[name] = text
            cleaned[name] = validate_structure(text, expected).text
        historical = [cleaned[k] for k in ["v1_31", "v1_35", "gemma"] if k in cleaned]
        other = [cleaned[k] for k in ["v1_31", "v1_35"] if k in cleaned]
        guarded, changed = apply_blank_evidence(cleaned["fresh"], evidence[sid])
        historical_text, _ = merge_answers(historical[0], historical, expected)
        voted, _ = merge_answers(cleaned["fresh"], [cleaned["fresh"], *other], expected)
        combined, _ = merge_answers(guarded, [guarded, *other], expected)
        # Apply guard last as well: other models cannot restore text in an
        # image-supported blank candidate after voting.
        combined, _ = apply_blank_evidence(combined, evidence[sid])
        selected = dict(zip(variants, [originals["v1_31"], cleaned["v1_31"], historical_text,
                                       originals["fresh"], guarded, voted, combined]))
        label = (ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8")
        for name, prediction in selected.items():
            variants[name].append({"sample_id": sid, "prediction": prediction, "ground_truth": label,
                                   "error": None, "variant": name})
    gt = load_gt()
    frames = {name: pd.DataFrame(score_records(records, gt)) for name, records in variants.items()}
    results, comparisons = [], []
    for name, records in variants.items():
        frame = frames[name]
        clean = frame[(frame.kind == "matched") & ~frame.unsure.astype(bool)]
        strict_edits = sum(Levenshtein.distance(normalize_text(r["ground_truth"]), normalize_text(r["prediction"])) for r in records)
        strict_chars = sum(len(normalize_text(r["ground_truth"])) for r in records)
        results.append({"variant": name, "pages": len(records), **stats(frame),
                        "whole_page_edit_chars": strict_edits, "whole_page_ref_chars": strict_chars,
                        "strict_page_cer_pct": strict_edits / max(strict_chars, 1) * 100,
                        "blank_filled_cells": int((clean.gt_empty.astype(bool) & ~clean.pred_empty.astype(bool)).sum())})
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    for before, after in [("v1_baseline", "v1_consensus"), ("v5_fresh", "v5_blank_guard"),
                          ("v5_fresh", "v5_guard_consensus"), ("v1_baseline", "v5_guard_consensus")]:
        comparisons.append({"before": before, "after": after,
                            "clean_delta_95ci_pp": bootstrap(frames[before], frames[after], n=3000),
                            "all_cell_delta_95ci_pp": paired_interval(frames[before], frames[after])})
    pd.DataFrame(results).to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    report = {"results": results, "comparisons": comparisons, "input_provenance": provenance,
              "whole_page_cer_definition": "Corpus CER across all evaluated pages and all labels, including question headers and uncertain labels. Unicode NFC, whitespace collapse, trim and lowercase; no formula equivalence conversion. Sum page edit distances / sum reference lengths. This is not case-sensitive or byte-exact CER.",
              "evaluated_ids": [r["sample_id"] for r in variants["v5_fresh"]],
              "guard_thresholds": {"coherent_limit": 250, "ink_limit": 500},
              "evidence_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
              "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                                ["scripts/evaluate_quality_variants.py", "src/consensus.py", "src/blank_guard.py", "src/structure.py"]},
              "interpretation": "Exploratory ablations on a common frozen successful subset, using historical calls and a post-hoc guard. No reference text used to choose output; thresholds examined on this dataset. Not independent validation or a complete fresh ensemble benchmark. For cascade inputs, v5_fresh may contain both 3.1 and 3.5; its consensus means three reads, not necessarily three distinct models. Inspect source model provenance."}
    (out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
