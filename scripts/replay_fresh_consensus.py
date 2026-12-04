"""Combine a frozen v5 snapshot with two historical reads, then score.

This is a mixed historical/fresh replay, not a fresh three-model benchmark.
Reference text is read only after selecting the prediction.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, load_runs, score_records
from scripts.audit_all_errors import stats, bootstrap
from scripts.evaluate_pipeline_v5 import paired_interval
from src.consensus import merge_answers
from src.postprocess import postprocess
from src.structure import validate_structure


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default="results_baigiai_v5_full")
    ap.add_argument("--out", default="results_fresh_consensus_20261015")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    paths = {"v5": ROOT / args.fresh / "predictions.jsonl",
             "v1_31": ROOT / "results_baigiai/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl",
             "v1_35": ROOT / "results_baigiai/raw/gemini-3.5-flash-lite+tiling_predictions.jsonl"}
    # Snapshot each input once so concurrent API appends cannot change this replay.
    provenance = {}
    for name, path in paths.items():
        payload = path.read_bytes()
        # Ignore only an incomplete final line from a concurrent writer.
        if payload and not payload.endswith(b"\n"):
            payload = payload[:payload.rfind(b"\n") + 1]
        snapshot = out / f"input_{name}.jsonl"
        snapshot.write_bytes(payload)
        provenance[name] = {"source": str(path.relative_to(ROOT)),
                            "snapshot": str(snapshot.relative_to(ROOT)),
                            "sha256": hashlib.sha256(payload).hexdigest()}
    runs = load_runs([f"{name}={ROOT / p['snapshot']}" for name, p in provenance.items()])
    images = pd.read_csv(ROOT / "results_audit_20261015/images.csv").set_index("sample_id")
    metadata = pd.read_csv(ROOT / "data/baigiai/metadata.csv").set_index("sample_id").content_type.to_dict()
    merged, fresh, baseline, changed = [], [], [], []
    for sid, row in sorted(runs["v5"].items()):
        if row.get("error"):
            continue
        im_path = ROOT / "data/baigiai/images/test" / f"{sid}.png"
        if hashlib.sha256(im_path.read_bytes()).hexdigest() != images.loc[sid, "sha256"]:
            raise ValueError(f"Layout audit image changed: {sid}")
        expected = int(images.loc[sid, "crop_count"]) or None
        candidates, components = [], []
        for name, records in runs.items():
            r = records.get(sid)
            if r is None or r.get("error"):
                continue
            text = r.get("prediction") or ""
            if name != "v5":
                text = postprocess(text, metadata[sid])
            text = validate_structure(text, expected).text
            candidates.append(text)
            components.append({"run": name, "sample_id": sid})
        prediction, strategy = merge_answers(candidates[0], candidates, expected)
        # Labels begin here: none of the code above reads the reference.
        label = (ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8")
        common = {"sample_id": sid, "ground_truth": label, "error": None}
        merged.append({**common, "prediction": prediction, "strategy": strategy, "components": components})
        fresh.append({**common, "prediction": candidates[0]})
        b = runs["v1_31"].get(sid)
        if b and not b.get("error"):
            baseline.append({**common, "prediction": postprocess(b.get("prediction") or "", metadata[sid])})
        if prediction != candidates[0]:
            changed.append(sid)
    (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8")
    gt = load_gt()
    a, b, c = [pd.DataFrame(score_records(records, gt)) for records in [baseline, fresh, merged]]
    c.to_csv(out / "cells.csv", index=False, encoding="utf-8-sig")
    report = {"successful_fresh_pages": len(fresh), "historical_baseline_pages": len(baseline),
              "baseline": stats(a), "fresh": stats(b), "consensus": stats(c),
              "clean_delta_vs_fresh_95ci_pp": bootstrap(b, c, n=3000),
              "all_cell_delta_vs_fresh_95ci_pp": paired_interval(b, c),
              "strategies": dict(Counter(r["strategy"] for r in merged)),
              "changed_pages": changed, "provenance": provenance,
              "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                                for p in ["scripts/replay_fresh_consensus.py", "src/consensus.py", "src/structure.py", "src/metrics.py"]},
              "note": "Exploratory mixed replay using fresh v5 and historical v1 3.1/3.5. Correlated reads, observed evaluation set; not independent testing or three fresh calls. Reference labels never select predictions."}
    (out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ["provenance", "changed_pages", "source_sha256"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
