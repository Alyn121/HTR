"""Reconcile saved v4 CER with current whole-page evaluation; no API calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_runs
from src.metrics import normalize_text
from src.postprocess import postprocess


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_cer_reconciliation_20261015"
    out.mkdir(exist_ok=True)
    models = ["gemini-3.1-flash-lite", "gemma-4-31b-it", "gemini-3.5-flash-lite"]
    paths = {f"v4/{m}": ROOT / f"results_baigiai_v4/raw/{m}+tiling_predictions.jsonl" for m in models}
    paths.update(v1_31=ROOT / "results_baigiai/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl",
                 v5_31=ROOT / "results_baigiai_v5_full/predictions.jsonl",
                 v5_guard_consensus=ROOT / "results_quality_cascade_20261015/v5_guard_consensus.jsonl")
    runs = load_runs([f"{name}={path}" for name, path in paths.items()])
    ids = {name: {sid for sid, r in rows.items() if not r.get("error")} for name, rows in runs.items()}
    metadata = pd.read_csv(ROOT / "data/baigiai/metadata.csv").set_index("sample_id").content_type.to_dict()
    labels = {sid: (ROOT / f"data/baigiai/labels/test/{sid}.txt").read_text(encoding="utf-8") for sid in metadata}
    def score(name, chosen, mode):
        edit_chars = ref_chars = 0
        for sid in sorted(chosen):
            r = runs[name][sid]
            ref = r["ground_truth"] if mode == "raw_saved_labels" else labels[sid]
            pred = r.get("prediction") or ""
            if mode == "postprocess_current_labels" and (name.startswith("v4/") or name == "v1_31"):
                pred = postprocess(pred, metadata[sid])
            a, b = normalize_text(ref), normalize_text(pred)
            edit_chars += Levenshtein.distance(a, b)
            ref_chars += len(a)
        return {"pages": len(chosen), "reference_chars": ref_chars,
                "edit_chars": edit_chars, "whole_page_cer_pct": 100 * edit_chars / ref_chars}
    saved = pd.read_csv(ROOT / "results_baigiai_v4/reports/summary.csv").set_index("model")
    bridge = []
    for name in runs:
        for mode in ["raw_saved_labels", "raw_current_labels", "postprocess_current_labels"]:
            bridge.append({"run": name, "mode": mode, **score(name, ids[name], mode)})
    pd.DataFrame(bridge).to_csv(out / "normalization_bridge.csv", index=False, encoding="utf-8-sig")
    old = [{"run": f"v4/{m}", "pages": len(ids[f"v4/{m}"]),
            "saved_report_cer_pct": float(saved.loc[m + "+tiling", "cer_corpus"]) * 100,
            **score(f"v4/{m}", ids[f"v4/{m}"], "postprocess_current_labels")} for m in models]
    chosen = ids["v4/gemini-3.1-flash-lite"] & ids["v5_31"] & ids["v5_guard_consensus"]
    paired = [{"run": name, **score(name, chosen, "postprocess_current_labels")} for name in
              ["v4/gemini-3.1-flash-lite", "v1_31", "v5_31", "v5_guard_consensus"]]
    pd.DataFrame(old).to_csv(out / "v4_saved_report_reproduced.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired).to_csv(out / "paired_594.csv", index=False, encoding="utf-8-sig")
    report = {"saved_v4_report": old, "paired_latest_31": paired, "paired_ids": sorted(chosen),
              "normalization": "NFC, lowercase, collapse whitespace; no equivalence conversion; whole page including headers and all uncertain labels",
              "aggregation": "Sum page edit distances / sum reference lengths; not mean page CER",
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(__file__), ROOT / "src/metrics.py", ROOT / "src/postprocess.py"]},
              "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}}
    (out / "reconciliation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(old).round(4).to_string(index=False))
    print(pd.DataFrame(paired).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
