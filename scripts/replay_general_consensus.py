"""Replay conservative medoid voting for free-form OCR; labels only score it."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import normalize_text


def medoid_text(texts):
    keys = [normalize_text(t) for t in texts]
    costs = [sum(Levenshtein.distance(a, b) for b in keys) for a in keys]
    return texts[min(range(len(texts)), key=lambda i: costs[i])]


def main():
    out = ROOT / "results_consensus_general_20261015"
    out.mkdir(exist_ok=True)
    source = ROOT / "results_audit_general_20261015/pages.csv"
    pages = pd.read_csv(source, keep_default_na=False, dtype={"sample_id": str})
    image_hashes = pd.read_csv(ROOT / "results_audit_general_20261015/images.csv", dtype={"sample_id": str}).set_index("sample_id").sha256.to_dict()
    models = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemma-4-31b-it"]
    # Fix priorities before looking at any reference text.
    chosen = pages[(pages.status == "success") & pages.run.isin(models)]
    rows, paired = [], []
    for sid, group in chosen.groupby("sample_id"):
        by_model = {r["run"]: r for r in group.to_dict("records")}
        candidates = [by_model[m] for m in models if m in by_model]
        primary = candidates[0]["prediction"]
        prediction = medoid_text([c["prediction"] for c in candidates]) if len(candidates) == 3 else primary
        reference = candidates[0]["reference"]
        ref = normalize_text(reference)
        before = Levenshtein.distance(ref, normalize_text(primary))
        after = Levenshtein.distance(ref, normalize_text(prediction))
        rows.append({"sample_id": sid, "prediction": prediction, "reference": reference,
                     "source_models": [c["run"] for c in candidates],
                     "strategy": "medoid_3models" if len(candidates) == 3 else "first_available_fallback",
                     "before_edit_chars": before, "after_edit_chars": after, "reference_chars": len(ref)})
        if len(candidates) == 3:
            paired.append({"hash": image_hashes[sid], "before": before, "after": after, "ref": len(ref)})
    (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    # Resample duplicate photos as a cluster, rather than pretending identical
    # images with different IDs are statistically independent.
    a = pd.DataFrame(paired).groupby("hash")[["before", "after", "ref"]].sum().to_numpy()
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(3000):
        sampled = a[rng.integers(0, len(a), len(a))].sum(0)
        delta.append((sampled[1] - sampled[0]) / max(sampled[2], 1) * 100)
    report = {"covered_images_any_success_main_models": len(rows), "three_model_common_images": len(paired),
              "bootstrap_units": len(a), "resampling_unit": "exact_image_hash_cluster",
              "common_baseline_strict_cer_pct": float(a[:, 0].sum() / a[:, 2].sum() * 100),
              "common_consensus_strict_cer_pct": float(a[:, 1].sum() / a[:, 2].sum() * 100),
              "delta_95ci_percentage_points": np.quantile(delta, [.025, .975]).tolist(),
              "strategies": dict(collections.Counter(r["strategy"] for r in rows)),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "interpretation": "Offline historical replay; three fixed models, strict text medoid; no label-based selection. No independent test or cost-free inference claim."}
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
