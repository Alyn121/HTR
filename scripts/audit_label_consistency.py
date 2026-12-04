"""Find duplicate-image label conflicts and unusual script flags for review."""
from __future__ import annotations

import itertools
import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import normalize_text


def label_for(sid):
    for split in ["train", "val"]:
        p = ROOT / f"data/_output_/Viet-OCR-labels/{split}/{sid}.txt"
        if p.exists():
            return p.read_text(encoding="utf-8"), split
    raise ValueError(sid)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_audit_general_20261015"
    images = pd.read_csv(out / "images.csv", dtype={"sample_id": str})
    labels = {sid: label_for(sid) for sid in images.sample_id}
    pairs = []
    for digest, group in images.groupby("sha256"):
        for a, b in itertools.combinations(group.sample_id, 2):
            ta, sa = labels[a]
            tb, sb = labels[b]
            na, nb = normalize_text(ta), normalize_text(tb)
            pairs.append({"image_sha256": digest, "sample_a": a, "sample_b": b,
                          "split_a": sa, "split_b": sb, "same_label_raw": ta == tb,
                          "same_label_normalized": na == nb, "edit_chars": Levenshtein.distance(na, nb),
                          "reference_a": ta, "reference_b": tb})
    pd.DataFrame(pairs).to_csv(out / "duplicate_label_pairs.csv", index=False, encoding="utf-8-sig")
    flagged = []
    for sid, (text, split) in labels.items():
        # Foreign scripts can be legitimate. This is not an automatic corruption rule.
        unusual = sorted({c for c in text if "CYRILLIC" in unicodedata.name(c, "") or c == "\ufffd"})
        if unusual:
            flagged.append({"sample_id": sid, "split": split, "characters": "".join(unusual),
                            "reason": "unusual_script_review", "label": text})
    pd.DataFrame(flagged).to_csv(out / "label_script_review.csv", index=False, encoding="utf-8-sig")
    report = {"duplicate_image_groups": int((images.groupby("sha256").size() > 1).sum()),
              "duplicate_pairs": len(pairs), "duplicate_pairs_different_normalized_labels": sum(not r["same_label_normalized"] for r in pairs),
              "duplicate_pairs_cross_train_val": sum(r["split_a"] != r["split_b"] for r in pairs),
              "unusual_script_label_pages": len(flagged),
              "interpretation": "Review cues, not automatic relabeling; exact-byte duplicates only."}
    (out / "label_consistency.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
