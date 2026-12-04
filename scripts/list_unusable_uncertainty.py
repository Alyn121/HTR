"""List GT v2 uncertainty annotations the multi-reference scorer cannot use.

Reuses evaluate_gt_v2.uncertainty_segments (single source of the rules).
"""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_gt_v2 import uncertainty_segments

GT = ROOT / "data/baigiai_gt_v2/release/ground_truth.jsonl"
OUT = ROOT / "data/baigiai_gt_v2_1/unusable_uncertainty.csv"


def main():
    rows = []
    for line in GT.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        page = json.loads(line)
        sid = Path(page["file"]).stem
        for i, cell in enumerate(page["cau"]):
            skipped = []
            uncertainty_segments(cell, skipped)
            rows += [(sid, i, item["doan"], reason) for item, reason in skipped]
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "cell", "doan", "ly_do_bo_qua"])
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
