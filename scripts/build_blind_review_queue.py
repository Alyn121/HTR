"""Build the blind second-reading queue (no GT text, no model text in output).

Queue = cells listed in unusable_uncertainty.csv (Task 4)
      U ambiguous cells where >=2 of the 3 v4 models "differ at an uncertain span".

Selection-only use of predictions. Simplification: a model differs when
normalize_text(doan) is not a substring of normalize_text(prediction) for some
content `khong_chac` annotation (word-level overlap is not computed). Cells a
model did not produce (kind == "missing") are non-votes, not differences.
"""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import normalize_text  # noqa: E402

GT = ROOT / "data/baigiai_gt_v2/release/ground_truth.jsonl"
CSV = ROOT / "data/baigiai_gt_v2_1/unusable_uncertainty.csv"
PER_PAGE = ROOT / "results_gt_v2_benchmark_20261016/per_page.jsonl"
DL = ROOT / "data/baigiai_dl_v1"
OUT = ROOT / "data/baigiai_gt_v2_1/review_queue.json"
PAGE_DIR = "data/baigiai/images/test"
RUNS = ["v4/gemma-4-31b-it", "v4/gemini-3.1-flash-lite", "v4/gemini-3.5-flash-lite"]


def differs_at_span(cell, prediction):
    pred = normalize_text(prediction)
    return any(normalize_text(a["doan"]) not in pred
               for a in cell.get("khong_chac") or []
               if a.get("truong", "noi_dung") == "noi_dung" and normalize_text(a.get("doan") or ""))


def build_queue(gt_pages, unusable, predictions, crops, page_dir=PAGE_DIR):
    """predictions: {run: {sample_id: {cell: prediction}}} (absent = non-vote)."""
    chosen = set(unusable)
    for page in gt_pages:
        sid = Path(page["file"]).stem
        states = page.get("_gt_revision", {}).get("review_states", [])
        for i, cell in enumerate(page["cau"]):
            if i < len(states) and states[i] == "ambiguous":
                votes = [differs_at_span(cell, run[sid][i])
                         for run in predictions.values() if i in run.get(sid, {})]
                if sum(votes) >= 2:
                    chosen.add((sid, i))
    return [{"sample_id": s, "cell": c, "crop_path": crops.get((s, c)),
             "page_path": f"{page_dir}/{s}.png"} for s, c in sorted(chosen)]


def main():
    pages = [json.loads(l) for l in GT.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        unusable = {(r["sample_id"], int(r["cell"])) for r in csv.DictReader(f)}
    preds = {r: {} for r in RUNS}
    for line in PER_PAGE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["run"] in preds:
            preds[row["run"]][row["sample_id"]] = {
                c["cell"]: c["prediction"] for c in row["cells"] if c["kind"] != "missing"}
    crops = {}
    for name in ("train", "validation", "test_exploratory"):
        for line in (DL / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                crops[(r["sample_id"], r["cell"])] = f"data/baigiai_dl_v1/{r['image']}"
    queue = build_queue(pages, unusable, preds, crops)
    missing = sum(not (ROOT / q["crop_path"]).exists() if q["crop_path"] else True for q in queue)
    OUT.write_text(json.dumps(queue, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(queue)} items ({len(unusable)} from CSV) -> {OUT}; crop_path null/missing: {missing}")


if __name__ == "__main__":
    main()
