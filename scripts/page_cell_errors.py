"""Lỗi theo ô của một lượt chạy đọc theo trang (Gemma / Gemini qua phương pháp đề xuất) → errors_{dev,test}.csv, đầu vào
của scripts/bench_error_report.py (phân loại 8 nhóm lỗi, E22 của khóa luận).

python -X utf8 scripts/page_cell_errors.py --out results_ocr_bench/_gemini_3.1_errors \
    --pred results_1026_v8/v11_gemini-3.1-flash-lite_final/baigiai/predictions.jsonl \
    --pred results_1026_v8/v11_gemini-3.1-flash-lite_final/run1453/predictions.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scripts.report_ocr_bench import cell_errors  # noqa: E402
from src.structure import split_answers  # noqa: E402
from tools.colab import ocr_bench as ob  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, type=Path, help="predictions.jsonl (lặp được, gộp lại)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    pages = ob.load_pages(str(ROOT))
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    preds = {}
    for p in a.pred:
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            r = json.loads(line)
            if not r.get("error") and isinstance(r.get("prediction"), str):
                preds[r["sample_id"]] = r
    a.out.mkdir(parents=True, exist_ok=True)
    for sp in ("dev", "test"):
        rows, missing = [], 0
        for sid in splits[sp]:
            g = preds.get(sid)
            if g is None:
                missing += 1
                continue
            n_pred, n_gt = len(split_answers(g["prediction"])[0]), len(pages[sid]["cau"])
            for r in cell_errors(pages[sid], g["prediction"]):
                r.pop("_subs")
                r.update(sample_id=sid, de=sid.rsplit("_", 1)[0], n_pred=n_pred, n_gt=n_gt,
                         vung=pages[sid]["cau"][r["idx"]].get("vung") or "", finish=g.get("finish_reason"),
                         raw_len=len(g.get("raw_prediction") or ""))
                rows.append(r)
        with open(a.out / f"errors_{sp}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{sp}: {len(rows)} ô, {sum(r['edits'] for r in rows)} ký tự lỗi, thiếu dự đoán {missing} trang")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
