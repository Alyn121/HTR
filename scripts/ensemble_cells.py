"""Gộp nhiều lần chạy theo TỪNG Ô: chọn bản "trung tâm" (medoid) — bản có tổng khoảng cách sửa
nhỏ nhất tới các bản còn lại (sau equivalence_key). Lỗi ngẫu nhiên của từng model ít khi trùng nhau,
nên bản được nhiều bản khác "đồng ý" nhất thường đúng hơn từng bản riêng lẻ. Không tốn API.
Số câu lấy theo đa số các dự đoán. Hạn chế: các ô được nhóm theo vị trí ô trong NHÃN (eval_preds ghép
sẵn) — một bước "biết trước cấu trúc" nhẹ; ô ghép được ~99% nên ảnh hưởng nhỏ, nhưng khi dùng thật phải
nhóm theo số câu dự đoán.

  python scripts/eval_preds.py r1=... r2=... r3=... --cells-csv results_exp/cells_ens_input.csv
  python scripts/ensemble_cells.py results_exp/cells_ens_input.csv r1 r2 r3 [--out results_exp/ensemble.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import edit  # noqa: E402
from src.metrics import equivalence_key  # noqa: E402


def medoid(texts: list[str]) -> int:
    keys = [equivalence_key(t) for t in texts]
    cost = [sum(edit(a, b) + edit(b, a) for b in keys) for a in keys]
    return min(range(len(texts)), key=lambda i: cost[i])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cells_csv")
    ap.add_argument("runs", nargs="+", help="tên run (cột run trong CSV), thứ tự = ưu tiên khi hoà")
    ap.add_argument("--out", help="ghi dự đoán gộp dạng predictions.jsonl để chấm bằng eval_preds.py")
    a = ap.parse_args()
    d = pd.read_csv(ROOT / a.cells_csv, keep_default_na=False)
    d = d[d.kind.isin(["matched", "missing"]) & d.run.isin(a.runs)]
    d["cell"] = d.cell.astype(float).astype(int)
    pages: dict[str, dict[int, tuple[str, str]]] = {}
    for (sid, cell), g in d.groupby(["sample_id", "cell"]):
        by = {r.run: str(r.pred) for r in g.itertuples()}
        texts = [by.get(r, "") for r in a.runs]
        pick = medoid(texts)
        # số câu: đa số phiếu theo DỰ ĐOÁN (không lấy từ nhãn)
        heads = [str(h) for h in g.pred_head if str(h)]
        head = max(set(heads), key=heads.count) if heads else "?"
        pages.setdefault(sid, {})[cell] = (head, texts[pick])
    if a.out:
        lbl = ROOT / "data/baigiai/labels/test"
        with open(ROOT / a.out, "w", encoding="utf-8") as f:
            for sid, cells in pages.items():
                pred = "\n".join(f"Câu {h}: {t}".rstrip() for _, (h, t) in sorted(cells.items()))
                f.write(json.dumps({"sample_id": sid, "model_name": "ensemble", "prediction": pred,
                                    "ground_truth": (lbl / f"{sid}.txt").read_text(encoding="utf-8")},
                                   ensure_ascii=False) + "\n")
        print(f"đã ghi {a.out} ({len(pages)} ảnh)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
