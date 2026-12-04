"""Chuẩn bị bộ ô để PHÂN XỬ "lỗi do nhãn hay do model": cắt ảnh từng ô, trộn nhãn + dự đoán thành
các phương án ẩn danh X1..Xn (người phân xử không biết đâu là nhãn), chia thành các lô.

  python scripts/adjudicate_prep.py results_baigiai_v2/cells_all.csv --runs 3.1v1 3.5v1 gemma_v1 --per-group 12 --batches 4

Ghi results_exp/adjudicate/: img/*.png, batch_<k>.json (cho người phân xử), _key.json (đáp án, KHÔNG đưa ra).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import edit  # noqa: E402
from src.blocks import detect_blocks  # noqa: E402
from src.metrics import equivalence_key  # noqa: E402

OUT = ROOT / "results_exp/adjudicate"
IMG = ROOT / "data/baigiai/images/test"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cells_csv")
    ap.add_argument("--runs", nargs=3, required=True, help="3 run: gemini A, gemini B, gemma")
    ap.add_argument("--per-group", type=int, default=12)
    ap.add_argument("--batches", type=int, default=4)
    a = ap.parse_args()
    r1, r2, rg = a.runs
    d = pd.read_csv(ROOT / a.cells_csv, keep_default_na=False)
    d = d[(d.kind == "matched") & d.run.isin(a.runs)].copy()
    d["cell"] = d["cell"].astype(float).astype(int)
    w = d.pivot_table(index=["sample_id", "cell"], columns="run", values="pred", aggfunc="first").dropna()
    meta = d.drop_duplicates(["sample_id", "cell"]).set_index(["sample_id", "cell"])[["gt", "unsure", "gt_empty", "phieu"]]
    w = w.join(meta)
    w = w[(w.unsure.astype(str) == "False") & (w.gt_empty.astype(str) == "False")]
    k = {c: w[c].map(equivalence_key) for c in a.runs}
    g = w["gt"].map(equivalence_key)
    dist = {c: [edit(x, y) for x, y in zip(g, k[c])] for c in a.runs}
    w = w.assign(d1=dist[r1], d2=dist[r2], dg=dist[rg],
                 d12=[edit(x, y) for x, y in zip(k[r1], k[r2])])
    rng = random.Random(7)
    groups = {
        "nghi_nhan": w[(w.d12 <= 1) & (w.d1 >= 3) & (w.d2 >= 3)],
        "kho_ca_ba": w[(w.d1 >= 3) & (w.d2 >= 3) & (w.dg >= 3) & (w.d12 > 1)],
        "loi_3.1": w[(w.d1 >= 2) & (w.d2 == 0)],
        "loi_gemma": w[(w.dg >= 5) & (w.d1 <= 1) & (w.d2 <= 1)],
    }
    items, key = [], {}
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    for gname, df in groups.items():
        idx = list(df.index)
        rng.shuffle(idx)
        print(f"{gname}: {len(df)} ô ứng viên → lấy {min(a.per_group, len(idx))}")
        for sid, cell in idx[: a.per_group]:
            row = w.loc[(sid, cell)]
            cid = f"{sid}_c{int(cell)}"
            boxes = detect_blocks(IMG / f"{sid}.png")
            im = Image.open(IMG / f"{sid}.png").convert("RGB")
            whole = len(boxes) <= int(cell)
            crop = im if whole else im.crop((0, boxes[int(cell)][0] - 8, im.width, boxes[int(cell)][1] + 8))
            if crop.width > 1800:
                crop = crop.resize((1800, round(crop.height * 1800 / crop.width)))
            crop.save(OUT / "img" / f"{cid}.png")
            cands = [("NHAN", row["gt"]), (r1, row[r1]), (r2, row[r2]), (rg, row[rg])]
            rng.shuffle(cands)
            labels = {f"X{i + 1}": src for i, (src, _) in enumerate(cands)}
            key[cid] = {"group": gname, "labels": labels, "phieu": row["phieu"]}
            items.append({"id": cid, "image": str(OUT / "img" / f"{cid}.png"),
                          "ghi_chu_anh": ("ẢNH CẢ TRANG — chỉ xét ô/khối thứ " + str(int(cell) + 1) + " từ trên xuống")
                          if whole else "ảnh đã cắt đúng ô cần xét",
                          "phieu": row["phieu"],
                          "phuong_an": {f"X{i + 1}": str(t) for i, (_, t) in enumerate(cands)}})
    rng.shuffle(items)
    for b in range(a.batches):
        (OUT / f"batch_{b + 1}.json").write_text(json.dumps(items[b::a.batches], ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    (OUT / "_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} ô → {a.batches} lô trong {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
