"""Chọn tham số lọc thành phần của bottom_handwriting_extent (kéo dài ô cuối phủ chữ dưới bảng) và đo trước/sau.

Nhãn dương: trang có câu "ngoai_khung" dưới bảng (bỏ trang nhãn ghi chữ ngoài khung chỉ ở lề phải), như
scripts/analyze_stage12_errors.py. Lưới tham số chỉ chấm trên train+dev; test chỉ chấm luật cũ (tắt lọc) và mặc định.
    python -X utf8 scripts/eval_margin_v9.py  -> docs/v8_walkthrough/layout_v9/margin.json
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DS = {"run1453": "data/baigiai_2026_10_26_run1453", "baigiai": "data/baigiai"}
OFF = (0.0, 0, 0)
DEFAULT = (90.0, 8, 60)   # chọn trên train+dev: recall như (90, 8, 25) nhưng ít báo nhầm hơn
GRID = [OFF, DEFAULT, (90.0, 8, 25), (60.0, 8, 25), (120.0, 8, 25), (90.0, 12, 60), (90.0, 5, 15)]


def one(task):
    sid, kind, img, sp = task
    sys.path.insert(0, str(ROOT))
    from src.blocks_flex import ALLOWED_BLOCKS, detect_blocks_flex
    from src.blocks_v8 import bottom_handwriting_extent
    cau = json.loads((ROOT / "data/gt_v3/final" / f"{sid}.json").read_text(encoding="utf-8"))["cau"]
    nk = [q for q in cau if q.get("vung") == "ngoai_khung"]
    notes = " ".join((q.get("ghi_chu") or "").lower() for q in nk)
    right_only = bool(nk) and "phải" in notes and not any(w in notes for w in ("dưới", "đáy", "cuối"))
    boxes = detect_blocks_flex(img)
    boxes = boxes if len(boxes) in ALLOWED_BLOCKS.get(kind, (2, 3, 5)) else []
    grid = GRID if sp != "test" else [OFF, DEFAULT]
    pred = {str(g): bottom_handwriting_extent(img, boxes, min_contrast=g[0], min_comp_h=g[1], min_comp_area=g[2])["has_ink"]
            for g in grid}
    return {"sid": sid, "split": sp, "y": bool(nk) and not right_only, "pred": pred}


def conf(rows, key):
    rows = [r for r in rows if key in r["pred"]]
    tp = sum(r["y"] and r["pred"][key] for r in rows); fn = sum(r["y"] and not r["pred"][key] for r in rows)
    fp = sum(r["pred"][key] and not r["y"] for r in rows)
    p, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"TP": tp, "FN": fn, "FP": fp, "TN": len(rows) - tp - fn - fp, "precision": round(p, 4), "recall": round(rc, 4),
            "f1": round(2 * p * rc / max(1e-9, p + rc), 4)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    split_of = {s: k for k, ids in splits.items() for s in ids}
    tasks, seen = [], set()
    for droot in DS.values():
        for r in csv.DictReader(open(ROOT / droot / "metadata.csv", encoding="utf-8-sig")):
            sid = r["sample_id"]
            img = ROOT / droot / "images/test" / f"{sid}.png"
            if sid in seen or sid not in split_of or not img.exists() or not (ROOT / "data/gt_v3/final" / f"{sid}.json").exists():
                continue
            seen.add(sid)
            tasks.append((sid, r["content_type"].removeprefix("phieu_"), img, split_of[sid]))
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, tasks, chunksize=8))
    td = [r for r in rows if r["split"] in ("train", "dev")]
    test = [r for r in rows if r["split"] == "test"]
    res = {"tham_so": "(min_contrast, min_comp_h, min_comp_area); (0, 0, 0) = luật cũ",
           "train_dev": {str(g): conf(td, str(g)) for g in GRID},
           "test": {str(g): conf(test, str(g)) for g in (OFF, DEFAULT)}}
    out = ROOT / "docs/v8_walkthrough/layout_v9/margin.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for part in ("train_dev", "test"):
        for k, v in res[part].items():
            print(part, k, v)


if __name__ == "__main__":
    main()
