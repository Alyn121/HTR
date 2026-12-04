"""Huấn luyện & Đánh giá Cổng Đặc trưng Hình thái học + Thành phần Liên thông v2 (Stage 2: cell_flags_v2).

So sánh trực tiếp 25 đặc trưng gốc (src/cell_flags.py) vs 29 đặc trưng mới (src/cell_flags_v2.py, có thêm
cc_strike_count, strike_span_width_ratio, double_line_strike) trên nhãn chuẩn gt_v3.
Lưu mô hình đã huấn luyện ra `src/cell_flags_v2_model.json` để Pipeline v8 sử dụng trực tiếp.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cell_flags import fit_length, fit_logreg, predict_logreg
from src.cell_flags_v2 import extract_cell_features_v2, save_v2_models
from src.metrics import normalize_text


def clean_char_len(text: str) -> int:
    return len(normalize_text(text or "").replace(" ", ""))


def collect_cells_from_gt_v3() -> list[dict]:
    """Thu thập toàn bộ các ô có ảnh crop từ:
    1) data/baigiai_dl_v1/images (bộ 721 trang)
    2) results_1026_v7/gemini-3.1-flash-lite/blocks (bộ 1453 trang đã tách ô bằng blocks_flex)
    Chỉ giữ những trang mà số lượng ảnh crop khớp 100% với số câu trong khung của data/gt_v3/final.
    """
    splits_data = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    sid_to_split = {sid: sp for sp, sids in splits_data.items() for sid in sids}

    dl_dir = ROOT / "data/baigiai_dl_v1"
    blocks_1026_dir = ROOT / "results_1026_v7/gemini-3.1-flash-lite/blocks"
    gt_dir = ROOT / "data/gt_v3/final"

    # Map sample_id -> list[Path] từ baigiai_dl_v1
    dl_crops: dict[str, list[Path]] = {}
    for sp in ("train", "validation", "test_exploratory"):
        jl = dl_dir / f"{sp}.jsonl"
        if not jl.exists():
            continue
        for line in jl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = r["sample_id"]
            dl_crops.setdefault(sid, []).append(dl_dir / r["image"])

    cells: list[dict] = []
    for gt_path in sorted(gt_dir.glob("*.json")):
        sid = gt_path.stem
        sp = sid_to_split.get(sid)
        if not sp:
            continue
        page = json.loads(gt_path.read_text(encoding="utf-8"))
        cau_list = page.get("cau") or []
        in_frame = [c for c in cau_list if c.get("vung", "trong_khung") != "ngoai_khung"]

        crop_paths: list[Path] = []
        if sid in dl_crops and len(dl_crops[sid]) == len(in_frame):
            crop_paths = dl_crops[sid]
        elif (blocks_1026_dir / sid).is_dir():
            cand = sorted((blocks_1026_dir / sid).glob("b*.png"))
            if len(cand) == len(in_frame):
                crop_paths = cand

        if not crop_paths:
            continue

        for idx, (c, cp) in enumerate(zip(in_frame, crop_paths)):
            if not cp.exists():
                continue
            cells.append(
                {
                    "id": f"{sid}_c{idx}",
                    "sample_id": sid,
                    "cell_idx": idx,
                    "split": sp,
                    "image_path": str(cp),
                    "noi_dung": c.get("noi_dung") or "",
                    "has_crossout": bool(c.get("gach_xoa")),
                    "gach_xoa": c.get("gach_xoa") or [],
                }
            )
    return cells


def compute_or_load_features(cells: list[dict], cache_path: Path, refresh: bool = False):
    if cache_path.exists() and not refresh:
        data = np.load(cache_path, allow_pickle=True)
        cached_ids = {str(k): i for i, k in enumerate(data["ids"])}
        if all(c["id"] in cached_ids for c in cells):
            ix = [cached_ids[c["id"]] for c in cells]
            return data["x"][ix], data["ink"][ix], data["cc"][ix]

    xs, inks, ccs = [], [], []
    for i, c in enumerate(cells):
        with Image.open(c["image_path"]) as im:
            f29, info = extract_cell_features_v2(im)
            xs.append(f29)
            inks.append(info["ink_pixels"])
            ccs.append(info["cc_strike_count"])
        if (i + 1) % 500 == 0:
            print(f"[Stage 2 Features] {i + 1}/{len(cells)} cells processed...", flush=True)

    x_arr = np.asarray(xs, dtype=np.float32)
    ink_arr = np.asarray(inks, dtype=np.int32)
    cc_arr = np.asarray(ccs, dtype=np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        ids=np.asarray([c["id"] for c in cells]),
        x=x_arr,
        ink=ink_arr,
        cc=cc_arr,
    )
    return x_arr, ink_arr, cc_arr


def eval_pr(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = probs >= threshold
    tp = int((y_true & pred).sum())
    fp = int((~y_true & pred).sum())
    fn = int((y_true & ~pred).sum())
    rec = tp / max(int(y_true.sum()), 1)
    prec = tp / max(int(pred.sum()), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    # Average precision
    order = np.argsort(-probs)
    hits = y_true[order]
    cum_prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    ap = float((cum_prec * hits).sum() / max(int(hits.sum()), 1))
    return {
        "total_cells": int(len(y_true)),
        "positives": int(y_true.sum()),
        "flagged": int(pred.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "ap": round(ap, 4),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--model-out", default="src/cell_flags_v2_model.json")
    args = ap.parse_args()

    cells = collect_cells_from_gt_v3()
    print(f"Collected {len(cells)} aligned in-frame cells across gt_v3 splits.", flush=True)
    cache_path = ROOT / "results_cell_flags_20261024" / "cell_flags_v2_gtv3_cache.npz"
    x29, inks, ccs = compute_or_load_features(cells, cache_path, refresh=args.refresh)

    splits = np.asarray([c["split"] for c in cells])
    y = np.asarray([c["has_crossout"] for c in cells], dtype=bool)
    char_lens = np.asarray([clean_char_len(c["noi_dung"]) for c in cells], dtype=np.int32)

    tr_mask = splits == "train"
    dv_mask = splits == "dev"
    te_mask = splits == "test"

    # Huấn luyện v1 (25 đặc trưng đầu) vs v2 (29 đặc trưng đầy đủ) trên tập train
    model_v1 = fit_logreg(x29[tr_mask, :25], y[tr_mask].astype(np.float32))
    model_v2 = fit_logreg(x29[tr_mask], y[tr_mask].astype(np.float32))

    # Chọn ngưỡng tối ưu F1 (ưu tiên recall >= 0.78) trên dev
    p_dev_v1 = predict_logreg(model_v1, x29[dv_mask, :25])
    p_dev_v2 = predict_logreg(model_v2, x29[dv_mask])

    best_th = 0.53
    best_f1 = -1.0
    for th in np.linspace(0.40, 0.70, 31):
        stats = eval_pr(y[dv_mask], p_dev_v2, float(th))
        if stats["recall"] >= 0.75 and stats["f1"] > best_f1:
            best_f1 = stats["f1"]
            best_th = round(float(th), 3)

    # Huấn luyện mô hình độ dài kỳ vọng từ lượng mực (chỉ trên các ô sạch không có gạch xóa ở tập train)
    clean_nonblank_tr = tr_mask & (~y) & (char_lens > 0) & (inks > 20)
    len_model = fit_length(inks[clean_nonblank_tr], char_lens[clean_nonblank_tr], q=(0.02, 0.98))

    save_v2_models(ROOT / args.model_out, model_v2, len_model, threshold=best_th)

    report = {
        "threshold_selected_on_dev": best_th,
        "length_model": len_model,
        "dev_v1_25feat": eval_pr(y[dv_mask], p_dev_v1, best_th),
        "dev_v2_29feat": eval_pr(y[dv_mask], p_dev_v2, best_th),
        "test_v1_25feat": eval_pr(y[te_mask], predict_logreg(model_v1, x29[te_mask, :25]), best_th),
        "test_v2_29feat": eval_pr(y[te_mask], predict_logreg(model_v2, x29[te_mask]), best_th),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

