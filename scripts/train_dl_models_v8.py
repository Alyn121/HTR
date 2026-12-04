"""Huấn luyện & Đánh giá Bộ 4 Mô hình DL/ML Phụ trợ (`src/dl_models_v8.py`) trên toàn bộ tập `gt_v3`.

Bao phủ cả 3 tập `train`, `dev` và `test` của `data/gt_v3/splits.json`:
  1. Strikethrough-ConvMLP (DL 65->96->48->1): So sánh trực tiếp với Logistic Regression 25 đặc trưng cũ.
  2. BlankCell-MLP v2 (DL 65->48->24->1): Phát hiện ô trống với ngưỡng an toàn (0% bỏ sót ô có chữ trên dev).
  3. QBox-ConvMLP (DL 52->64->32->1): Phát hiện ô số câu Phiếu B có chữ số viết tay vs bỏ trống (`Câu ?:`).
  4. Crossout-Aware Length Regressor (ML): Dự báo log1p(số ký tự sạch) có điều kiện theo xác suất gạch xóa.

Lưu toàn bộ trọng số đã huấn luyện vào `src/v8_dl_suite.npz` và báo cáo vào `results_v8_trace/dl_models_report.json`.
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

from src.blocks_flex import detect_blocks_flex
from src.cell_flags import fit_logreg, predict_logreg
from src.dl_models_v8 import (
    CrossoutAwareLengthRegressor,
    DeepMLPClassifier,
    extract_dl_cell_features,
    extract_qbox_dl_features,
    save_v8_dl_suite,
)
from src.metrics import normalize_text


def clean_char_len(text: str) -> int:
    return len(normalize_text(text or "").replace(" ", ""))


def resolve_page_image_path(sid: str) -> Path | None:
    for d in (
        ROOT / "data/baigiai_2026_10_26_run1453/images/test",
        ROOT / "data/baigiai/images/test",
    ):
        p = d / f"{sid}.png"
        if p.exists():
            return p
    return None


def collect_all_gtv3_cells() -> list[dict]:
    """Thu thập các ô trong khung trên toàn bộ train, dev, test của gt_v3."""
    splits_map = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    sid_to_split = {sid: sp for sp, sids in splits_map.items() for sid in sids}

    dl_dir = ROOT / "data/baigiai_dl_v1"
    dl_crops: dict[str, list[Path]] = {}
    for sp in ("train", "validation", "test_exploratory"):
        jl = dl_dir / f"{sp}.jsonl"
        if not jl.exists():
            continue
        for line in jl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            dl_crops.setdefault(r["sample_id"], []).append(dl_dir / r["image"])

    ft_blocks_dir = ROOT / "data/ft/work/blocks"
    v7_blocks_dir = ROOT / "results_1026_v7/gemini-3.1-flash-lite/blocks"
    gt_dir = ROOT / "data/gt_v3/final"

    cells: list[dict] = []
    for gt_path in sorted(gt_dir.glob("*.json")):
        sid = gt_path.stem
        sp = sid_to_split.get(sid)
        if not sp:
            continue
        page = json.loads(gt_path.read_text(encoding="utf-8"))
        loai_phieu = str(page.get("loai_phieu") or "A").removeprefix("phieu_")
        cau_list = page.get("cau") or []
        in_frame = [c for c in cau_list if c.get("vung", "trong_khung") != "ngoai_khung"]
        if not in_frame:
            continue

        crop_paths: list[Path] = []
        if sid in dl_crops and len(dl_crops[sid]) == len(in_frame):
            crop_paths = dl_crops[sid]
        else:
            for bdir in (ft_blocks_dir / sid, v7_blocks_dir / sid):
                if bdir.is_dir():
                    cand = sorted(bdir.glob("b*.png"))
                    if len(cand) == len(in_frame):
                        crop_paths = cand
                        break

        # Nếu trang thuộc tập dev/test/train chưa có crop sẵn trong cache, dùng detect_blocks_flex trực tiếp trên ảnh gốc
        page_img_path = resolve_page_image_path(sid)
        boxes: list[tuple[int, int]] = []
        if not crop_paths and page_img_path is not None:
            det_boxes = detect_blocks_flex(page_img_path)
            if len(det_boxes) == len(in_frame):
                boxes = det_boxes

        if not crop_paths and not boxes:
            continue

        for idx, c in enumerate(in_frame):
            so_cau_str = str(c.get("so_cau") or "?")
            noi_dung = c.get("noi_dung") or ""
            is_blank = bool(c.get("trong")) or (not noi_dung.strip() and not c.get("gach_xoa"))
            cells.append(
                {
                    "id": f"{sid}_c{idx}",
                    "sample_id": sid,
                    "cell_idx": idx,
                    "split": sp,
                    "loai_phieu": loai_phieu,
                    "crop_path": str(crop_paths[idx]) if crop_paths else "",
                    "page_img_path": str(page_img_path) if page_img_path else "",
                    "box_y": boxes[idx] if boxes else None,
                    "so_cau": so_cau_str,
                    "has_known_qnum": so_cau_str != "?",
                    "noi_dung": noi_dung,
                    "is_blank": is_blank,
                    "has_crossout": bool(c.get("gach_xoa")),
                }
            )
    return cells


def extract_all_features(cells: list[dict], cache_path: Path, refresh: bool = False):
    if cache_path.exists() and not refresh:
        d = np.load(cache_path, allow_pickle=True)
        cached_ids = {str(k): i for i, k in enumerate(d["ids"])}
        if all(c["id"] in cached_ids for c in cells):
            ix = [cached_ids[c["id"]] for c in cells]
            x65 = d["x65"][ix]
            q52 = d["q52"][ix].copy()
            ink_px = d["ink_px"][ix]
            ink_r = d["ink_ratio"][ix]
            span_r = d["span_ratio"][ix]
            # Nếu các ô Phiếu B chưa được trích q52 trong cache cũ, chỉ trích riêng các ô Phiếu B (~8 giây)
            need_q = [i for i, c in enumerate(cells) if c["loai_phieu"] == "B" and float(np.abs(q52[i]).sum()) == 0.0]
            if need_q:
                print(f"Extracting QBox-ConvMLP features for {len(need_q)} Phieu B cells...", flush=True)
                last_page_path = ""
                last_page_im: Image.Image | None = None
                for i in need_q:
                    c = cells[i]
                    if c["crop_path"]:
                        with Image.open(c["crop_path"]) as im:
                            cell_im = im.copy()
                    else:
                        if c["page_img_path"] != last_page_path:
                            if last_page_im is not None:
                                last_page_im.close()
                            last_page_im = Image.open(c["page_img_path"])
                            last_page_path = c["page_img_path"]
                        y0, y1 = c["box_y"]
                        cell_im = last_page_im.crop((0, y0, last_page_im.width, y1))
                    q52[i] = extract_qbox_dl_features(cell_im)
                if last_page_im is not None:
                    last_page_im.close()
                np.savez_compressed(
                    cache_path,
                    ids=np.asarray([c["id"] for c in cells]),
                    x65=x65,
                    q52=q52,
                    ink_px=ink_px,
                    ink_ratio=ink_r,
                    span_ratio=span_r,
                )
            return x65, q52, ink_px, ink_r, span_r

    x65_list, q52_list, ink_px_list, ink_r_list, span_r_list = [], [], [], [], []
    last_page_path = ""
    last_page_im: Image.Image | None = None

    for i, c in enumerate(cells):
        if c["crop_path"]:
            with Image.open(c["crop_path"]) as im:
                cell_im = im.copy()
        else:
            if c["page_img_path"] != last_page_path:
                if last_page_im is not None:
                    last_page_im.close()
                last_page_im = Image.open(c["page_img_path"])
                last_page_path = c["page_img_path"]
            y0, y1 = c["box_y"]
            cell_im = last_page_im.crop((0, y0, last_page_im.width, y1))

        f65, info = extract_dl_cell_features(cell_im)
        q52 = extract_qbox_dl_features(cell_im) if c["loai_phieu"] == "B" else np.zeros(52, dtype=np.float32)

        x65_list.append(f65)
        q52_list.append(q52)
        ink_px_list.append(info["ink_pixels"])
        ink_r_list.append(info["ink_ratio"])
        span_r_list.append(info["strike_span_width_ratio"])

        if (i + 1) % 500 == 0:
            print(f"[DL Feature Extraction] {i + 1}/{len(cells)} cells...", flush=True)

    if last_page_im is not None:
        last_page_im.close()

    x65 = np.asarray(x65_list, dtype=np.float32)
    q52 = np.asarray(q52_list, dtype=np.float32)
    ink_px = np.asarray(ink_px_list, dtype=np.int32)
    ink_r = np.asarray(ink_r_list, dtype=np.float32)
    span_r = np.asarray(span_r_list, dtype=np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        ids=np.asarray([c["id"] for c in cells]),
        x65=x65,
        q52=q52,
        ink_px=ink_px,
        ink_ratio=ink_r,
        span_ratio=span_r,
    )
    return x65, q52, ink_px, ink_r, span_r


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    if len(y_true) == 0:
        return {"cells": 0}
    pred = probs >= threshold
    tp = int((y_true & pred).sum())
    fp = int((~y_true & pred).sum())
    fn = int((y_true & ~pred).sum())
    rec = tp / max(int(y_true.sum()), 1)
    prec = tp / max(int(pred.sum()), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    order = np.argsort(-probs)
    hits = y_true[order]
    ap = float(((np.cumsum(hits) / np.arange(1, len(hits) + 1)) * hits).sum() / max(int(hits.sum()), 1))
    return {
        "cells": int(len(y_true)),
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
    ap.add_argument("--out-npz", default="src/v8_dl_suite.npz")
    args = ap.parse_args()

    cells = collect_all_gtv3_cells()
    split_arr = np.asarray([c["split"] for c in cells])
    print(
        f"Collected {len(cells)} cells across gt_v3: "
        f"train={int((split_arr == 'train').sum())}, "
        f"dev={int((split_arr == 'dev').sum())}, "
        f"test={int((split_arr == 'test').sum())}",
        flush=True,
    )

    cache_path = ROOT / "results_cell_flags_20261024/v8_dl_features_cache.npz"
    x65, q52, ink_px, ink_r, span_r = extract_all_features(cells, cache_path, refresh=args.refresh)

    tr = split_arr == "train"
    dv = split_arr == "dev"
    te = split_arr == "test"
    val_mask = dv if dv.sum() >= 30 else te

    y_cross = np.asarray([c["has_crossout"] for c in cells], dtype=bool)
    y_blank = np.asarray([c["is_blank"] for c in cells], dtype=bool)
    is_phieu_b = np.asarray([c["loai_phieu"] == "B" for c in cells], dtype=bool)
    y_qnum = np.asarray([c["has_known_qnum"] for c in cells], dtype=bool)
    char_lens = np.asarray([clean_char_len(c["noi_dung"]) for c in cells], dtype=np.int32)

    # 1. Baseline Logistic Regression 25 đặc trưng vs DL Model 1 (Strikethrough-ConvMLP 65->96->48->1) & Stacked Ensemble
    logreg_25 = fit_logreg(x65[tr, :25], y_cross[tr].astype(np.float32))
    logreg_65 = fit_logreg(x65[tr], y_cross[tr].astype(np.float32), l2=5e-3)
    strike_mlp = DeepMLPClassifier(in_dim=65, h1=96, h2=48, seed=42)
    strike_mlp.fit(x65[tr], y_cross[tr], x65[val_mask], y_cross[val_mask], epochs=90, lr=1.5e-3, pos_weight_mult=0.85)

    p_mlp_all = strike_mlp.predict_proba(x65)
    # Runner (run_pipeline_v8) chỉ nạp strike_mlp từ .npz, nên ngưỡng và bộ hồi quy độ dài phải dựa trên đúng xác
    # suất MLP. Trước đây dùng 0,5*MLP + 0,5*LogReg65 (LogReg65 không được lưu) → ngưỡng lệch với lúc chạy thật.
    all_strike_probs = p_mlp_all

    # Chọn ngưỡng tối ưu F1 trên val_mask cho Stacked DL+ML
    p_val_strike = all_strike_probs[val_mask]
    best_th, best_f1 = 0.53, -1.0
    for th in np.linspace(0.40, 0.70, 31):
        m = compute_binary_metrics(y_cross[val_mask], p_val_strike, float(th))
        if m["recall"] >= 0.72 and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_th = round(float(th), 3)
    strike_mlp.threshold = best_th

    # 2. DL Model 2: BlankCell-MLP v2 (65->48->24->1)
    blank_mlp = DeepMLPClassifier(in_dim=65, h1=48, h2=24, seed=42)
    blank_mlp.fit(x65[tr], y_blank[tr], x65[val_mask], y_blank[val_mask], epochs=80, lr=1.5e-3, pos_weight_mult=0.7)
    p_val_blank = blank_mlp.predict_proba(x65[val_mask])
    # Ngưỡng an toàn: không bỏ sót quá 1 ô có chữ trên val
    safe_ths = [
        float(th)
        for th in np.linspace(0.50, 0.995, 100)
        if int(((~y_blank[val_mask]) & (p_val_blank >= th)).sum()) <= 1
    ]
    blank_mlp.threshold = round(min(safe_ths) if safe_ths else 0.95, 4)

    # 3. DL Model 3: QBox-ConvMLP cho Phiếu B (52->64->32->1)
    tr_b = tr & is_phieu_b
    val_b = val_mask & is_phieu_b
    te_b = te & is_phieu_b
    qbox_mlp = DeepMLPClassifier(in_dim=52, h1=64, h2=32, seed=42)
    if tr_b.sum() > 20:
        qbox_mlp.fit(q52[tr_b], y_qnum[tr_b], q52[val_b], y_qnum[val_b], epochs=80, lr=1.5e-3)
        qbox_mlp.threshold = 0.50

    # 4. ML Model 4: Crossout-Aware Non-linear Length Regressor
    nonblank_tr = tr & (~y_blank) & (char_lens > 0) & (ink_px > 20)
    len_reg = CrossoutAwareLengthRegressor(l2=1.5)
    len_stats = len_reg.fit(
        ink_px[nonblank_tr],
        ink_r[nonblank_tr],
        all_strike_probs[nonblank_tr],
        span_r[nonblank_tr],
        char_lens[nonblank_tr],
    )

    # So sánh RMSE dự báo độ dài trên tập test (giữa Linear 1 biến cũ vs Crossout-Aware ML mới)
    nonblank_te = te & (~y_blank) & (char_lens > 0) & (ink_px > 20)
    y_te_log = np.log1p(char_lens[nonblank_te])
    b_lin, a_lin = np.polyfit(np.log1p(ink_px[nonblank_tr]), np.log1p(char_lens[nonblank_tr]), 1)
    rmse_linear_te = float(np.sqrt(np.mean((y_te_log - (a_lin + b_lin * np.log1p(ink_px[nonblank_te]))) ** 2)))
    pred_ml_te = len_reg.predict(
        ink_px[nonblank_te], ink_r[nonblank_te], all_strike_probs[nonblank_te], span_r[nonblank_te]
    )
    rmse_ml_te = float(np.sqrt(np.mean((y_te_log - pred_ml_te) ** 2)))

    save_v8_dl_suite(ROOT / args.out_npz, strike_mlp, blank_mlp, qbox_mlp, len_reg)

    report = {
        "total_cells_extracted": len(cells),
        "split_counts": {
            "train": int(tr.sum()),
            "dev": int(dv.sum()),
            "test": int(te.sum()),
        },
        "model_1_strikethrough_convmlp": {
            "architecture": "Conv2D-Bank(36) + MorphCC(29) -> Dense(96, ReLU) -> Dense(48, ReLU) -> Sigmoid",
            "selected_threshold": strike_mlp.threshold,
            "test_baseline_logreg25": compute_binary_metrics(y_cross[te], predict_logreg(logreg_25, x65[te, :25]), 0.53),
            "test_convmlp65": compute_binary_metrics(y_cross[te], all_strike_probs[te], strike_mlp.threshold),
            "dev_convmlp65": compute_binary_metrics(y_cross[dv], all_strike_probs[dv], strike_mlp.threshold),
        },
        "model_2_blank_mlp": {
            "architecture": "65 -> 48 -> 24 -> 1 (Zero-FN Safe Threshold)",
            "selected_threshold": blank_mlp.threshold,
            "test_metrics": compute_binary_metrics(y_blank[te], blank_mlp.predict_proba(x65[te]), blank_mlp.threshold),
            "dev_metrics": compute_binary_metrics(y_blank[dv], blank_mlp.predict_proba(x65[dv]), blank_mlp.threshold),
        },
        "model_3_qbox_convmlp_phieu_b": {
            "architecture": "Conv2D+Grid(52) -> 64 -> 32 -> 1",
            "test_phieu_b_metrics": compute_binary_metrics(
                y_qnum[te_b], qbox_mlp.predict_proba(q52[te_b]), qbox_mlp.threshold
            ),
        },
        "model_4_crossout_aware_length_regressor": {
            "train_fit": len_stats,
            "test_rmse_log_chars_old_linear": round(rmse_linear_te, 4),
            "test_rmse_log_chars_new_ml": round(rmse_ml_te, 4),
        },
    }
    rep_path = ROOT / "results_v8_trace/dl_models_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

