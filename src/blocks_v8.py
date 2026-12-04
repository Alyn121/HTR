"""Tách ô khung bảng v8 + Phát hiện chữ viết tràn lề dưới (ngoai_khung) + Kiểm tra ô số câu Phiếu B (Stage 1).

Không sửa src/blocks.py hay src/blocks_flex.py để bảo toàn SHA256 trong manifest của các run cũ.
Bổ sung 2 năng lực mới cho Pipeline v8:
  1. detect_bottom_margin_overflow: Phát hiện vùng có mực viết tay bên dưới đáy khung bảng cuối cùng
     (nơi chứa 153 câu `ngoai_khung` đang bị VLM bỏ sót nhiều nhất).
  2. inspect_phieu_b_qbox: Đo mật độ mực trong 2 ô vuông ghi số thứ tự câu hỏi ở góc trên-trái của Phiếu B
     để phân biệt ô thực sự bỏ trống số câu (`Câu ?:`) với ô có viết số câu nhưng VLM đọc sót.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.blocks import DARK_BELOW_BG
from src.blocks_flex import ALLOWED_BLOCKS, crop_blocks_flex, detect_blocks_flex


def detect_bottom_margin_overflow(
    image_path: str | Path,
    boxes: list[tuple[int, int]] | None = None,
    min_ink_ratio: float = 0.008,
    min_active_rows: int = 8,
) -> dict[str, Any]:
    """Kiểm tra vùng lề dưới bên ngoài khung bảng cuối cùng.
    Trả về dict gồm:
      - has_margin_bottom_crop: bool
      - ink_outside_bottom: float
      - margin_bbox: (x0, y0, x1, y1) hoặc None
    """
    im = Image.open(image_path).convert("L")
    if boxes is None:
        boxes = detect_blocks_flex(image_path)
    if not boxes:
        return {"has_margin_bottom_crop": False, "ink_outside_bottom": 0.0, "margin_bbox": None}

    last_y1 = boxes[-1][1]
    # Bỏ qua 12px sát đường kẻ đáy bảng và 20px sát mép giấy dưới cùng
    y_start = min(last_y1 + 12, im.height)
    y_end = max(y_start, im.height - 20)
    if y_end - y_start < 36:
        return {"has_margin_bottom_crop": False, "ink_outside_bottom": 0.0, "margin_bbox": None}

    x_start = int(0.05 * im.width)
    x_end = int(0.95 * im.width)
    sub = np.asarray(im.crop((x_start, y_start, x_end, y_end)), dtype=np.float32)
    bg = float(np.percentile(sub, 85))
    mask = sub < min(230.0, bg - DARK_BELOW_BG)
    # Loại bỏ dòng kẻ ngang in sẵn nếu có
    row_mean = mask.mean(axis=1)
    mask[row_mean > 0.55] = False

    ink_ratio = float(mask.mean()) if mask.size else 0.0
    active_rows = int((mask.mean(axis=1) >= 0.015).sum())
    has_overflow = bool(ink_ratio >= min_ink_ratio and active_rows >= min_active_rows)

    margin_bbox = None
    if has_overflow:
        ys = np.where(mask.mean(axis=1) >= 0.01)[0]
        y0_rel = max(0, int(ys.min()) - 10)
        y1_rel = min(sub.shape[0], int(ys.max()) + 12)
        margin_bbox = (0, y_start + y0_rel, im.width, y_start + y1_rel)

    return {
        "has_margin_bottom_crop": has_overflow,
        "ink_outside_bottom": round(ink_ratio, 5),
        "active_rows": active_rows,
        "margin_bbox": margin_bbox,
    }


def bottom_handwriting_extent(
    image_path: str | Path,
    boxes: list[tuple[int, int]],
    min_rows: int = 5,   # chọn trên train+dev (scripts/analyze_stage12_errors.py): giữ đủ trang có chữ dưới bảng
    pad: int = 14,
    drop_border: bool = True,
    min_contrast: float = 90.0,   # thành phần phải có điểm tối hơn nền >= 90 mức xám: bỏ chữ in hằn mặt sau (xám nhạt)
    min_comp_h: int = 8,          # và cao >= 8 px, diện tích >= 25 px: bỏ chấm bẩn li ti rải khắp vùng lề
    min_comp_area: int = 60,      # (0 = tắt lọc thành phần, đúng luật cũ). Chọn bằng scripts/eval_margin_v9.py trên train+dev:
                                  # báo nhầm 178 -> 80 trang, recall 0,86 -> 0,85
) -> dict[str, Any]:
    """Vùng chữ viết tay dưới đáy bảng để MỞ RỘNG khung câu cuối xuống (không bỏ sót chữ tràn lề).

    Khác detect_bottom_margin_overflow (ngưỡng mật độ 0,8% + 8 hàng, recall 78% so với nhãn): ở đây loại trước các
    thứ không phải chữ rồi nhận MỌI dải mực còn lại, dù ít:
      - ô vuông đen in sẵn để căn trang (khối mực đặc: mật độ cửa sổ 9×9 >= 0,8),
      - vết gấp / vết quét dọc (cột có mực trên >= 60% chiều cao vùng),
      - dòng kẻ in (hàng phủ > 55% bề rộng), chấm lẻ (hàng có < 3 điểm mực).
    Trả {has_ink, y_end (toạ độ trang, đáy mới của câu cuối) hoặc None, rows, bbox}."""
    im = Image.open(image_path).convert("L")
    if not boxes:
        return {"has_ink": False, "y_end": None, "rows": 0, "bbox": None}
    y_start = min(boxes[-1][1] + 10, im.height)
    y_stop = max(y_start, im.height - 12)
    if y_stop - y_start < 12:
        return {"has_ink": False, "y_end": None, "rows": 0, "bbox": None}
    x0, x1 = int(0.02 * im.width), int(0.98 * im.width)
    sub = np.asarray(im.crop((x0, y_start, x1, y_stop)), dtype=np.float32)
    bg = float(np.percentile(sub, 85))
    m = sub < min(230.0, bg - DARK_BELOW_BG - 15)
    # khối mực đặc (ô vuông đen in sẵn): mật độ cửa sổ 9×9 >= 0,8 → bỏ cả vùng lân cận
    k = 9
    ii = np.pad(m.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    if m.shape[0] > k and m.shape[1] > k:
        dens = (ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]) / (k * k)
        solid = np.zeros_like(m)
        for y, x in zip(*np.where(dens >= 0.8)):
            solid[max(0, y - 6):y + k + 6, max(0, x - 6):x + k + 6] = True
        m &= ~solid
    m[:, m.mean(axis=0) >= 0.6] = False          # vết gấp / vết quét dọc
    m[m.mean(axis=1) > 0.55, :] = False          # dòng kẻ in
    if drop_border:  # vệt viền đáy bảng (ảnh hơi nghiêng → đường kẻ trải 3–8 hàng, mỗi hàng phủ < 55%): dải mỏng sát mép
        act = m.sum(axis=1) >= 3
        a = int(np.argmax(act))
        if act[a] and a < 12:
            e = a
            while e < len(act) and act[e]:
                e += 1
            if e - a <= 10:
                m[:e] = False
    if min_comp_area and m.any():
        # chỉ giữ thành phần mực giống nét chữ: đủ đậm (chữ hằn từ mặt sau và vết bẩn chỉ xám nhạt) và đủ lớn
        from src.strike_localize import components
        labels, stats = components(m)
        keep = [s["label"] for s in stats
                if s["area"] >= min_comp_area and s["y1"] - s["y0"] + 1 >= min_comp_h
                and float(sub[labels == s["label"]].min()) <= bg - min_contrast]
        m = np.isin(labels, keep) if keep else np.zeros_like(m)
    rows = np.where(m.sum(axis=1) >= 3)[0]
    if rows.size < min_rows:
        return {"has_ink": False, "y_end": None, "rows": int(rows.size), "bbox": None}
    cols = np.where(m[rows].any(axis=0))[0]
    y_end = min(im.height, y_start + int(rows.max()) + pad)
    return {"has_ink": True, "y_end": y_end, "rows": int(rows.size),
            "bbox": (x0 + int(cols.min()), y_start + int(rows.min()), x0 + int(cols.max()), y_end)}


def inspect_phieu_b_qbox(cell_image: Image.Image) -> dict[str, Any]:
    """Kiểm tra vùng 2 ô vuông số câu hỏi ở góc trên bên trái của một ô trả lời Phiếu B.
    Vùng cột nhãn chiếm ~8% chiều rộng bên trái (`x: 1.5% -> 7.8%`, `y: 8px -> min(90px, 45% chiều cao)`).
    """
    g = np.asarray(cell_image.convert("L"), dtype=np.float32)
    h, w = g.shape
    x0, x1 = max(4, int(0.015 * w)), max(12, int(0.078 * w))
    y0, y1 = min(10, h // 6), min(max(24, int(0.45 * h)), 96, h - 4)
    if x1 <= x0 or y1 <= y0:
        return {"qbox_ink_ratio": 0.0, "has_handwritten_qnum": False}

    patch = g[y0:y1, x0:x1]
    bg = float(np.percentile(patch, 85))
    m = patch < min(230.0, bg - 28.0)
    # Bỏ viền khung của chính ô vuông nhỏ (hàng hoặc cột kín mực > 65%)
    m[m.mean(axis=1) > 0.65, :] = False
    m[:, m.mean(axis=0) > 0.65] = False
    ratio = float(m.mean()) if m.size else 0.0
    return {
        "qbox_ink_ratio": round(ratio, 5),
        "has_handwritten_qnum": bool(ratio >= 0.025),
        "qbox_bbox": (x0, y0, x1, y1),
    }


__all__ = [
    "ALLOWED_BLOCKS",
    "crop_blocks_flex",
    "detect_blocks_flex",
    "detect_bottom_margin_overflow",
    "inspect_phieu_b_qbox",
]

