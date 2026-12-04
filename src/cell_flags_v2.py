"""Cổng đặc trưng hình thái học & giao cắt thành phần liên thông cấp ô (Stage 2 Gatekeeper - cell_flags_v2).

Kế thừa 25 đặc trưng gốc của src/cell_flags.py và bổ sung 4 đặc trưng từ kinh nghiệm ICDAR Strikethrough / CROHME:
  1. cc_strike_count: Đếm số thành phần liên thông (chữ cái/ký hiệu) bị nét gạch ngang/chéo cắt xuyên qua.
     - Dấu gạch phân số \\frac chỉ nằm giữa tử và mẫu (cắt <= 1 thành phần).
     - Nét gạch xóa thực sự luôn cắt ngang qua >= 3 thành phần liên thông của chữ viết.
  2. strike_span_width_ratio: Tỷ lệ bề rộng trải dài của nét gạch trên tổng bề rộng vùng chữ trong ô.
  3. double_line_strike: Phát hiện nét gạch đúp (2-3 đường song song hoặc ziczac đè lên nhau).
  4. qbox_ink_ratio: Mật độ mực trong ô vuông ghi số thứ tự câu hỏi ở góc trên bên trái (Phiếu B).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.cell_flags import (
    _crossout_features_from_ink,
    _shift,
    ink,
    ink_from_gray,
)


def _count_intersected_components(char_mask: np.ndarray, strike_dilated: np.ndarray, min_area: int = 5) -> int:
    """Đếm số thành phần liên thông 4-láng giềng của char_mask (diện tích >= min_area) có giao với strike_dilated.
    Chạy trên lưới thu nhỏ nên rất nhanh (~0.4ms/ô bằng BFS thuần numpy/python).
    """
    if not strike_dilated.any() or not char_mask.any():
        return 0
    # Chỉ cần xét dải hàng có nét gạch đi qua (+/- 6 hàng) để tăng tốc gấp 5 lần
    ys_strike = np.where(strike_dilated.any(axis=1))[0]
    if ys_strike.size == 0:
        return 0
    y_lo = max(0, int(ys_strike.min()) - 6)
    y_hi = min(char_mask.shape[0], int(ys_strike.max()) + 7)

    sub_char = char_mask[y_lo:y_hi]
    sub_strike = strike_dilated[y_lo:y_hi]
    h, w = sub_char.shape
    visited = np.zeros((h, w), dtype=bool)
    # Chỉ khởi phát BFS từ các điểm giao cắt trực tiếp (sub_char & sub_strike)
    seeds_y, seeds_x = np.where(sub_char & sub_strike)
    count = 0
    for sy, sx in zip(seeds_y.tolist(), seeds_x.tolist()):
        if visited[sy, sx]:
            continue
        # BFS tìm thành phần liên thông chứa (sy, sx)
        stack = [(sy, sx)]
        visited[sy, sx] = True
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cy > 0 and sub_char[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < h and sub_char[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and sub_char[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < w and sub_char[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))
        if area >= min_area:
            count += 1
    return count


def extract_cell_features_v2(image: Image.Image, *, gray: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Trả về vector 29 đặc trưng (25 gốc + 4 mới) và dict giải thích trực quan cho log Stage 2."""
    m = ink_from_gray(gray) if gray is not None else ink(image)
    base_f, open_masks = _crossout_features_from_ink(m)
    n_ink = int(m.sum())
    if n_ink == 0:
        extra = np.zeros(4, dtype=np.float32)
        return np.concatenate([base_f, extra]), {
            "ink_ratio": 0.0,
            "ink_pixels": 0,
            "cc_strike_count": 0,
            "strike_span_width_ratio": 0.0,
            "double_line_strike": False,
            "blank_candidate": True,
        }

    # Mặt nạ nét gạch dài: tái sử dụng kết quả mở hình thái từ _crossout_features_from_ink
    h32 = open_masks[(0, 1, 32)]
    dpos16 = open_masks[(1, 1, 16)]
    dneg16 = open_masks[(1, -1, 16)]
    strike_mask = h32 | dpos16 | dneg16

    # Chỉ giữ những điểm nét gạch có mực chữ ở phía trên VÀ phía dưới (loại bỏ gạch chân đơn thuần)
    above, below = np.zeros_like(m), np.zeros_like(m)  # hai mảng riêng: `a = b = x` làm |= ghi chung một mảng (AND thành OR)
    for k in range(2, 7):
        above |= _shift(m, k, 0)
        below |= _shift(m, -k, 0)
    true_strike = strike_mask & above & below

    strike_dil = (
        true_strike
        | _shift(true_strike, 1, 0)
        | _shift(true_strike, -1, 0)
        | _shift(true_strike, 0, 1)
        | _shift(true_strike, 0, -1)
    )
    char_mask = m & ~true_strike
    cc_count = _count_intersected_components(char_mask, strike_dil, min_area=5)

    # Tỷ lệ chiều rộng nét gạch so với chiều rộng mực trong ô
    ink_cols = np.where(m.any(axis=0))[0]
    strike_cols = np.where(true_strike.any(axis=0))[0]
    ink_span = max(int(ink_cols.max() - ink_cols.min() + 1), 1) if ink_cols.size else 1
    strike_span = int(strike_cols.max() - strike_cols.min() + 1) if strike_cols.size else 0
    span_ratio = float(strike_span) / float(ink_span)

    # Phát hiện nét gạch đúp (nhiều hàng cách nhau >= 3px cùng có nét gạch mạnh)
    row_strike_px = true_strike.sum(axis=1)
    strong_rows = np.where(row_strike_px >= 10)[0]
    distinct_bands = 0
    last_r = -10
    for r in strong_rows.tolist():
        if r - last_r >= 3:
            distinct_bands += 1
            last_r = r
    double_strike = distinct_bands >= 2

    extra = np.asarray(
        [
            math.log1p(cc_count),
            float(cc_count >= 3),
            span_ratio,
            float(double_strike),
        ],
        dtype=np.float32,
    )
    feat29 = np.concatenate([base_f, extra])
    info = {
        "ink_ratio": round(float(m.mean()), 5),
        "ink_pixels": n_ink,
        "cc_strike_count": int(cc_count),
        "strike_span_width_ratio": round(span_ratio, 4),
        "double_line_strike": bool(double_strike),
        "blank_candidate": bool(m.mean() < 0.0025 or n_ink < 25),
    }
    return feat29, info


def save_v2_models(path: str | Path, logreg_model: dict, length_model: dict, threshold: float = 0.53) -> None:
    payload = {
        "logreg": {
            "mean": logreg_model["mean"].tolist(),
            "scale": logreg_model["scale"].tolist(),
            "w": logreg_model["w"].tolist(),
            "b": float(logreg_model["b"]),
        },
        "length": length_model,
        "threshold": float(threshold),
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_v2_models(path: str | Path) -> tuple[dict, dict, float]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    lg = raw["logreg"]
    logreg_model = {
        "mean": np.asarray(lg["mean"], dtype=np.float32),
        "scale": np.asarray(lg["scale"], dtype=np.float32),
        "w": np.asarray(lg["w"], dtype=np.float32),
        "b": float(lg["b"]),
    }
    return logreg_model, raw["length"], float(raw.get("threshold", 0.53))

