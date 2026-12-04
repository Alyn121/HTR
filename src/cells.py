"""Cắt phiếu bài làm thành các ô/khối theo CẤU TRÚC cố định của phiếu (xem GUIDELINES của bộ dữ liệu):

  * Phiếu A: LUÔN 5 hàng "Câu 11..15" (590/590 ảnh) — cột nhãn in sẵn bên trái, bài viết bên phải.
  * Phiếu B: LUÔN 3 khối (131/131 ảnh) — mỗi khối: cột trái = "Câu số" + 2 ô vuông viết tay + cột ô tròn OMR,
    bên phải = bài làm.

Vì sao cắt thay vì đưa cả trang: model không còn phải đếm ô, không trộn chữ giữa các ô, không bỏ sót
ô/khối, ô trống bị loại TRƯỚC khi gọi API (không thể bịa chữ), và mỗi ô được đưa ở độ phân giải đủ lớn.
Số câu của phiếu A (11..15) do mã gán, không để model đoán.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

A_ROWS = 5
B_BLOCKS = 3
A_LABEL_RATIO = 0.092       # cột nhãn "Câu N" chiếm ~9.2% bề rộng
B_LEFT_RATIO = 0.095        # cột "Câu số + ô vuông + OMR"
B_DIGIT_HEIGHT = 0.27       # vùng nhãn + 2 ô vuông nằm ở ~27% trên của khối
INK_THRESHOLD = 100         # xám < ngưỡng = nét mực (đường kẻ mờ/chấm chấm sáng hơn)
PAD = 14
CORE_MARGIN = 14            # bỏ sát mép để không đếm đường kẻ bảng
MIN_INK_PIXELS = 40         # ít hơn → coi là ô trống. Hiệu chỉnh trên nhãn: ô trống median 4px,
                            # ô có chữ chỉ 1% thấp hơn ~130px


@dataclass
class Cell:
    key: str                # "A11" ... / "B1" ...
    label: str              # số câu cho phiếu A, "" cho phiếu B (đọc từ ô vuông)
    image: Image.Image      # vùng bài viết
    digits: Image.Image | None  # phiếu B: vùng 2 ô vuông số câu
    empty: bool
    digits_empty: bool = True


def _ink(im: Image.Image) -> int:
    return int((np.asarray(im.convert("L")) < INK_THRESHOLD).sum())


def _boundaries(gray: np.ndarray, n: int) -> list[int]:
    """n+1 mốc dọc. Quanh mỗi mốc kỳ vọng k*h/n tìm hàng tối nhất (đường kẻ), không thấy thì giữ mốc đều."""
    h, w = gray.shape
    dark = (gray < 200).mean(axis=1)
    out = [0]
    for k in range(1, n):
        c = int(k * h / n)
        lo, hi = max(0, c - int(0.05 * h)), min(h, c + int(0.05 * h))
        seg = dark[lo:hi]
        y = lo + int(seg.argmax())
        out.append(y if seg.max() > 0.35 else c)
    out.append(h)
    return out


def split(path: str | Path, loai: str) -> list[Cell]:
    im = Image.open(path).convert("RGB")
    gray = np.asarray(im.convert("L"))
    h, w = gray.shape
    cells: list[Cell] = []
    if loai == "A":
        ys = _boundaries(gray, A_ROWS)
        for i in range(A_ROWS):
            top, bot = max(0, ys[i] - PAD), min(h, ys[i + 1] + PAD)
            crop = im.crop((int(A_LABEL_RATIO * w), top, w, bot))
            core = im.crop((int(A_LABEL_RATIO * w) + 12, ys[i] + CORE_MARGIN, w - CORE_MARGIN,
                            ys[i + 1] - CORE_MARGIN))
            cells.append(Cell(f"A{11 + i}", str(11 + i), crop, None, _ink(core) < MIN_INK_PIXELS))
    else:
        ys = _boundaries(gray, B_BLOCKS)
        for i in range(B_BLOCKS):
            top, bot = ys[i], ys[i + 1]
            bh = bot - top
            x0 = int(B_LEFT_RATIO * w)
            ans = im.crop((x0, max(0, top - PAD), w, min(h, bot + PAD)))
            core = im.crop((x0 + 12, top + CORE_MARGIN, w - CORE_MARGIN, bot - CORE_MARGIN))
            dig = im.crop((0, top, x0, top + int(B_DIGIT_HEIGHT * bh)))
            # ô vuông in sẵn luôn có mực → không phân biệt được trống bằng đếm điểm; luôn đưa model đọc
            cells.append(Cell(f"B{i + 1}", "", ans, dig, _ink(core) < MIN_INK_PIXELS, False))
    return cells
