"""Cắt ảnh phiếu bài làm thành các dải ngang chồng lấn để người gán nhãn xem ở độ phân giải gốc.

Không dò viền ô: khung scan nghiêng/đứt nét làm dò viền không ổn định, và chữ có thể tràn
ra ngoài khung. Dải chồng lấn phủ toàn trang nên không bỏ sót nét nào; người đọc dùng ảnh
toàn trang để xác định ô, dùng dải để đọc chi tiết.

Chạy: python scripts/gt1026_crop_cells.py <ảnh.png> [<ảnh.png> ...] --out <thư_mục>
Ra:   <id>_page.png (toàn trang, cạnh dài 1900px), <id>_s<k>.png (dải k, từ trên xuống).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

BAND = 560      # chiều cao dải (px ảnh gốc) ~ 2–3 dòng viết
OVERLAP = 140   # chồng lấn để dòng nằm trên ranh giới vẫn đọc trọn trong một dải


def cat(path: Path, out: Path) -> int:
    im = Image.open(path).convert("L")
    w, h = im.size
    sid = path.stem
    page = im.copy()
    page.thumbnail((1900, 1900))
    page.save(out / f"{sid}_page.png")
    # bỏ phần trắng cuối trang (dưới ô định vị) để không tạo dải rỗng
    g = np.asarray(im)
    ink_rows = np.where((g < 140).sum(1) > 3)[0]
    bottom = min(h, int(ink_rows.max()) + 40) if len(ink_rows) else h
    k, y = 0, 0
    while y < bottom:
        im.crop((0, y, w, min(h, y + BAND))).save(out / f"{sid}_s{k}.png")
        k += 1
        y += BAND - OVERLAP
    return k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.images:
        print(p.stem, "strips", cat(p, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
