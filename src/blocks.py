"""Cắt phiếu trả lời thành từng ô / khối câu hỏi theo các đường kẻ ngang đậm chạy hết bề rộng.

Phiếu A: mỗi hàng "Câu 11"…"Câu 15" là một ô.  Phiếu B: mỗi khối "Câu số" là một ô.
Cả hai được ngăn bởi đường kẻ đậm gần như phủ kín bề rộng; dòng kẻ chấm mờ và chữ viết tay
không đạt ngưỡng phủ, nên không bị nhầm là ranh giới.

Dùng cho chế độ "blocks": gửi ảnh toàn trang + từng ô phóng to trong MỘT request, và báo
trước số ô cho model → tăng độ phân giải hiệu dụng (mỗi ảnh ~1120 token cố định) và sửa lỗi
đếm sai/thiếu khối.

Chạy kiểm tra: python -m src.blocks
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image

# Tham số dò trên 721 ảnh (khớp số ô với nhãn 97%): xem scratchpad tune_blocks / báo cáo.
# Đường kẻ BẢNG cắt ngang cả cột nhãn bên trái ("Câu 11" / ô "Câu số"); dòng kẻ chấm và chữ viết
# chỉ nằm trong vùng nội dung → yêu cầu phủ kín cột trái là tiêu chí phân biệt chính.
DARK_BELOW_BG = 10  # pixel tối hơn (độ sáng nền − 10) coi là mực — thích nghi với bản quét nhạt
SMOOTH = 2          # OR ±2 hàng (ảnh đã thu 1/2) để đường kẻ hơi nghiêng vẫn liền
LEFT_COVER = 0.95   # cột nhãn trái (1–8% bề rộng) phải gần kín
RIGHT_COVER = 0.2   # vùng nội dung (12–98%) phủ tối thiểu
MIN_BLOCK = 0.06    # khối thấp hơn 6% chiều cao ảnh coi là khe giữa hai đường kẻ đôi → bỏ
PAD = 4             # px cắt lùi vào trong đường kẻ (ở ảnh gốc)
MAX_RATIO = 1.6     # ô cao nhất / thấp nhất vượt ngưỡng → nghi dò thiếu đường kẻ → không dùng


def detect_blocks(image_path: str | Path) -> list[tuple[int, int]]:
    """Trả [(y0, y1)] (toạ độ ảnh gốc) của từng ô theo thứ tự trên → dưới; [] nếu dò không tin cậy."""
    im = Image.open(image_path).convert("L")
    g = np.asarray(im.reduce(2))
    h, w = g.shape
    m = g < float(np.median(g)) - DARK_BELOW_BG
    acc = m.copy()
    for s in range(1, SMOOTH + 1):
        acc[s:] |= m[:-s]
        acc[:-s] |= m[s:]
    left = acc[:, int(0.01 * w): int(0.08 * w)].mean(axis=1)
    right = acc[:, int(0.12 * w): int(0.98 * w)].mean(axis=1)
    is_line = (left >= LEFT_COVER) & (right >= RIGHT_COVER)
    bands, start = [], None
    for y, v in enumerate(is_line):
        if v and start is None:
            start = y
        elif not v and start is not None:
            bands.append((start, y - 1)); start = None
    if start is not None:
        bands.append((start, h - 1))
    if len(bands) < 2:
        return []
    edges = [(0, -1)] + bands + [(h, h)]  # coi mép ảnh như đường kẻ để không mất ô đầu/cuối
    out = []
    for (_, a_end), (b_start, _) in zip(edges, edges[1:]):
        if b_start - a_end - 1 >= MIN_BLOCK * h:
            out.append((2 * (a_end + 1) + PAD, min(2 * b_start, im.height) - PAD))
    heights = [y1 - y0 for y0, y1 in out]
    if len(out) < 2 or max(heights) > MAX_RATIO * min(heights):
        return []
    return out


def crop_blocks(image_path: str | Path, cache_dir: str | Path) -> list[Path]:
    """Cắt & lưu từng ô (PNG) vào cache_dir/<stem>/b<i>.png; trả danh sách đường dẫn theo thứ tự."""
    image_path = Path(image_path)
    out_dir = Path(cache_dir) / image_path.stem
    # Legacy caches have no provenance. Rebuild rather than silently accepting
    # crops made from another image or another detector version.
    fingerprint = {"image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                   "detector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            done = [out_dir / f"b{i:02d}.png" for i in range(cached["count"])]
            if all(cached.get(k) == v for k, v in fingerprint.items()) and done and all(p.exists() for p in done):
                return done
        except (ValueError, KeyError, TypeError):
            pass
    boxes = detect_blocks(image_path)
    if not boxes:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(image_path)
    paths = []
    for i, (y0, y1) in enumerate(boxes):
        p = out_dir / f"b{i:02d}.png"
        im.crop((0, y0, im.width, y1)).save(p)
        paths.append(p)
    manifest_path.write_text(json.dumps({**fingerprint, "count": len(paths), "boxes": boxes}), encoding="utf-8")
    return paths


def _self_check():
    """Phiếu giả: 3 đường kẻ đậm ngang tạo 2 ô; chữ & dòng kẻ trong ô không được tính là ranh giới."""
    import tempfile

    a = np.full((300, 400), 255, np.uint8)
    for y in (10, 150, 290):
        a[y:y + 3, :] = 0                  # đường kẻ đậm
    a[80:82, 48:] = 120                     # dòng kẻ trong ô: không cắt qua cột nhãn trái
    a[60:70, 50:120] = 0                    # "chữ viết": phủ < 50% bề rộng
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.png"
        Image.fromarray(a).save(p)
        boxes = detect_blocks(p)
        assert len(boxes) == 2, boxes
        assert boxes[0][0] > 12 and boxes[0][1] < 150 and boxes[1][0] > 152, boxes
        assert len(crop_blocks(p, Path(td) / "c")) == 2
    print("blocks.py: all checks passed")


if __name__ == "__main__":
    _self_check()
