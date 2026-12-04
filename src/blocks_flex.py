"""Cắt phiếu thành ô theo đường kẻ ngang cho mẫu phiếu mới (trang cao hơn, có vùng trống dưới bảng).

src/blocks.py coi cả vùng trống dưới/trên bảng (chữ ký, ô vuông canh lề) là một "ô" nên tỉ lệ cao/thấp vượt
MAX_RATIO và bỏ cả trang. Ở đây các ô là vùng GIỮA hai đường kẻ liên tiếp; vùng mép (trước đường kẻ đầu, sau đường
kẻ cuối) chỉ tính là ô khi vạch dọc ngăn cột nhãn (≈8% bề rộng) còn kéo dài tới đó, nên vùng trống/chân trang
bị loại còn ảnh cắt sát bảng kiểu cũ vẫn ra đúng số ô. Số ô KHÔNG cố định: ép đúng số ô là việc của nơi gọi
(xem ALLOWED_BLOCKS).

Không sửa src/blocks.py vì digest của nó nằm trong manifest các run cũ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.blocks import (DARK_BELOW_BG, LEFT_COVER, MAX_RATIO, MIN_BLOCK, PAD,
                        RIGHT_COVER, SMOOTH)

RULE_COVER = 0.8  # vạch dọc cột nhãn phải phủ ≥ 80% số hàng của vùng đang xét
# Số ô trong khung mỗi loại phiếu của bộ baigiai_2026_10_26 (đo từ nhãn: A 2 hoặc 5, B 2). Là thuộc tính của
# mẫu phiếu, không phải đáp án của từng trang; số ô dò được ngoài tập này thì không tin và quay về chế độ tiles.
ALLOWED_BLOCKS = {"A": (2, 5), "B": (2, 3)}


def _line_bands(im: Image.Image) -> tuple[list[tuple[int, int]], int, np.ndarray]:
    """Các dải đường kẻ ngang (toạ độ ảnh đã thu 1/2), chiều cao ảnh thu nhỏ và mảng mực (đã làm dày ±SMOOTH hàng)."""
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
    return bands, h, acc


def _label_rule_column(acc: np.ndarray, top: int, bottom: int) -> int | None:
    """Cột x của vạch dọc ngăn cột nhãn (≈8% bề rộng) nếu nó chạy suốt phần bảng [top, bottom); không có → None."""
    w = acc.shape[1]
    lo, hi = int(0.04 * w), int(0.16 * w)
    cover = acc[top:bottom, lo:hi].mean(axis=0)
    x = int(np.argmax(cover))
    return lo + x if cover[x] >= RULE_COVER else None


def _is_table_region(acc: np.ndarray, rule_x: int | None, y0: int, y1: int) -> bool:
    """Vùng mép là ô của bảng khi vạch dọc cột nhãn kéo dài tới đó; vùng trống/chân trang không có vạch này."""
    if rule_x is None or y1 - y0 < 3:
        return False
    return float(acc[y0:y1, max(0, rule_x - 2): rule_x + 3].any(axis=1).mean()) >= RULE_COVER


def detect_blocks_flex(image_path: str | Path) -> list[tuple[int, int]]:
    """[(y0, y1)] (toạ độ ảnh gốc) từng ô trên → dưới; [] nếu dò không tin cậy."""
    im = Image.open(image_path).convert("L")
    bands, h, acc = _line_bands(im)
    if len(bands) < 2:
        return []
    min_h = MIN_BLOCK * h
    spans = [(a_end + 1, b_start) for (_, a_end), (b_start, _) in zip(bands, bands[1:])
             if b_start - a_end - 1 >= min_h]
    if not spans:
        return []
    rule_x = _label_rule_column(acc, bands[0][0], bands[-1][1] + 1)
    head, tail = (0, bands[0][0]), (bands[-1][1] + 1, h)
    for edge, where in ((head, 0), (tail, len(spans))):
        if edge[1] - edge[0] >= min_h and _is_table_region(acc, rule_x, *edge):
            spans.insert(where, edge)
    out = [(2 * s + PAD, min(2 * e, im.height) - PAD) for s, e in spans]
    heights = [y1 - y0 for y0, y1 in out]
    if len(out) < 2 or min(heights) <= 0 or max(heights) > MAX_RATIO * min(heights):
        return []
    return out


def crop_blocks_flex(image_path: str | Path, cache_dir: str | Path) -> list[Path]:
    """Cắt & lưu ô vào cache_dir/<stem>/b<i>.png (cùng quy ước và kiểm provenance như blocks.crop_blocks)."""
    image_path = Path(image_path)
    out_dir = Path(cache_dir) / image_path.stem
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
    boxes = detect_blocks_flex(image_path)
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
