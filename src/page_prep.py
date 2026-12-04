"""Chuẩn hóa trang phiếu trước khi tách ô (đợt 1 xử lý ảnh truyền thống, chỉ NumPy + PIL).

  1. find_marks   : ô vuông đen canh trang in sẵn ở đáy phiếu (khối mực đặc, gần vuông) — mốc để biết CHIỀU và ĐỘ NGHIÊNG.
  2. prepare_page : xoay 180° nếu ô vuông nằm ở nửa trên (trang quét ngược), rồi xoay ngược góc nghiêng đo từ các ô vuông
                    (dự phòng: góc làm hồ sơ chiếu ngang sắc nhất).
  3. table_rows   : luật đường kẻ dự phòng theo loại phiếu. A: nhận thêm đường kẻ phủ >= 75% bề rộng dù đoạn ở cột nhãn
                    hơi đứt; B: bỏ hàng không chạy LIỀN qua vạch cột nhãn (mép ô "Câu số", hàng ô tròn).
  4. detect_blocks_v9 : như detect_blocks_flex nhưng dùng table_rows.
  5. split_page   : trang detect_blocks_flex tách được giữ nguyên; trang hỏng thử làm thẳng + bộ cũ, rồi luật dự phòng.
                    Đo bằng scripts/eval_layout_v9.py: cứu 71/79 trang hỏng, cả 71 đúng số câu theo nhãn, 0 trang sai.

src/blocks_flex.py giữ nguyên để lượt v8 20261114 tái lập được (nó nằm trong vân tay cache ô cắt).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.blocks import MAX_RATIO, MIN_BLOCK, PAD

# ô vuông canh trang ~30–45 px cạnh ở ảnh gốc (~2300 px bề rộng); dò ở 1/4 độ phân giải
MARK_SCALE = 4
MARK_SIDE = (5, 16)      # cạnh (điểm ảnh ở 1/4) chấp nhận
MARK_FILL = 0.80         # mực lấp >= 80% khung bao
MARK_ASPECT = 0.5        # cạnh ngắn / cạnh dài >= 0,5 (có ô hình chữ nhật dẹt ở giữa đáy phiếu)


def _dark(g: np.ndarray) -> np.ndarray:
    return g < min(200.0, float(np.median(g)) - 60)


def _label(M: np.ndarray) -> list[dict]:
    from src.strike_localize import components
    return components(M)[1]


def find_marks(im: Image.Image) -> list[dict]:
    """Ô vuông đen canh trang: [{cx, cy, w, h}] toạ độ ảnh gốc, chỉ trong dải 15% sát mép trên/dưới."""
    small = im.convert("L").reduce(MARK_SCALE)
    g = np.asarray(small, dtype=np.float32)
    H = g.shape[0]
    band = int(0.15 * H)
    out = []
    for y_off, sub in ((0, g[:band]), (H - band, g[H - band:])):
        for s in _label(_dark(sub)):
            w, h = s["x1"] - s["x0"] + 1, s["y1"] - s["y0"] + 1
            if min(w, h) < MARK_SIDE[0] or max(w, h) > 3 * MARK_SIDE[1] or min(w, h) > MARK_SIDE[1]:
                continue
            if min(w, h) / max(w, h) < MARK_ASPECT or s["area"] / (w * h) < MARK_FILL:
                continue
            out.append({"cx": (s["x0"] + s["x1"] + 1) / 2 * MARK_SCALE,
                        "cy": ((s["y0"] + s["y1"] + 1) / 2 + y_off) * MARK_SCALE,
                        "w": w * MARK_SCALE, "h": h * MARK_SCALE})
    return out


def _projection_angle(im: Image.Image, span: float = 2.0, step: float = 0.1) -> float:
    """Góc (độ) làm hồ sơ chiếu ngang của mực sắc nhất (phương sai lớn nhất): dự phòng khi không có ô vuông canh trang."""
    small = im.convert("L").reduce(4)
    best, best_a = -1.0, 0.0
    for a in np.arange(-span, span + 1e-9, step):
        g = np.asarray(small.rotate(float(a), resample=Image.BILINEAR, fillcolor=255), dtype=np.float32)
        v = float(_dark(g).sum(axis=1).astype(np.float64).var())
        if v > best:
            best, best_a = v, float(a)
    return best_a


def page_geometry(im: Image.Image) -> dict:
    """{flip: trang ngược 180°, angle: góc (độ) truyền cho PIL.rotate để làm thẳng, marks, source}."""
    marks = find_marks(im)
    H = im.height
    top = [m for m in marks if m["cy"] < H / 2]
    bot = [m for m in marks if m["cy"] >= H / 2]
    flip = len(top) >= 2 and len(top) > len(bot)
    row = top if flip else bot
    if len(row) >= 2:
        a, b = min(row, key=lambda m: m["cx"]), max(row, key=lambda m: m["cx"])
        if b["cx"] - a["cx"] > 0.5 * im.width:
            # y hướng xuống: điểm phải thấp hơn (dy > 0) = trang nghiêng theo chiều kim đồng hồ → PIL.rotate(+góc)
            ang = float(np.degrees(np.arctan2(b["cy"] - a["cy"], b["cx"] - a["cx"])))
            return {"flip": flip, "angle": -ang if flip else ang, "marks": len(marks), "source": "marks"}
    return {"flip": flip, "angle": _projection_angle(im.rotate(180) if flip else im), "marks": len(marks),
            "source": "projection"}


def prepare_page(image_path: str | Path, out_path: str | Path, min_angle: float = 0.05) -> dict:
    """Ghi ảnh trang đã quay đúng chiều và làm thẳng vào out_path (không cần thì chép nguyên ảnh).
    Trả page_geometry + {changed}."""
    im = Image.open(image_path)
    geo = page_geometry(im)
    out = im if im.mode in ("RGB", "L") else im.convert("RGB")
    changed = False
    if geo["flip"]:
        out, changed = out.rotate(180), True
    if abs(geo["angle"]) >= min_angle:
        fill = 255 if out.mode == "L" else (255, 255, 255)
        out, changed = out.rotate(geo["angle"], resample=Image.BICUBIC, fillcolor=fill), True
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if changed:
        out.save(out_path)
    else:
        Path(out_path).write_bytes(Path(image_path).read_bytes())
    return {**geo, "changed": changed}


# ----------------------------------------------------------------------------------------------- đường kẻ bảng
# Luật dự phòng, CHỈ dùng khi detect_blocks_flex không tách được (giữ nguyên các trang nó đã tách đúng).
WIDE_RIGHT, WIDE_LEFT = 0.75, 0.6   # phiếu A: đường kẻ phủ >= 75% bề rộng dù đoạn ở cột nhãn hơi đứt (chữ "Câu N" sát)
REACH = 0.3   # phiếu B: đoạn mực liền xuất phát trong 3% mép trái phải kéo tới >= 30% bề rộng (qua vạch cột nhãn ~8%);
              # mép trên ô "Câu số" và hàng ô tròn dừng trước vạch (đo: <= 0,09), đường kẻ bảng thật >= 0,4


def _reach(row: np.ndarray) -> float:
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    w = row.size
    ends = [e for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if s <= 0.03 * w]
    return max(ends, default=0) / max(1, w)


def table_rows(im: Image.Image, kind: str) -> tuple[list[tuple[int, int]], int, np.ndarray]:
    """Dải đường kẻ ngang của bảng (toạ độ 1/2) theo luật dự phòng của từng loại phiếu, chiều cao 1/2, mặt nạ mực."""
    from src.blocks import LEFT_COVER, RIGHT_COVER
    from src.blocks_flex import _line_bands
    _, h, acc = _line_bands(im)
    w = acc.shape[1]
    left = acc[:, int(0.01 * w): int(0.08 * w)].mean(axis=1)
    right = acc[:, int(0.12 * w): int(0.98 * w)].mean(axis=1)
    old = (left >= LEFT_COVER) & (right >= RIGHT_COVER)
    if kind == "B":
        is_line = old & np.array([_reach(acc[y]) >= REACH if old[y] else False for y in range(h)])
    else:
        is_line = old | ((left >= WIDE_LEFT) & (right >= WIDE_RIGHT))
    bands, start = [], None
    for y, v in enumerate(is_line):
        if v and start is None:
            start = y
        elif not v and start is not None:
            bands.append((start, y - 1))
            start = None
    if start is not None:
        bands.append((start, h - 1))
    return bands, h, acc


def detect_blocks_v9(image_path: str | Path, kind: str) -> list[tuple[int, int]]:
    """[(y0, y1)] toạ độ ảnh gốc từng ô theo luật dự phòng; [] nếu không tin cậy. Ô biên / tỉ lệ cao thấp như
    detect_blocks_flex."""
    from src.blocks_flex import _is_table_region, _label_rule_column
    im = Image.open(image_path).convert("L")
    bands, h, acc = table_rows(im, kind)
    if len(bands) < 2:
        return []
    min_h = MIN_BLOCK * h
    spans = [(a_end + 1, b_start) for (_, a_end), (b_start, _) in zip(bands, bands[1:]) if b_start - a_end - 1 >= min_h]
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


def split_page(image_path: str | Path, kind: str, work_dir: str | Path) -> tuple[list[tuple[int, int]], Path, dict]:
    """Tách ô có dự phòng: (boxes, ảnh trang dùng để cắt ô, info). Trang detect_blocks_flex đã tách được số ô đúng mẫu
    giữ NGUYÊN (ảnh gốc, cùng kết quả lượt v8); chỉ trang hỏng mới thử lần lượt: xoay/làm thẳng + bộ cũ, rồi luật dự
    phòng theo loại phiếu (trên ảnh đã làm thẳng)."""
    from src.blocks_flex import ALLOWED_BLOCKS, detect_blocks_flex
    image_path = Path(image_path)
    ok = lambda b: len(b) in ALLOWED_BLOCKS.get(kind, (2, 3, 5))  # noqa: E731
    boxes = detect_blocks_flex(image_path)
    if ok(boxes):
        return boxes, image_path, {"layout": "flex"}
    fixed = Path(work_dir) / "pages" / image_path.name
    geo = prepare_page(image_path, fixed)
    for name, fn in (("prep+flex", lambda: detect_blocks_flex(fixed)), ("prep+v9", lambda: detect_blocks_v9(fixed, kind))):
        b = fn()
        if ok(b):
            return b, fixed, {"layout": name, **geo}
    return boxes, image_path, {"layout": "fail", **geo}
