import numpy as np
from PIL import Image

from src import blocks_flex as bf


def sheet(h=1000, w=1200, lines=(), rule_x=None, rule_span=None, footer=False):
    """Ảnh phiếu giả: nền trắng, đường kẻ ngang đậm chạy hết bề rộng, vạch dọc cột nhãn, chân trang tùy chọn."""
    a = np.full((h, w), 255, np.uint8)
    for y in lines:
        a[y:y + 4, :] = 0
    if rule_x is not None:
        y0, y1 = rule_span or (0, h)
        a[y0:y1, rule_x:rule_x + 3] = 0
    if footer:
        a[h - 80:h - 20, 20:80] = 0       # ô vuông canh lề ở chân trang, không phải đường kẻ
    return a


def save(tmp_path, a, name="x.png"):
    p = tmp_path / name
    Image.fromarray(a).save(p)
    return p


def test_footer_below_table_is_not_a_block(tmp_path):
    # Viền trên, đường giữa, viền dưới; vạch dọc chỉ trong bảng; vùng trống 40% bên dưới (lỗi của src/blocks.py)
    a = sheet(lines=(4, 300, 596), rule_x=120, rule_span=(4, 600), footer=True)
    boxes = bf.detect_blocks_flex(save(tmp_path, a))
    assert len(boxes) == 2
    assert boxes[0][0] > 8 and boxes[1][1] <= 600
    assert max(y1 - y0 for y0, y1 in boxes) < 330


def test_five_rows_with_outer_borders(tmp_path):
    a = sheet(lines=(4, 120, 236, 352, 468, 584), rule_x=120, rule_span=(4, 588), footer=True)
    assert len(bf.detect_blocks_flex(save(tmp_path, a))) == 5


def test_edge_rows_without_outer_borders_kept_when_rule_continues(tmp_path):
    # Kiểu ảnh cũ cắt sát bảng: chỉ có đường kẻ giữa, vạch dọc chạy suốt → hàng đầu/cuối vẫn là ô
    a = sheet(lines=(330, 660), rule_x=120)
    assert len(bf.detect_blocks_flex(save(tmp_path, a))) == 3


def test_no_lines_returns_empty_and_crop_writes_nothing(tmp_path):
    p = save(tmp_path, sheet())
    assert bf.detect_blocks_flex(p) == []
    assert bf.crop_blocks_flex(p, tmp_path / "cache") == []


def test_crop_blocks_flex_saves_and_reuses_cache(tmp_path):
    p = save(tmp_path, sheet(lines=(4, 300, 596), rule_x=120, rule_span=(4, 600), footer=True))
    paths = bf.crop_blocks_flex(p, tmp_path / "cache")
    assert [q.name for q in paths] == ["b00.png", "b01.png"] and all(q.exists() for q in paths)
    mtimes = [q.stat().st_mtime_ns for q in paths]
    assert bf.crop_blocks_flex(p, tmp_path / "cache") == paths
    assert [q.stat().st_mtime_ns for q in paths] == mtimes   # dùng lại cache, không cắt lại


def test_allowed_blocks_per_sheet_kind():
    assert 5 in bf.ALLOWED_BLOCKS["A"] and 2 in bf.ALLOWED_BLOCKS["A"]
    assert 2 in bf.ALLOWED_BLOCKS["B"] and 6 not in bf.ALLOWED_BLOCKS["A"]
