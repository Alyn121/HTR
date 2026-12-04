"""Đợt 1 xử lý ảnh (src/page_prep): chiều trang + góc nghiêng từ ô vuông canh trang, và tách ô dự phòng."""
from pathlib import Path

from PIL import Image, ImageDraw

from src.page_prep import page_geometry, split_page

ROOT = Path(__file__).resolve().parents[1]


def _page() -> Image.Image:
    im = Image.new("L", (2300, 1800), 250)
    d = ImageDraw.Draw(im)
    for x in (60, 2200):                                   # hai ô vuông canh trang ở đáy
        d.rectangle((x, 1650, x + 40, 1690), fill=10)
    d.line((100, 200, 2200, 200), fill=20, width=4)        # một ít nội dung phía trên
    return im


def test_geometry_detects_skew_and_flip():
    skewed = _page().rotate(-0.8, fillcolor=250)             # nghiêng 0,8° theo chiều kim đồng hồ
    g = page_geometry(skewed)
    assert not g["flip"] and g["source"] == "marks" and abs(g["angle"] - 0.8) < 0.15
    assert abs(page_geometry(skewed.rotate(g["angle"], fillcolor=250))["angle"]) < 0.15   # xoay lại theo góc đo → thẳng
    g = page_geometry(_page().rotate(180))                  # trang quét ngược
    assert g["flip"]


def test_split_page_rescues_page_old_detector_missed(tmp_path):
    """lop21_bai02_0001: đường kẻ giữa hai ô đứt ở cột nhãn, bộ tách cũ trả 0 ô; nhãn có 2 câu trong khung."""
    img = next((ROOT / "data").glob("*/images/test/lop21_bai02_0001.png"))
    boxes, used, info = split_page(img, "A", tmp_path)
    assert len(boxes) == 2 and info["layout"].startswith("prep")
