"""Bước 2b bằng U-Net (src/strike_seg): khung từ bản đồ xác suất; nạp checkpoint và khoanh nét gạch thật (cần torch)."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.strike_seg import mask_boxes

ROOT = Path(__file__).resolve().parents[1]


def test_mask_boxes_joins_strokes_and_drops_specks():
    pm = np.zeros((100, 400), np.float32)
    pm[50:53, 40:100] = 0.9
    pm[50:53, 104:160] = 0.9     # một nét gạch đứt 4 điểm → một khung
    pm[10:12, 300:303] = 0.9                               # chấm lẻ 6 điểm → bỏ
    boxes = mask_boxes(pm, s=0.5)
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]["bbox"]
    assert x0 <= 80 and x1 >= 318 and y0 <= 100 and y1 >= 104    # toạ độ ô gốc = toạ độ bản đồ / 0,5


def test_unet_finds_drawn_strike():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.strike_seg import StrikeSeg
    seg = StrikeSeg.load(device="cpu")
    if seg is None:
        pytest.skip("chưa có models/strike_seg_unet_r18.pt")
    cell = next((ROOT / "results_v8_trace/strike_cells").glob("*/b00.png"), None)
    if cell is None:
        pytest.skip("chưa có ảnh ô cắt")
    im = Image.open(cell).convert("RGB")
    clean_score, _ = seg.cell(im)
    d = ImageDraw.Draw(im)
    w = im.width
    d.line((int(0.15 * w), im.height // 3, int(0.45 * w), im.height // 3 + 4), fill=(20, 20, 90), width=6)
    struck_score, boxes = seg.cell(im)
    assert struck_score > clean_score and boxes
