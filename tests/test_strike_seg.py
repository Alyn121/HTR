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


def test_v4_arrays_and_models():
    from src.strike_seg import H_V4, W_V4, to_arrays_v4

    im = Image.new("RGB", (600, 300), (245, 245, 245))
    mask = Image.new("L", (600, 300), 0)
    ign = Image.new("L", (600, 300), 0)
    ign.paste(128, (0, 0, 50, 50))
    x, y, valid, s = to_arrays_v4(im, mask=mask, ignore_mask=ign)
    assert x.shape == (3, H_V4, W_V4)
    assert y.shape == (H_V4, W_V4)
    assert valid.shape == (H_V4, W_V4)
    assert valid[0, 0] == 0.0 and valid[100, 100] == 1.0 and s > 0

    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.strike_seg import build_model_v4, mil_score_per_image

    xt = torch.zeros((2, 3, 256, 384), dtype=torch.float32)
    vt = torch.ones((2, 256, 384), dtype=torch.float32)
    for arch in ("convnext_tiny", "resnet34_aspp"):
        m = build_model_v4(arch, pretrained=False).eval()
        out = m(xt)
        assert out.shape == (2, 256, 384)
        ms = mil_score_per_image(out, vt)
        assert ms.shape == (2,)


def test_v4_ensemble_json_load(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.strike_seg import StrikeSeg, build_model_v4

    m_cnx = build_model_v4("convnext_tiny", pretrained=False).eval()
    m_r34 = build_model_v4("resnet34_aspp", pretrained=False).eval()
    p_cnx = tmp_path / "cnx.pt"
    p_r34 = tmp_path / "r34.pt"
    torch.save(m_cnx.state_dict(), p_cnx)
    torch.save(m_r34.state_dict(), p_r34)

    ens_json = tmp_path / "ens.json"
    import json
    ens_json.write_text(json.dumps({
        "arch": "convnext_tiny",
        "th": 0.3,
        "th_high": 0.4,
        "pix_th": 0.5,
        "min_px": 16,
        "min_mean": 0.55,
        "tta_hflip": False,
        "ensemble_ckpts": [
            {"arch": "convnext_tiny", "ckpt": "cnx.pt"},
            {"arch": "resnet34_aspp", "ckpt": "r34.pt"},
        ],
    }), encoding="utf-8")

    seg = StrikeSeg.load(ens_json, device="cpu")
    assert seg is not None and len(seg.extra_models) == 1
    im = Image.new("RGB", (320, 160), (245, 245, 245))
    sc, boxes = seg.cell(im)
    assert isinstance(sc, float) and isinstance(boxes, list)


def test_v4_ema_buffer_sync():
    torch = pytest.importorskip("torch")
    import copy
    bn = torch.nn.BatchNorm2d(3)
    ema_bn = copy.deepcopy(bn).eval()
    bn.train()
    _ = bn(torch.randn(4, 3, 8, 8) + 3.5)
    assert not torch.allclose(ema_bn.running_mean, bn.running_mean)
    with torch.no_grad():
        for eb, mb in zip(ema_bn.buffers(), bn.buffers()):
            eb.copy_(mb)
    assert torch.allclose(ema_bn.running_mean, bn.running_mean)
    assert torch.allclose(ema_bn.running_var, bn.running_var)

