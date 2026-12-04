"""Phân đoạn nét gạch xóa trong ô bằng U-Net (encoder ResNet18) — thay ConvMLP + bộ định vị theo luật cho lời nhắc gạch.

Huấn luyện: scripts/strike_seg_train.py (ô thật train của gt_v3 + gạch tổng hợp trên ô sạch cùng người viết + MIL trên ô
có gạch). Test (chấm một lần): AP mức ô 0,869 (ConvMLP 0,643).
Dùng trong pipeline: StrikeSeg.load() → .cell(ảnh ô) → (điểm cấp ô, khung các vùng gạch theo toạ độ ô).
Cần torch + torchvision; không có thì load() trả None và pipeline quay về luật cũ.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "models/strike_seg_unet_r18.pt"
SCALE, H, W = 0.4, 352, 928          # ô thu về 0,4 (nét gạch 4–8 px gốc còn 2–3 px), đệm về 352×928 (bội của 32)


def to_arrays(im: Image.Image, mask: Image.Image | None = None):
    """(x 1×H×W, nhãn H×W, vùng hợp lệ H×W, hệ số thu). Ảnh xám, mực = 1, đệm 0."""
    s = min(SCALE, H / im.height, W / im.width)
    w, h = max(1, round(im.width * s)), max(1, round(im.height * s))
    g = np.asarray(im.convert("L").resize((w, h), Image.BILINEAR), dtype=np.float32)
    x = np.zeros((H, W), np.float32)
    x[:h, :w] = (255.0 - g) / 255.0
    valid = np.zeros((H, W), np.float32)
    valid[:h, :w] = 1
    y = np.zeros((H, W), np.float32)
    if mask is not None:
        y[:h, :w] = np.asarray(mask.resize((w, h), Image.BILINEAR), dtype=np.float32) >= 128
    return x[None], y, valid, s


def build_model(pretrained: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class UNetR18(nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)        # 1/2, 64
            self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4

            def blk(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                     nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
            self.d4, self.d3 = blk(512 + 256, 256), blk(256 + 128, 128)
            self.d2, self.d1 = blk(128 + 64, 64), blk(64 + 64, 64)
            self.head = nn.Conv2d(64, 1, 1)

        def forward(self, x):
            x = (x.repeat(1, 3, 1, 1) - 0.2) / 0.3
            s = self.stem(x)
            e1 = self.l1(self.pool(s))
            e2 = self.l2(e1)
            e3 = self.l3(e2)
            e4 = self.l4(e3)

            def up(a, b):
                return torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)

            d = self.d4(up(e4, e3))
            d = self.d3(up(d, e2))
            d = self.d2(up(d, e1))
            d = self.d1(up(d, s))
            return F.interpolate(self.head(d), scale_factor=2, mode="bilinear", align_corners=False)[:, 0]

    return UNetR18()


def mil_score(logits, valid, frac: float = 0.002, kmin: int = 30):
    """Điểm cấp ô = trung bình top-k logit trong vùng hợp lệ (k = 0,2% số điểm, >= 30)."""
    flat = logits.masked_fill(valid < 0.5, -1e4).flatten(1)
    k = max(kmin, int(frac * float(valid[0].sum())))
    return flat.topk(k, dim=1).values.mean(1)


def mask_boxes(pm: np.ndarray, s: float, th: float = 0.5, min_px: int = 20, join: int = 6,
               min_mean: float = 0.85) -> list[dict]:
    """Khung (toạ độ ô gốc) các vùng xác suất >= th: nối các nét cách nhau <= join điểm theo chiều ngang, bỏ vùng
    < min_px điểm và vùng có xác suất trung bình < min_mean (thường là gạch phân số: nhỏ, 0,75–0,79). min_mean chọn
    trên dev: F1 mức ô 0,828 -> 0,836, khung ở ô sạch 64 -> 42."""
    from src.strike_localize import components
    m = pm >= th
    if int(m.sum()) < min_px:
        return []
    grown = m.copy()
    for d in range(1, join + 1):
        grown[:, d:] |= m[:, :-d]
        grown[:, :-d] |= m[:, d:]
    labels, stats = components(grown)
    out = []
    for st in stats:
        own = m & (labels == st["label"])
        n = int(own.sum())
        mean = float(pm[own].mean())
        if n >= min_px and mean >= min_mean:
            out.append({"bbox": (int(st["x0"] / s) - 3, int(st["y0"] / s) - 3, int((st["x1"] + 1) / s) + 3,
                                 int((st["y1"] + 1) / s) + 3), "kind": "unet", "score": n, "mean": round(mean, 4)})
    return out


class StrikeSeg:
    """Mô hình đã nạp + ngưỡng (models/strike_seg_unet_r18.json: th = có gạch, th_high = tin cậy cao; chọn trên dev)."""
    _lock = threading.Lock()   # ponytail: một mô hình dùng chung cho mọi luồng trang, khoá toàn cục; ~10 ms/ô trên GPU

    def __init__(self, model, device: str, th: float, th_high: float):
        self.model, self.device, self.th, self.th_high = model, device, th, th_high

    @classmethod
    def load(cls, ckpt: Path = CKPT, device: str | None = None) -> "StrikeSeg | None":
        try:
            import torch
        except ImportError:
            return None
        ckpt = Path(ckpt)
        if not ckpt.exists():
            return None
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model().to(dev)
        state = torch.load(ckpt, map_location=dev, weights_only=True)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        model.eval()
        meta_p = ckpt.with_suffix(".json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        return cls(model, dev, float(meta.get("th", 0.5)), float(meta.get("th_high", 0.8)))

    def predict(self, im: Image.Image) -> tuple[float, np.ndarray, float]:
        """(điểm cấp ô, bản đồ xác suất H×W trong vùng hợp lệ, hệ số thu)."""
        import torch
        x, _, valid, s = to_arrays(im if im.mode in ("L", "RGB") else im.convert("RGB"))
        with self._lock, torch.inference_mode():
            lg = self.model(torch.from_numpy(x)[None].to(self.device)).float()
            v = torch.from_numpy(valid)[None].to(self.device)
            score = float(torch.sigmoid(mil_score(lg, v))[0])
            pm = torch.sigmoid(lg[0]).cpu().numpy() * valid
        return score, pm, s

    def cell(self, im: Image.Image) -> tuple[float, list[dict]]:
        score, pm, s = self.predict(im)
        return score, mask_boxes(pm, s)
