"""Phân đoạn nét gạch xóa trong ô bằng U-Net (ResNet18 cho v1–v3; ConvNeXt-Tiny / ResNet34-ASPP + StripPooling RGB cho v4).

Huấn luyện:
  - v1–v3: scripts/strike_seg_train.py
  - v4   : scripts/strike_seg_v4_train.py (RGB SCALE_V4=0.6, Focal+Tversky, pseudo-label + hard-neg, Flip-TTA)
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
SCALE, H, W = 0.4, 352, 928          # v1–v3: thu về 0,4, đệm về 352×928 (bội của 32)
SCALE_V4, H_V4, W_V4 = 0.6, 512, 1280  # v4: giữ nét bút mảnh + 3 kênh RGB, đệm về 512×1280 (bội của 32)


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


def to_arrays_v4(
    im: Image.Image,
    mask: Image.Image | None = None,
    ignore_mask: Image.Image | None = None,
    scale: float = SCALE_V4,
    H: int = H_V4,
    W: int = W_V4,
):
    """(x 3×H×W RGB, nhãn H×W, vùng hợp lệ H×W, hệ số thu). Mực đậm = 1, đệm = 0; ignore_mask >= 128 loại khỏi loss."""
    s = min(scale, H / im.height, W / im.width)
    w, h = max(1, round(im.width * s)), max(1, round(im.height * s))
    rgb = np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.float32)
    x = np.zeros((3, H, W), np.float32)
    x[:, :h, :w] = ((255.0 - rgb) / 255.0).transpose(2, 0, 1)
    valid = np.zeros((H, W), np.float32)
    valid[:h, :w] = 1.0
    if ignore_mask is not None:
        ign = np.asarray(ignore_mask.resize((w, h), Image.NEAREST), dtype=np.float32) >= 128
        valid[:h, :w][ign] = 0.0
    y = np.zeros((H, W), np.float32)
    if mask is not None:
        y[:h, :w] = np.asarray(mask.resize((w, h), Image.BILINEAR), dtype=np.float32) >= 128
    return x, y, valid, s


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


def build_model_v4(arch: str = "convnext_tiny", pretrained: bool = False):
    """Kiến trúc v4 nhận RGB (B, 3, H, W) → logits (B, H, W): ConvNeXt-Tiny hoặc ResNet34-ASPP + StripPooling."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    def _blk(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o),
            nn.GELU(),
            nn.Conv2d(o, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o),
            nn.GELU(),
        )

    class StripPooling(nn.Module):
        def __init__(self, ch: int):
            super().__init__()
            mid = max(32, ch // 4)
            self.ph = nn.AdaptiveAvgPool2d((None, 1))
            self.pw = nn.AdaptiveAvgPool2d((1, None))
            self.ch_conv = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.GELU())
            self.cw_conv = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.GELU())
            self.fuse = nn.Sequential(nn.Conv2d(ch + mid, ch, 1, bias=False), nn.BatchNorm2d(ch), nn.GELU())

        def forward(self, x):
            h, w = x.shape[-2:]
            xh = F.interpolate(self.ch_conv(self.ph(x)), size=(h, w), mode="bilinear", align_corners=False)
            xw = F.interpolate(self.cw_conv(self.pw(x)), size=(h, w), mode="bilinear", align_corners=False)
            return self.fuse(torch.cat([x, xh + xw], dim=1))

    if arch == "convnext_tiny":
        class UNetConvNeXtTiny(nn.Module):
            def __init__(self):
                super().__init__()
                cn = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
                self.s0, self.s1 = cn.features[0], cn.features[1]
                self.s2, self.s3 = cn.features[2], cn.features[3]
                self.s4, self.s5 = cn.features[4], cn.features[5]
                self.s6, self.s7 = cn.features[6], cn.features[7]
                self.strip = StripPooling(768)
                self.d4 = _blk(768 + 384, 384)
                self.d3 = _blk(384 + 192, 192)
                self.d2 = _blk(192 + 96, 96)
                self.d1 = _blk(96, 48)
                self.head = nn.Conv2d(48, 1, 1)

            def forward(self, x):
                h, w = x.shape[-2:]
                x = (x - 0.15) / 0.28
                c1 = self.s1(self.s0(x))   # 1/4, 96
                c2 = self.s3(self.s2(c1))  # 1/8, 192
                c3 = self.s5(self.s4(c2))  # 1/16, 384
                c4 = self.strip(self.s7(self.s6(c3)))  # 1/32, 768

                def up(a, b):
                    return torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1)

                d = self.d4(up(c4, c3))
                d = self.d3(up(d, c2))
                d = self.d2(up(d, c1))
                d = self.d1(F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False))
                return F.interpolate(self.head(d), size=(h, w), mode="bilinear", align_corners=False)[:, 0]

        return UNetConvNeXtTiny()

    if arch == "resnet34_aspp":
        class UNetR34ASPP(nn.Module):
            def __init__(self):
                super().__init__()
                r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
                self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
                self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
                self.b1 = nn.Sequential(nn.Conv2d(512, 128, 1, bias=False), nn.BatchNorm2d(128), nn.GELU())
                self.b3 = nn.Sequential(nn.Conv2d(512, 128, 3, padding=3, dilation=3, bias=False), nn.BatchNorm2d(128), nn.GELU())
                self.b6 = nn.Sequential(nn.Conv2d(512, 128, 3, padding=6, dilation=6, bias=False), nn.BatchNorm2d(128), nn.GELU())
                self.strip = StripPooling(512)
                self.aspp_proj = nn.Sequential(nn.Conv2d(512 + 384, 512, 1, bias=False), nn.BatchNorm2d(512), nn.GELU())
                self.d4 = _blk(512 + 256, 256)
                self.d3 = _blk(256 + 128, 128)
                self.d2 = _blk(128 + 64, 64)
                self.d1 = _blk(64 + 64, 64)
                self.head = nn.Conv2d(64, 1, 1)

            def forward(self, x):
                h, w = x.shape[-2:]
                x = (x - 0.15) / 0.28
                s = self.stem(x)
                e1 = self.l1(self.pool(s))
                e2 = self.l2(e1)
                e3 = self.l3(e2)
                e4 = self.l4(e3)
                e4 = self.aspp_proj(torch.cat([self.strip(e4), self.b1(e4), self.b3(e4), self.b6(e4)], dim=1))

                def up(a, b):
                    return torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1)

                d = self.d4(up(e4, e3))
                d = self.d3(up(d, e2))
                d = self.d2(up(d, e1))
                d = self.d1(up(d, s))
                return F.interpolate(self.head(d), size=(h, w), mode="bilinear", align_corners=False)[:, 0]

        return UNetR34ASPP()

    raise ValueError(f"Unsupported v4 arch: {arch}")


def mil_score(logits, valid, frac: float = 0.002, kmin: int = 30):
    """Điểm cấp ô = trung bình top-k logit trong vùng hợp lệ (k = 0,2% số điểm, >= 30)."""
    flat = logits.masked_fill(valid < 0.5, -1e4).flatten(1)
    k = max(kmin, int(frac * float(valid[0].sum())))
    return flat.topk(k, dim=1).values.mean(1)


def mil_score_per_image(logits, valid, frac: float = 0.002, kmin: int = 30):
    """Tính MIL top-k theo đúng kích thước hợp lệ của từng ảnh trong batch."""
    import torch
    flat = logits.masked_fill(valid < 0.5, -1e4).flatten(1)
    counts = (valid >= 0.5).flatten(1).sum(1)
    outs = []
    for i in range(flat.shape[0]):
        n_val = max(1, int(counts[i].item()))
        k = max(1, min(n_val, max(kmin, int(frac * n_val))))
        outs.append(flat[i].topk(k).values.mean())
    return torch.stack(outs, dim=0)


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
    """Mô hình đã nạp + ngưỡng (models/strike_seg_unet_r18.json hoặc cấu hình v4: th, th_high, arch, TTA/ensemble)."""
    _lock = threading.Lock()   # ponytail: một mô hình dùng chung cho mọi luồng trang, khoá toàn cục; ~10 ms/ô trên GPU

    def __init__(self, model, device: str, th: float, th_high: float, meta: dict | None = None,
                 extra_models: list[tuple[object, dict]] | None = None):
        self.model, self.device, self.th, self.th_high = model, device, th, th_high
        self.meta = meta or {}
        self.arch = self.meta.get("arch", "unet_r18")
        self.tta_hflip = bool(self.meta.get("tta_hflip", False))
        self.min_px = int(self.meta.get("min_px", 20))
        self.min_mean = float(self.meta.get("min_mean", 0.85))
        self.pix_th = float(self.meta.get("pix_th", 0.5))
        self.extra_models = extra_models or []

    @classmethod
    def load(cls, ckpt: Path = CKPT, device: str | None = None) -> "StrikeSeg | None":
        try:
            import torch
        except ImportError:
            return None
        ckpt = Path(ckpt)
        is_json = ckpt.suffix.lower() == ".json"
        meta_p = ckpt if is_json else ckpt.with_suffix(".json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        ens_specs = list(meta.get("ensemble_ckpts") or [])
        ckpt_is_weights = (not is_json) and ckpt.exists()
        if not ckpt_is_weights and not ens_specs:
            return None
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

        def _load_one(path: Path, arch_name: str):
            m = build_model() if arch_name == "unet_r18" else build_model_v4(arch_name)
            m = m.to(dev)
            state = torch.load(path, map_location=dev, weights_only=True)
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
            m.eval()
            return m

        arch = meta.get("arch", "unet_r18")
        extra_models = []
        if ckpt_is_weights:
            primary_model = _load_one(ckpt, arch)
        else:
            first_spec = ens_specs[0]
            p0 = Path(first_spec["ckpt"])
            if not p0.is_absolute():
                p0 = ckpt.parent / p0
            primary_model = _load_one(p0, first_spec.get("arch", arch))
            ens_specs = ens_specs[1:]

        for spec in ens_specs:
            ep = Path(spec["ckpt"])
            if not ep.is_absolute():
                ep = ckpt.parent / ep
            if ep.exists():
                extra_models.append((_load_one(ep, spec.get("arch", arch)), spec))

        return cls(primary_model, dev, float(meta.get("th", 0.5)), float(meta.get("th_high", 0.8)),
                   meta=meta, extra_models=extra_models)

    def _predict_single(self, model, im: Image.Image, arch: str, spec_meta: dict) -> tuple[float, np.ndarray, float]:
        import torch
        if arch == "unet_r18":
            x, _, valid, s = to_arrays(im if im.mode in ("L", "RGB") else im.convert("RGB"))
            xt = torch.from_numpy(x)[None].to(self.device)
            vt = torch.from_numpy(valid)[None].to(self.device)
            lg = model(xt).float()
            score = float(torch.sigmoid(mil_score(lg, vt))[0])
            pm = torch.sigmoid(lg[0]).cpu().numpy() * valid
            return score, pm, s

        sc = float(spec_meta.get("scale", SCALE_V4))
        hh = int(spec_meta.get("height", H_V4))
        ww = int(spec_meta.get("width", W_V4))
        x, _, valid, s = to_arrays_v4(im, scale=sc, H=hh, W=ww)
        xt = torch.from_numpy(x)[None].to(self.device)
        vt = torch.from_numpy(valid)[None].to(self.device)
        lg = model(xt).float()
        pm = torch.sigmoid(lg[0]).cpu().numpy()
        if self.tta_hflip:
            lg_f = model(torch.flip(xt, dims=[3])).float()
            lg_f = torch.flip(lg_f, dims=[2])
            pm = 0.5 * (pm + torch.sigmoid(lg_f[0]).cpu().numpy())
            lg = 0.5 * (lg + lg_f)
        score = float(torch.sigmoid(mil_score_per_image(lg, vt))[0])
        return score, pm * valid, s

    def predict(self, im: Image.Image) -> tuple[float, np.ndarray, float]:
        """(điểm cấp ô, bản đồ xác suất H×W trong vùng hợp lệ, hệ số thu)."""
        import torch
        with self._lock, torch.inference_mode():
            sc, pm, s = self._predict_single(self.model, im, self.arch, self.meta)
            if not self.extra_models:
                return sc, pm, s
            scores, pms = [sc], [pm]
            for em, sm in self.extra_models:
                e_sc, e_pm, _ = self._predict_single(em, im, sm.get("arch", self.arch), sm)
                scores.append(e_sc)
                pms.append(e_pm)
            return float(np.mean(scores)), np.mean(pms, axis=0), s

    def cell(self, im: Image.Image) -> tuple[float, list[dict]]:
        score, pm, s = self.predict(im)
        return score, mask_boxes(pm, s, th=self.pix_th, min_px=self.min_px, min_mean=self.min_mean)
