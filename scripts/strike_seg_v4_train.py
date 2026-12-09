"""Huấn luyện & hiệu chuẩn U-Net v4 phân đoạn nét gạch xóa (ConvNeXt-Tiny / ResNet34-ASPP + StripPooling RGB).

Các lệnh:
  pseudo    : sinh mặt nạ giả 3 mức (0 / 255 / 128=ignore) trên các ô thật có gạch của tập train (zero leak dev/test)
  train     : huấn luyện RGB SCALE_V4=0.6 với Focal+Tversky+MIL, alpha-blended strokes, hard negatives, EMA & resume
  eval      : đánh giá trên dev/test với Horizontal Flip TTA (hỗ trợ 1 hoặc nhiều --ckpt arch=path để ensemble)
  calibrate : quét ngưỡng (pix_th, min_px, min_mean, th, th_high) trên dev và ghi file .json chuẩn cho StrikeSeg.load()
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.strike_seg_train import ap, cm  # noqa: E402
from src.strike_seg import (  # noqa: E402
    H_V4,
    SCALE_V4,
    W_V4,
    StrikeSeg,
    build_model_v4,
    mask_boxes,
    mil_score_per_image,
    to_arrays_v4,
)

KINDS = ["đơn", "kép", "nghiêng", "chéo", "chữ X", "lượn sóng", "zigzag", "tô rối", "tô đen"]
KIND_W = [0.20, 0.10, 0.12, 0.10, 0.10, 0.10, 0.10, 0.10, 0.08]


def resolve_cells_path(cells_arg: str | None) -> Path:
    if cells_arg and Path(cells_arg).is_file():
        return Path(cells_arg)
    for cand in (
        ROOT / "results_v8_trace/strike_seg/cells.json",
        ROOT / "data/strike_seg_cells_portable.json",
    ):
        if cand.is_file():
            return cand
    raise SystemExit("Không thấy cells.json hay data/strike_seg_cells_portable.json")


def resolve_img_path(row: dict) -> Path:
    p = Path(row.get("path", ""))
    if p.is_file():
        return p
    rel = ROOT / f"data/ft_v8/work/blocks/{row['sid']}/b{int(row['ci']):02d}.png"
    if rel.is_file():
        return rel
    return p


def _sample_ink_rgba(im: Image.Image, x0: int, y0: int, x1: int, y1: int, rnd: random.Random) -> tuple[int, int, int, int]:
    rgb = np.asarray(im)
    sub = rgb[max(0, y0):min(im.height, y1), max(0, x0):min(im.width, x1)]
    dark = sub.mean(axis=2) < 145 if sub.size else None
    if dark is not None and dark.any():
        med = np.median(sub[dark], axis=0)
        r, g, b = (int(np.clip(med[c] + rnd.randint(-12, 12), 5, 130)) for c in range(3))
    else:
        r, g, b = 28, 32, 96
    alpha = rnd.randint(165, 235)
    return r, g, b, alpha


def _curve(p0, p1, bend, n=24):
    (x0, y0), (x1, y1) = p0, p1
    mx, my, dx, dy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    L = max((dx * dx + dy * dy) ** 0.5, 1)
    cx, cy = mx - dy / L * bend, my + dx / L * bend
    return [
        ((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t * t * x1, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t * t * y1)
        for t in np.linspace(0, 1, n)
    ]


def _composite_overlay(im: Image.Image, overlay: Image.Image, rnd: random.Random) -> Image.Image:
    if rnd.random() < 0.7:
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=rnd.uniform(0.35, 0.75)))
    return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")


def draw_strike_realistic(im: Image.Image, mask: Image.Image, oy, ox, a, b, x0, x1, kind, rnd) -> Image.Image:
    gx0, gx1 = ox + 2 * x0 - 6, ox + 2 * x1 + 6
    h = 2 * (b - a)
    top, bot = oy + 2 * a, oy + 2 * b
    yc = top + h * rnd.uniform(0.42, 0.58)
    col = _sample_ink_rgba(im, gx0, top, gx1, bot, rnd)
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    di, dm = ImageDraw.Draw(overlay), ImageDraw.Draw(mask)
    w = rnd.randint(2, 6)

    def stroke(pts):
        jit = [(x + rnd.uniform(-1.5, 1.5), y + rnd.uniform(-1.5, 1.5)) for x, y in pts]
        di.line(jit, fill=col, width=w, joint="curve")
        dm.line(jit, fill=255, width=w + 2, joint="curve")

    if kind == "tô đen":
        cx, cy = (gx0 + gx1) / 2, (top + bot) / 2
        rx, ry = (gx1 - gx0) / 2 + 4, 0.42 * (bot - top)
        pts = [(cx + rx * rnd.uniform(0.85, 1.1) * np.cos(t), cy + ry * rnd.uniform(0.8, 1.1) * np.sin(t))
               for t in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
        di.polygon(pts, fill=col)
        dm.polygon(pts, fill=255)
    elif kind in ("chéo", "chữ X"):
        stroke(_curve((gx0, bot - 0.1 * h), (gx1, top + 0.1 * h), rnd.uniform(-0.1, 0.1) * h))
        if kind == "chữ X":
            stroke(_curve((gx0, top + 0.1 * h), (gx1, bot - 0.1 * h), rnd.uniform(-0.1, 0.1) * h))
    elif kind == "lượn sóng":
        per = max(0.6 * h, 10)
        stroke([(x, yc + 0.15 * h * np.sin(2 * np.pi * (x - gx0) / per)) for x in np.linspace(gx0, gx1, 40)])
    elif kind == "tô rối":
        for _ in range(rnd.randint(2, 3)):
            n = max(4, int((gx1 - gx0) / max(4, 0.22 * h)))
            ph = rnd.uniform(-0.1, 0.1) * h
            stroke([(x, yc + ph + (0.32 * h if k % 2 else -0.32 * h)) for k, x in enumerate(np.linspace(gx0, gx1, n + 1))])
    elif kind == "zigzag":
        n = max(3, int((gx1 - gx0) / max(h, 8)))
        stroke([(x, yc + (0.3 * h if k % 2 else -0.3 * h)) for k, x in enumerate(np.linspace(gx0, gx1, 2 * n + 1))])
    else:
        slope = rnd.uniform(-0.15, 0.15) * h * (3 if kind == "nghiêng" else 1)
        for off in ([0.0] if kind != "kép" else [-0.15 * h, 0.15 * h]):
            stroke(_curve((gx0, yc + off - slope), (gx1, yc + off + slope), rnd.uniform(-0.15, 0.15) * h))
    return _composite_overlay(im, overlay, rnd)


def draw_block_strike_v4(im: Image.Image, mask: Image.Image, oy: int, ox: int, all_units: list, kind: str, rnd: random.Random) -> Image.Image:
    """Gạch khối đa dòng với nét alpha-blended; mask bám chặt nét gạch thực thay vì tô mù toàn bộ hình chữ nhật."""
    lines = sorted({(u[0], u[1]) for u in all_units})
    if len(lines) < 2:
        a, b = lines[0]
        lw = [u for u in all_units if (u[0], u[1]) == (a, b)]
        return draw_strike_realistic(im, mask, oy, ox, a, b, lw[0][2], lw[-1][3], "chữ X", rnd)

    k_lines = rnd.randint(2, min(5, len(lines)))
    s_idx = rnd.randrange(len(lines) - k_lines + 1)
    chosen = set(lines[s_idx:s_idx + k_lines])
    block_units = [u for u in all_units if (u[0], u[1]) in chosen]
    y0 = oy + 2 * min(u[0] for u in block_units)
    y1 = oy + 2 * max(u[1] for u in block_units)
    x0 = max(0, ox + 2 * min(u[2] for u in block_units) - 8)
    x1 = min(im.width, ox + 2 * max(u[3] for u in block_units) + 8)

    col = _sample_ink_rgba(im, x0, y0, x1, y1, rnd)
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    di, dm = ImageDraw.Draw(overlay), ImageDraw.Draw(mask)
    w = rnd.randint(3, 7)

    def _bstroke(p0, p1):
        pts = _curve(p0, p1, rnd.uniform(-0.08, 0.08) * max(1, y1 - y0))
        jit = [(x + rnd.uniform(-2.0, 2.0), y + rnd.uniform(-2.0, 2.0)) for x, y in pts]
        di.line(jit, fill=col, width=w, joint="curve")
        dm.line(jit, fill=255, width=w + 5, joint="curve")

    if kind == "block_X":
        _bstroke((x0, y0), (x1, y1))
        _bstroke((x0, y1), (x1, y0))
    elif kind == "block_box_X":
        di.rectangle((x0, y0, x1, y1), outline=col, width=max(2, w - 1))
        dm.rectangle((x0, y0, x1, y1), outline=255, width=w + 3)
        _bstroke((x0, y0), (x1, y1))
        _bstroke((x0, y1), (x1, y0))
    else:
        _bstroke((x0, y1), (x1, y0))
        if rnd.random() < 0.5:
            _bstroke((x0 + 12, y1), (x1 - 12, y0))
    return _composite_overlay(im, overlay, rnd)


def draw_hard_negative(row: dict, rnd: random.Random) -> Image.Image:
    """Mẫu âm khó (mask = 0): gạch chân, gạch phân số, hoặc ngoặc ma trận cao."""
    im = Image.open(resolve_img_path(row)).convert("RGB")
    units = row.get("units") or []
    if not units:
        return im
    oy, ox = row["oy"], row["ox"]
    lines = sorted({(u[0], u[1]) for u in units})
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    di = ImageDraw.Draw(overlay)
    mode = rnd.choice(["underline", "fraction_bar", "matrix_brackets"])

    if mode == "matrix_brackets" and len(lines) >= 2:
        k_lines = rnd.randint(2, min(4, len(lines)))
        s_idx = rnd.randrange(len(lines) - k_lines + 1)
        bu = [u for u in units if (u[0], u[1]) in set(lines[s_idx:s_idx + k_lines])]
        y0 = oy + 2 * min(u[0] for u in bu)
        y1 = oy + 2 * max(u[1] for u in bu)
        x0 = max(2, ox + 2 * min(u[2] for u in bu) - 10)
        x1 = min(im.width - 3, ox + 2 * max(u[3] for u in bu) + 10)
        col = _sample_ink_rgba(im, x0, y0, x1, y1, rnd)
        w = rnd.randint(2, 4)
        cap = 8
        di.line([(x0 + cap, y0), (x0, y0), (x0, y1), (x0 + cap, y1)], fill=col, width=w, joint="curve")
        di.line([(x1 - cap, y0), (x1, y0), (x1, y1), (x1 - cap, y1)], fill=col, width=w, joint="curve")
    else:
        a, b = rnd.choice(lines)
        lw = [u for u in units if (u[0], u[1]) == (a, b)]
        k = rnd.randint(1, min(4, len(lw)))
        s = rnd.randrange(len(lw) - k + 1)
        x0, x1 = ox + 2 * lw[s][2] - 4, ox + 2 * lw[s + k - 1][3] + 4
        col = _sample_ink_rgba(im, x0, oy + 2 * a, x1, oy + 2 * b, rnd)
        w = rnd.randint(2, 4)
        if mode == "fraction_bar":
            y = oy + 2 * b + rnd.uniform(2, 6)
            di.line([(x0, y), (x1, y)], fill=col, width=w)
            di.line([(x0 + 6, y + 6), (x1 - 6, y + 8)], fill=col, width=max(2, w - 1))
        else:
            y = oy + 2 * b + rnd.uniform(2, 7)
            di.line([(x0, y + rnd.uniform(-2, 2)), ((x0 + x1) / 2, y + rnd.uniform(-2, 2)), (x1, y + rnd.uniform(-2, 2))],
                    fill=col, width=w, joint="curve")
    return _composite_overlay(im, overlay, rnd)


def synth_v4(row: dict, rnd: random.Random, block_prob: float = 0.25):
    im = Image.open(resolve_img_path(row)).convert("RGB")
    mask = Image.new("L", im.size, 0)
    units = row["units"]
    if rnd.random() < block_prob and len({(u[0], u[1]) for u in units}) >= 2:
        bkind = rnd.choice(["block_X", "block_diag", "block_box_X"])
        im = draw_block_strike_v4(im, mask, row["oy"], row["ox"], units, bkind, rnd)
        return im, mask
    a, b = rnd.choice(sorted({(u[0], u[1]) for u in units}))
    lw = [u for u in units if (u[0], u[1]) == (a, b)]
    kind = rnd.choices(KINDS, KIND_W)[0]
    k = rnd.randint(1, min(2 if kind in ("zigzag", "tô rối", "tô đen", "chéo", "chữ X") else 6, len(lw)))
    s = rnd.randrange(len(lw) - k + 1)
    im = draw_strike_realistic(im, mask, row["oy"], row["ox"], a, b, lw[s][2], lw[s + k - 1][3], kind, rnd)
    return im, mask


class MixV4(torch.utils.data.Dataset):
    """synth (2) : clean/hard-neg (1) : real-pos-with-pseudo (1) ở độ phân giải RGB SCALE_V4=0.6."""

    def __init__(self, rows: list[dict], n: int, seed: int = 0, block_prob: float = 0.25, pseudo_dir: Path | None = None):
        self.clean = [r for r in rows if r["clean"] and r.get("units")]
        self.pos = [r for r in rows if r["y"] and not r["unsure"]]
        self.n, self.seed, self.block_prob = n, seed, block_prob
        self.pseudo_dir = pseudo_dir if (pseudo_dir and pseudo_dir.is_dir()) else None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rnd = random.Random(self.seed * 1_000_003 + i)
        t = ("synth", "synth", "clean", "pos")[i % 4]
        ign = None
        if t == "synth":
            im, mask = synth_v4(rnd.choice(self.clean), rnd, block_prob=self.block_prob)
            kind = 0
        elif t == "clean":
            row = rnd.choice(self.clean)
            im = draw_hard_negative(row, rnd) if rnd.random() < 0.55 else Image.open(resolve_img_path(row)).convert("RGB")
            mask = Image.new("L", im.size, 0)
            kind = 1
        else:
            row = rnd.choice(self.pos)
            im = Image.open(resolve_img_path(row)).convert("RGB")
            mask = None
            kind = 2
            if self.pseudo_dir is not None:
                pp = self.pseudo_dir / f"{row['sid']}_b{int(row['ci']):02d}.png"
                if pp.is_file():
                    pm = Image.open(pp).convert("L")
                    arr = np.asarray(pm, dtype=np.uint8)
                    mask = Image.fromarray(((arr >= 200) * 255).astype(np.uint8), mode="L")
                    ign = Image.fromarray((((arr > 40) & (arr < 200)) * 255).astype(np.uint8), mode="L")
                    kind = 3  # real pos with pseudo pixel mask + ignore region

        x, y, valid, _ = to_arrays_v4(im, mask, ignore_mask=ign, scale=SCALE_V4, H=H_V4, W=W_V4)
        if rnd.random() < 0.5:
            x = np.flip(x, axis=2).copy()
            y = np.flip(y, axis=1).copy()
            valid = np.flip(valid, axis=1).copy()
        x = np.clip(x * rnd.uniform(0.75, 1.22), 0.0, 1.0)
        return x, y, valid, kind


def loss_fn_v4(logits: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    pix = kind != 2  # synth (0), clean/hard-neg (1), real-pos-pseudo (3)
    lp = torch.zeros((), device=logits.device, dtype=torch.float32)
    if pix.any():
        lg_p = logits[pix].float()
        y_p = y[pix].float()
        v_p = valid[pix].float()
        bce = F.binary_cross_entropy_with_logits(lg_p, y_p, reduction="none", pos_weight=torch.tensor(2.5, device=logits.device))
        pt = torch.exp(-bce.clamp(max=20.0))
        focal = ((1.0 - pt) ** 2.0) * bce
        lp = (focal * v_p).sum() / v_p.sum().clamp(min=1.0)

        has_fg = (kind == 0) | (kind == 3)
        if has_fg.any():
            p = torch.sigmoid(logits[has_fg].float()) * valid[has_fg].float()
            yt = y[has_fg].float() * valid[has_fg].float()
            tp = (p * yt).flatten(1).sum(1)
            fp = (p * (1.0 - yt)).flatten(1).sum(1)
            fn = ((1.0 - p) * yt).flatten(1).sum(1)
            tversky = 1.0 - (tp + 1.0) / (tp + 0.65 * fp + 0.35 * fn + 1.0)
            lp = lp + tversky.mean()

    mil_valid = (valid >= 0.5).float()
    has_any_valid = mil_valid.flatten(1).sum(1) > 0
    if has_any_valid.any():
        lm = F.binary_cross_entropy_with_logits(
            mil_score_per_image(logits[has_any_valid].float(), mil_valid[has_any_valid]),
            (kind[has_any_valid] != 1).float(),
        )
    else:
        lm = torch.zeros((), device=logits.device, dtype=torch.float32)
    return lp + 0.35 * lm


@torch.no_grad()
def predict_v4(model, path: Path, dev: str, tta_hflip: bool = True) -> tuple[float, np.ndarray, float]:
    im = Image.open(path).convert("RGB")
    x, _, valid, s = to_arrays_v4(im, scale=SCALE_V4, H=H_V4, W=W_V4)
    xt = torch.from_numpy(x)[None].to(dev)
    vt = torch.from_numpy(valid)[None].to(dev)
    lg = model(xt).float()
    pm = torch.sigmoid(lg[0]).cpu().numpy()
    if tta_hflip:
        lg_f = model(torch.flip(xt, dims=[3])).float()
        lg_f = torch.flip(lg_f, dims=[2])
        pm = 0.5 * (pm + torch.sigmoid(lg_f[0]).cpu().numpy())
        lg = 0.5 * (lg + lg_f)
    score = float(torch.sigmoid(mil_score_per_image(lg, vt))[0])
    return score, pm * valid, s


def evaluate_v4(model, rows: list[dict], dev: str, tta_hflip: bool = True, limit: int | None = None) -> dict:
    model.eval()
    sub = rows[:limit] if limit else rows
    sc, has, y, mlp = [], [], [], []
    for r in sub:
        s, pm, _ = predict_v4(model, resolve_img_path(r), dev, tta_hflip=tta_hflip)
        sc.append(s)
        has.append(int((pm >= 0.5).sum()) >= 20)
        y.append(r["y"])
        mlp.append(r["mlp"] or 0.0)
    res = {
        "n": len(sub),
        "AP_o": round(ap(sc, y), 4),
        "AP_convmlp": round(ap(mlp, y), 4),
        "co_vung": cm(has, y),
        "co_vung_va_mlp>=0.5": cm([h and m >= 0.5 for h, m in zip(has, mlp)], y),
    }
    model.train()
    return res


def cmd_pseudo(a) -> int:
    rows = json.loads(resolve_cells_path(a.cells).read_text(encoding="utf-8"))
    pos_train = [r for r in rows if r["split"] == "train" and r["y"] and not r["unsure"]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teachers = []
    for p in a.teacher:
        tp = Path(p)
        if tp.is_file():
            seg = StrikeSeg.load(tp, device=dev)
            if seg is not None:
                teachers.append(seg)
    if not teachers:
        raise SystemExit("Không tìm thấy teacher checkpoint nào để sinh pseudo-masks")

    out_dir = Path(a.pseudo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in pos_train:
        out_p = out_dir / f"{r['sid']}_b{int(r['ci']):02d}.png"
        if out_p.is_file() and not a.overwrite:
            continue
        im = Image.open(resolve_img_path(r)).convert("RGB")
        pms = []
        for t in teachers:
            _, pm, s = t.predict(im)
            uh = max(1, round(im.height * s))
            uw = max(1, round(im.width * s))
            crop_pm = Image.fromarray((np.clip(pm[:uh, :uw], 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
            pms.append(np.asarray(crop_pm.resize(im.size, Image.BILINEAR), dtype=np.float32) / 255.0)
        avg_pm = np.mean(pms, axis=0)
        tri = np.full(avg_pm.shape, 128, dtype=np.uint8)
        tri[avg_pm <= 0.10] = 0
        tri[avg_pm >= 0.90] = 255
        Image.fromarray(tri, mode="L").save(out_p)
    print(json.dumps({"pseudo_dir": str(out_dir), "count": len(pos_train), "teachers": len(teachers)}, ensure_ascii=False))
    return 0


def cmd_train(a) -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp, amp_dtype, use_scaler = False, torch.float32, False
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        cap = torch.cuda.get_device_capability(0)
        cc = cap[0] * 10 + cap[1]
        if cc >= 80 and torch.cuda.is_bf16_supported():
            use_amp, amp_dtype, use_scaler = True, torch.bfloat16, False
        elif cc >= 70:
            use_amp, amp_dtype, use_scaler = True, torch.float16, True

    rows = json.loads(resolve_cells_path(a.cells).read_text(encoding="utf-8"))
    tr = [r for r in rows if r["split"] == "train"]
    dv = [r for r in rows if r["split"] == "dev"]

    work_dir = Path(a.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = Path(a.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    model = build_model_v4(a.arch, pretrained=not a.no_pretrain).to(dev)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    total_opt_steps = max(1, a.epochs * ((a.steps + a.grad_accum - 1) // a.grad_accum))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total_opt_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_ep, best_ap, best_score, opt_step, log_rows = 0, -1.0, -1.0, 0, []
    last_ckpt = work_dir / "ckpt_last.pt"
    if last_ckpt.is_file() and not a.fresh:
        st = torch.load(last_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        ema_model.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        if "scaler" in st and use_scaler:
            scaler.load_state_dict(st["scaler"])
        start_ep = int(st["epoch"]) + 1
        best_ap = float(st["best_ap"])
        best_score = float(st.get("best_score", best_ap))
        opt_step = int(st.get("opt_step", 0))
        log_rows = st.get("log", [])
        print(f"[RESUME {a.arch}] epoch={start_ep}/{a.epochs} best_score={best_score:.4f} best_AP={best_ap:.4f}", flush=True)

    pseudo_dir = Path(a.pseudo_dir) if a.pseudo_dir else None
    amp_tag = str(amp_dtype).split(".")[-1] if use_amp else "fp32"
    print(f"[TRAIN {a.arch}] dev={dev} amp={amp_tag} batch={a.batch}x{a.grad_accum} pseudo={pseudo_dir}", flush=True)

    for ep in range(start_ep, a.epochs):
        if a.deadline and time.time() > a.deadline:
            print(f"[DEADLINE {a.arch}] dừng gọn trước epoch {ep}", flush=True)
            break
        dl = torch.utils.data.DataLoader(
            MixV4(tr, a.steps * a.batch, seed=100 + ep, block_prob=a.block_prob, pseudo_dir=pseudo_dir),
            batch_size=a.batch,
            num_workers=a.workers,
            pin_memory=(dev == "cuda"),
        )
        t0, run_loss = time.time(), 0.0
        model.train()
        opt.zero_grad(set_to_none=True)
        for i, (x, y, valid, kind) in enumerate(dl):
            x, y, valid, kind = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), valid.to(dev, non_blocking=True), kind.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lg = model(x)
                loss = loss_fn_v4(lg, y, valid, kind) / a.grad_accum
            scaler.scale(loss).backward()
            run_loss += float(loss.item()) * a.grad_accum
            if (i + 1) % a.grad_accum == 0 or (i + 1) == a.steps:
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale() if use_scaler else 1.0
                scaler.step(opt)
                scaler.update()
                step_ran = (not use_scaler) or (scaler.get_scale() >= scale_before)
                if step_ran:
                    sched.step()
                    opt_step += 1
                    ema_d = min(0.995, (1.0 + opt_step) / (10.0 + opt_step))
                    with torch.no_grad():
                        for ep_p, mp in zip(ema_model.parameters(), model.parameters()):
                            ep_p.mul_(ema_d).add_(mp.data, alpha=1.0 - ema_d)
                        for eb, mb in zip(ema_model.buffers(), model.buffers()):
                            eb.copy_(mb)
                opt.zero_grad(set_to_none=True)
            if (i + 1) % 200 == 0:
                print(f"[{a.arch}] ep {ep} step {i + 1}/{a.steps} loss {run_loss / (i + 1):.4f} ({time.time() - t0:.0f}s)", flush=True)

        if a.no_eval:
            ev = {"n": 0, "AP_o": 0.0}
            cur_ap, cur_f1, cur_score = 0.0, 0.0, 0.0
        else:
            ev = evaluate_v4(ema_model, dv, dev, tta_hflip=True, limit=a.eval_limit)
            cur_ap = float(ev["AP_o"])
            cur_f1 = float((ev.get("co_vung") or {}).get("F1") or 0.0)
            cur_score = 0.7 * cur_f1 + 0.3 * cur_ap
        log_rows.append({"epoch": ep, "loss": round(run_loss / max(1, a.steps), 4), **ev})
        print(f"[{a.arch}] ep {ep} dev:", json.dumps(ev, ensure_ascii=False), flush=True)

        if cur_score >= best_score:
            best_score = cur_score
            best_ap = max(best_ap, cur_ap)
            torch.save(ema_model.state_dict(), out_ckpt)
            torch.save(ema_model.state_dict(), work_dir / "best.pt")

        torch.save({
            "epoch": ep, "best_ap": best_ap, "best_score": best_score, "opt_step": opt_step, "log": log_rows,
            "model": model.state_dict(), "ema": ema_model.state_dict(),
            "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
        }, last_ckpt)
        (work_dir / "train_log.json").write_text(json.dumps(log_rows, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[{a.arch}] best_dev_score={best_score:.4f} best_dev_AP={best_ap:.4f} -> {out_ckpt}", flush=True)
    return 0


def _parse_ckpt_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out = []
    for s in specs:
        if "=" in s:
            arch, p = s.split("=", 1)
        else:
            arch, p = "convnext_tiny", s
        out.append((arch.strip(), Path(p.strip())))
    return out


def cmd_calibrate(a) -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads(resolve_cells_path(a.cells).read_text(encoding="utf-8"))
    dv = [r for r in rows if r["split"] == a.split]
    specs = _parse_ckpt_specs(a.ckpt)

    models = []
    for arch, cp in specs:
        m = build_model_v4(arch).to(dev)
        m.load_state_dict(torch.load(cp, map_location=dev, weights_only=True))
        m.eval()
        models.append((arch, cp, m))

    cached = []
    for r in dv:
        pms, scs = [], []
        s_scale = 1.0
        for _, _, m in models:
            sc, pm, s = predict_v4(m, resolve_img_path(r), dev, tta_hflip=True)
            pms.append(pm)
            scs.append(sc)
            s_scale = s
        cached.append((float(np.mean(scs)), np.mean(pms, axis=0), s_scale, bool(r["y"])))

    scores = [c[0] for c in cached]
    ys = [c[3] for c in cached]
    clean_scores = sorted(sc for sc, _, _, y in cached if not y)
    th_high = round(clean_scores[max(0, int(0.963 * len(clean_scores)) - 1)], 3) if clean_scores else 0.90
    th_low = round(clean_scores[max(0, int(0.936 * len(clean_scores)) - 1)], 3) if clean_scores else 0.55

    best = None
    for pix_th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        for min_px in (12, 16, 20, 28, 36):
            for min_mean in (0.45, 0.52, 0.58, 0.64, 0.70, 0.78, 0.85):
                if min_mean < pix_th:
                    continue
                preds = [len(mask_boxes(pm, s, th=pix_th, min_px=min_px, min_mean=min_mean)) > 0 for _, pm, s, _ in cached]
                m_res = cm(preds, ys)
                cand = (m_res["F1"], m_res["P"], -m_res["FP"], pix_th, min_px, min_mean, m_res)
                if best is None or cand[:3] > best[:3]:
                    best = cand

    _, _, _, b_pix, b_px, b_mean, b_cm = best
    meta = {
        "arch": specs[0][0],
        "scale": SCALE_V4,
        "height": H_V4,
        "width": W_V4,
        "rgb": True,
        "tta_hflip": True,
        "pix_th": b_pix,
        "min_px": b_px,
        "min_mean": b_mean,
        "th": th_low,
        "th_high": th_high,
        "dev_metrics": {"n": len(dv), "AP_o": round(ap(scores, ys), 4), "co_vung": b_cm},
    }
    if len(specs) > 1:
        meta["ensemble_ckpts"] = [{"arch": arch, "ckpt": cp.name} for arch, cp in specs]
    out_json = Path(a.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("pseudo")
    ps.add_argument("--cells", default=None)
    ps.add_argument("--teacher", action="append", default=["models/strike_seg_unet_r18_v2.pt", "models/strike_seg_unet_r18_v3.pt"])
    ps.add_argument("--pseudo-dir", required=True)
    ps.add_argument("--overwrite", action="store_true")

    tr = sub.add_parser("train")
    tr.add_argument("--arch", default="convnext_tiny", choices=["convnext_tiny", "resnet34_aspp"])
    tr.add_argument("--cells", default=None)
    tr.add_argument("--pseudo-dir", default=None)
    tr.add_argument("--epochs", type=int, default=14)
    tr.add_argument("--steps", type=int, default=700)
    tr.add_argument("--batch", type=int, default=6)
    tr.add_argument("--grad-accum", type=int, default=2)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--block-prob", type=float, default=0.25)
    tr.add_argument("--workers", type=int, default=2)
    tr.add_argument("--work-dir", required=True)
    tr.add_argument("--out-ckpt", required=True)
    tr.add_argument("--deadline", type=float, default=None)
    tr.add_argument("--fresh", action="store_true")
    tr.add_argument("--no-pretrain", action="store_true")
    tr.add_argument("--no-eval", action="store_true")
    tr.add_argument("--eval-limit", type=int, default=None)

    cal = sub.add_parser("calibrate")
    cal.add_argument("--ckpt", action="append", required=True, metavar="ARCH=PATH")
    cal.add_argument("--cells", default=None)
    cal.add_argument("--split", default="dev")
    cal.add_argument("--out-json", required=True)

    a = p.parse_args()
    if a.cmd == "pseudo":
        return cmd_pseudo(a)
    if a.cmd == "train":
        return cmd_train(a)
    return cmd_calibrate(a)


if __name__ == "__main__":
    raise SystemExit(main())
