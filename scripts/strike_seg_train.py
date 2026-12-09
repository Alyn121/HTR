"""Mô hình phân đoạn nét gạch xóa trong ô (phương án B): U-Net, encoder ResNet18 khởi tạo ImageNet.

Học từ dữ liệu THẬT của gt_v3 (chỉ split train) theo ba loại mẫu trong mỗi batch:
  - "synth": ô sạch thật + nét gạch tổng hợp vẽ lên (cùng người viết, như Heil et al. 2022 khuyên) → mặt nạ điểm ảnh;
  - "clean": ô sạch thật nguyên vẹn → mặt nạ toàn 0 (dạy gạch ngang chữ T/t/đ, dấu =, phân số KHÔNG phải nét gạch);
  - "pos"  : ô thật có gạch (chỉ có nhãn cấp ô) → MIL: trung bình top-k logit phải cao.
Chấm trên ô thật dev: AP mức ô, và số ô có vùng gạch đúng/sai theo cách pipeline dùng (ô ConvMLP >= 0,5).
Chạy trong môi trường Python có PyTorch, dữ liệu từ scripts/strike_seg_prep.py:
    python -X utf8 scripts/strike_seg_train.py train --epochs 12
    python -X utf8 scripts/strike_seg_train.py eval --split test      (chỉ một lần, sau khi chọn trên dev)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.strike_seg import build_model, mil_score, to_arrays  # noqa: E402  (mô hình dùng chung với pipeline)
from src.strike_localize import ink_mask  # noqa: E402
DATA = ROOT / "results_v8_trace/strike_seg"
AMP = False   # fp16 trên GTX 16xx (không có tensor core) cho logit NaN → huấn luyện fp32
KINDS = ["đơn", "kép", "nghiêng", "chéo", "chữ X", "lượn sóng", "zigzag", "tô rối", "tô đen"]
KIND_W = [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]


# ----------------------------------------------------------------- nét gạch tổng hợp (như eval_strike_localize)
def _curve(p0, p1, bend, n=24):
    (x0, y0), (x1, y1) = p0, p1
    mx, my, dx, dy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    L = max((dx * dx + dy * dy) ** 0.5, 1)
    cx, cy = mx - dy / L * bend, my + dx / L * bend
    return [((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t * t * x1, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t * t * y1)
            for t in np.linspace(0, 1, n)]


def draw_strike(im: Image.Image, mask: Image.Image, oy, ox, a, b, x0, x1, kind, rnd):
    """Vẽ cùng một nét lên ảnh (màu mực) và mặt nạ (255). Toạ độ từ ở 1/2 độ phân giải."""
    rgb = np.asarray(im)
    gx0, gx1 = ox + 2 * x0 - 6, ox + 2 * x1 + 6
    h = 2 * (b - a)
    top, bot = oy + 2 * a, oy + 2 * b
    yc = top + h * rnd.uniform(0.42, 0.58)
    sub = rgb[top:bot, max(0, gx0):gx1]
    dark = sub.mean(axis=2) < 140 if sub.size else None
    col = tuple(int(v) for v in np.median(sub[dark], axis=0)) if dark is not None and dark.any() else (30, 30, 90)
    di, dm = ImageDraw.Draw(im), ImageDraw.Draw(mask)
    w = rnd.randint(2, 6)   # v2: thêm nét 2 px (gạch bút mảnh trên chuỗi ngắn bị sót, điểm ô 0,74–0,87)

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


def draw_block_strike(im: Image.Image, mask: Image.Image, oy: int, ox: int, all_units: list, kind: str, rnd: random.Random):
    """Synthesize large multi-line block cancellations (X / diagonal slashes) for v3 training."""
    lines = sorted({(u[0], u[1]) for u in all_units})
    if len(lines) < 2:
        a, b = lines[0]
        lw = [u for u in all_units if (u[0], u[1]) == (a, b)]
        draw_strike(im, mask, oy, ox, a, b, lw[0][2], lw[-1][3], "chữ X", rnd)
        return

    k_lines = rnd.randint(2, min(5, len(lines)))
    s_idx = rnd.randrange(len(lines) - k_lines + 1)
    chosen = set(lines[s_idx : s_idx + k_lines])
    block_units = [u for u in all_units if (u[0], u[1]) in chosen]
    y0 = oy + 2 * min(u[0] for u in block_units)
    y1 = oy + 2 * max(u[1] for u in block_units)
    x0 = max(0, ox + 2 * min(u[2] for u in block_units) - 8)
    x1 = min(im.width, ox + 2 * max(u[3] for u in block_units) + 8)

    rgb = np.asarray(im)
    sub = rgb[max(0, y0):min(im.height, y1), max(0, x0):min(im.width, x1)]
    dark = sub.mean(axis=2) < 140 if sub.size else None
    col = tuple(int(v) for v in np.median(sub[dark], axis=0)) if dark is not None and dark.any() else (30, 30, 90)
    di, dm = ImageDraw.Draw(im), ImageDraw.Draw(mask)
    w = rnd.randint(3, 7)

    def _bstroke(p0, p1):
        pts = _curve(p0, p1, rnd.uniform(-0.08, 0.08) * max(1, y1 - y0))
        jit = [(x + rnd.uniform(-2.0, 2.0), y + rnd.uniform(-2.0, 2.0)) for x, y in pts]
        di.line(jit, fill=col, width=w, joint="curve")
        dm.line(jit, fill=255, width=w + 4, joint="curve")

    if kind == "block_X":
        _bstroke((x0, y0), (x1, y1))
        _bstroke((x0, y1), (x1, y0))
    elif kind == "block_box_X":
        di.rectangle((x0, y0, x1, y1), outline=col, width=max(2, w - 1))
        dm.rectangle((x0, y0, x1, y1), outline=255, width=w + 2)
        _bstroke((x0, y0), (x1, y1))
        _bstroke((x0, y1), (x1, y0))
    else:
        _bstroke((x0, y1), (x1, y0))
        if rnd.random() < 0.5:
            _bstroke((x0 + 12, y1), (x1 - 12, y0))

    # Mark crossed ink inside the cancelled block so U-Net learns block-level suppression
    M, m_oy, m_ox = ink_mask(im)
    mh, mw = M.shape
    hy0, hy1 = max(0, (y0 - m_oy) // 2), min(mh, (y1 - m_oy) // 2 + 1)
    hx0, hx1 = max(0, (x0 - m_ox) // 2), min(mw, (x1 - m_ox) // 2 + 1)
    if hy1 > hy0 and hx1 > hx0:
        m_arr = np.asarray(mask, dtype=np.uint8).copy()
        ys, xs = np.where(M[hy0:hy1, hx0:hx1])
        for ry, rx in zip(ys, xs):
            py, px = m_oy + 2 * (hy0 + int(ry)), m_ox + 2 * (hx0 + int(rx))
            m_arr[max(0, py - 1):min(im.height, py + 3), max(0, px - 1):min(im.width, px + 3)] = 255
        mask.paste(Image.fromarray(m_arr, mode="L"))


def synth(row: dict, rnd: random.Random, v3_block: bool = False, block_prob: float = 0.25):
    """(ảnh, mặt nạ, (từ bị gạch, kiểu)) — gạch 1–4 từ liền nhau hoặc gạch khối đa dòng (v3)."""
    im = Image.open(row["path"]).convert("RGB")
    mask = Image.new("L", im.size, 0)
    units = row["units"]
    if v3_block and rnd.random() < block_prob and len({(u[0], u[1]) for u in units}) >= 2:
        bkind = rnd.choice(["block_X", "block_diag", "block_box_X"])
        draw_block_strike(im, mask, row["oy"], row["ox"], units, bkind, rnd)
        return im, mask, (units, bkind)
    a, b = rnd.choice(sorted({(u[0], u[1]) for u in units}))
    lw = [u for u in units if (u[0], u[1]) == (a, b)]
    kind = rnd.choices(KINDS, KIND_W)[0]
    # v2: nét một đường phủ tới 6 từ (gạch nguyên câu: "Không phải tối ưu của hàm primal" bị sót/khung hụt)
    k = rnd.randint(1, min(2 if kind in ("zigzag", "tô rối", "tô đen", "chéo", "chữ X") else 6, len(lw)))
    s = rnd.randrange(len(lw) - k + 1)
    draw_strike(im, mask, row["oy"], row["ox"], a, b, lw[s][2], lw[s + k - 1][3], kind, rnd)
    return im, mask, (lw[s:s + k], kind)


def underline(row: dict, rnd: random.Random) -> Image.Image:
    """Ô sạch + nét GẠCH CHÂN tổng hợp dưới 1–4 từ (mặt nạ vẫn toàn 0): mẫu âm khó, gạch chân không phải gạch xóa."""
    im = Image.open(row["path"]).convert("RGB")
    units = row["units"]
    a, b = rnd.choice(sorted({(u[0], u[1]) for u in units}))
    lw = [u for u in units if (u[0], u[1]) == (a, b)]
    k = rnd.randint(1, min(4, len(lw)))
    s = rnd.randrange(len(lw) - k + 1)
    oy, ox = row["oy"], row["ox"]
    x0, x1 = ox + 2 * lw[s][2] - 4, ox + 2 * lw[s + k - 1][3] + 4
    y = oy + 2 * b + rnd.uniform(1, 6)
    ImageDraw.Draw(im).line([(x0, y + rnd.uniform(-2, 2)), ((x0 + x1) / 2, y + rnd.uniform(-3, 3)), (x1, y + rnd.uniform(-2, 2))],
                            fill=(30, 30, 90), width=rnd.randint(2, 4), joint="curve")
    return im


class Mix(torch.utils.data.Dataset):
    """Chỉ số → mẫu theo tỉ lệ synth : clean : pos = 2 : 1 : 1; tăng cường độ đậm mực."""
    def __init__(self, rows, n, seed=0, v3_block: bool = False, block_prob: float = 0.25):
        self.clean = [r for r in rows if r["clean"] and r.get("units")]
        self.pos = [r for r in rows if r["y"] and not r["unsure"]]
        self.n, self.seed, self.v3_block, self.block_prob = n, seed, v3_block, block_prob

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rnd = random.Random(self.seed * 1_000_003 + i)
        t = ("synth", "synth", "clean", "pos")[i % 4]
        if t == "synth":
            im, mask, _ = synth(rnd.choice(self.clean), rnd, v3_block=self.v3_block, block_prob=self.block_prob)
        elif t == "clean":
            row = rnd.choice(self.clean)
            im = underline(row, rnd) if rnd.random() < 0.4 else Image.open(row["path"]).convert("RGB")
            mask = Image.new("L", im.size, 0)
        else:
            im, mask = Image.open(rnd.choice(self.pos)["path"]).convert("RGB"), None
        x, y, valid, _ = to_arrays(im, mask)
        x = np.clip(x * rnd.uniform(0.7, 1.2), 0, 1)
        return x, y, valid, {"synth": 0, "clean": 1, "pos": 2}[t]


def loss_fn(logits, y, valid, kind):
    pix = kind <= 1
    lp = torch.zeros((), device=logits.device)
    if pix.any():
        bce = F.binary_cross_entropy_with_logits(logits[pix], y[pix], reduction="none",
                                                 pos_weight=torch.tensor(5.0, device=logits.device))
        lp = (bce * valid[pix]).sum() / valid[pix].sum()
        sy = kind == 0
        if sy.any():                                                   # dice trên mẫu có nét gạch tổng hợp
            p = torch.sigmoid(logits[sy]) * valid[sy]
            inter = (p * y[sy]).flatten(1).sum(1)
            lp = lp + (1 - (2 * inter + 1) / (p.flatten(1).sum(1) + y[sy].flatten(1).sum(1) + 1)).mean()
    lm = F.binary_cross_entropy_with_logits(mil_score(logits, valid), (kind != 1).float())
    return lp + 0.5 * lm


# ----------------------------------------------------------------- chấm
def ap(score, y):
    o = np.argsort(-np.asarray(score))
    h = np.asarray(y, dtype=float)[o]
    return float(((np.cumsum(h) / np.arange(1, len(h) + 1)) * h).sum() / max(1, h.sum()))


def cm(p, y):
    tp = sum(a and b for a, b in zip(p, y))
    fp = sum(a and not b for a, b in zip(p, y))
    fn = sum(b and not a for a, b in zip(p, y))
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"TP": tp, "FP": fp, "FN": fn, "P": round(pr, 3), "R": round(rc, 3), "F1": round(2 * pr * rc / max(1e-9, pr + rc), 3)}


@torch.no_grad()
def predict(model, path: str, dev) -> tuple[float, np.ndarray, float]:
    x, _, valid, s = to_arrays(Image.open(path).convert("RGB"), None)
    with torch.autocast("cuda", enabled=AMP and dev == "cuda"):
        lg = model(torch.from_numpy(x)[None].to(dev)).float()
    v = torch.from_numpy(valid)[None].to(dev)
    return float(torch.sigmoid(mil_score(lg, v))[0]), torch.sigmoid(lg[0]).cpu().numpy() * valid, s


def evaluate(model, rows, dev, pix_th=0.5, min_px=20):
    """AP mức ô + "có vùng gạch" (>= min_px điểm xác suất >= pix_th) theo cách pipeline dùng."""
    model.eval()
    sc, has, y, mlp = [], [], [], []
    for r in rows:
        s, pm, _ = predict(model, r["path"], dev)
        sc.append(s)
        has.append(int((pm >= pix_th).sum()) >= min_px)
        y.append(r["y"])
        mlp.append(r["mlp"] or 0.0)
    res = {"n": len(rows), "AP_o": round(ap(sc, y), 4), "AP_convmlp": round(ap(mlp, y), 4), "co_vung": cm(has, y),
           "co_vung_va_mlp>=0.5": cm([h and m >= 0.5 for h, m in zip(has, mlp)], y),
           "co_vung_va_mlp>=0.8": cm([h and m >= 0.8 for h, m in zip(has, mlp)], y)}
    model.train()
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int, default=800, help="số bước mỗi epoch")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--split", default="dev")
    p.add_argument("--workers", type=int, default=2, help="tiến trình nạp dữ liệu (mỗi tiến trình nạp lại torch, ~0,5 GB RAM)")
    p.add_argument("--ckpt", default=str(DATA / "unet_r18_best.pt"))
    p.add_argument("--out-ckpt", default=None, help="đường dẫn lưu checkpoint đầu ra (mặc định giống --ckpt)")
    p.add_argument("--init", default=None, help="train tiếp từ checkpoint này (vd models/strike_seg_unet_r18.pt)")
    p.add_argument("--v3-block", action="store_true", default=False,
                   help="bật tổng hợp nét gạch chéo/khối đa dòng (v3) và mẫu âm gạch chân")
    p.add_argument("--block-prob", type=float, default=0.25,
                   help="tỉ lệ mẫu tổng hợp dùng nét gạch khối đa dòng khi bật --v3-block")
    a = p.parse_args()
    out_ckpt = Path(a.out_ckpt) if a.out_ckpt else Path(a.ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads((DATA / "cells.json").read_text(encoding="utf-8"))
    split = lambda s: [r for r in rows if r["split"] == s]  # noqa: E731
    model = build_model(pretrained=a.mode == "train").to(dev)
    if a.mode == "eval":
        model.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=True))
        print(json.dumps({a.split: evaluate(model, split(a.split), dev)}, ensure_ascii=False))
        return
    tr = split("train")
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True))
        print(f"train tiếp từ {a.init}; dev ban đầu:", json.dumps(evaluate(model, split("dev"), dev), ensure_ascii=False),
              flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and dev == "cuda")
    best, log = -1.0, []
    for ep in range(a.epochs):
        dl = torch.utils.data.DataLoader(
            Mix(tr, a.steps * a.batch, seed=ep, v3_block=a.v3_block, block_prob=a.block_prob),
            batch_size=a.batch, num_workers=a.workers,
        )
        t0, run = time.time(), 0.0
        for i, (x, y, valid, kind) in enumerate(dl):
            x, y, valid, kind = x.to(dev), y.to(dev), valid.to(dev), kind.to(dev)
            with torch.autocast("cuda", enabled=AMP and dev == "cuda"):
                lg = model(x)
            loss = loss_fn(lg.float(), y, valid, kind)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += float(loss)
            if (i + 1) % 200 == 0:
                print(f"ep {ep} step {i + 1}/{a.steps} loss {run / (i + 1):.4f} ({time.time() - t0:.0f}s)", flush=True)
        r = evaluate(model, split("dev"), dev)
        log.append({"epoch": ep, "loss": run / a.steps, **r})
        print(f"ep {ep} dev:", json.dumps(r, ensure_ascii=False), flush=True)
        if r["AP_o"] > best:
            best = r["AP_o"]
            torch.save(model.state_dict(), out_ckpt)
        (DATA / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("dev AP tốt nhất:", best)


if __name__ == "__main__":
    main()
