"""Tạo trang train có gạch xóa TỔNG HỢP từ chính trang tập train (nhãn chính xác tuyệt đối).

python -X utf8 scripts/make_synth_crossout.py [--n 400] [--out data/ft_v8] [--seed 3407]

Mỗi trang tổng hợp = 1 trang train gốc, vẽ nét gạch lên ĐÚNG MỘT ô sạch (không gạch/không chắc trong nhãn):
  - whole (1/3): gạch chéo chữ X cả vùng chữ → nhãn: noi_dung rỗng, gach_xoa = [nội dung cũ] (giống ô bị hủy cả ô).
  - line  (2/3): chỉ khi số dòng mực dò được == số dòng nhãn: gạch 1 dòng (đơn / kép / zigzag)
                 → dòng đó chuyển sang gach_xoa, bỏ khỏi noi_dung.
Màu nét = màu mực của chính ô. Sau khi vẽ, dò khung lại; số ô đổi thì bỏ mẫu (nét gạch không được thành vạch kẻ).
Mẫu dựng bằng build_one_v8 (ảnh + prompt + gợi ý động y như lúc suy luận) và target_text(del_mode="tag").
Ghi <out>/synth/images/*.png và <out>/synth.jsonl (split=train, thêm trường synth={op, cell, src}).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_ft_dataset import CONFIG_V8, GT, SETS, build_one_v8, load_sources, target_text, v8_models  # noqa: E402
from src.blocks_flex import ALLOWED_BLOCKS, detect_blocks_flex  # noqa: E402

DARK = 110          # mực viết tay/khung: xám < DARK
RULE_FRAC = 0.5     # cột/hàng tối > 50% chiều dài → vạch kẻ khung, không phải chữ


def clean_cell(c: dict) -> bool:
    nd = (c.get("noi_dung") or "").strip()
    return (len(nd) >= 3 and not c.get("gach_xoa") and not c.get("khong_chac") and "không đọc được" not in nd
            and c.get("vung", "trong_khung") == "trong_khung")


def long_runs(m: np.ndarray, length: int) -> np.ndarray:
    """Mask các điểm thuộc đoạn True liên tiếp dài >= length theo từng hàng."""
    out = np.zeros_like(m)
    pad = np.pad(m.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(pad, axis=1)
    for r in np.where(m.any(axis=1))[0]:
        starts, ends = np.where(d[r] == 1)[0], np.where(d[r] == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= length:
                out[r, s:e] = True
    return out


def ink_region(gray: np.ndarray):
    """(mask mực, x0, x1) của vùng viết trong một ô: bỏ cột nhãn bên trái và vạch khung."""
    dark = gray < DARK
    h, w = dark.shape
    rule_cols = np.where(dark.mean(axis=0) > RULE_FRAC)[0]
    left = [x for x in rule_cols if 0.02 * w < x < 0.3 * w]
    right = [x for x in rule_cols if x > 0.7 * w]
    x0 = (max(left) + 6) if left else int(0.1 * w)
    x1 = (min(right) - 6) if right else int(0.97 * w)
    m = dark.copy()
    m[:, :x0] = False
    m[:, x1:] = False
    m[dark.mean(axis=1) > RULE_FRAC, :] = False
    # Vạch kẻ mảnh còn sót (vạch dọc trong khung, vạch ngang ngắn): bỏ đoạn mực thẳng dài liền một mạch.
    m &= ~long_runs(m, 80) & ~long_runs(m.T, int(0.35 * h)).T
    # Dòng kẻ chấm: dải ngang mỏng (<= 5 px) phủ > 15% bề rộng; dòng chữ thì dày hơn nhiều.
    dense = m.sum(axis=1) > 0.15 * max(x1 - x0, 1)
    y = 0
    while y < h:
        if dense[y]:
            e = y
            while e < h and dense[e]:
                e += 1
            if e - y <= 5:
                m[max(0, y - 1):min(h, e + 1)] = False
            y = e
        else:
            y += 1
    return m, x0, x1


def text_lines(m: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Dòng chữ theo chiếu ngang: [(y0, y1, x0, x1)] (toạ độ trong ô)."""
    rows = m.sum(axis=1) > 2
    spans, start = [], None
    for y, on in enumerate(np.append(rows, False)):
        if on and start is None:
            start = y
        elif not on and start is not None:
            spans.append([start, y])
            start = None
    if not spans:
        return []
    hs = sorted(b - a for a, b in spans)
    med = hs[len(hs) // 2]
    merged = [spans[0]]
    for a, b in spans[1:]:  # nối mảnh của cùng một dòng (dấu, chỉ số) cách nhau ít
        if a - merged[-1][1] < 0.45 * med:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        if b - a < 0.4 * med:
            continue  # vụn (dấu chấm, nét lẻ)
        cols = np.where(m[a:b].any(axis=0))[0]
        out.append((a, b, int(cols[0]), int(cols[-1])))
    return out


def ink_color(rgb: np.ndarray, m: np.ndarray) -> tuple[int, int, int]:
    px = rgb[m]
    return tuple(int(v) for v in np.median(px, axis=0)) if len(px) else (30, 30, 60)


def stroke(draw, pts, color, width, rnd):
    jit = [(x + rnd.uniform(-1.5, 1.5), y + rnd.uniform(-1.5, 1.5)) for x, y in pts]
    draw.line(jit, fill=color, width=width, joint="curve")


def curve(p0, p1, bend, n=24):
    """Đường cong bậc 2 từ p0 tới p1, phình `bend` px theo pháp tuyến (nét tay không thẳng tắp)."""
    (x0, y0), (x1, y1) = p0, p1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x1 - x0, y1 - y0
    L = max((dx * dx + dy * dy) ** 0.5, 1)
    cx, cy = mx - dy / L * bend, my + dx / L * bend
    ts = np.linspace(0, 1, n)
    return [((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t * t * x1,
             (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t * t * y1) for t in ts]


def synth_page(page_img: Image.Image, box, gt_cell: dict, rnd: random.Random, allow_whole: bool = True):
    """Vẽ gạch lên ô `box`=(y0,y1) của ảnh trang. Trả (ảnh mới, op, ô nhãn mới) hoặc None nếu không hợp."""
    y0, y1 = box
    rgb = np.asarray(page_img.convert("RGB"))
    cell_rgb = rgb[y0:y1]
    m, _, _ = ink_region(np.asarray(Image.fromarray(cell_rgb).convert("L")))
    if m.mean() < 0.002:
        return None
    lines = text_lines(m)
    gt_lines = [ln for ln in (gt_cell.get("noi_dung") or "").split("\n") if ln.strip()]
    col = ink_color(cell_rgb, m)
    width = rnd.randint(3, 6)
    out = page_img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    new = copy.deepcopy(gt_cell)
    can_line = bool(lines) and len(lines) == len(gt_lines)
    if not can_line and not allow_whole:
        return None
    if can_line and (not allow_whole or rnd.random() < 2 / 3):
        j = rnd.randrange(len(lines))
        a, b, lx0, lx1 = lines[j]
        if m[a:b, lx0:lx1 + 1].any(axis=0).mean() < 0.5:
            return None  # "dòng" lẫn vạch kẻ/vụn ở xa: nét gạch sẽ kéo dài vô lý
        h = b - a
        yc = y0 + (a + b) / 2 + rnd.uniform(-0.12, 0.12) * h
        kind = rnd.choices(["single", "double", "zigzag"], [0.6, 0.25, 0.15])[0]
        if kind == "zigzag":
            n = max(4, int((lx1 - lx0) / max(h, 8)))
            xs = np.linspace(lx0, lx1, n * 2 + 1)
            stroke(draw, [(x, yc + (0.35 * h if k % 2 else -0.35 * h)) for k, x in enumerate(xs)], col, width, rnd)
        else:
            for off in ([0.0] if kind == "single" else [-0.18 * h, 0.18 * h]):
                slope = rnd.uniform(-0.15, 0.15) * h
                stroke(draw, curve((lx0 - 4, yc + off - slope), (lx1 + 4, yc + off + slope), rnd.uniform(-0.2, 0.2) * h),
                       col, width, rnd)
        new["gach_xoa"] = [gt_lines[j].strip()]
        new["noi_dung"] = "\n".join(ln for k, ln in enumerate(gt_lines) if k != j)
        op = f"line_{kind}"
    else:
        ys, xs = np.where(m)
        bx0, bx1 = np.percentile(xs, [0.5, 99.5]).astype(int)  # bỏ chấm lẻ ở mép
        cy0, cy1 = np.percentile(ys, [0.5, 99.5]).astype(int)
        sub = m[cy0:cy1 + 1, bx0:bx1 + 1]
        if sub.any(axis=0).mean() < 0.5 or sub.mean() < 0.015:
            return None  # khung chữ bị kéo giãn bởi vạch kẻ sót: dấu X sẽ lệch khỏi chữ (đo trên 12 mẫu thử)
        by0, by1 = y0 + cy0, y0 + cy1
        bend = rnd.uniform(-0.08, 0.08) * (bx1 - bx0)
        stroke(draw, curve((bx0, by0), (bx1, by1), bend), col, width, rnd)
        stroke(draw, curve((bx0, by1), (bx1, by0), -bend), col, width, rnd)
        new["gach_xoa"] = [(gt_cell.get("noi_dung") or "").strip()]
        new["noi_dung"] = ""
        op = "whole_x"
    return out, op, new


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="data/ft_v8")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--max-whole", type=float, default=0.5, help="tỉ lệ tối đa trang gạch cả ô")
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    out = ROOT / a.out
    img_dir = out / "synth/images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG_V8.read_text(encoding="utf-8"))
    models = v8_models()
    meta, ctx = load_sources()
    train = sorted(json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]["train"])
    rnd.shuffle(train)
    rows, skipped = [], {"layout": 0, "no_clean": 0, "no_ink": 0, "relayout": 0}
    for sid in train:
        if len(rows) >= a.n:
            break
        name, kind = meta[sid]
        src = SETS[name] / "images/test" / f"{sid}.png"
        page = json.loads((GT / f"{sid}.json").read_text(encoding="utf-8"))
        in_frame = [i for i, c in enumerate(page["cau"]) if c.get("vung", "trong_khung") == "trong_khung"]
        boxes = detect_blocks_flex(src)
        if not boxes or len(boxes) not in ALLOWED_BLOCKS.get(kind, ()) or len(boxes) != len(in_frame):
            skipped["layout"] += 1
            continue
        cand = [k for k, i in enumerate(in_frame) if clean_cell(page["cau"][i])]
        if not cand:
            skipped["no_clean"] += 1
            continue
        k = rnd.choice(cand)
        n_whole = sum(r["synth"]["op"] == "whole_x" for r in rows)
        # Gạch cả ô dễ tạo hơn (không cần khớp dòng) nên tự nhiên chiếm ~80%; giới hạn để còn đủ mẫu gạch một dòng.
        res = synth_page(Image.open(src), boxes[k], page["cau"][in_frame[k]], rnd,
                         allow_whole=n_whole < a.max_whole * a.n)
        if res is None:
            skipped["no_ink"] += 1
            continue
        im, op, new_cell = res
        new_id = f"{sid}__syn{len(rows):03d}"
        path = img_dir / f"{new_id}.png"
        im.save(path)
        if len(detect_blocks_flex(path)) != len(boxes):
            path.unlink()
            skipped["relayout"] += 1
            continue
        page2 = copy.deepcopy(page)
        page2["cau"][in_frame[k]] = new_cell
        row = build_one_v8(new_id, path, kind, ctx[sid], cfg, out / "work", models)
        rows.append({**row, "split": "train", "del_mode": "tag", "target": target_text(page2, del_mode="tag"),
                     "synth": {"op": op, "cell": k, "src": sid}})
    (out / "synth.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    ops: dict[str, int] = {}
    for r in rows:
        ops[r["synth"]["op"]] = ops.get(r["synth"]["op"], 0) + 1
    print(f"{len(rows)} trang tổng hợp {ops} | bỏ {skipped} → {out / 'synth.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
