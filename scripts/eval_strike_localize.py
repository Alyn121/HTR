"""Đánh giá bộ định vị gạch xóa (src/strike_localize.py) bằng MA TRẬN NHẦM LẪN ở ba mức.

1. TỪ (ảnh tổng hợp, biết chính xác chỗ gạch): lấy ô sạch của trang TRAIN, kẻ một nét gạch dài (đơn / kép / hơi nghiêng /
   zigzag) qua 1–4 từ liền nhau của một dòng. Mỗi từ của ô là một mẫu: "bị gạch" nếu nằm trong đoạn đã kẻ; "dự đoán gạch"
   nếu một khung dự đoán cùng dòng phủ >= 50% bề rộng từ. Mỗi ô được chấm hai lần: trước khi kẻ (mọi từ đều sạch) và sau.
2. Ô (ảnh THẬT dev/test): "có gạch" theo trường gach_xoa của nhãn gt_v3. So ba bộ: luật lời nhắc cũ (P >= 0,53 hoặc
   >= 3 thành phần bị cắt), ConvMLP (P >= 0,5), ConvMLP VÀ bộ định vị có khung (cách dùng trong pipeline).
3. Ký hiệu toán (ảnh THẬT test): ô KHÔNG có gạch xóa trong nhãn nhưng có θ/φ/∅, phân số, ≠, căn, gạch trên… — mọi khung
   khoanh ở đây là báo nhầm.
Ghi hình ma trận + ảnh ví dụ vào docs/v8_walkthrough/strike_eval/ và tóm tắt JSON.
    python -X utf8 scripts/eval_strike_localize.py [--words 300] [--splits dev,test] [--grid]
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import src.strike_localize as SL  # noqa: E402
from src.blocks_flex import crop_blocks_flex  # noqa: E402

DS = {"run1453": "data/baigiai_2026_10_26_run1453", "baigiai": "data/baigiai"}
TRACE = ROOT / "results_1026_v8/v8_full_20261114"
CACHE = ROOT / "results_v8_trace/strike_cells"
OUT = ROOT / "docs/v8_walkthrough/strike_eval"
SPLITS = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
MATH = {"θ φ ∅ (gạch trong ký hiệu)": r"\\theta|\\phi|\\varphi|\\emptyset|\\varnothing|\\Theta|\\Phi",
        "phân số": r"\\frac|\\dfrac", "≠": r"\\neq|\\ne\b", "căn / gạch trên": r"\\sqrt|\\overline|\\bar",
        "dấu = và mũi tên": r"=|\\Rightarrow|\\rightarrow|\\to\b"}


def page_cells(sid: str):
    """[(ảnh ô, câu nhãn)] khi số ô cắt được khớp số câu trong khung của nhãn; None nếu không khớp."""
    droot = next((d for d in DS.values() if (ROOT / d / "images/test" / f"{sid}.png").exists()), None)
    if not droot:
        return None
    gt = [q for q in json.loads((ROOT / "data/gt_v3/final" / f"{sid}.json").read_text(encoding="utf-8"))["cau"]
          if q.get("vung") != "ngoai_khung"]
    crops = crop_blocks_flex(ROOT / droot / "images/test" / f"{sid}.png", CACHE)
    return list(zip(crops, gt)) if crops and len(crops) == len(gt) else None


def cm_counts(pred, y):
    tp = sum(p and t for p, t in zip(pred, y)); fp = sum(p and not t for p, t in zip(pred, y))
    fn = sum(t and not p for p, t in zip(pred, y)); tn = len(y) - tp - fp - fn
    return tp, fp, fn, tn


def summary(name, c):
    tp, fp, fn, tn = c
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"name": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / max(1e-9, p + r), 4), "specificity": round(tn / max(1, tn + fp), 4)}


def plot_cms(items, path, title):
    fig, axs = plt.subplots(1, len(items), figsize=(3.6 * len(items), 3.6), squeeze=False)
    for ax, s in zip(axs[0], items):
        m = np.array([[s["TP"], s["FN"]], [s["FP"], s["TN"]]])
        ax.imshow(m / np.maximum(1, m.sum(axis=1, keepdims=True)), cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                    color="white" if v > 0.5 * max(1, m[i].sum()) else "black")
        ax.set_xticks([0, 1], ["dự đoán: gạch", "dự đoán: sạch"]); ax.set_yticks([0, 1], ["thật: gạch", "thật: sạch"])
        ax.set_title(f"{s['name']}\nP={s['precision']:.0%} R={s['recall']:.0%} F1={s['f1']:.2f}", fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 1. mức từ, ảnh tổng hợp
def draw_strike(im: Image.Image, oy, ox, a, b, x0, x1, kind, rnd):
    """Kẻ nét gạch dài qua [x0, x1] (toạ độ nửa phân giải) ở dòng [a, b) lên ảnh ô (toạ độ gốc)."""
    from make_synth_crossout import curve, ink_color, stroke
    rgb = np.asarray(im)
    gx0, gx1 = ox + 2 * x0 - 6, ox + 2 * x1 + 6
    h = 2 * (b - a)
    yc = oy + 2 * a + h * rnd.uniform(0.42, 0.58)
    sub = rgb[oy + 2 * a: oy + 2 * b, max(0, gx0):gx1]
    col = ink_color(sub, sub.mean(axis=2) < 140) if sub.size else (30, 30, 90)
    d = ImageDraw.Draw(im)
    w = rnd.randint(3, 6)
    top, bot = oy + 2 * a, oy + 2 * b
    if kind == "tô đen":         # cục tô đen: đa giác kín lấp đầy, viền gồ ghề, phủ chữ
        n = 14
        cx, cy = (gx0 + gx1) / 2, (top + bot) / 2
        rx, ry = (gx1 - gx0) / 2 + 4, 0.42 * (bot - top)
        pts = [(cx + rx * rnd.uniform(0.85, 1.1) * np.cos(t), cy + ry * rnd.uniform(0.8, 1.1) * np.sin(t))
               for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
        d.polygon(pts, fill=col)
        return
    if kind in ("chéo", "chữ X"):  # gạch chéo cả đoạn (một nét, hoặc hai nét chéo nhau)
        stroke(d, curve((gx0, bot - 0.1 * h), (gx1, top + 0.1 * h), rnd.uniform(-0.1, 0.1) * h), col, w, rnd)
        if kind == "chữ X":
            stroke(d, curve((gx0, top + 0.1 * h), (gx1, bot - 0.1 * h), rnd.uniform(-0.1, 0.1) * h), col, w, rnd)
        return
    if kind == "lượn sóng":      # nét lượn sóng biên độ nhỏ qua giữa chữ
        xs = np.linspace(gx0, gx1, 40)
        per = max(0.6 * h, 10)
        stroke(d, [(x, yc + 0.15 * h * np.sin(2 * np.pi * (x - gx0) / per)) for x in xs], col, w, rnd)
        return
    if kind == "tô rối":       # tô xóa: 2–3 lượt zigzag dày, chu kỳ ngắn, lệch pha nhau, phủ kín chữ
        for _ in range(rnd.randint(2, 3)):
            n = max(4, int((gx1 - gx0) / max(4, 0.22 * h)))
            xs = np.linspace(gx0, gx1, n + 1)
            ph = rnd.uniform(-0.1, 0.1) * h
            stroke(d, [(x, yc + ph + (0.32 * h if k % 2 else -0.32 * h)) for k, x in enumerate(xs)], col, w, rnd)
        return
    if kind == "zigzag":
        n = max(3, int((gx1 - gx0) / max(h, 8)))
        xs = np.linspace(gx0, gx1, 2 * n + 1)
        stroke(d, [(x, yc + (0.3 * h if k % 2 else -0.3 * h)) for k, x in enumerate(xs)], col, w, rnd)
        return
    slope = rnd.uniform(-0.15, 0.15) * h * (3 if kind == "nghiêng" else 1)
    for off in ([0.0] if kind != "kép" else [-0.15 * h, 0.15 * h]):
        stroke(d, curve((gx0, yc + off - slope), (gx1, yc + off + slope), rnd.uniform(-0.15, 0.15) * h), col, w, rnd)


def word_units(im):
    M, lines, oy, ox = SL.prepare(im)
    return [(a, b, x0, x1) for a, b in lines for x0, x1 in SL.words(M, a, b)], oy, ox


def predicted(units, boxes, oy, ox):
    """Từ nào bị khung dự đoán phủ >= 50% bề rộng (khung cùng dòng: chồng >= 50% chiều cao dòng)."""
    out = []
    for a, b, x0, x1 in units:
        ga, gb, gx0, gx1 = oy + 2 * a, oy + 2 * b, ox + 2 * x0, ox + 2 * x1
        hit = False
        for bx in boxes:
            X0, Y0, X1, Y1 = bx["bbox"]
            if min(gb, Y1) - max(ga, Y0) >= 0.5 * (gb - ga) and min(gx1, X1) - max(gx0, X0) >= 0.5 * max(1, gx1 - gx0):
                hit = True
        out.append(hit)
    return out


def word_eval(n_cells: int, seed: int = 11, gallery: int = 6):
    from make_synth_crossout import clean_cell
    rnd = random.Random(seed)
    ids = list(SPLITS["train"]); rnd.shuffle(ids)
    y, p, kinds, done, shots = [], [], {}, 0, []
    for sid in ids:
        if done >= n_cells:
            break
        cells = page_cells(sid)
        if not cells:
            continue
        cand = [(cp, q) for cp, q in cells if clean_cell(q)]
        if not cand:
            continue
        cp, _ = rnd.choice(cand)
        im = Image.open(cp).convert("RGB")
        units, oy, ox = word_units(im)
        lines = sorted({(a, b) for a, b, _, _ in units})
        multi = [ln for ln in lines if sum((a, b) == ln for a, b, _, _ in units) >= 2]
        if not multi:
            continue
        a, b = rnd.choice(multi)
        lw = [u for u in units if (u[0], u[1]) == (a, b)]
        # 7 kiểu gạch theo Chaudhuri & Adak (2017): đơn, kép, chéo, chữ X, lượn sóng, zigzag, cào rối; thêm tô đen
        kind = rnd.choices(["đơn", "kép", "nghiêng", "chéo", "chữ X", "lượn sóng", "zigzag", "tô rối", "tô đen"],
                           [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])[0]
        k = rnd.randint(1, min(2 if kind in ("zigzag", "tô rối", "tô đen", "chéo", "chữ X") else 4, len(lw)))
        s = rnd.randrange(len(lw) - k + 1)
        span = lw[s:s + k]
        struck = im.copy()
        draw_strike(struck, oy, ox, a, b, span[0][2], span[-1][3], kind, rnd)
        truth = [u in span for u in units]
        pb = predicted(units, SL.localize_strikes(im), oy, ox)       # trước khi kẻ: mọi từ sạch
        y += [False] * len(units); p += pb
        boxes = SL.localize_strikes(struck)                          # sau khi kẻ
        pa = predicted(units, boxes, oy, ox)
        y += truth; p += pa
        kc = kinds.setdefault(kind, [0, 0]); kc[0] += sum(t and q for t, q in zip(truth, pa)); kc[1] += sum(truth)
        done += 1
        if len(shots) < gallery:
            shots.append(SL.draw_strike_marks(struck, boxes))
    s = summary("Từng từ (ảnh tổng hợp)", cm_counts(p, y))
    s["recall_theo_kieu_gach"] = {k: f"{a}/{b}" for k, (a, b) in kinds.items()}
    s["cells"] = done
    return s, shots


# ---------------------------------------------------------------- 2–3. mức ô và ký hiệu toán, ảnh thật
def real_cells(split: str):
    probs = {}
    for ds in DS:
        for l in open(TRACE / ds / "trace_v8.jsonl", encoding="utf-8"):
            q = json.loads(l)
            if q["sample_id"] in SPLITS[split]:
                probs[q["sample_id"]] = [(c["stage2"]["crossout_prob"], c["stage2"].get("cc_strike_count", 0)) for c in q["cells"]]
    rows = []
    for sid in sorted(SPLITS[split]):
        cells = page_cells(sid)
        if not cells or sid not in probs or len(probs[sid]) != len(cells):
            continue
        for (cp, q), (pr, cc) in zip(cells, probs[sid]):
            rows.append(dict(sid=sid, path=cp, y=bool(q.get("gach_xoa")), mlp=pr, cc=cc, text=q.get("noi_dung") or "",
                             unsure=bool(q.get("khong_chac"))))
    for r in rows:
        r["boxes"] = SL.localize_strikes(Image.open(r["path"]))
    return rows


def cell_eval(rows, split):
    y = [r["y"] for r in rows]
    out = [summary("Luật lời nhắc cũ", cm_counts([r["mlp"] >= 0.53 or r["cc"] >= 3 for r in rows], y)),
           summary("ConvMLP (P ≥ 0,5)", cm_counts([r["mlp"] >= 0.5 for r in rows], y)),
           summary("Bộ định vị (có khung)", cm_counts([bool(r["boxes"]) for r in rows], y)),
           summary("ConvMLP VÀ có khung", cm_counts([r["mlp"] >= 0.5 and bool(r["boxes"]) for r in rows], y))]
    plot_cms(out, OUT / f"cm_cell_{split}.png", f"Ma trận nhầm lẫn mức ô — tập {split} ({len(rows)} ô thật)")
    return out


def math_eval(rows):
    neg = [r for r in rows if not r["y"] and not r["unsure"]]
    res = {}
    for name, rx in MATH.items():
        sub = [r for r in neg if re.search(rx, r["text"])]
        res[name] = {"ô": len(sub), "bị khoanh nhầm": sum(bool(r["boxes"]) for r in sub),
                     "tỉ lệ": round(sum(bool(r["boxes"]) for r in sub) / max(1, len(sub)), 4)}
    shots = [SL.draw_strike_marks(Image.open(r["path"]).convert("RGB"), r["boxes"])
             for r in neg if r["boxes"] and re.search(MATH["θ φ ∅ (gạch trong ký hiệu)"] + "|" + MATH["phân số"], r["text"])][:4]
    return res, shots


def save_gallery(imgs, path, title):
    if not imgs:
        return
    fig, axs = plt.subplots(len(imgs), 1, figsize=(12, 1.9 * len(imgs)), squeeze=False)
    for ax, im in zip(axs[:, 0], imgs):
        ax.imshow(im); ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=300, help="số ô tổng hợp cho mức từ (0 = bỏ qua)")
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--grid", action="store_true", help="dò MIN_CROSS, MIN_WIDTH trên ảnh tổng hợp từ trang TRAIN")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.grid:
        # chọn trên ảnh tổng hợp từ trang TRAIN (mức từ) + báo nhầm ở ô ký hiệu toán của DEV; không dùng test
        dev = real_cells("dev")
        # mẫu âm ký hiệu toán lấy từ TRAIN (dev gần như không có phân số / θ): ô sạch có ký hiệu toán
        rnd = random.Random(3)
        tr_ids = list(SPLITS["train"]); rnd.shuffle(tr_ids)
        mneg = []
        for sid in tr_ids:
            if len(mneg) >= 300:
                break
            for cp, q in page_cells(sid) or []:
                if not q.get("gach_xoa") and not q.get("khong_chac") and re.search("|".join(MATH.values()), q.get("noi_dung") or ""):
                    mneg.append(dict(path=cp, text=q.get("noi_dung") or "", y=False, unsure=False))
        SL.TOUCH_PER_H, SL.MIN_WIDTH = 0, 1.6
        for rel, ab, fill in itertools.product((2.5, 3.5), (4, 5), (0.5, 0.6)):
            SL.BLK_DEPTH_REL, SL.BLK_DEPTH_ABS, SL.BLK_FILL, SL.BLACKOUT = rel, ab, fill, True
            tph, mw, blk = rel, ab, fill
            s, _ = word_eval(150)
            for r in dev + mneg:
                r["boxes"] = SL.localize_strikes(Image.open(r["path"]))
            m, _ = math_eval(mneg)
            c = summary("", cm_counts([bool(r["boxes"]) for r in dev], [r["y"] for r in dev]))
            print(f"tô đen: sâu>={tph}×bút và >={mw}, lấp>={blk} | từ: P={s['precision']:.1%} R={s['recall']:.1%} F1={s['f1']:.3f} "
                  f"{s['recall_theo_kieu_gach']} | ô dev: "
                  f"P={c['precision']:.1%} R={c['recall']:.1%} | toán train khoanh nhầm: "
                  + ", ".join(f"{k.split(' ')[0]} {v['bị khoanh nhầm']}/{v['ô']}" for k, v in m.items()), flush=True)
        return
    report = {"tham_so": {"MIN_CROSS": SL.MIN_CROSS, "MIN_WIDTH": SL.MIN_WIDTH, "DIAG_SPAN": SL.DIAG_SPAN, "MID": SL.MID}}
    if a.words:
        s, shots = word_eval(a.words)
        report["tu_tong_hop"] = s
        plot_cms([s], OUT / "cm_word_synth.png", "Ma trận nhầm lẫn mức từ — ảnh tổng hợp từ trang train")
        save_gallery(shots, OUT / "ex_synth.png", "Ảnh tổng hợp: nét gạch kẻ thêm và khung bộ định vị khoanh (đỏ)")
        print(json.dumps(s, ensure_ascii=False), flush=True)
    for sp in a.splits.split(","):
        rows = real_cells(sp)
        report[f"o_{sp}"] = cell_eval(rows, sp)
        for s in report[f"o_{sp}"]:
            print(sp, json.dumps(s, ensure_ascii=False), flush=True)
        if sp == "test":
            m, shots = math_eval(rows)
            report["ky_hieu_toan_test"] = m
            print(json.dumps(m, ensure_ascii=False), flush=True)
            save_gallery(shots, OUT / "ex_math_fp.png", "Ô có ký hiệu toán, KHÔNG gạch xóa, nhưng bị khoanh (báo nhầm)")
            tp = [SL.draw_strike_marks(Image.open(r["path"]).convert("RGB"), r["boxes"])
                  for r in rows if r["y"] and r["boxes"] and r["mlp"] >= 0.5][:5]
            save_gallery(tp, OUT / "ex_real_tp.png", "Ô thật có gạch xóa (nhãn) và khung bộ định vị khoanh")
            fn = [Image.open(r["path"]).convert("RGB") for r in rows if r["y"] and not r["boxes"]][:4]
            save_gallery(fn, OUT / "ex_real_fn.png", "Ô thật có gạch xóa nhưng bộ định vị KHÔNG khoanh (bỏ sót)")
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
