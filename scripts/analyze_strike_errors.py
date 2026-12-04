"""Phân tích lỗi của bộ định vị gạch xóa (src/strike_localize.py) trên TOÀN BỘ ô thật của train + dev + test.

Mỗi ô (trang có số ô cắt khớp số câu của nhãn) được chấm theo nhãn gach_xoa; ô bỏ sót (FN) và ô báo nhầm (FP) được
gán MỘT nguyên nhân bằng các phép đo xử lý ảnh trên chính ô đó:
  FN — vì sao không khoanh:
    nội dung gạch không đọc được  : mọi đoạn gach_xoa của nhãn là "[không đọc được]" (thường là tô đen / gạch rối)
    gạch ngắn (≤ 3 ký tự)         : đoạn bị gạch dài nhất trong nhãn ≤ 3 ký tự — nét gạch ngắn hơn 1,6 × chiều cao dòng
    nét ngang quá ngắn            : có nét ngang ở giữa dòng nhưng dài < MIN_WIDTH × chiều cao dòng
    nét dài nhưng ít chỗ chạm     : có nét ngang đủ dài nhưng < MIN_CROSS đoạn chạm chữ
    không có nét ngang giữa dòng  : gạch nằm lệch (sát đáy/đỉnh dòng), zigzag, gạch chéo ngắn hoặc tô
    phủ < 50% cụm chữ             : có nét gạch đạt nhưng không phủ đủ nửa bề rộng cụm chữ nào
  FP — vì sao khoanh nhầm:
    nhãn có đoạn chưa chắc        : ô có trường khong_chac (nhãn có thể sót gạch xóa)
    khung gần hết bề rộng ô       : khung > 70% bề rộng vùng viết (thường là dòng kẻ in chưa xóa hết)
    ô có công thức                : nội dung nhãn có ký hiệu toán (phân số, =, mũi tên…)
    ô chữ thường                  : còn lại
    python -X utf8 scripts/analyze_strike_errors.py   -> docs/v8_walkthrough/strike_eval/errors_all.{json,png}, ex_*.png
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import eval_strike_localize as E  # noqa: E402
import src.strike_localize as SL  # noqa: E402
from src.cell_flags import _line_open, _shift  # noqa: E402

MATH_RX = "|".join(E.MATH.values())
CLEAN = re.compile(r"\s|\$|\\[a-zA-Z]+|[{}]")


def diagnose_fn(im: Image.Image) -> str:
    """Nguyên nhân hình học khiến ô có gạch không được khoanh (đo lại đúng các bước của bộ định vị)."""
    M, lines, _, _ = SL.prepare(im)
    if not lines:
        return "không tách được dòng chữ"
    t = M | _shift(M, 1, 0) | _shift(M, -1, 0) | _shift(M, 0, 1) | _shift(M, 0, -1)
    H = _line_open(t, 0, 1, 16) & M
    best = None   # (đủ dài, số đoạn chạm, độ dài/h)
    for a, b in lines:
        h = max(b - a, 4)
        lo, hi = a + int(SL.MID * h), b - int(SL.MID * h)
        mid = np.zeros_like(H); mid[lo:hi] = H[lo:hi]
        for x0, x1 in SL._runs(mid.any(axis=0)):
            w = (x1 - x0 + 1) / h
            nc = len(SL._runs(SL._crossing_cols(M, mid, x0, x1), gap=1)) if w >= SL.MIN_WIDTH else 0
            cand = (w >= SL.MIN_WIDTH, nc, w)
            best = cand if best is None or cand > best else best
    if best is None:
        return "không có nét ngang giữa dòng"
    if not best[0]:
        return "nét ngang quá ngắn"
    if best[1] < SL.MIN_CROSS:
        return "nét dài nhưng ít chỗ chạm"
    return "phủ < 50% cụm chữ"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    E.OUT.mkdir(parents=True, exist_ok=True)
    allrows = {}
    for sp in ("train", "dev", "test"):
        allrows[sp] = E.real_cells(sp)
        print(sp, len(allrows[sp]), "ô", flush=True)
    res = {"tham_so": {"MIN_CROSS": SL.MIN_CROSS, "MIN_WIDTH": SL.MIN_WIDTH, "MID": SL.MID}, "ma_tran": {}, "fn": {}, "fp": {}}
    for sp, rows in list(allrows.items()) + [("tất cả", [r for v in allrows.values() for r in v])]:
        y = [r["y"] for r in rows]
        res["ma_tran"][sp] = [E.summary("Bộ định vị (có khung)", E.cm_counts([bool(r["boxes"]) for r in rows], y)),
                              E.summary("ConvMLP VÀ có khung", E.cm_counts([r["mlp"] >= 0.5 and bool(r["boxes"]) for r in rows], y)),
                              E.summary("ConvMLP (P ≥ 0,5)", E.cm_counts([r["mlp"] >= 0.5 for r in rows], y))]
    ex_fn, ex_fp = collections.defaultdict(list), collections.defaultdict(list)
    struck_len = []
    for sp, rows in allrows.items():
        gts = {}
        for sid in {r["sid"] for r in rows}:
            for cp, q in E.page_cells(sid) or []:
                gts[cp] = q
        fn, fp = collections.Counter(), collections.Counter()
        for r in rows:
            q = gts.get(r["path"], {})
            gx = list(q.get("gach_xoa") or [])
            legible = [g for g in gx if "không đọc được" not in g]
            if r["y"]:
                struck_len += [len(CLEAN.sub("", g)) for g in legible]
            if r["y"] and not r["boxes"]:
                if not legible:
                    cause = "nội dung gạch không đọc được"
                elif max(len(CLEAN.sub("", g)) for g in legible) <= 3:
                    cause = "gạch ngắn (≤ 3 ký tự)"
                else:
                    cause = diagnose_fn(Image.open(r["path"]).convert("RGB"))
                fn[cause] += 1
                if len(ex_fn[cause]) < 3:
                    ex_fn[cause].append(r["path"])
            if not r["y"] and r["boxes"]:
                im = Image.open(r["path"])
                wmax = max(b["bbox"][2] - b["bbox"][0] for b in r["boxes"]) / (0.88 * im.width)
                if q.get("khong_chac"):
                    cause = "nhãn có đoạn chưa chắc"
                elif wmax > 0.7:
                    cause = "khung gần hết bề rộng ô"
                elif re.search(MATH_RX, q.get("noi_dung") or ""):
                    cause = "ô có công thức"
                else:
                    cause = "ô chữ thường"
                fp[cause] += 1
                if len(ex_fp[cause]) < 3:
                    ex_fp[cause].append((r["path"], r["boxes"]))
        res["fn"][sp], res["fp"][sp] = dict(fn.most_common()), dict(fp.most_common())
        print(sp, "FN", dict(fn.most_common()), "| FP", dict(fp.most_common()), flush=True)
    sl = np.array(struck_len)
    res["do_dai_doan_gach"] = {"n": int(sl.size), "≤3 ký tự": int((sl <= 3).sum()), "4–10": int(((sl > 3) & (sl <= 10)).sum()),
                               ">10": int((sl > 10).sum()), "trung_vi": float(np.median(sl)) if sl.size else 0.0}
    E.plot_cms(res["ma_tran"]["tất cả"], E.OUT / "cm_cell_all.png",
               f"Ma trận nhầm lẫn mức ô — TOÀN BỘ {sum(len(v) for v in allrows.values())} ô thật (train + dev + test)")
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, key, title, col in ((axs[0], "fn", "Bỏ sót (FN): vì sao ô có gạch không được khoanh", "#2a78d6"),
                                (axs[1], "fp", "Báo nhầm (FP): vì sao ô sạch bị khoanh", "#eb6834")):
        tot = collections.Counter()
        for sp in allrows:
            tot.update(res[key][sp])
        names = [k for k, _ in tot.most_common()][::-1]
        ax.barh(names, [tot[k] for k in names], color=col)
        for i, k in enumerate(names):
            ax.text(tot[k], i, f" {tot[k]}", va="center", fontsize=9)
        ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(E.OUT / "errors_all.png", dpi=110); plt.close(fig)
    for i, (cause, paths) in enumerate(ex_fn.items()):
        E.save_gallery([Image.open(p).convert("RGB") for p in paths], E.OUT / f"ex_fn_{i}.png", f"Bỏ sót — {cause}")
        res.setdefault("anh_fn", {})[cause] = f"ex_fn_{i}.png"
    for i, (cause, items) in enumerate(ex_fp.items()):
        E.save_gallery([SL.draw_strike_marks(Image.open(p).convert("RGB"), b) for p, b in items],
                       E.OUT / f"ex_fp_{i}.png", f"Báo nhầm — {cause}")
        res.setdefault("anh_fp", {})[cause] = f"ex_fp_{i}.png"
    (E.OUT / "errors_all.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("ma_tran", "do_dai_doan_gach")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
