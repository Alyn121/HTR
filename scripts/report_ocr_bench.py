"""Báo cáo bench OCR (tools/colab/ocr_bench.py): bảng độ đo, biểu đồ so sánh CER/WER, log lỗi từng ô.

python -X utf8 scripts/report_ocr_bench.py --root <thư mục có <model>/<zeroshot|lora>/<split>/> --out <thư mục báo cáo>
    [--models qwen3_vl_8b ocria_1 ...] [--gemma results_1026_v8/v9_full_erase_20261119/report/merged/predictions.jsonl]

Đầu ra trong --out:
  summary.csv                    độ đo khóa luận theo mô hình × giai đoạn × split (+ mốc Gemma cấu hình cuối)
  errors/<model>_<phase>_<split>.csv  MỘT dòng mỗi ô: nhãn, dự đoán (sau Bước 5), số lỗi thay/thêm/xoá, loại lỗi
  error_breakdown.csv            tổng lỗi thay/thêm/xoá + số ô theo loại lỗi
  confusions.csv                 các cặp ký tự nhãn → dự đoán hay nhầm nhất (lỗi thay)
  cer_wer_<split>.png, text_math_<split>.png, page_cer_<split>.png, error_types_<split>.png
Loại lỗi một ô: empty (nhãn có chữ, đọc rỗng) · loop (dài > 3× nhãn + 100 ký tự: lặp/bịa) · diacritic (chỉ sai dấu) ·
hallucinated (nhãn rỗng, đọc ra chữ) · math / text (còn lại, theo ô có công thức hay không) · ok.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from tools.colab import ocr_bench as ob  # noqa: E402

# Mốc Gemma cấu hình cuối (v9_full_erase_20261119), cùng hàm ob.corpus_metrics — khớp số trong khóa luận
GEMMA = {"dev": {"cer_norm": 7.23, "cer_norm_nd": 6.64, "des": 8.1, "wer_norm": 14.46, "cer_text": 10.04, "cer_math": 55.47},
         "test": {"cer_norm": 9.40, "cer_norm_nd": 8.98, "des": 4.5, "wer_norm": 21.22, "cer_text": 8.04, "cer_math": 29.35}}
# Màu theo MÔ HÌNH (cố định, không theo hạng) — bảng màu danh mục mặc định, đã kiểm (validate_palette.js, light)
COLORS = {"qwen3_vl_8b": "#2a78d6", "ocria_1": "#eb6834", "lightonocr_3_1b": "#1baf7a", "lightonocr_3_1b_hr": "#0f6e4c", "qwen35_0.8b": "#eda100",
          "minicpm_ocr_1.0": "#e87ba4", "oxr_1.0": "#008300"}
OPS = {"sub": "#6250d6", "ins": "#e34948", "del": "#52514e"}   # thay / thêm / xoá
SURFACE, INK, INK2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#0b0b0b"
PHASES = ("zeroshot", "lora")
LABEL = {"zeroshot": "zero-shot", "lora": "LoRA"}


def collect(root: Path, models) -> dict:
    """{(model, phase, split): {"preds": {sid: dự đoán sau Bước 5}, "cells": [ô]}} cho mọi giai đoạn có predictions."""
    out = {}
    for m in models:
        for ph in PHASES:
            for s in ("dev", "test"):
                d = root / m / ph / s
                recs = ob.read_jsonl(d / "predictions.jsonl")
                if recs:
                    out[(m, ph, s)] = {"preds": {r["sample_id"]: r["prediction"] for r in recs},
                                       "cells": ob.read_jsonl(d / "cells.jsonl")}
    return out


def merge_margin(page: dict, rec: dict) -> tuple[dict, dict[int, int]] | None:
    """Trang có ô cuối được KÉO DÀI phủ chữ dưới đáy bảng (rec["margin_extended_into"], như --merge-margin của
    run_pipeline_v8): bench đọc ảnh đó bằng CELL_PROMPT chung nên chữ ngoài khung nằm trong dự đoán của ô kéo dài,
    còn câu "ngoai_khung" của nhãn không có ảnh riêng. Gộp nhãn các câu ngoài khung không có ảnh vào câu của ô kéo dài
    → (trang đã gộp, {chỉ số câu cũ: chỉ số mới}); None nếu không áp dụng. Gemma tự tách khối "Câu ?:" nên vẫn chấm
    trên nhãn gốc."""
    m, cau = rec.get("margin_extended_into"), page["cau"]
    if rec.get("mode") != "crops" or m is None or rec["n_crops"] == len(cau):
        return None
    inside = [i for i, c in enumerate(cau) if c.get("vung") != "ngoai_khung"]
    outside = [i for i, c in enumerate(cau) if c.get("vung") == "ngoai_khung"]
    if len(inside) != rec["n_crops"] or not outside or m >= len(inside):
        return None
    target = dict(cau[inside[m]])
    extra = [(cau[i].get("noi_dung") or "").strip() for i in outside]
    target["noi_dung"] = "\n".join(t for t in [(target.get("noi_dung") or "").strip(), *extra] if t)
    target["trong"] = not target["noi_dung"]
    new_cau = [target if i == inside[m] else c for i, c in enumerate(cau) if i not in outside]
    return {**page, "cau": new_cau}, {old: new for new, old in enumerate(inside)}


def merged_view(pages: dict, inputs: dict, preds: dict, cells: list[dict]) -> tuple[dict, dict, int]:
    """(nhãn, dự đoán, số trang đã gộp) để chấm: trang merge_margin được ghép lại từ cells.jsonl theo nhãn đã gộp rồi
    qua Bước 5 như ob.write_predictions; trang khác giữ nguyên."""
    by_sid: dict[str, dict[int, str]] = {}
    for r in cells:
        if not r.get("error"):
            by_sid.setdefault(r["sid"], {})[r["idx"]] = r["text"]
    pg, pr, n = dict(pages), dict(preds), 0
    for sid in preds:
        got, rec = by_sid.get(sid), inputs.get(sid)
        mm = merge_margin(pages[sid], rec) if got and -1 not in got and rec else None
        if mm is None:
            continue
        pg[sid], remap = mm
        raw = ob.assemble(pg[sid], {remap[i]: t for i, t in got.items() if i in remap})
        pr[sid] = ob.stage5_page(raw, rec["kind"], rec["n_crops"])
        n += 1
    return pg, pr, n


def cell_errors(page: dict, prediction: str) -> list[dict]:
    """Lỗi từng ô của một trang: tách dự đoán (sau Bước 5) theo "Câu ..." và ghép với ô nhãn theo thứ tự."""
    from scripts.score_run1453 import norm_key
    from src.metrics import strip_diacritics
    from src.structure import split_answers
    bodies = [b for _, b in split_answers(prediction)[0]]
    rows = []
    for i, c in enumerate(page["cau"]):
        ref, hyp = c.get("noi_dung", "") or "", bodies[i] if i < len(bodies) else ""
        r, p = norm_key(ref), norm_key(hyp)
        ops = collections.Counter(op for op, _, _ in Levenshtein.editops(r, p))
        e = Levenshtein.distance(r, p)
        kind = ("ok" if e == 0 else "empty" if r and not p else "hallucinated" if p and not r
                else "loop" if len(p) > 3 * len(r) + 100
                else "diacritic" if strip_diacritics(r) == strip_diacritics(p)
                else "math" if "$" in ref else "text")
        subs = [(r[a], p[b]) for op, a, b in Levenshtein.editops(r, p) if op == "replace"]
        rows.append({"idx": i, "so_cau": c.get("so_cau") or "?", "ref_len": len(r), "edits": e,
                     "cer": round(100 * e / max(len(r), 1), 1), "sub": ops["replace"], "ins": ops["insert"],
                     "del": ops["delete"], "kind": kind, "label": ref, "prediction": hyp, "_subs": subs})
    return rows


def lop(sid: str) -> str:
    m = re.search(r"lop\d+", sid)
    return m.group(0) if m else "khác"


def style(ax, title: str, ylabel: str = ""):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def grouped_bars(ax, models, values: dict, ref: float | None, cap: float = 100.0):
    """Cột nhóm theo mô hình: zero-shot (nhạt, gạch chéo) | LoRA (đặc); giá trị ghi trên cột; vượt trần thì cắt + ghi số."""
    import numpy as np
    x, w = np.arange(len(models)), 0.36
    top = min(cap, max([v for v in values.values() if v is not None] + [ref or 0]) * 1.18 or 1)
    for k, ph in enumerate(PHASES):
        for i, m in enumerate(models):
            v = values.get((m, ph))
            if v is None:
                continue
            h = min(v, top * 0.97)
            ax.bar(x[i] + (k - 0.5) * w, h, w * 0.92, color=COLORS.get(m, INK2), alpha=0.45 if ph == "zeroshot" else 1,
                   hatch="///" if ph == "zeroshot" else None, edgecolor=SURFACE, linewidth=2)
            ax.text(x[i] + (k - 0.5) * w, h + top * 0.01, f"{v:.1f}" + ("↑" if v > h else ""), ha="center", va="bottom",
                    fontsize=7.5, color=INK)
    if ref is not None:
        ax.axhline(ref, color=REF, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(-0.5, ref, f" Gemma cấu hình cuối {ref:.2f}", ha="left", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, models, fontsize=8.5)
    ax.set_ylim(0, top)


def plot_all(out: Path, data: dict, summary: list[dict], page_cer: dict, breakdown: list[dict], models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    legend = [Patch(facecolor="#bdbcb6", hatch="///", alpha=0.6, label="zero-shot"), Patch(facecolor=INK2, label="LoRA")]
    for s in ("dev", "test"):
        ms = [m for m in models if any((m, ph, s) in data for ph in PHASES)]
        if not ms:
            continue
        get = lambda key: {(r["model"], r["phase"]): r[key] for r in summary if r["split"] == s and r["model"] in ms}
        # 1) CER và WER: hai khung riêng (không dùng hai trục y)
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE)
        for ax, key, name in ((axs[0], "cer_norm", "CER chuẩn hoá (%)"), (axs[1], "wer_norm", "WER chuẩn hoá (%)")):
            grouped_bars(ax, ms, get(key), GEMMA[s][key])
            style(ax, f"{name} — {s}", "% (thấp hơn là tốt hơn)")
        fig.legend(handles=legend, frameon=False, fontsize=8.5, loc="lower center", ncol=2)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out / f"cer_wer_{s}.png", dpi=150)
        plt.close(fig)
        # 2) CER phần chữ / phần công thức
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE)
        for ax, key, name in ((axs[0], "cer_text", "CER phần chữ (%)"), (axs[1], "cer_math", "CER phần công thức (%)")):
            grouped_bars(ax, ms, get(key), GEMMA[s][key], cap=150)
            style(ax, f"{name} — {s}", "%")
        fig.legend(handles=legend, frameon=False, fontsize=8.5, loc="lower center", ncol=2)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out / f"text_math_{s}.png", dpi=150)
        plt.close(fig)
        # 3) Phân bố CER theo trang (ECDF), giai đoạn tốt nhất hiện có của mỗi mô hình
        fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=SURFACE)
        for m in ms:
            ph = "lora" if (m, "lora", s) in page_cer else "zeroshot"
            v = sorted(min(x, 100) for x in page_cer.get((m, ph, s), []))
            if v:
                ax.step(v, [(i + 1) / len(v) for i in range(len(v))], where="post", color=COLORS.get(m, INK2), linewidth=2,
                        label=f"{m} ({LABEL[ph]})")
        if ("gemma", "final", s) in page_cer:
            v = sorted(min(x, 100) for x in page_cer[("gemma", "final", s)])
            ax.step(v, [(i + 1) / len(v) for i in range(len(v))], where="post", color=REF, linewidth=1.5,
                    linestyle=(0, (4, 3)), label="Gemma cấu hình cuối")
        style(ax, f"Tỉ lệ trang có CER ≤ x — {s}", "tỉ lệ trang")
        ax.set_xlabel("CER chuẩn hoá của trang (%) — cắt ở 100", color=INK2, fontsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.legend(frameon=False, fontsize=8, loc="center right")
        fig.tight_layout()
        fig.savefig(out / f"page_cer_{s}.png", dpi=150)
        plt.close(fig)
        # 4) Cơ cấu lỗi: tỉ lệ thay / thêm / xoá trong tổng lỗi ký tự (thanh xếp chồng ngang)
        rows = [r for r in breakdown if r["split"] == s and r["model"] in ms]
        if rows:
            fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.4), facecolor=SURFACE)
            names = [f"{r['model']} · {LABEL[r['phase']]}" for r in rows]
            left = [0.0] * len(rows)
            for op, lab in (("sub", "thay"), ("ins", "thêm"), ("del", "xoá")):
                share = [100 * r[op] / max(r["sub"] + r["ins"] + r["del"], 1) for r in rows]
                ax.barh(names, share, left=left, color=OPS[op], edgecolor=SURFACE, linewidth=2, label=lab, height=0.7)
                for i, (l0, sh) in enumerate(zip(left, share)):
                    if sh >= 8:
                        ax.text(l0 + sh / 2, i, f"{sh:.0f}%", ha="center", va="center", fontsize=7.5, color="#ffffff")
                left = [a + b for a, b in zip(left, share)]
            style(ax, f"Cơ cấu lỗi ký tự (thay / thêm / xoá) — {s}")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, 100)
            ax.invert_yaxis()
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=3, loc="lower center")
            fig.tight_layout(rect=(0, 0.08, 1, 1))
            fig.savefig(out / f"error_types_{s}.png", dpi=150)
            plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=list(COLORS))
    ap.add_argument("--gemma", default=None, help="predictions.jsonl của Gemma cấu hình cuối (để vẽ phân bố theo trang)")
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    (out / "errors").mkdir(parents=True, exist_ok=True)
    pages = ob.load_pages(ROOT)
    data = collect(root, a.models)
    models = [m for m in a.models if any(k[0] == m for k in data)]
    inputs = {r["id"]: r for s in ("dev", "test") for r in ob.read_jsonl(ROOT / f"data/v8_final_inputs/{s}.jsonl")}
    raw_pages = pages
    summary, breakdown, page_cer, conf = [], [], {}, collections.Counter()
    for (m, ph, s), d in sorted(data.items()):
        pages, preds, n_merged = merged_view(raw_pages, inputs, d["preds"], d["cells"])
        print(f"{m} {ph} {s}: gộp chữ ngoài khung vào ô kéo dài ở {n_merged} trang", flush=True)
        summary.append({"model": m, "phase": ph, "split": s, "pages": len(preds), **ob.corpus_metrics(pages, preds)})
        page_cer[(m, ph, s)] = [100 * x["c_e"] / max(x["c_n"], 1) for x in (ob.page_edits(pages[sid], p) for sid, p in preds.items())]
        rows = []
        for sid, p in preds.items():
            for r in cell_errors(pages[sid], p):
                for pair in r.pop("_subs"):
                    conf[(m, ph, s, *pair)] += 1
                rows.append({"sample_id": sid, "lop": lop(sid), **r})
        rows.sort(key=lambda r: -r["edits"])
        with (out / "errors" / f"{m}_{ph}_{s}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        kinds = collections.Counter(r["kind"] for r in rows)
        breakdown.append({"model": m, "phase": ph, "split": s, "cells": len(rows),
                          "sub": sum(r["sub"] for r in rows), "ins": sum(r["ins"] for r in rows),
                          "del": sum(r["del"] for r in rows), **{f"o_{k}": kinds.get(k, 0) for k in
                          ("ok", "text", "math", "diacritic", "empty", "hallucinated", "loop")}})
    for s in ("dev", "test"):
        summary.append({"model": "gemma_final", "phase": "pipeline", "split": s, "pages": 132 if s == "dev" else 518,
                        **GEMMA[s]})
    if a.gemma and Path(a.gemma).is_file():
        g = {r["sample_id"]: r["prediction"] for r in ob.read_jsonl(a.gemma) if not r.get("error")}
        splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
        for s in ("dev", "test"):
            page_cer[("gemma", "final", s)] = [100 * x["c_e"] / max(x["c_n"], 1) for x in
                                              (ob.page_edits(pages[sid], g[sid]) for sid in splits[s] if sid in g)]
    for name, rows in (("summary.csv", summary), ("error_breakdown.csv", breakdown)):
        with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    with (out / "confusions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "phase", "split", "nhan", "doc_thanh", "so_lan"])
        top = collections.defaultdict(list)
        for (m, ph, s, a_, b_), n in conf.most_common():
            if len(top[(m, ph, s)]) < 50:
                top[(m, ph, s)].append(n)
                wr.writerow([m, ph, s, a_, b_, n])
    plot_all(out, data, summary, page_cer, breakdown, models)
    for r in summary:
        print(f"{r['model']:16s} {r['phase']:9s} {r['split']:5s} cer {r['cer_norm']:7.2f}  wer {r['wer_norm']:7.2f}  "
              f"chữ {r['cer_text']:7.2f}  công thức {r['cer_math']:7.2f}")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
