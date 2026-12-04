"""Huấn luyện + đánh giá hai cờ rà soát cấp ô (src/cell_flags.py) trên data/baigiai_dl_v1, nhãn GT v2.

- Gạch xóa: hồi quy logistic trên đặc trưng ảnh; ngưỡng chọn trên validation để recall >= --recall.
  So với việc VLM tự bọc <del> (raw_prediction của run v6): ảnh có bắt được ô VLM bỏ sót không.
- Độ dài/mực: khớp trên train (ô GT), áp lên dự đoán v6 đã hậu xử lý ở validation + test_exploratory.

Mọi split đều exploratory: cùng 721 trang đã dùng để phân tích lỗi, chia theo lớp/bài chứ không theo người viết.
Không gọi API, không sửa nhãn hay dự đoán.

    python -X utf8 scripts/train_cell_flags.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import align_physical, split_cells
from scripts.evaluate_gt_v2 import load_frozen_gt, load_prediction_run
from src.cell_flags import crossout_features, fit_length, fit_logreg, ink, length_flag, predict_logreg
from src.metrics import normalize_text

SPLITS = ("train", "validation", "test_exploratory")


def chars(text):
    return len(normalize_text(text).replace(" ", ""))


def load_cells(data, pages):
    rows = [json.loads(s) for sp in SPLITS for s in (data / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    crops = Counter(r["sample_id"] for r in rows)
    out = []
    for r in rows:
        cau = pages[r["sample_id"]]["cau"]
        if len(cau) != crops[r["sample_id"]]:
            continue  # crop và GT v2 lệch số ô: không gán nhãn mù
        c = cau[r["cell"]]
        out.append({**r, "gt": c.get("noi_dung") or "", "crossout": bool(c.get("gach_xoa"))})
    return out


def features(data, cells, refresh):
    cache = data / "cell_flag_features.npz"
    if cache.exists() and not refresh:
        d = np.load(cache)
        idx = {k: i for i, k in enumerate(d["ids"])}
        if all(c["id"] in idx for c in cells):
            ix = [idx[c["id"]] for c in cells]
            return d["x"][ix], d["ink"][ix]
    xs, inks = [], []
    for i, c in enumerate(cells):
        with Image.open(data / c["image"]) as im:
            xs.append(crossout_features(im))
            inks.append(int(ink(im).sum()))
        if (i + 1) % 500 == 0:
            print(f"features {i + 1}/{len(cells)}", flush=True)
    x, k = np.array(xs), np.array(inks)
    np.savez_compressed(cache, ids=np.array([c["id"] for c in cells]), x=x, ink=k)
    return x, k


def cell_predictions(path, pages, manifest, field):
    """{(sample_id, ô): text}; ô GT không ghép được với ô dự đoán nào = chuỗi rỗng (bỏ sót)."""
    records, _ = load_prediction_run(path, pages, manifest)
    out = {}
    for sid, row in records.items():
        if row.get("error") or row.get(field) is None:
            continue
        pcells, _ = split_cells(row[field])
        heads = [str(c.get("so_cau") or "?") for c in pages[sid]["cau"]]
        mapped = dict(align_physical(heads, [h for h, _ in pcells]))
        for i in range(len(heads)):
            out[(sid, i)] = pcells[mapped[i]][1] if i in mapped else ""
    return out


def pr(y, flag):
    tp = int((y & flag).sum())
    return {"cells": int(len(y)), "positives": int(y.sum()), "flagged": int(flag.sum()), "true_flags": tp,
            "recall": round(tp / max(int(y.sum()), 1), 4), "precision": round(tp / max(int(flag.sum()), 1), 4)}


def average_precision(y, p):
    hits = y[np.argsort(-p)]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return round(float((precision * hits).sum() / max(hits.sum(), 1)), 4)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/baigiai_dl_v1")
    ap.add_argument("--gt", default="data/baigiai_gt_v2")
    ap.add_argument("--runs", nargs="+", default=["results_v6_full/gemini-3.1-flash-lite", "results_v6_full/gemini-3.5-flash-lite"])
    ap.add_argument("--recall", type=float, default=.9, help="recall gạch xóa mục tiêu trên validation")
    ap.add_argument("--out", default="results_cell_flags_20261024")
    ap.add_argument("--refresh", action="store_true", help="tính lại đặc trưng ảnh, bỏ cache")
    args = ap.parse_args()
    data, out = ROOT / args.data, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    pages, manifest = load_frozen_gt(ROOT / args.gt)
    cells = load_cells(data, pages)
    x, inks = features(data, cells, args.refresh)
    split = np.array([c["split"] for c in cells])
    train, val, test = (split == s for s in SPLITS)
    held = val | test
    y = np.array([c["crossout"] for c in cells])
    report = {"gt": args.gt, "cells": len(cells), "skipped_cells_count_mismatch": 3343 - len(cells),
              "caveat": "Exploratory: cùng 721 trang đã phân tích lỗi; chia theo lớp/bài, không theo người viết."}

    # --- Gạch xóa ---
    model = fit_logreg(x[train], y[train].astype(float))
    p = predict_logreg(model, x)
    pos = np.sort(p[val & y])
    threshold = float(pos[int((1 - args.recall) * len(pos))])
    flag = p >= threshold
    xo = {"features": int(x.shape[1]), "threshold": round(threshold, 4), "target_validation_recall": args.recall,
          "validation": {**pr(y[val], flag[val]), "average_precision": average_precision(y[val], p[val])},
          "test_exploratory": {**pr(y[test], flag[test]), "average_precision": average_precision(y[test], p[test])}}
    raw = cell_predictions(ROOT / args.runs[0] / "predictions.jsonl", pages, manifest, "raw_prediction")
    has = np.array([(c["sample_id"], c["cell"]) in raw for c in cells])
    vlm = np.array(["<del" in raw.get((c["sample_id"], c["cell"]), "").lower() for c in cells])
    m = held & has
    xo["vs_vlm_del_tags"] = {"run": args.runs[0], "vlm_only": pr(y[m], vlm[m]), "image_only": pr(y[m], flag[m]),
                             "union": pr(y[m], vlm[m] | flag[m]),
                             "crossout_missed_by_vlm": int((y & ~vlm & m).sum()),
                             "of_which_caught_by_image": int((y & ~vlm & flag & m).sum())}
    report["crossout"] = xo
    np.savez_compressed(out / "crossout_model.npz", threshold=threshold, **model)

    # --- Độ dài so với lượng mực ---
    gt_chars = np.array([chars(c["gt"]) for c in cells])
    lm = fit_length(inks[train], gt_chars[train])
    (out / "length_model.json").write_text(json.dumps(lm, indent=2), encoding="utf-8")
    report["length"] = {"model": lm, "runs": {}}
    length_cols = {}
    for run in args.runs:
        preds = cell_predictions(ROOT / run / "predictions.jsonl", pages, manifest, "prediction")
        name = Path(run).name
        got = np.array([(c["sample_id"], c["cell"]) in preds for c in cells])
        texts = [preds.get((c["sample_id"], c["cell"]), "") for c in cells]
        pc = np.array([chars(t) for t in texts])
        lf = np.array([length_flag(lm, int(k), int(n)) for k, n in zip(inks, pc)])
        length_cols[name] = np.where(got, lf, "n/a")
        gap = np.abs(pc - gt_chars) >= np.maximum(5, .3 * gt_chars)
        cer = np.array([Levenshtein.distance(normalize_text(c["gt"]), normalize_text(t)) / max(len(normalize_text(c["gt"])), 1)
                        for c, t in zip(cells, texts)])
        m = held & got
        report["length"]["runs"][name] = {
            "length_gap_errors": pr(gap[m], lf[m] != ""),
            "cell_cer_ge_30pct": pr(cer[m] >= .3, lf[m] != ""),
            "short_flags_truly_shorter": pr((pc < gt_chars)[m] & gap[m], lf[m] == "ngan"),
            "long_flags_truly_longer": pr((pc > gt_chars)[m] & gap[m], lf[m] == "dai")}

    with (out / "flagged_cells.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "crossout_gt", "crossout_prob", "vlm_del", *[f"len_{k}" for k in length_cols]])
        for i, c in enumerate(cells):
            w.writerow([c["id"], c["split"], int(y[i]), round(float(p[i]), 4), int(vlm[i]), *[v[i] for v in length_cols.values()]])
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
