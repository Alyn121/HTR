"""Đánh giá AI Judge JEV trên các trang TEST có nhãn, chạy qua API web demo (cùng pipeline + mô hình như lúc demo).

  python -X utf8 demo_web/eval_jev.py [--n 50] [--job <mã lượt có sẵn>]      (trên máy GPU, web demo đang chạy)

Chỉ số (định nghĩa như tools/colab/make_grpo_cdm_notebook.py): một (ô, mô hình) là "đúng" khi CER chuẩn hoá của ô <= 5%;
AUROC của điểm JEV (tổng / ô có công thức trong nhãn / ô chữ); CER kho (tổng lỗi / tổng ký tự nhãn) của từng mô hình và
của Best-of-N; hàng đợi xem lại: xem 15% ô Gemma điểm thấp nhất thì bắt được bao nhiêu % ô Gemma sai.
Chỉ dùng ô ghép được 1-1 với nhãn (số ô = số câu của nhãn), như cách web tô lệch từng ô.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from scripts.revise_baigiai_gt import render  # noqa: E402
from scripts.score_run1453 import norm_key  # noqa: E402
from src.jev_judge import compute_binary_auroc  # noqa: E402

API = "http://localhost:7860"
MODELS = "qwen3_vl_8b,ocria_1,lightonocr_3_1b_hr,jev"


def get(path):
    return json.loads(urllib.request.urlopen(API + path, timeout=60).read())


def submit(sids):
    b = f"----{uuid4().hex}"
    body = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                   for k, v in (("samples", ",".join(sids)), ("models", MODELS))) + f"--{b}--\r\n"
    req = urllib.request.Request(API + "/api/jobs", data=body.encode(), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["job"]


def corpus(pairs):   # [(nhãn, dự đoán)] → CER kho %
    e = n = 0
    for ref, hyp in pairs:
        r = norm_key(ref)
        e += Levenshtein.distance(r, norm_key(hyp))
        n += len(r)
    return round(100 * e / max(1, n), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--job")
    a = ap.parse_args()
    if not a.job:
        test = [s["sid"] for s in get("/api/samples") if s["split"] == "test"][: a.n]
        a.job = submit(test)
        print(f"lượt {a.job}: {len(test)} trang test", flush=True)
    while (j := get(f"/api/jobs/{a.job}"))["state"] not in ("xong", "lỗi"):
        print(f"  {j['state']} · {round(100 * j.get('progress', 0))}% · {j.get('elapsed_s')} s", flush=True)
        time.sleep(30)
    assert j["state"] == "xong", j.get("error")

    rows, pages = [], {}           # rows: (sid, k, model, nhãn đúng?, điểm, ô toán?)
    for sid, pg in j["results"].items():
        lab = json.loads((ROOT / "data/gt_v3/final" / f"{sid}.json").read_text(encoding="utf-8"))
        pages[sid] = (render(lab), pg["page_text"])
        cau = lab["cau"]
        if len(cau) != len(pg["cells"]):
            continue
        for c, l in zip(pg["cells"], cau):
            ref = l.get("noi_dung") or ""
            for m, (score, _) in (c.get("jev") or {}).items():
                r = norm_key(ref)
                cer = Levenshtein.distance(r, norm_key(c["texts"][m])) / max(1, len(r))
                rows.append((sid, c["k"], m, int(cer <= 0.05), score, "$" in ref or "\\begin{" in ref))

    au = lambda rs: compute_binary_auroc([r[3] for r in rs], [r[4] for r in rs])
    res = {"job": a.job, "pages": len(pages), "cells_scored": len(rows),
           "auroc": {"all": au(rows), "math": au([r for r in rows if r[5]]), "text": au([r for r in rows if not r[5]])},
           "auroc_gemma_only": au([r for r in rows if r[2] == "gemma"]),
           "positive_rate": round(sum(r[3] for r in rows) / max(1, len(rows)), 3)}
    models = sorted({m for _, (_, pt) in pages.items() for m in pt})
    res["cer_corpus"] = {m: corpus([(ref, pt.get(m, "")) for ref, pt in pages.values()]) for m in models}
    g = sorted([r for r in rows if r[2] == "gemma"], key=lambda r: r[4])
    k = max(1, round(0.15 * len(g)))
    wrong = sum(1 - r[3] for r in g)
    res["review_queue_15pct"] = {"gemma_cells": len(g), "gemma_wrong": wrong,
                                 "caught_in_lowest_15pct": sum(1 - r[3] for r in g[:k]),
                                 "recall": round(sum(1 - r[3] for r in g[:k]) / max(1, wrong), 3),
                                 "random_baseline": 0.15}
    out = ROOT / "results_1026_v8" / f"jev_eval_{a.job}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
