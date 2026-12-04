"""Chạy pipeline OCR theo ô và chấm điểm.

  python run_cells.py --model gemini-3.1-flash-lite --limit 60 [--verify] [--baseline results_baigiai_v2/raw]
  python run_cells.py --model gemini-3.1-flash-lite --report-only      # chấm lại từ cache, không gọi API

Báo CER/WER thô và bản gộp cách viết tương đương (equivalence_key), corpus-level (tổng lỗi / tổng độ dài).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from jiwer import process_words

from src.api_router import APIKeyRouter
from src.cellocr import CellOCR, Store, run_pages
from src.cells import split
from src.metrics import calculate_sample_metrics, equivalence_key, tokenize_syllables
from src.postprocess import postprocess

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).parent
IMG = ROOT / "data/baigiai/images/test"
LBL = ROOT / "data/baigiai/labels/test"


def wer_counts(ref: str, hyp: str) -> tuple[int, int]:
    r, h = tokenize_syllables(ref), tokenize_syllables(hyp)
    if not r:
        return len(h), 0
    w = process_words([" ".join(r)], [" ".join(h) or " "])
    return w.substitutions + w.insertions + w.deletions, len(r)


def score(preds: dict[str, str], ctype: dict[str, str], label: str):
    d = n = de = ne = wd = wn = wde = wne = 0
    em = 0
    per = {}
    for sid, p in preds.items():
        gt = (LBL / f"{sid}.txt").read_text(encoding="utf-8")
        m = calculate_sample_metrics(sid, label, p, gt, content_type=ctype[sid])
        d += m.char_sub + m.char_ins + m.char_del
        n += m.char_ref_len
        de += m.char_eq_dist
        ne += m.char_eq_ref_len
        a, b = wer_counts(gt, p)
        wd += a
        wn += b
        a, b = wer_counts(equivalence_key(gt), equivalence_key(p))
        wde += a
        wne += b
        em += m.exact_match
        per[sid] = (m.cer_eq, m.cer)
    print(f"{label:34} n={len(preds):3} CER={d / n:.4f} CER_eq={de / ne:.4f} "
          f"WER={wd / wn:.4f} WER_eq={wde / wne:.4f} exact={em / len(preds):.3f}")
    return per


def baseline(raw_dir: Path, ids: set[str], ctype, postproc=True):
    for f in sorted(raw_dir.glob("*_predictions.jsonl")):
        last = {}
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                last[r["sample_id"]] = r
        p = {s: (postprocess(r["prediction"], ctype[s]) if postproc else r["prediction"])
             for s, r in last.items() if s in ids}
        score(p, ctype, "BASE " + f.stem.split("_predictions")[0][:28])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="config_cells.yaml")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default="results_cells")
    ap.add_argument("--baseline")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()

    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))
    ctype = {r["sample_id"]: r["content_type"]
             for r in csv.DictReader(open(ROOT / "data/baigiai/metadata.csv", encoding="utf-8"))}
    ids = sorted(ctype)
    if a.limit:
        random.Random(a.seed).shuffle(ids)
        ids = sorted(ids[:a.limit])
    idset = set(ids)

    store = Store(ROOT / a.out / f"{a.model}_cells.jsonl")
    router = APIKeyRouter(rpm_limit=5, cooldown_seconds=65)
    ocr = CellOCR(router, a.model, store, cfg, timeout=240 if a.model.startswith("gemma") else 120)
    items = [(s, ctype[s][-1], split(IMG / f"{s}.png", ctype[s][-1])) for s in ids]
    preds = run_pages(items, ocr, a.verify, a.workers)
    tag = f"CELLS{'+verify' if a.verify else ''} {a.model}"
    score(preds, ctype, tag)
    if a.baseline:
        baseline(ROOT / a.baseline, idset, ctype)
    (ROOT / a.out / f"{a.model}{'_v' if a.verify else ''}_pages.json").write_text(
        json.dumps(preds, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
