"""So CER trước/sau hậu xử lý trên raw đã có (không gọi API).

Chạy: python scripts/eval_postprocess.py [thư mục raw] [metadata.csv]
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.metrics import calculate_sample_metrics  # noqa: E402
from src.postprocess import postprocess  # noqa: E402

raw = Path(sys.argv[1] if len(sys.argv) > 1 else "results_baigiai_v2/raw")
meta = Path(sys.argv[2] if len(sys.argv) > 2 else "data/baigiai/metadata.csv")
ct = {r["sample_id"]: r["content_type"] for r in csv.DictReader(open(meta, encoding="utf-8"))}


def corpus(rows, use_eq):
    d = sum((m.char_eq_dist if use_eq else m.char_sub + m.char_ins + m.char_del) for m in rows)
    n = sum((m.char_eq_ref_len if use_eq else m.char_ref_len) for m in rows)
    return d / n


for f in sorted(raw.glob("*_predictions.jsonl")):
    last = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[r["sample_id"]] = r
    for tag, fn in (("raw ", lambda p, c: p), ("post", postprocess)):
        ms = [calculate_sample_metrics(s, f.stem, fn(r["prediction"], ct.get(s, "")),
                                       r["ground_truth"], content_type=ct.get(s, ""))
              for s, r in last.items()]
        em = sum(m.exact_match for m in ms) / len(ms)
        print(f"{f.stem[:34]:34} {tag} n={len(ms)} CER={corpus(ms, False):.4f} "
              f"CER_eq={corpus(ms, True):.4f} exact={em:.3f}")
