"""So sánh hai lần chạy (vd prompt v1 vs v2) trên CÙNG tập ảnh, từ detailed_results.csv.

Chạy: python scripts/compare_runs.py results_baigiai results_baigiai_v2 [--model gemini-3.1-flash-lite+tiling]
In: CER thô / CER-eq gộp, theo loại phiếu, phân bố ảnh theo ngưỡng CER-eq, khớp danh sách "Câu N".
Lưu ý: detailed_results.csv của lần chạy CŨ chưa có cột cer_eq → script tự tính lại từ prediction/ground_truth.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from jiwer import process_characters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import equivalence_key  # noqa: E402

HDR = re.compile(r"^Câu\s*([^:\n]*):", re.M)
BINS = [-1, 0, 0.05, 0.10, 0.20, 1e9]
LABELS = ["=0", "0-5%", "5-10%", "10-20%", ">20%"]


def _eq(gt: str, pred: str) -> tuple[int, int]:
    a, b = equivalence_key(str(gt)), equivalence_key(str(pred))
    if not a:
        return len(b), 0
    c = process_characters(a, b)
    return c.substitutions + c.insertions + c.deletions, len(a)


def load(run: str, model: str | None) -> pd.DataFrame:
    d = pd.read_csv(ROOT / run / "reports" / "detailed_results.csv")
    if model:
        d = d[d.model == model]
    meta = pd.read_csv(ROOT / "data/baigiai/metadata.csv").set_index("sample_id").content_type
    d = d.assign(ct=d.sample_id.map(meta))
    d["struct_ok"] = [HDR.findall(str(g)) == HDR.findall(str(p)) for g, p in zip(d.ground_truth, d.prediction)]
    e = [_eq(g, p) for g, p in zip(d.ground_truth, d.prediction)]  # tính lại cho cả hai run → so sánh cùng thước đo
    d["eq_dist"], d["eq_len"] = [x[0] for x in e], [x[1] for x in e]
    d["cer_eq2"] = d.eq_dist / d.eq_len.clip(lower=1)
    return d


def summarize(d: pd.DataFrame) -> dict:
    raw = (d.char_sub + d.char_ins + d.char_del).sum() / d.gt_len.sum() * 100
    out = {"n": len(d), "CER thô %": raw, "CER-eq %": d.eq_dist.sum() / d.eq_len.sum() * 100,
           "exact %": d.exact_match.mean() * 100, "khớp danh sách Câu %": d.struct_ok.mean() * 100}
    for ct in ("phieu_A", "phieu_B"):
        g = d[d.ct == ct]
        out[f"CER-eq % {ct[-1]}"] = g.eq_dist.sum() / max(g.eq_len.sum(), 1) * 100
        out[f"khớp Câu % {ct[-1]}"] = g.struct_ok.mean() * 100
    b = pd.cut(d.cer_eq2, BINS, labels=LABELS).value_counts(normalize=True).reindex(LABELS) * 100
    out.update({f"ảnh CER-eq {k} %": v for k, v in b.items()})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--model", default=None, help="tên model trong CSV, vd gemini-3.1-flash-lite+tiling")
    x = ap.parse_args()
    da, db = load(x.a, x.model), load(x.b, x.model)
    mods = sorted({m.replace("+tiling", "") for m in da.model} & {m.replace("+tiling", "") for m in db.model})
    for m in mods:
        sa, sb = da[da.model.str.startswith(m)], db[db.model.str.startswith(m)]
        ids = set(sa.sample_id) & set(sb.sample_id)
        ra, rb = summarize(sa[sa.sample_id.isin(ids)]), summarize(sb[sb.sample_id.isin(ids)])
        print(f"\n=== {m} — {len(ids)} ảnh chung ===")
        print(pd.DataFrame({x.a: ra, x.b: rb}).round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
