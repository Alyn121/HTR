"""Số liệu cuối cho luận văn: cấu hình cuối (E16 + che vùng gạch U-Net, run v9_full_erase_20261119) so với baseline,
E16, E16 + thị giác, E16 + khung đỏ — trên toàn bộ trang có nhãn và từng tập; KTC 95% bootstrap ghép cặp theo trang;
WER chuẩn hoá; phân bố CER/WER theo trang.

python -X utf8 scripts/thesis_final_numbers.py   →  results_1026_v8/final_thesis/final_numbers.json (+ in bảng)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from scripts.compare_ft_runs import micro, paired_bootstrap  # noqa: E402
from scripts.revise_baigiai_gt import render  # noqa: E402
from scripts.score_run1453 import STRUCK, _LATEX_EQ, load_pages, load_predictions, norm_edits  # noqa: E402
from src.metrics import equivalence_key, normalize_text  # noqa: E402

R8 = ROOT / "results_1026_v8"
RUNS = {  # tên → predictions.jsonl
    "baseline": R8 / "thesis_runs/baseline_full/predictions.jsonl",        # Gemma 4 31B gốc, 1 ảnh trang, không xử lý
    "e16": R8 / "thesis_runs/v8/predictions.jsonl",                         # phương pháp đề xuất bản E16
    "e16_thi_giac": R8 / "v8_vis_ckpt96/all/predictions.jsonl",             # E17
    "e16_khung_do": R8 / "v9_full_20261119/report/merged/predictions.jsonl",  # E18 khung đỏ + <del>
    "cuoi": R8 / "v9_full_erase_20261119/report/merged/predictions.jsonl",  # E18 che vùng gạch = CẤU HÌNH CUỐI
}
BUCKETS = (5, 10, 20)


def words(text: str) -> list[str]:
    """Từ của WER chuẩn hoá: cùng phép chuẩn hoá với cer_norm (bỏ chữ gạch, $, LaTeX tương đương) nhưng giữ khoảng trắng."""
    s = equivalence_key(normalize_text(STRUCK.sub(" ", text or "").replace("$", "")))
    for rx, rep in _LATEX_EQ:
        s = rx.sub(rep, s)
    return s.split()


def bucket(rate: float) -> int:
    return sum(rate >= b for b in BUCKETS)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pages = load_pages(ROOT / "data/gt_v3/final")
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    preds = {k: load_predictions(p) for k, p in RUNS.items()}
    common = sorted(set(pages).intersection(*map(set, preds.values())))
    edits = {k: {s: norm_edits(pages[s], preds[k][s]) for s in common} for k in RUNS}
    out = {"pages_common": len(common), "runs": {k: str(p.relative_to(ROOT)) for k, p in RUNS.items()}, "cer": {}, "ci95": {},
           "wer": {}, "phan_bo_cer": {}, "phan_bo_wer": {}, "trang_tot_te": {}}
    sets = {"toan_bo": common, **{sp: [s for s in common if s in set(splits[sp])] for sp in ("train", "dev", "test")}}
    for name, ids in sets.items():
        out["cer"][name] = {k: round(micro(edits[k], ids), 2) for k in RUNS}
        out["cer"][name]["pages"] = len(ids)
        for base in ("baseline", "e16"):
            lo, hi = paired_bootstrap(edits[base], edits["cuoi"], ids, 10000)
            out["ci95"][f"cuoi_vs_{base}_{name}"] = [round(lo, 2), round(hi, 2)]
        b, c = edits["baseline"], edits["cuoi"]
        out["trang_tot_te"][name] = {"tot_hon": sum(c[s][0] < b[s][0] for s in ids), "te_hon": sum(c[s][0] > b[s][0] for s in ids),
                                     "bang": sum(c[s][0] == b[s][0] for s in ids)}
    for k in ("baseline", "e16", "cuoi"):
        e = n = 0
        cb, wb = [0] * 4, [0] * 4
        for s in common:
            ref = words(render(pages[s]))
            d = Levenshtein.distance(ref, words(preds[k][s]))
            e, n = e + d, n + len(ref)
            wb[bucket(100 * d / max(len(ref), 1))] += 1
            ce, cn = edits[k][s]
            cb[bucket(100 * ce / max(cn, 1))] += 1
        out["wer"][k] = round(100 * e / n, 2)
        out["phan_bo_cer"][k] = cb
        out["phan_bo_wer"][k] = wb
    dst = R8 / "final_thesis/final_numbers.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
