"""Số liệu Gemini Flash-Lite chạy qua cấu hình cuối của phương pháp đề xuất (lượt v11, 20–23/11/2026: cứu trang,
kéo dài ô cuối, che vùng gạch dùng lại vùng U-Net của lượt Gemma), so với Gemma cấu hình cuối và baseline — cùng cách
chấm như scripts/thesis_final_numbers.py (CER chuẩn hoá mức kho, KTC 95% bootstrap ghép cặp theo trang, WER chuẩn hoá).

python -X utf8 scripts/gemini_final_numbers.py  →  results_1026_v8/final_thesis/gemini_final_numbers.json (+ in ra)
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
from scripts.score_run1453 import load_pages, load_predictions, norm_edits  # noqa: E402
from scripts.thesis_final_numbers import RUNS as THESIS_RUNS, words  # noqa: E402

R8 = ROOT / "results_1026_v8"
GEMINI = {m: [R8 / f"v11_gemini-{m}-flash-lite_final/{s}/predictions.jsonl" for s in ("baigiai", "run1453")]
          for m in ("3.1", "3.5")}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pages = load_pages(ROOT / "data/gt_v3/final")
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    preds = {"baseline": load_predictions(THESIS_RUNS["baseline"]), "gemma_cuoi": load_predictions(THESIS_RUNS["cuoi"])}
    for m, paths in GEMINI.items():
        preds[f"gemini_{m}"] = {k: v for p in paths for k, v in load_predictions(p).items()}
    common = sorted(set(pages).intersection(*map(set, preds.values())))
    edits = {k: {s: norm_edits(pages[s], p[s]) for s in common} for k, p in preds.items()}
    sets = {"toan_bo": common, **{sp: [s for s in common if s in set(splits[sp])] for sp in ("train", "dev", "test")}}
    out = {"pages_common": len(common), "cer": {}, "ci95_vs_gemma_cuoi": {}, "trang_tot_te_vs_gemma": {}, "wer": {}}
    for name, ids in sets.items():
        out["cer"][name] = {k: round(micro(edits[k], ids), 2) for k in preds} | {"pages": len(ids)}
        for m in GEMINI:
            g = edits[f"gemini_{m}"]
            lo, hi = paired_bootstrap(edits["gemma_cuoi"], g, ids, 10000)   # gemini − gemma, điểm %
            out["ci95_vs_gemma_cuoi"][f"gemini_{m}_{name}"] = [round(lo, 2), round(hi, 2)]
            c = edits["gemma_cuoi"]
            out["trang_tot_te_vs_gemma"][f"gemini_{m}_{name}"] = {
                "gemini_tot_hon": sum(g[s][0] < c[s][0] for s in ids), "gemini_te_hon": sum(g[s][0] > c[s][0] for s in ids)}
    for k, p in preds.items():
        e = n = 0
        for s in sets["test"]:
            ref = words(render(pages[s]))
            e, n = e + Levenshtein.distance(ref, words(p[s])), n + len(ref)
        out["wer"][f"{k}_test"] = round(100 * e / n, 2)
    dst = R8 / "final_thesis/gemini_final_numbers.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
