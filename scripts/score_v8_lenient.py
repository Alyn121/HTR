"""CER khoan dung (khóa luận, Bảng tab:r-v8): CER chuẩn hóa, nhận phương án đọc đã duyệt của đoạn bất định và
không phạt đoạn gạch xóa (>=6 ký tự) bị chép lọt. Cần chạy scripts/build_v8_baseline_runs.py trước.
    python -X utf8 scripts/score_v8_lenient.py
"""
import collections, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from scripts.score_run1453 import load_pages, load_predictions, norm_key
from scripts.revise_baigiai_gt import render
from src.postprocess_v8 import v3_canon_cell_with_trace
def struck_keys(pg):
    ks = [norm_key(g) for c in pg["cau"] for g in (c.get("gach_xoa") or []) if "không đọc được" not in g]
    return sorted({k for k in ks if len(k) >= 6}, key=len, reverse=True)
def alts(pg):
    out = []
    for c in pg["cau"]:
        for u in c.get("khong_chac") or []:
            d = norm_key(u.get("doan") or "")
            if d: out.append((d, [norm_key(a) for a in (u.get("phuong_an_khac") or []) if a]))
    return out
def edits(pg, pred):
    rk, pk = norm_key(render(pg)), norm_key(pred)
    n = len(rk); e0 = cur = Levenshtein.distance(rk, pk)
    for s in struck_keys(pg):
        a = fuzz.partial_ratio_alignment(s, pk, score_cutoff=70)
        if not a: continue
        cand = pk[:a.dest_start] + pk[a.dest_end:]; d = Levenshtein.distance(rk, cand)
        if d <= cur: pk, cur = cand, d
    for d, al in alts(pg):
        if d not in rk: continue
        for a in al:
            cand = rk.replace(d, a, 1); dd = Levenshtein.distance(cand, pk)
            if dd < cur: rk, cur = cand, dd; break
    return e0, cur, n
import random
splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
pages = load_pages(ROOT / "data/gt_v3/final")
T = ROOT / "results_1026_v8/thesis_runs"
R = {"baseline_raw": T / "baseline_raw", "zero_shot": ROOT / "results_1026_vllm/report_r16a32_lr1e-4_e2_lang/base",
     "lora_v7": ROOT / "results_1026_vllm/report_r16a32_lr1e-4_e2_lang/lora", "v8_full": T / "v8_full", "v8": T / "v8"}
E = {k: {i: edits(pages[i], t) for i, t in load_predictions(v / "predictions.jsonl").items() if i in pages} for k, v in R.items()}
def cer(m, ids, j=1): return 100 * sum(E[m][i][j] for i in ids) / sum(E[m][i][2] for i in ids)
def boot(a, b, ids, n=10000):
    rng = random.Random(0); ds = sorted(cer(b, s) - cer(a, s) for s in ([ids[rng.randrange(len(ids))] for _ in ids] for _ in range(n)))
    bt = sum(E[b][i][1] < E[a][i][1] for i in ids); wt = sum(E[b][i][1] > E[a][i][1] for i in ids)
    print(f"  {a}->{b}: {cer(a,ids):.2f}->{cer(b,ids):.2f} d={cer(b,ids)-cer(a,ids):+.2f} CI[{ds[250]:+.2f};{ds[9750]:+.2f}] {bt}/{wt}/{len(ids)-bt-wt}")
test, dev = set(splits["test"]), set(splits["dev"])
c404 = sorted(test & set.intersection(*[set(E[m]) for m in E]))
print("404:", {m: (round(cer(m, c404, 0), 2), round(cer(m, c404), 2)) for m in E})
for a, b in [("baseline_raw", "v8"), ("baseline_raw", "zero_shot"), ("zero_shot", "lora_v7"), ("lora_v7", "v8"), ("v8_full", "v8")]: boot(a, b, c404)
cd = sorted(dev & set(E["baseline_raw"]) & set(E["v8"])); print("dev", len(cd)); boot("baseline_raw", "v8", cd)
c518 = sorted(test & set(E["v8"]) & set(E["lora_v7"])); print("518 v8", round(cer("v8", c518), 2), "lora", round(cer("lora_v7", c518), 2))
call = sorted(set(E["v8"]) & set(pages)); print("all", len(call), round(cer("v8", call), 2))
for lop in sorted({i[:5] for i in c404}):
    ids = [i for i in c404 if i.startswith(lop)]; print(lop, *[f"{cer(m, ids):.1f}" for m in ("baseline_raw", "zero_shot", "lora_v7", "v8")])
