"""Phân loại lỗi của baseline (gọi trực tiếp mô hình, không xử lý) theo nguồn gây lỗi, trên CER chuẩn hóa.

Gỡ lần lượt từng nguồn lỗi khỏi dự đoán và đo số thao tác sửa giảm được ở mỗi bước (quy công tuần tự):
  1. Định dạng thừa do mô hình tự thêm: [BLANK], markdown (**, __, #, khối ```), câu dẫn trước "Câu" đầu tiên.
  2. Chép lại chữ đã gạch xóa (đoạn gach_xoa trong nhãn, >= 6 ký tự).
  3. Đọc khác ở đoạn nhãn chưa chắc chắn (nhận phương án đọc đã duyệt).
  4. Phần còn lại, chia theo trang: chép thừa/lặp/bịa (dự đoán dài hơn nhãn > 30%), bỏ sót (ngắn hơn > 30%),
     đọc sai chữ/công thức (còn lại).
Kèm chỉ báo: CER phần chữ / công thức, trang lặp dòng, trang LaTeX hóa chữ Việt, trang không theo dạng "Câu <số>:".

    python -X utf8 scripts/analyze_baseline_errors.py --run results_baseline_raw/gemma-4-31b-it_raw --split test
    python -X utf8 scripts/analyze_baseline_errors.py --run ... --split test --compare results_1026_v8/thesis_runs/v8
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rapidfuzz import fuzz  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from scripts.revise_baigiai_gt import render  # noqa: E402
from scripts.score_run1453 import load_pages, load_predictions, norm_key, text_math_edits  # noqa: E402

PLACEHOLDER = re.compile(r"\[(?:BLANK|blank|không đọc được|unreadable)\]")
FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*$", re.M)
MD = re.compile(r"\*\*|__|^\s{0,3}#{1,6}\s+", re.M)
HEADER = re.compile(r"^\s*C[âa]u\s*[0-9?]+\s*[:.]", re.M | re.I)
MATH_SPAN = re.compile(r"\$[^$]*\$")   # ghép $ theo thứ tự từ trái sang, giống bộ chấm
VN_CHAR = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
CATS = ["Định dạng thừa do mô hình tự thêm", "Chép lại chữ đã gạch xóa", "Đọc khác ở đoạn nhãn chưa chắc chắn",
        "Chép thừa, lặp hoặc tự thêm nội dung", "Bỏ sót nội dung", "Đọc sai chữ hoặc công thức"]


def clean_format(pred: str) -> str:
    s = FENCE.sub("", PLACEHOLDER.sub("", pred))
    s = MD.sub("", s)
    m = HEADER.search(s)
    return s[m.start():] if m and m.start() > 0 else s   # bỏ câu dẫn trước "Câu" đầu tiên


def struck_keys(pg):
    ks = [norm_key(g) for c in pg["cau"] for g in (c.get("gach_xoa") or []) if "không đọc được" not in g]
    return sorted({k for k in ks if len(k) >= 6}, key=len, reverse=True)


def alts(pg):
    out = []
    for c in pg["cau"]:
        for u in c.get("khong_chac") or []:
            d = norm_key(u.get("doan") or "")
            if d:
                out.append((d, [norm_key(a) for a in (u.get("phuong_an_khac") or []) if a]))
    return out


def repeated(pred: str) -> bool:
    lines = [l.strip() for l in pred.splitlines() if len(l.strip()) >= 8]
    return any(n >= 3 for n in collections.Counter(lines).values())


def analyze_page(pg: dict, pred: str) -> dict:
    ref = norm_key(render(pg))
    e0 = Levenshtein.distance(ref, norm_key(pred))
    cleaned = clean_format(pred)
    pk = norm_key(cleaned)
    e1 = Levenshtein.distance(ref, pk)
    if e1 > e0:                       # làm sạch không giúp thì giữ nguyên
        pk, e1, cleaned = norm_key(pred), e0, pred
    cur = e1
    for s in struck_keys(pg):
        a = fuzz.partial_ratio_alignment(s, pk, score_cutoff=70)
        if a:
            cand = pk[:a.dest_start] + pk[a.dest_end:]
            d = Levenshtein.distance(ref, cand)
            if d <= cur:
                pk, cur = cand, d
    e2, rk = cur, ref
    for d, al in alts(pg):
        if d in rk:
            for a in al:
                cand = rk.replace(d, a, 1)
                dd = Levenshtein.distance(cand, pk)
                if dd < cur:
                    rk, cur = cand, dd
                    break
    e3 = cur
    ratio = len(pk) / max(1, len(ref))
    rest = 3 if ratio > 1.3 else 4 if ratio < 0.7 else 5
    edits = [0] * 6
    edits[0], edits[1], edits[2], edits[rest] = e0 - e1, e1 - e2, e2 - e3, e3
    te, tr, me, mr = text_math_edits(pg, cleaned)
    n_gt = len(pg["cau"])
    return {"ref": len(ref), "e0": e0, "edits": edits, "te": te, "tr": tr, "me": me, "mr": mr,
            "repeat": repeated(pred), "vn_math": any(VN_CHAR.search(m) for m in MATH_SPAN.findall(pred)),
            "no_header": len(HEADER.findall(pred)) < max(1, n_gt // 2), "rest": rest}


def report(name: str, res: dict, examples: int) -> dict:
    R = sum(r["ref"] for r in res.values())
    E = sum(r["e0"] for r in res.values())
    tot = [sum(r["edits"][i] for r in res.values()) for i in range(6)]
    print(f"\n== {name}: {len(res)} trang, {R} ký tự nhãn, CER chuẩn hóa {100 * E / R:.2f}%")
    print(f"{'Nguồn lỗi':45s} | {'thao tác':>8s} | {'% lỗi':>6s} | {'điểm CER':>8s} | trang")
    for i, c in enumerate(CATS):
        pages = sum(1 for r in res.values() if r["edits"][i] > 0) if i < 3 else sum(1 for r in res.values() if r["rest"] == i)
        print(f"{c:45s} | {tot[i]:8d} | {100 * tot[i] / max(1, E):5.1f}% | {100 * tot[i] / R:8.2f} | {pages}")
    te, tr = sum(r["te"] for r in res.values()), sum(r["tr"] for r in res.values())
    me, mr = sum(r["me"] for r in res.values()), sum(r["mr"] for r in res.values())
    print(f"Sau khi bỏ định dạng thừa: CER phần chữ {100 * te / tr:.2f}% · CER phần công thức {100 * me / mr:.2f}%")
    print(f"Trang lặp dòng >= 3 lần: {sum(r['repeat'] for r in res.values())} · "
          f"trang có chữ Việt trong $...$: {sum(r['vn_math'] for r in res.values())} · "
          f"trang không chép theo dạng 'Câu <số>:': {sum(r['no_header'] for r in res.values())}")
    if examples:
        for i, c in enumerate(CATS):
            top = sorted(res, key=lambda s: -res[s]["edits"][i])[:examples]
            print(f"  ví dụ {c}: " + ", ".join(f"{s} ({res[s]['edits'][i]})" for s in top if res[s]["edits"][i] > 0))
    return {"pages": len(res), "ref_chars": R, "edits": E, "by_cause": dict(zip(CATS, tot))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="thư mục có predictions.jsonl của baseline")
    ap.add_argument("--split", default="test", help="train/dev/test hoặc all")
    ap.add_argument("--compare", help="thư mục predictions.jsonl của cấu hình khác để phân loại trên cùng trang")
    ap.add_argument("--gt", default=str(ROOT / "data/gt_v3/final"))
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--json", help="ghi tóm tắt ra file JSON")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    pages = load_pages(Path(a.gt))
    ids = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    keep = set(pages) if a.split == "all" else set(ids[a.split])
    runs = {"baseline": load_predictions(Path(a.run) / "predictions.jsonl")}
    if a.compare:
        runs["so sánh"] = load_predictions(Path(a.compare) / "predictions.jsonl")
    common = keep & set(pages) & set.intersection(*[set(p) for p in runs.values()])
    out = {}
    for name, preds in runs.items():
        res = {s: analyze_page(pages[s], preds[s]) for s in sorted(common)}
        out[name] = report(f"{name} ({a.split})", res, a.examples)
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
