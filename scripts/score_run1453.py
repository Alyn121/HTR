"""Chấm các lần chạy trên bộ baigiai_2026_10_26 bằng bộ chấm ngữ nghĩa của GT v2 (scripts/evaluate_gt_v2.py).

python -X utf8 scripts/score_run1453.py                               # mọi model dưới results_1026_v7 (mặc định)
python -X utf8 scripts/score_run1453.py --run tiles=<dir> --run crops=<dir> --common   # so cặp trên trang chung
Mỗi <dir> chứa predictions.jsonl. Trang lỗi bị bỏ (không tính như dự đoán rỗng); bản OK cuối cùng của mỗi trang thắng.

Cột: whole_page = CER ký tự toàn trang (như số trên web); verbatim/semantic = CER nội dung theo ô, cdm = F1 CDM trung bình theo ô
có công thức (scripts/cdm_score.py; cdm_todo = số ô chưa render). semantic bỏ qua
khác biệt cách viết LaTeX và nhận các phương án đã duyệt. *_khung = chỉ tính các ô trong khung bảng (bỏ ô vung=ngoai_khung).
Nhãn là bản đọc một lượt của AI chưa có người xác minh nên mọi CER chỉ để tham khảo.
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
from rapidfuzz.distance import Levenshtein  # noqa: E402

from scripts.evaluate_gt_v2 import aggregate, evaluate_page  # noqa: E402
from scripts.cdm_score import cdm_of, cell_pairs, load_cache as load_cdm_cache  # noqa: E402
from scripts.revise_baigiai_gt import render  # noqa: E402
from src.metrics import equivalence_key, normalize_text  # noqa: E402

FINAL = ROOT / "data" / "baigiai_2026_10_26" / "_work" / "final"
DEFAULT_ROOT = ROOT / "results_1026_v7"  # v6 (tiles) ở results_1026_run1453; truyền --root để chấm
COLUMNS = ["run", "pages", "whole_page", "verbatim", "semantic", "semantic_khung", "cer_norm", "text_cer",
           "math_cer", "cdm", "cdm_todo", "omitted", "extra", "no_cell_match"]
MATH = re.compile(r"\$[^$]*\$")
# Chữ gạch xoá model tự đánh dấu: nhãn không chép phần này (gach_xoa) nên bỏ trước khi chấm.
STRUCK = re.compile(r"\\(?:del|sout)\{(?:[^{}]|\{[^{}]*\})*\}|<del>.*?</del>|\\langle\s*del\s*\\rangle.*?\\langle\s*/del\s*\\rangle",
                    re.S)
_LATEX_EQ = [(re.compile(r"\\[dt]frac(?![A-Za-z])"), r"\\frac"),
             (re.compile(r"\\(le|ge|ne)(?![A-Za-z])"), r"\\\1q"),
             (re.compile(r"\\to(?![A-Za-z])"), r"\\rightarrow"),
             (re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)[lr]?(?![A-Za-z])\.?"), ""),
             (re.compile(r"\\[,;:! ]|~"), ""),
             (re.compile(r"\\(?:mathrm|text|operatorname)\{([^{}]*)\}"), r"\1"),
             (re.compile(r"\{([^{}])\}"), r"\1")]


def norm_key(text: str) -> str:
    """Chuỗi so sánh của cer_norm: bỏ ranh giới $, phần gạch xoá, khác biệt trình bày LaTeX tương đương và khoảng trắng.
    Đọc sai thật (chữ/ký hiệu/số khác) vẫn là lỗi."""
    s = equivalence_key(normalize_text(STRUCK.sub(" ", text or "").replace("$", "")))
    for rx, rep in _LATEX_EQ:
        s = rx.sub(rep, s)
    return re.sub(r"\s+", "", s)


def norm_edits(page: dict, prediction: str) -> tuple[int, int]:
    ref = norm_key(render(page))
    return Levenshtein.distance(ref, norm_key(prediction)), len(ref)


def split_text_math(text: str) -> tuple[str, str]:
    """(phần văn bản, phần công thức) của một chuỗi, đã normalize_text; công thức = các đoạn $...$ nối lại."""
    return normalize_text(MATH.sub(" ", text or "")), normalize_text(" ".join(MATH.findall(text or "")))


def text_math_edits(page: dict, prediction: str) -> tuple[int, int, int, int]:
    """(lỗi văn bản, ký tự văn bản nhãn, lỗi công thức, ký tự công thức nhãn) cho cả trang."""
    rt, rm = split_text_math(render(page))
    pt, pm = split_text_math(prediction)
    return Levenshtein.distance(rt, pt), len(rt), Levenshtein.distance(rm, pm), len(rm)


def load_pages(final_dir: Path = FINAL, ids=None) -> dict:
    pages = {}
    for p in sorted(Path(final_dir).glob("*.json")):
        if ids is None or p.stem in ids:
            pages[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return pages


def load_predictions(path: Path) -> dict:
    """{sample_id: prediction} cho trang OK; dòng lỗi và dòng ghi dở bị bỏ."""
    preds = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("error") or not isinstance(row.get("prediction"), str):
            continue
        preds[row["sample_id"]] = row["prediction"]
    return preds


def merge_margin(page: dict) -> dict:
    """Quy ước "gộp lề": câu ngoài khung không có số (`Câu ?`) được nối vào câu ngay phía trên, để chấm cấu hình
    ghép ảnh vùng tràn lề vào ô cuối (run_pipeline_v8 --merge-margin). Câu ngoài khung có số riêng giữ nguyên."""
    out: list[dict] = []
    for c in page["cau"]:
        if c.get("vung") == "ngoai_khung" and not c.get("so_cau") and out:
            prev = dict(out[-1])
            prev["noi_dung"] = "\n".join(t for t in ((prev.get("noi_dung") or "").rstrip(), (c.get("noi_dung") or "").strip()) if t)
            for k in ("gach_xoa", "khong_chac"):
                prev[k] = list(prev.get(k) or []) + list(c.get(k) or [])
            out[-1] = prev
        else:
            out.append(c)
    return {**page, "cau": out}


def in_frame(page: dict) -> dict:
    return {**page, "cau": [c for c in page["cau"] if c.get("vung") != "ngoai_khung"]}


def has_mergeable_margin(page: dict) -> bool:
    """Có câu ngoài khung không số (`Câu ?`) nằm sau một câu khác — thứ merge_margin sẽ gộp."""
    return any(c.get("vung") == "ngoai_khung" and not c.get("so_cau") for c in page["cau"][1:])


def evaluate_margin(page: dict, prediction: str, margin: str = "flex") -> dict:
    """evaluate_page với quy ước chữ ngoài khung:
    split = nhãn tách câu `?` riêng; merge = nhãn gộp vào câu trên (như pipeline --merge-margin);
    flex = lấy cách ít lỗi hơn (content_semantic) — model ghi chữ lề riêng hay chung với câu trên đều không bị phạt oan."""
    if margin == "merge":
        return evaluate_page(merge_margin(page), prediction, sensitivity=False)
    r = evaluate_page(page, prediction, sensitivity=False)
    if margin == "flex" and has_mergeable_margin(page):
        r2 = evaluate_page(merge_margin(page), prediction, sensitivity=False)
        if r2["content_semantic"]["edit_chars"] < r["content_semantic"]["edit_chars"]:
            return r2
    return r


def score(pages: dict, preds: dict, ids=None, margin: str = "flex") -> dict:
    ids = sorted(s for s in (ids if ids is not None else preds) if s in preds and s in pages)
    if not ids:
        return {"pages": 0}
    full = {s: evaluate_margin(pages[s], preds[s], margin) for s in ids}
    frame = {s: evaluate_page(in_frame(pages[s]), preds[s], sensitivity=False) for s in ids}
    a, f = aggregate(full, ids), aggregate(frame, ids)
    st = a["structure"]
    te = tr = me = mr = ne = nr = 0
    for s in ids:
        e1, r1, e2, r2 = text_math_edits(pages[s], preds[s])
        te, tr, me, mr = te + e1, tr + r1, me + e2, mr + r2
        e3, r3 = norm_edits(pages[s], preds[s])
        ne, nr = ne + e3, nr + r3
    cache, f1s, todo = load_cdm_cache(), [], 0
    for s in ids:
        got, miss = cdm_of(cell_pairs(full[s]["cells"]), cache)
        f1s, todo = f1s + got, todo + miss
    return {"cdm": 100 * sum(f1s) / len(f1s) if f1s and cache else None, "cdm_todo": todo,"pages": len(ids), "whole_page": a["whole_page"]["cer_pct"], "verbatim": a["content_verbatim"]["cer_pct"],
            "semantic": a["content_semantic"]["cer_pct"], "semantic_khung": f["content_semantic"]["cer_pct"],
            "cer_norm": 100 * ne / nr if nr else None,
            "text_cer": 100 * te / tr if tr else None, "math_cer": 100 * me / mr if mr else None,
            "omitted": st.get("nonempty_answer_omitted", 0), "extra": st.get("extra_cells", 0),
            "no_cell_match": st.get("missing_cells", 0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", metavar="NHÃN=THƯ_MỤC", help="lặp được; mặc định mọi model dưới --root")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--common", action="store_true", help="chỉ chấm các trang mà MỌI run đều có kết quả OK")
    ap.add_argument("--csv", type=Path, help="ghi bảng ra CSV")
    ap.add_argument("--by-course", action="store_true", help="thêm bảng theo môn/bài (lopNN_baiNN) cho từng run")
    ap.add_argument("--gt", type=Path, default=FINAL, help="thư mục nhãn <id>.json (vd data/gt_v3/final)")
    ap.add_argument("--split", help="chỉ chấm trang thuộc tập này trong data/gt_v3/splits.json (train/dev/test)")
    ap.add_argument("--merge-margin", action="store_true",
                    help="nhãn: nối câu ngoài khung không số (`Câu ?`) vào câu phía trên (= --margin merge)")
    ap.add_argument("--margin", choices=["flex", "split", "merge"], default="flex",
                    help="chấm theo câu với chữ ngoài khung không số: flex (mặc định) = lấy cách ít lỗi hơn giữa tách riêng "
                         "và gộp vào câu trên; split = nhãn tách riêng; merge = nhãn gộp")
    a = ap.parse_args(argv)
    if a.run:
        runs = {}
        for item in a.run:
            label, _, path = item.partition("=")
            if not path:
                raise SystemExit(f"--run cần dạng NHÃN=THƯ_MỤC, nhận {item!r}")
            runs[label] = Path(path)
    else:
        runs = {d.name: d for d in sorted(a.root.iterdir()) if (d / "predictions.jsonl").exists()}
    if not runs:
        raise SystemExit("Không tìm thấy predictions.jsonl nào.")
    preds = {label: load_predictions(d / "predictions.jsonl") for label, d in runs.items()}
    ids = set.intersection(*(set(p) for p in preds.values())) if a.common else None
    if a.split:
        keep = set(json.loads((ROOT / "data" / "gt_v3" / "splits.json").read_text(encoding="utf-8"))["ids"][a.split])
        ids = (ids if ids is not None else set().union(*(set(p) for p in preds.values()))) & keep
    pages = load_pages(a.gt, ids=ids if ids is not None else set().union(*(set(p) for p in preds.values())))
    margin = "merge" if a.merge_margin else a.margin
    rows = [{"run": label, **score(pages, p, ids, margin)} for label, p in preds.items()]
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    print(" | ".join(COLUMNS))
    for r in rows:
        print(" | ".join(fmt(r.get(c, "")) for c in COLUMNS))
    if ids is not None:
        print(f"(chấm trên {len(ids)} trang{' chung' if a.common else ''}{', tập ' + a.split if a.split else ''})")
    if a.by_course:
        for label, p in preds.items():
            groups = collections.defaultdict(list)
            for s in (ids if ids is not None else p):
                if s in pages:
                    groups["_".join(s.split("_")[:2])].append(s)
            print(f"\n## {label}: theo môn/bài")
            print(" | ".join(["course"] + COLUMNS[1:]))
            for course, ss in sorted(groups.items()):
                r = score(pages, p, ss, margin)
                print(" | ".join([course] + [fmt(r.get(c, "")) for c in COLUMNS[1:]]))
    if a.csv:
        with a.csv.open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
