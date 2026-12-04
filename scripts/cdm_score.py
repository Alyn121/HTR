"""CDM (Character Detection Matching, Wang et al. 2024; code: opendatalab/UniMERNet/cdm) cho phần công thức.

Đơn vị chấm là một ô: mọi đoạn $...$ của ô (nhãn và dự đoán) ghép thành một \\begin{array}{l}, mỗi đoạn một hàng.
Ô nhãn có công thức mà dự đoán không có (hoặc thiếu cả ô) tính F1 = 0. Ô nhãn không có công thức bị bỏ qua.
Dấu tiếng Việt trong công thức bị bỏ ở cả hai phía: CDM render bằng pdflatex (không có chữ Việt), và lỗi dấu đã
được tính ở text_cer.

1) python -X utf8 scripts/cdm_score.py export --run results_1026_v7/gemini-3.1-flash-lite [--run ...] -o results_cdm/pairs.json
2) WSL: tools/cdm/run_cdm.sh results_cdm/pairs.json        (render + so khớp, xem tools/cdm/README.md)
3) python -X utf8 scripts/cdm_score.py merge results_cdm/out/pairs/metrics_res.json results_cdm/pairs.json
Sau bước 3, scripts/score_run1453.py tự có cột cdm (trung bình F1 theo ô, %) và cdm_todo (số ô chưa chấm).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results_cdm" / "cache.jsonl"
MATH = re.compile(r"\$\$(.+?)\$\$|\$([^$]+)\$", re.S)


def strip_marks(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if not unicodedata.combining(ch))


def cell_latex(text: str) -> str:
    segs = [(a or b).strip() for a, b in MATH.findall(text or "")]
    segs = [strip_marks(s) for s in segs if s]
    if len(segs) <= 1:
        return segs[0] if segs else ""
    # Đoạn bắt đầu bằng "[" sau "\\" bị KaTeX hiểu là kích thước dòng ("Invalid size") và làm CDM thoát lỗi.
    segs = [segs[0]] + ["{}" + s if s.startswith("[") else s for s in segs[1:]]
    return r"\begin{array}{l} " + r" \\ ".join(segs) + r" \end{array}"


def cell_pairs(cells: list) -> list[tuple[str, str]]:
    """[(latex nhãn, latex dự đoán)] cho các ô nhãn có công thức; cells = evaluate_page(...)['cells']."""
    out = []
    for c in cells:
        if c["kind"] == "extra":
            continue
        gt = cell_latex(c.get("reference", ""))
        if gt:
            out.append((gt, cell_latex(c.get("prediction", "")) if c["kind"] == "matched" else ""))
    return out


def pair_key(gt: str, pred: str) -> str:
    return hashlib.sha1(f"{gt}\0{pred}".encode()).hexdigest()[:20]


def load_cache(path: Path = CACHE) -> dict:
    """{key: f1 | None}; None = nhãn không render được (bỏ khỏi trung bình)."""
    if not path.exists():
        return {}
    return {r["key"]: r["f1"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def cdm_of(pairs, cache) -> tuple[list[float], int]:
    """(các F1 đã có, số cặp chưa chấm)."""
    f1s, todo = [], 0
    for gt, pred in pairs:
        if not pred:
            f1s.append(0.0)
            continue
        k = pair_key(gt, pred)
        if k not in cache:
            todo += 1
        elif cache[k] is not None:
            f1s.append(cache[k])
    return f1s, todo


def export(runs: list[Path], out: Path, gt: Path | None = None) -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.evaluate_gt_v2 import evaluate_page
    from scripts.score_run1453 import FINAL, load_pages, load_predictions

    cache, todo = load_cache(), {}
    for run in runs:
        preds = load_predictions(run / "predictions.jsonl")
        pages = load_pages(gt or FINAL, ids=set(preds))  # --gt phải trùng --gt lúc chấm score_run1453
        for s, page in pages.items():
            for gt, pred in cell_pairs(evaluate_page(page, preds[s], sensitivity=False)["cells"]):
                k = pair_key(gt, pred)
                if pred and k not in cache:
                    todo[k] = {"img_id": k, "gt": gt, "pred": pred}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(list(todo.values()), ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{out}: {len(todo)} cặp cần chấm (cache đã có {len(cache)})")


def merge(metrics: Path, pairs: Path) -> None:
    details = json.loads(metrics.read_text(encoding="utf-8"))["details"]
    keys = [p["img_id"] for p in json.loads(pairs.read_text(encoding="utf-8"))]
    cache = load_cache()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a", encoding="utf-8") as f:
        for k in keys:
            if k not in cache:
                f1 = details.get(k, {}).get("F1_score")
                f.write(json.dumps({"key": k, "f1": f1}) + "\n")
    print(f"merge {len(keys)} cặp, {sum(k in details for k in keys)} có điểm")


def _selftest() -> None:
    assert strip_marks("$\\text{với } x$") == "$\\text{voi } x$"
    assert cell_latex("a) $x$ và $$y^2$$") == r"\begin{array}{l} x \\ y^2 \end{array}"
    assert cell_latex("không có công thức") == ""
    cells = [{"kind": "matched", "reference": "$x$", "prediction": "chữ"},
             {"kind": "missing", "reference": "$y$"}, {"kind": "extra", "prediction": "$z$"},
             {"kind": "matched", "reference": "chữ", "prediction": "$z$"}]
    assert cell_pairs(cells) == [("x", ""), ("y", "")]
    k = pair_key("a", "b")
    assert cdm_of([("a", "b"), ("c", ""), ("d", "e")], {k: 0.5}) == ([0.5, 0.0], 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", action="append", type=Path, required=True)
    e.add_argument("-o", "--out", type=Path, default=ROOT / "results_cdm" / "pairs.json")
    e.add_argument("--gt", type=Path, help="thư mục nhãn <id>.json (vd data/gt_v3/final); mặc định nhãn cũ")
    m = sub.add_parser("merge")
    m.add_argument("metrics", type=Path)
    m.add_argument("pairs", type=Path)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export(a.run, a.out, a.gt)
    elif a.cmd == "merge":
        merge(a.metrics, a.pairs)
    else:
        _selftest()
        print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
