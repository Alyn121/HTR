import csv, re, sys
sys.path.insert(0, ".")
from rapidfuzz.distance import Levenshtein as L
from scripts.score_run1453 import norm_key

SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
RULES = [
    ("cdot", [(r"\\cdot\b", "."), (r"\\times\b", ".")]),
    ("prime", [(r"\^\{?\\prime\}?", "'")]),
    ("frac", [(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2")]),
    ("env", [(r"\\begin\{(cases|aligned|bmatrix|pmatrix|matrix|array)\}(\{[^}]*\})?", ""),
             (r"\\end\{(cases|aligned|bmatrix|pmatrix|matrix|array)\}", ""), (r"\\\\", ";"), (r"&", ",")]),
    ("font", [(r"\\(mathbb|mathrm|operatorname|text|mathbf)\{([^{}]*)\}", r"\2")]),
    ("brace", [(r"[{}\[\]()]", "")]),
    ("punct", [(r"[;,]", ","), (r"\\quad|\\,", "")]),
    ("unisub", [("UNI", "")]),
    ("case", [("LOWER", "")]),
]


def apply(s, names):
    for n, rs in RULES:
        if n not in names:
            continue
        for a, b in rs:
            if a == "UNI":
                s = s.translate(SUB)
            elif a == "LOWER":
                s = s.lower()
            else:
                s = re.sub(a, b, s)
    return s


def score(rows, names):
    return sum(L.distance(norm_key(apply(x["label"], names)), norm_key(apply(x["prediction"], names))) for x in rows)


SRC = {"gemma": "results_ocr_bench/_gemma_errors/errors_{}.csv",
       "qwen": "results_ocr_bench/_report_merge_margin/errors/qwen3_vl_8b_lora_{}.csv"}
for sp in ("test", "dev"):
    for m, p in SRC.items():
        rows = list(csv.DictReader(open(p.format(sp), encoding="utf-8-sig")))
        base = score(rows, [])
        print(f"{sp} {m}: gốc {base} lỗi")
        acc = []
        for n, _ in RULES:
            acc.append(n)
            s = score(rows, acc)
            print(f"   + {n:7s} → {s:6d}  (gỡ {100 * (base - s) / base:4.1f}% cộng dồn)")
