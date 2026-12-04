"""Lọc công thức viết tay ngoài (HME100K, MathWriting) bằng LUẬT, giữ mẫu hợp với nhãn gt_v3.

python -X utf8 scripts/filter_external_math.py [--ext data/external] [--out data/external/filtered]

Luật (không cần model):
  1. Nhãn chuẩn hóa về quy ước gt_v3 bằng v3_canon (HME100K: ghép token trước).
  2. Mọi lệnh LaTeX phải nằm trong tập lệnh xuất hiện ở nhãn gt_v3 (bỏ \\angle, \\because, \\textcircled, \\lim...).
  3. Bỏ chữ Hán/Nhật/Hàn và công thức hóa học (>= 2 nguyên tố có chỉ số dưới kiểu Na_{2}, H_{2}).
  4. Độ dài 6–160 ký tự sau chuẩn hóa.
  5. Chấm điểm ưu tiên theo cấu trúc model đang đọc sai: chỉ số kèm số mũ, \\frac, chữ Hy Lạp, \\partial/\\nabla,
     \\sum, ma trận, mũi tên, \\max/\\min.
Ghi <out>/rule_pass.jsonl {src, id, image, latex_raw, latex, feats, score, n_chars} và stats.json.
Chỉ đọc dữ liệu tải về (không chạy mã nào trong đó).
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
from src.postprocess_v8 import v3_canon_cell_with_trace  # noqa: E402

B = chr(92)
CMD = re.compile(re.escape(B) + r"[A-Za-z]+")
CMD_END = re.compile(re.escape(B) + r"[A-Za-z]+$")
CJK = re.compile(r"[　-鿿가-힯＀-￯]")
# Chuỗi >= 2 ký hiệu nguyên tố liền nhau, có ít nhất một chỉ số số: SO_{4}, H_{2}O, Na_{2}S. ponytail: cũng loại
# cạnh hình học kiểu A_{1}B_{1} (ngoài phạm vi đề), thêm danh sách nguyên tố nếu cần giữ chúng.
CHEM = re.compile(r"(?<![A-Za-z" + re.escape(B) + r"])(?:[A-Z][a-z]?(?:_\{\d+\})?){2,}")
GREEK = {B + g for g in ("alpha", "beta", "gamma", "delta", "lambda", "mu", "pi", "eta", "phi", "theta",
                         "sigma", "epsilon", "omega", "Delta")}
ARROWS = {B + a for a in ("rightarrow", "Rightarrow", "Leftrightarrow", "leftarrow", "xrightarrow")}
SUB_SUP = re.compile(r"_\{[^{}]+\}\^\{[^{}]+\}|\^\{[^{}]+\}_\{[^{}]+\}")
# Lệnh tương đương → đúng dạng nhãn gt_v3 dùng.
ALIASES = {B + "ne": B + "neq", B + "le": B + "leq", B + "ge": B + "geq", B + "to": B + "rightarrow",
           B + "dfrac": B + "frac", B + "tfrac": B + "frac", B + "gets": B + "leftarrow"}


def gt_vocab(gt_dir: Path) -> collections.Counter:
    voc: collections.Counter = collections.Counter()
    for f in gt_dir.glob("*.json"):
        for c in json.loads(f.read_text(encoding="utf-8"))["cau"]:
            for seg in re.findall(r"\$[^$]+\$", c.get("noi_dung") or ""):
                voc.update(CMD.findall(seg))
    return voc


def detok(tokens: str) -> str:
    """'x ^ { 2 } + \\alpha x' → 'x^{2}+\\alpha x' (giữ dấu cách sau lệnh khi token sau là chữ cái)."""
    out = ""
    for t in tokens.split():
        if out and t[0].isalpha() and CMD_END.search(out):
            out += " "
        out += t
    return out


def normalize(latex: str) -> str:
    s = CMD.sub(lambda m: ALIASES.get(m.group(0), m.group(0)), latex.strip())
    body = v3_canon_cell_with_trace(f"${s}$")[0].strip()
    return body[1:-1].strip() if len(body) > 1 and body[0] == "$" and body[-1] == "$" else body


def judge(latex: str, vocab: set[str]) -> tuple[str | None, dict]:
    """(lý do loại hoặc None, đặc trưng)."""
    if CJK.search(latex):
        return "cjk", {}
    cmds = CMD.findall(latex)
    bad = sorted({c for c in cmds if c not in vocab})
    if bad:
        return "cmd:" + bad[0], {}
    if any("_{" in m for m in CHEM.findall(latex)):
        return "chem", {}
    if not 6 <= len(latex) <= 160:
        return "len", {}
    cs = set(cmds)
    feats = {"sub_sup": bool(SUB_SUP.search(latex)), "frac": B + "frac" in cs, "greek": bool(cs & GREEK),
             "calc": bool(cs & {B + "partial", B + "nabla", B + "sum"}), "matrix": B + "begin" in cs,
             "arrow": bool(cs & ARROWS), "maxmin": bool(cs & {B + "max", B + "min"}),
             "sub": "_" in latex, "sup": "^" in latex}
    return None, feats


def score(f: dict) -> int:
    return (3 * f["sub_sup"] + 2 * f["frac"] + 2 * f["greek"] + 2 * f["calc"] + 2 * f["matrix"]
            + f["arrow"] + f["maxmin"] + f["sub"] + f["sup"])


def iter_hme(root: Path):
    for line in (root / "train.txt").read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            img, toks = line.split("\t", 1)
            yield "hme100k", Path(img).stem, root / img, detok(toks)


def iter_mw(root: Path):
    for split in ("train", "val"):
        for txt in sorted((root / "shards" / split).rglob("*.txt")):
            yield (f"mathwriting_{split}", f"{txt.parent.name}/{txt.stem}", txt.with_suffix(".png"),
                   txt.read_text(encoding="utf-8").strip())


def demo() -> None:
    assert detok(B + "frac { 1 } { 2 } + " + B + "alpha x ^ { 2 }") == B + "frac{1}{2}+" + B + "alpha x^{2}"
    v = {B + "frac", B + "lambda"}
    assert judge("r_{P}^{1}=" + B + "frac{7}{24}", v)[0] is None
    assert judge(B + "angle A=40", v)[0] == "cmd:" + B + "angle"
    assert judge("2NaOH+CuSO_{4}=Na_{2}SO_{4}+Cu", v)[0] == "chem"
    assert judge("x_{1}+y_{2}=3", v)[0] is None  # chữ thường có chỉ số: không phải hóa học
    assert judge("V_{t}^{2}-V_{0}^{2}=2ax", v)[0] is None  # một chữ hoa có chỉ số: vẫn là toán
    assert judge("2H_{2}O=2H_{2}+O_{2}", v)[0] == "chem"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", default="data/external")
    ap.add_argument("--out", default="data/external/filtered")
    args = ap.parse_args()
    demo()
    ext, out = ROOT / args.ext, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    vocab = set(gt_vocab(ROOT / "data/gt_v3/final"))
    print(f"tập lệnh gt_v3: {len(vocab)}", flush=True)
    reasons: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    kept = 0
    with (out / "rule_pass.jsonl").open("w", encoding="utf-8") as fo:
        for it in (iter_hme(ext / "hme100k"), iter_mw(ext / "mathwriting")):
            for src, sid, img, raw in it:
                latex = normalize(raw)
                why, feats = judge(latex, vocab)
                reasons[src][why.split(":")[0] if why else "kept"] += 1
                if why and why.startswith("cmd:"):
                    reasons["badcmd_" + src.split("_")[0]][why[4:]] += 1
                if why:
                    continue
                kept += 1
                fo.write(json.dumps({"src": src, "id": sid, "image": img.relative_to(ROOT).as_posix(),
                                     "latex_raw": raw, "latex": latex, "feats": feats, "score": score(feats),
                                     "n_chars": len(latex)}, ensure_ascii=False) + "\n")
    stats = {k: dict(v.most_common(25)) for k, v in reasons.items()}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in stats.items():
        print(k, v)
    print(f"giữ {kept} mẫu → {out / 'rule_pass.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
