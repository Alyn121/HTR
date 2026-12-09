"""Chuỗi kết quả → HTML cho KaTeX, tô chỗ lệch so với nhãn (đỏ: nhãn có mà mô hình thiếu; vàng: mô hình thừa/sai).

Cùng cách so với docs/v8_walkthrough/<sid>/pipeline.html: so theo token LaTeX, bỏ qua khoảng trắng và dấu $.
"""
from __future__ import annotations

import difflib
import html
import re

from rapidfuzz.distance import Levenshtein

from scripts.score_run1453 import norm_key

E = html.escape
TOK = re.compile(r"\\[a-zA-Z]+\*?|\\.|\$\$?|\s+|.", re.S)
# lệnh nhận đối số / đổi token sau: bọc riêng chúng vào \htmlClass sẽ làm hỏng công thức
ARGCMD = {r"\frac", r"\dfrac", r"\tfrac", r"\sqrt", r"\left", r"\right", r"\text", r"\mathrm", r"\operatorname", r"\begin",
          r"\end", r"\overline", r"\underline", r"\hat", r"\bar", r"\vec", r"\tilde", r"\mathbf", r"\textbf", r"\mathbb",
          r"\mathcal", r"\binom", r"\cancel", r"\boxed", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\limits", r"\color",
          r"\textit", r"\emph", r"\widehat", r"\dot", r"\ddot", r"\stackrel", r"\overset", r"\underset", r"\xrightarrow"}
UNSAFE = set("{}^_&'") | {"\\\\", "\\{", "\\}"}
SAME = {"\\le": "\\leq", "\\ge": "\\geq", "\\to": "\\rightarrow", "\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\ne": "\\neq",
        "\\implies": "\\Rightarrow", "\\gets": "\\leftarrow", "\\lbrace": "\\{", "\\rbrace": "\\}", "\\ldots": "\\dots",
        "\\cdots": "\\dots"}   # cùng ký hiệu, khác cách viết: CER coi là bằng nhau nên không tô


def cer(ref: str, hyp: str) -> float:
    """CER chuẩn hoá của khóa luận (cer_norm) cho một đoạn, tính bằng %."""
    r = norm_key(ref)
    return 100 * Levenshtein.distance(r, norm_key(hyp)) / max(1, len(r))


def _paint(toks, marks, cls):
    out, math = [], False
    for k, t in enumerate(toks):
        if t in ("$", "$$"):
            math = not math
            out.append(t)
            continue
        if k in marks and t not in UNSAFE and t not in ARGCMD and not t.isspace():
            out.append(f"\\htmlClass{{{cls}}}{{{t}}}" if math else f"<span class={cls}>{E(t)}</span>")
        else:
            out.append(E(t) if not math else t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    return "".join(out)


def rich_pair(ref: str, hyp: str) -> tuple[str, str]:
    """(nhãn có tô đỏ chỗ thiếu, kết quả có tô vàng chỗ thừa/sai), đều là HTML để KaTeX render."""
    ta, tb = TOK.findall(ref or ""), TOK.findall(hyp or "")
    key = lambda t: [k for k, x in enumerate(t) if not x.isspace() and x not in ("$", "$$")]
    ka, kb = key(ta), key(tb)
    c = lambda t: SAME.get(t, t)
    sm = difflib.SequenceMatcher(None, [c(ta[k]) for k in ka], [c(tb[k]) for k in kb], autojunk=False)
    ma, mb = set(), set()
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            ma.update(ka[i1:i2])
            mb.update(kb[j1:j2])
    return _paint(ta, ma, "d"), _paint(tb, mb, "i")


def plain(text: str) -> str:
    """Không có nhãn: chỉ escape để KaTeX render."""
    return _paint(TOK.findall(text or ""), set(), "")


if __name__ == "__main__":
    ref, hyp = r"Câu 1: $x^{2} + 1 = 5$ nên x = 2", r"Câu 1: $x^{2} + 7 = 5$ nên x = 2"
    a, b = rich_pair(ref, hyp)
    assert r"\htmlClass{d}{1}" in a and r"\htmlClass{i}{7}" in b, (a, b)
    assert cer(ref, ref) == 0 and cer(ref, hyp) > 0
    assert "<" not in plain("a < b").replace("&lt;", "")
    print("render.py OK")
