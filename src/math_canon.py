"""Chuẩn hóa cú pháp toán học / LaTeX và tự động bọc `$...$` cho văn bản tiếng Việt xen công thức.

Tách từ `scripts/migrate_labels_v3.py` để các mô-đun trong `src/` dùng trực tiếp mà không phụ thuộc ngược vào `scripts/`.
"""

from __future__ import annotations

import collections
import re

MATH = re.compile(r"\$\$.+?\$\$|\$[^$]*\$", re.S)
TOKEN = re.compile(r"\$\$.+?\$\$|\$[^$]*\$|\S+", re.S)
VN = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)

# --- 1. Dạng chuẩn LaTeX bên trong $...$ ------------------------------------------------------------
SYMBOLS = [
    ("<=>", r"\Leftrightarrow"),
    ("<=", r"\leq"),
    (">=", r"\geq"),
    ("!=", r"\neq"),
    ("=>", r"\Rightarrow"),
    ("->", r"\rightarrow"),
    ("≤", r"\leq"),
    ("≥", r"\geq"),
    ("≠", r"\neq"),
    ("≈", r"\approx"),
    ("→", r"\rightarrow"),
    ("⇒", r"\Rightarrow"),
    ("⇔", r"\Leftrightarrow"),
    ("×", r"\times"),
    ("÷", r"\div"),
    ("·", r"\cdot"),
    ("−", "-"),
]
CANON = [
    ("dfrac", re.compile(r"\\[dt]frac(?![A-Za-z])"), r"\\frac"),
    ("le_ge_ne", re.compile(r"\\(le|ge|ne)(?![A-Za-z])"), lambda m: "\\" + m.group(1) + "q"),
    ("to", re.compile(r"\\to(?![A-Za-z])"), r"\\rightarrow"),
    ("left_right", re.compile(r"\\(?:left|right)\s*\.|\\(?:left|right)(?![A-Za-z])\s*"), ""),
    ("brace_atom", re.compile(r"(?<!\\)([\^_])(\\[A-Za-z]+|[A-Za-z0-9])"), r"\1{\2}"),
]

VN_WORD = re.compile(r"[^\W\d_]*" + VN.pattern + r"[^\W\d_]*(?:\s+[^\W\d_]*" + VN.pattern + r"[^\W\d_]*)*", re.I)
TEXT_CMD = re.compile(r"(\\text\{[^{}]*\}|\[không đọc được\])")  # token [không đọc được] giữ nguyên văn


def text_vn(body: str, stats=None) -> str:
    """Chữ Việt bên trong toán (tên hành động Q(C, về), chỉ số h_{cũ}, 'nếu' trong cases) → \\text{...}."""
    parts = TEXT_CMD.split(body)
    for i in range(0, len(parts), 2):
        parts[i], n = VN_WORD.subn(lambda m: "\\text{" + m.group(0) + "}", parts[i])
        if stats is not None and n:
            stats["text_tieng_viet"] += n
    return "".join(parts)


ROW_ENV = re.compile(
    r"(\\begin\{(bmatrix|pmatrix|vmatrix|Bmatrix|matrix|cases|array|aligned)\}(?:\{[^{}]*\})?)(.*?)(\\end\{\2\})",
    re.S,
)


def fix_env_rows(body: str, stats=None) -> str:
    """Nhãn nguồn (bộ 1453) có 142 môi trường mà dấu xuống dòng `\\\\` bị hỏng thành `\\ `:
    `\\begin{bmatrix} 6 & 2 \\ 2 & 6 \\end{bmatrix}`. Chỉ sửa môi trường chưa có `\\\\` nào."""

    def one(m):
        inner = m.group(3)
        if "\\\\" in inner or not re.search(r"(?<!\\)\\ ", inner):
            return m.group(0)
        if stats is not None:
            stats["xuong_dong_moi_truong"] += 1
        return m.group(1) + re.sub(r"(?<!\\)\\ ", r"\\\\ ", inner) + m.group(4)

    return ROW_ENV.sub(one, body)


def canon_body(body: str, stats: collections.Counter | None = None) -> str:
    body = fix_env_rows(text_vn(body, stats), stats)
    for src, dst in SYMBOLS:
        if src in body:
            if stats is not None:
                stats["ky_hieu_unicode"] += body.count(src)
            body = body.replace(src, f" {dst} ")
    for name, rx, rep in CANON:
        body, n = rx.subn(rep, body)
        if stats is not None and n:
            stats[name] += n
    return re.sub(r"[ \t]{2,}", " ", body)


def canon_math(text: str, stats=None) -> str:
    def one(m):
        d = "$$" if m.group(0).startswith("$$") else "$"
        inner = m.group(0)[len(d) : -len(d)]
        new = canon_body(inner, stats)
        return d + (new.strip() if new.strip() != inner.strip() else inner) + d

    return MATH.sub(one, text)


# --- 2. Bọc $ cho biểu thức toán đang nằm ngoài $ ---------------------------------------------------
FUNCS = {
    "sin", "cos", "tan", "cot", "log", "ln", "exp", "min", "max", "lim", "arg", "argmax", "argmin",
    "det", "mod", "gcd", "sqrt", "sum",
}
MATHISH = re.compile(r"[0-9A-Za-z.,()\[\]{}=+\-*/<>|^_'≤≥≠≈×÷·→⇒⇔−±%!&\\]+")
LATEX_CMD = re.compile(r"\\[A-Za-z]+")
LATEX_ENV = re.compile(r"\\(?:begin|end)\{\w+\*?\}")
ARROW_ONLY = re.compile(r"(?:<=>|=>|->|[→⇒⇔]|\\[A-Za-z]*arrow|\s)+")
LEAD_OP = re.compile(r"^[=<>≤≥≠≈+*/×÷^_]")
TAIL_OP = re.compile(r"[=<>≤≥≠≈+\-*/×÷^_]$")
LINE_HEAD = re.compile(r"\s*(?:[-+*•]|[A-Za-z0-9]{1,2}[).:])?\s*")
OP_CHARS = set("=<>≤≥≠≈→⇒⇔+-*/×÷·−^_")
REL = re.compile(r"[=<>≤≥≠≈→⇒⇔]")
BIN = re.compile(r"[\w)\]}]\s*[+\-*/×÷·−^_]\s*[\w(\[{\\]")
LABEL = re.compile(r"[A-Za-z0-9]{1,2}[).:]")
CODE = re.compile(r"[A-Za-z]_[A-Za-z0-9]{2,}|[A-Za-z]{2,}\.[A-Za-z]|\[\[|^(def|return|print|import|for|while|if|else|np|numpy)$")


def classify(tok: str, line_start: bool) -> tuple[str, str]:
    """(loại, hậu tố dấu câu). loại: mspan | vn | code | label | math | ambig | word."""
    if tok.startswith("$"):
        return "mspan", ""
    if line_start and (tok in {"-", "+", "*", "•"} or LABEL.fullmatch(tok)):
        return "label", ""
    probe = re.sub(r"\{[^{}]*\}", "{}", tok) if re.search(r"[_^\\]", tok) else tok
    if VN.search(probe):
        return "vn", ""
    core = tok.rstrip(".,;:!?")
    suffix = tok[len(core) :]
    if not core:
        return "word", ""
    if CODE.search(core):
        return "code", ""
    if MATHISH.fullmatch(re.sub(r"\{[^{}]*\}", "{}", core)):
        probe2 = re.sub(r"([_^])\{[^{}]*\}|\\(?:text|mathrm|operatorname)\{[^{}]*\}", " ", LATEX_ENV.sub(" ", core))
        alpha = re.findall(
            r"[A-Za-z]+",
            LATEX_CMD.sub(" ", re.sub(r"\{[^{}]*\}", " ", probe2) if VN.search(core) else probe2),
        )
        if all(len(a) == 1 or a.lower() in FUNCS for a in alpha):
            return "math", suffix
        if OP_CHARS & set(core):
            return "ambig", suffix
    return "word", ""


def has_op(text: str) -> bool:
    return bool(REL.search(text) or BIN.search(text))


def balanced(text: str) -> bool:
    """Chỉ ngoặc nhọn TeX phải cân; ( [ lẻ là hợp lệ (phép tính viết tràn dòng)."""
    depth = 0
    for m in re.finditer(r"(?<!\\)[{}]", text.replace("\\\\", " ")):
        depth += 1 if m.group(0) == "{" else -1
        if depth < 0:
            return False
    return depth == 0


def parens_ok(text: str) -> bool:
    depth = 0
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            return False
    return depth == 0


def wrap_math(text: str, stats: collections.Counter, flags: list, force: bool = False) -> str:
    """force: lượt hai cho ô còn LaTeX trần — biểu thức chứa lệnh LaTeX được bọc kể cả khi toán tử ở mép."""
    spans, pos = [], 0
    for m in MATH.finditer(text):
        spans += [(pos + mm.start(), pos + mm.end()) for mm in re.finditer(r"\S+", text[pos : m.start()])]
        spans.append(m.span())
        pos = m.end()
    spans += [(pos + mm.start(), pos + mm.end()) for mm in re.finditer(r"\S+", text[pos:])]
    toks = []
    for a, b in spans:
        line_start = text[:a].rsplit("\n", 1)[-1].strip() == ""
        kind, suffix = classify(text[a:b], line_start)
        toks.append((a, b, text[a:b], kind, suffix))
    runs, cur = [], []
    for i, t in enumerate(toks):
        brk = cur and "\n" in text[toks[i - 1][1] : t[0]]
        if t[3] in ("math", "mspan") and not brk:
            cur.append(t)
            joined = "".join(x[2] for x in cur)
            if t[4] and joined.count("[") <= joined.count("]") and joined.count("(") <= joined.count(")"):
                runs.append(cur)
                cur = []
            continue
        if cur:
            runs.append(cur)
            cur = []
        if t[3] in ("math", "mspan"):
            cur = [t]
    if cur:
        runs.append(cur)
    out, pos = [], 0
    for run in runs:
        plain = " ".join(t[2] for t in run if t[3] == "math")
        if not plain or not (has_op(plain) or LATEX_CMD.search(plain) or re.search(r"[_^]\{", plain)):
            continue
        start, end = run[0][0], run[-1][1] - len(run[-1][4])
        parts = []
        for j, t in enumerate(run):
            seg = t[2][: len(t[2]) - len(t[4])] if j == len(run) - 1 else t[2]
            parts.append(seg.strip("$") if t[3] == "mspan" else seg)
            if j < len(run) - 1:
                parts.append(text[t[1] : run[j + 1][0]])
        body = "".join(parts).strip()
        if not balanced(body):
            flags.append(("ngoac_lech", body))
            continue
        line_start = LINE_HEAD.fullmatch(text[:start].rsplit("\n", 1)[-1]) is not None
        line_end = text[end:].split("\n", 1)[0].strip(" .,;:") == ""
        if force and (LATEX_CMD.search(body) or re.search(r"[_^]\{", body)):
            line_start = line_end = True
        if not parens_ok(body) and not (line_start or line_end):
            continue
        if not ARROW_ONLY.fullmatch(body) and (
            (LEAD_OP.search(body) and not line_start) or (TAIL_OP.search(body) and not line_end)
        ):
            continue
        out.append(text[pos:start])
        out.append("$" + canon_body(body).strip() + "$")
        pos = end
        stats["boc_dollar"] += 1
        if any(t[3] == "mspan" for t in run):
            stats["gop_voi_dollar_san"] += 1
    out.append(text[pos:])
    return "".join(out)


def content_key(s: str) -> str:
    return re.sub(r"[\s$]|\\text\{|[{}]", "", canon_body(s.replace("$", " ")))


def raw_count(nd: str) -> int:
    outside = MATH.sub(" ", nd)
    return len(LATEX_CMD.findall(outside)) + len(re.findall(r"[_^]\{", outside))


def has_raw_latex(nd: str) -> bool:
    return raw_count(nd) > 0
