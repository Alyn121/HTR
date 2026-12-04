"""Hậu xử lý tất định chuẩn gt_v3 cho Pipeline v8 (Single-VLM Post-Processor with Rollback & Trace).

Giải quyết 4 nhóm lỗi định dạng/quy ước lớn nhất của Gemini 3.1, Gemini 3.5 và Gemma-4-31B trên gt_v3:
  1. Bóc tách <del>...</del> và [BLANK] an toàn cấp ô (kế thừa strip_markup của src/postprocess.py).
  2. Tách chữ tiếng Việt có dấu bị VLM bọc nhầm ở rìa hoặc giữa cặp $...$ (untrap_vn_from_dollar)
     thay vì chèn \\text{...} làm tăng CER.
  3. Chuẩn hóa LaTeX bên trong $...$ (canon_math_v8: \\dfrac->\\frac, \\le->\\leq, \\ge->\\geq,
     \\ne->\\neq, \\to->\\rightarrow, bỏ \\left/\\right, bọc {} cho mũ/chỉ số đơn).
  4. Tự động bọc $...$ cho biểu thức toán và phép tính số học thuần đang nằm ngoài $ (wrap_math_v8),
     kèm chốt an toàn (Rollback Guard): đảm bảo số dấu $ chẵn, ngoặc {} cân bằng và content_key bất biến.
"""

from __future__ import annotations

import collections
import re
from typing import Any

from src.math_canon import (
    CANON,
    SYMBOLS,
    VN,
    balanced,
    content_key,
    fix_env_rows,
    has_raw_latex,
    raw_count,
    wrap_math,
)
from src.postprocess import postprocess as postprocess_v7, strip_markup
from src.structure import split_answers

MATH_SPAN = re.compile(r"\$\$.+?\$\$|\$[^$]+\$", re.S)
VN_PHRASE_AT_END = re.compile(
    r"^\$([^$]+?)\s+(\(?[A-Za-zÀ-ỹ\s,;:]*?" + VN.pattern + r"[A-Za-zÀ-ỹ\s,;:()]*)\$$",
    re.S,
)
VN_PHRASE_AT_START = re.compile(
    r"^\$([A-Za-zÀ-ỹ\s,;:()]*?" + VN.pattern + r"[A-Za-zÀ-ỹ\s,;:()]*?)\s+([^$]+?)\$$",
    re.S,
)
TEXT_WRAP = re.compile(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}")


def _canon_math_no_textvn(text: str, stats: collections.Counter) -> str:
    """Chuẩn hóa LaTeX trong $...$ nhưng KHÔNG bọc \\text{...} quanh chữ Việt (tránh thêm 7 ký tự thừa)."""

    def _one(m: re.Match) -> str:
        d = "$$" if m.group(0).startswith("$$") else "$"
        inner = m.group(0)[len(d) : -len(d)]
        # Bỏ \text{...} nếu model tự sinh
        body = TEXT_WRAP.sub(r"\1", inner)
        body = fix_env_rows(body, stats)
        for src, dst in SYMBOLS:
            if src in body:
                stats["ky_hieu_unicode"] += body.count(src)
                body = body.replace(src, f" {dst} ")
        for name, rx, rep in CANON:
            body, n = rx.subn(rep, body)
            if n:
                stats[name] += n
        body = re.sub(r"[ \t]{2,}", " ", body)
        return d + (body.strip() if body.strip() != inner.strip() else inner) + d

    return MATH_SPAN.sub(_one, text)


_LATEX_DEL = re.compile(r"\\langle\s*(/?)\s*del\s*\\rangle")
_STRAY_HTML_TAG = re.compile(r"</?\s*(?!del\b)[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9]*(?:\s+[^>]*)?>")
_HEADER_VALID = re.compile(r"(?m)^\s*Câu\s+(\d+|\?)\s*:")
_HEADER_NO_COLON = re.compile(r"(?m)^(\s*)Câu\s+(\d+|\?)[ \t]+(?=\S)")


def pre_fix_v8(raw: str) -> str:
    """Sửa thẻ lạ (<br>, <span...>, <tex>, \\langle del\\rangle) và tiêu đề thiếu ':' trước khi bóc <del>."""
    t = _LATEX_DEL.sub(lambda m: f"<{m.group(1)}del>", raw or "")
    t = _STRAY_HTML_TAG.sub(" ", t)
    if not _HEADER_VALID.search(t):
        t = _HEADER_NO_COLON.sub(lambda m: f"{m.group(1)}Câu {m.group(2)}: ", t)
    return t


def untrap_vn_from_dollar(text: str, applied_rules: list[str]) -> str:
    """Nếu model bọc nhầm cụm chữ tiếng Việt ở đầu hoặc cuối biểu thức `$x = 2 (thỏa mãn)$` -> `$x = 2$ (thỏa mãn)`.
    Chỉ chạy trên các dòng có số dấu $ chẵn để không bao giờ ghép nhầm dấu $ đóng của công thức trước
    với dấu $ mở của công thức sau (`... $p^*$ do $x_1$ ...`).
    """
    out_lines: list[str] = []
    for line in text.splitlines():
        if line.replace("$$", "").count("$") % 2 != 0:
            out_lines.append(line)
            continue

        def _fix_span(m: re.Match) -> str:
            span = m.group(0)
            if span.startswith("$$"):
                return span
            # Đảm bảo dấu $ mở không dính vào ký tự toán liền trước (tránh ghép ngược `$a$ chữ $b$`)
            start_pos, end_pos = m.span()
            if start_pos > 0 and line[start_pos - 1] not in (" ", "\t", "(", "[", "{", ":", ";", ","):
                return span
            if end_pos < len(line) and line[end_pos] not in (" ", "\t", ")", "]", "}", ".", ",", ";", ":", "!", "?"):
                return span

            inner = span[1:-1]
            probe = re.sub(r"[_^]\{[^{}]*\}", "", inner)
            if not VN.search(probe):
                return span
            # Trường hợp 1: cả cặp $...$ chỉ là câu tiếng Việt không có toán tử/LaTeX
            if not re.search(r"[=<>+\-*/^_\\0-9]", probe):
                applied_rules.append("untrap_pure_vn_dollar")
                return inner.strip()
            # Trường hợp 2: cụm tiếng Việt nằm ở đuôi biểu thức: `$x = 5 (thỏa mãn)$`
            m_end = VN_PHRASE_AT_END.match(span)
            if m_end and not re.search(r"[=<>+\-*/^_\\0-9]", m_end.group(2)):
                math_part, vn_part = m_end.group(1).strip(), m_end.group(2).strip()
                if math_part and balanced(math_part):
                    applied_rules.append("untrap_trailing_vn_dollar")
                    return f"${math_part}$ {vn_part}"
            # Trường hợp 3: cụm tiếng Việt nằm ở đầu biểu thức: `$Ta có x = 5$`
            m_start = VN_PHRASE_AT_START.match(span)
            if m_start and not re.search(r"[=<>+\-*/^_\\0-9]", m_start.group(1)):
                vn_part, math_part = m_start.group(1).strip(), m_start.group(2).strip()
                if math_part and balanced(math_part):
                    applied_rules.append("untrap_leading_vn_dollar")
                    return f"{vn_part} ${math_part}$"
            return span

        out_lines.append(MATH_SPAN.sub(_fix_span, line))
    return "\n".join(out_lines)


def v3_canon_cell_with_trace(
    body: str,
    enable_wrap_math: bool = True,
) -> tuple[str, list[str], bool, str]:
    """Chuẩn hóa 1 ô theo chuẩn gt_v3, trả về:
    (after_canon, applied_rules, rollback_triggered, rollback_reason).
    """
    if not body or not body.strip():
        return "", [], False, ""

    applied_rules: list[str] = []
    rollback_triggered = False
    rollback_reason = ""

    # Bước 1: Gỡ chữ tiếng Việt bị bọc nhầm trong $...$
    step1 = untrap_vn_from_dollar(body, applied_rules)

    # Bước 2: Chuẩn hóa ký hiệu toán bên trong $...$
    canon_stats: collections.Counter = collections.Counter()
    step2 = _canon_math_no_textvn(step1, canon_stats)
    for k, v in canon_stats.items():
        if v > 0:
            applied_rules.append(f"canon:{k}({v})")

    if not enable_wrap_math:
        return step2, applied_rules, False, ""

    # Bước 3: Bọc $...$ cho biểu thức toán/số học đang trần ngoài $ (kèm Rollback Guard)
    # Không bọc $ cho dòng code Python có cú pháp slicing `[::-1]` hoặc `[ : :`
    if re.search(r":\s*:", step2):
        return step2, applied_rules, False, ""

    nd = step2
    for force in (False, True):
        trial_stats: collections.Counter = collections.Counter()
        trial_flags: list = []
        wrapped = wrap_math(nd, trial_stats, trial_flags, force=force)
        if wrapped == nd:
            continue
        # Rollback Guard 1: content_key phải bất biến
        if content_key(wrapped) != content_key(nd):
            rollback_triggered = True
            rollback_reason = f"content_key_mismatch(force={force})"
            break
        # Rollback Guard 2: số dấu $ đơn phải chẵn, ngoặc nhọn cân bằng, không bọc lẻ dấu `]` ở đầu `$]=`
        single_dollars = wrapped.replace("$$", "").count("$")
        bad_bracket_span = any(
            m.group(0).startswith("$]") or m.group(0).startswith("$)")
            for m in MATH_SPAN.finditer(wrapped)
        )
        if single_dollars % 2 != 0 or not balanced(wrapped) or bad_bracket_span:
            rollback_triggered = True
            rollback_reason = f"unbalanced_delimiters(force={force})"
            break
        if not has_raw_latex(wrapped) or not has_raw_latex(nd) or (force and raw_count(wrapped) < raw_count(nd)):
            nd = _canon_math_no_textvn(wrapped, collections.Counter())
            for k, v in trial_stats.items():
                if v > 0:
                    applied_rules.append(f"wrap:{k}({v}{',force' if force else ''})")
            break

    return nd, applied_rules, rollback_triggered, rollback_reason


def postprocess_v8_page(
    raw_pred: str,
    content_type: str = "",
    enable_wrap_math: bool = True,
    base_v7_pred: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Chạy hậu xử lý v8 trên toàn trang, trả về (clean_page_text, trace_dict)."""
    fixed_raw = pre_fix_v8(raw_pred or "")
    _, markup_info = strip_markup(fixed_raw)
    base_text = base_v7_pred if base_v7_pred is not None else postprocess_v7(fixed_raw, content_type=content_type)

    cells, preamble = split_answers(base_text)
    if not cells:
        after, rules, rb, rb_reason = v3_canon_cell_with_trace(base_text, enable_wrap_math=enable_wrap_math)
        return after, {
            "markup": markup_info,
            "preamble": preamble,
            "cells_post": [
                {
                    "so_cau": "?",
                    "before_canon": base_text,
                    "after_canon": after,
                    "applied_rules": rules,
                    "rollback_triggered": rb,
                    "rollback_reason": rb_reason,
                }
            ],
        }

    out_lines: list[str] = []
    cells_post: list[dict[str, Any]] = []
    for h, body in cells:
        after, rules, rb, rb_reason = v3_canon_cell_with_trace(body, enable_wrap_math=enable_wrap_math)
        out_lines.append(f"Câu {h}: {after}".rstrip())
        cells_post.append(
            {
                "so_cau": h,
                "before_canon": body,
                "after_canon": after,
                "applied_rules": rules,
                "rollback_triggered": rb,
                "rollback_reason": rb_reason,
            }
        )

    return "\n".join(out_lines), {
        "markup": markup_info,
        "preamble": preamble,
        "cells_post": cells_post,
    }

