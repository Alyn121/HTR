"""Hậu xử lý đầu ra OCR phiếu bài làm — sửa lỗi ĐỊNH DẠNG mà model lặp lại, không đụng nội dung đọc.

Mọi quy tắc đều rút ra từ phân tích lỗi thật trên results_baigiai_v2 (xem scripts/eval_postprocess.py
để kiểm chứng offline trên raw đã có, không tốn API):
  1. Phiếu B trắng: nhãn là N dòng "Câu ?:" (N = số khối in sẵn, 3 ở toàn bộ phiếu trắng quan sát được)
     nhưng model gộp thành 1 dòng → bù cho đủ.
  2. Mũi tên viết ASCII (->, =>) → \\rightarrow / \\Rightarrow đúng quy ước nhãn.
  3. Token LaTeX thừa mà prompt đã cấm nhưng model vẫn chèn: \\quad, \\boxed, \\displaystyle, \\text{..}.
  4. "negative 143" (model dịch dấu trừ thành chữ) → "-143".
  5. Bỏ code fence ``` nếu model lỡ thêm.
  6. Số câu phiếu B (2 ô vuông = 2 chữ số của MỘT số): "Câu 3.1:" / "Câu 3 1:" → "Câu 31:" (gemma: 41 ô);
     khối thứ k ghi "Câu k:" (model tự đánh số khi 2 ô trống) → "Câu ?:" (3.5: 24 ô, gemma: 18 ô).
"""

from __future__ import annotations

import re

BLANK_B_LINES = 3

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_NEG = re.compile(r"\bnegative\s+(?=\d)", re.IGNORECASE)
_TEXT = re.compile(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}")
_JUNK = re.compile(r"\\(?:q?quad|displaystyle)\b\s*|\\boxed\{([^{}]*)\}")
_RIGHT = re.compile(r"(?<![-=<\\])->|(?<![=<\\])=>")
_BLANK_LINE = re.compile(r"^\s*Câu\s*\?\s*:\s*$")
_HEAD_B = re.compile(r"^\s*Câu\s*(\?|\d[\d.,\s]{0,3}?)\s*:")


# Header như structure.HEADER: cho phép tiền tố markdown ([ \t*#>-]) và ** quanh "Câu N:".
_HEAD = r"[ \t*#>-]*Câu[ \t]*(?:\?|\d[\d.,\t ]{0,3}?)[ \t*]*:[ \t*]*"
_HDR_NL = re.compile(rf"\n{_HEAD}")  # header của ô khác: chặn <del> vượt ô
_DEL_TAG = re.compile(r"<\s*(/?)\s*del\s*(/?)\s*>", re.I)  # nhóm 1 = đóng, nhóm 2 = tự đóng
_SELF_DEL = re.compile(r"<\s*del\s*/\s*>", re.I)
# [BLANK] là toàn bộ thân ô: cùng dòng với header, hoặc một mình ở dòng ngay sau dòng header.
_BLANK_BODY = re.compile(rf"^({_HEAD})(?:[ \t]*\n)?[ \t]*(?i:\[\s*BLANK\s*\])[ \t.!,;:*]*$", re.M)


def _is_open(m: re.Match) -> bool:
    return not m.group(1) and not m.group(2)


def strip_markup(pred: str) -> tuple[str, dict]:
    """Bỏ <del>…</del> (ghi lại chữ bị gạch) và [BLANK] (chỉ khi là TOÀN BỘ thân ô sau header).

    - Đếm độ sâu: mỗi <del> ngoài cùng tìm </del> khớp (độ sâu về 0) mà không vượt qua header "Câu N:";
      xóa cả đoạn ngoài cùng, ghi chữ bên trong (bỏ thẻ lồng) vào deleted, mỗi thẻ lồng đếm 1 trong unclosed_del.
    - Nếu không khớp (hết văn bản / gặp header trước khi độ sâu về 0): <del> ngoài cùng là thẻ lẻ (bỏ thẻ, giữ chữ,
      đếm 1), rồi xét tiếp từ thẻ kế (cặp lồng bên trong vẫn xử lý như cặp thường). Không bao giờ xóa tới hết ô.
    - </del> thừa ở độ sâu 0: bỏ thẻ, đếm 1.
    - Chỉ khi có thay đổi mới gộp khoảng trắng thừa (không đụng xuống dòng) -> đầu ra cũ không markup giữ nguyên.
    """
    orig = t = pred or ""
    t, stray = _SELF_DEL.subn("", t)  # <del/> = thẻ lẻ: bỏ, đếm
    stray0 = stray
    deleted: list[str] = []
    toks = list(_DEL_TAG.finditer(t))
    out: list[str] = []
    pos = k = 0
    while k < len(toks):
        m = toks[k]
        end, depth, j = None, 1, k + 1
        if _is_open(m):
            while j < len(toks) and not _HDR_NL.search(t, toks[j - 1].end(), toks[j].start()):
                depth += 1 if _is_open(toks[j]) else -1
                if depth == 0:
                    end = j
                    break
                j += 1
        out.append(t[pos:m.start()])
        if end is None:  # </del> thừa hoặc <del> không khớp: chỉ bỏ thẻ
            pos, k, stray = m.end(), k + 1, stray + 1
            continue
        inner = t[m.end():toks[end].start()]
        if end > k + 1:  # có thẻ lồng
            inner = _DEL_TAG.sub("", inner)
            stray += end - k - 1
        if end > k + 1 or stray0:  # thẻ lồng / <del/> bị bỏ để lại khoảng trắng đôi
            inner = re.sub(r"[ \t]{2,}", " ", inner)
        deleted.append(inner)
        pos, k = toks[end].end(), end + 1
    out.append(t[pos:])
    t2 = "".join(out)
    if t2 != orig:
        t2 = re.sub(r"(?<=\S)[ \t]{2,}", " ", t2)
        t2 = re.sub(r"[ \t]+$", "", t2, flags=re.M)
    t2, blanks = _BLANK_BODY.subn(lambda m: m.group(1).rstrip(), t2)
    return t2, {"deleted": deleted, "unclosed_del": stray, "blank_cells": blanks}


def postprocess(pred: str, content_type: str = "") -> str:
    t = _FENCE.sub("", strip_markup(pred)[0].strip())
    t = _NEG.sub("-", t)
    t = _TEXT.sub(r"\1", t)
    t = _JUNK.sub(lambda m: m.group(1) or "", t)

    def arrow(m: re.Match) -> str:
        cmd = "\\rightarrow" if m.group(0) == "->" else "\\Rightarrow"
        # phiếu A bọc $…$ cho mũi tên; phiếu B viết trần
        return f"${cmd}$" if content_type == "phieu_A" else cmd

    t = _RIGHT.sub(arrow, t)
    t = re.sub(r"[ \t]+\n", "\n", t)

    lines = [ln for ln in t.splitlines() if ln.strip()]
    if (content_type == "phieu_B" and lines and len(lines) < BLANK_B_LINES
            and all(_BLANK_LINE.match(ln) for ln in lines)):
        lines = ["Câu ?:"] * BLANK_B_LINES
    if content_type == "phieu_B":
        k = 0
        for j, ln in enumerate(lines):
            m = _HEAD_B.match(ln)
            if not m:
                continue
            k += 1
            num = m.group(1)
            if re.fullmatch(r"\d\s*[.,]?\s*\d", num):
                num = re.sub(r"\D", "", num)
            # ponytail: số câu thật ở bộ này là 31–45, nên "Câu k" ở khối thứ k chắc chắn là model tự đánh số;
            # bộ có câu 1–3 thật thì bỏ dòng này.
            if num == str(k):
                num = "?"
            lines[j] = f"Câu {num}:" + ln[m.end():]
    return "\n".join(lines) if lines else t


def _self_check():
    b = postprocess("Câu 3.1: a\nb\nCâu 3 2: c\nCâu 3:\nCâu này: d", "phieu_B")
    assert b == "Câu 31: a\nb\nCâu 32: c\nCâu ?:\nCâu này: d", b
    assert postprocess("Câu 1: x\nCâu 2:\nCâu 33: y", "phieu_B") == "Câu ?: x\nCâu ?:\nCâu 33: y"
    assert postprocess("Câu 11: 3.1\nCâu 12:", "phieu_A") == "Câu 11: 3.1\nCâu 12:"
    print("postprocess.py: all checks passed")


if __name__ == "__main__":
    _self_check()
