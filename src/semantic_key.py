"""
Khóa chuẩn hóa ngữ nghĩa (semantic_key) cho CER "lenient".

Mở rộng `equivalence_key` lên mức NGHĨA: ma trận/bảng LaTeX ≡ chữ thường xuống dòng,
dấu câu cuối từ bị bỏ, viết tắt phổ biến của sinh viên → dạng đầy đủ. Áp CÙNG phép
quy đổi cho cả nhãn lẫn dự đoán (đối xứng); lỗi đọc thật (thẻ≠thể, w≠\\omega, 127≠121,
3,5≠35) vẫn khác nhau.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from src.metrics import equivalence_key

ABBREVIATIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "baigiai_gt_v2_1" / "abbreviations.json"

# Làm trên văn bản THÔ: equivalence_key bỏ ngoặc nhọn nên sẽ làm mất tên môi trường.
_ENV = re.compile(r"\\(?:begin|end)\{(?:matrix|array|pmatrix|bmatrix|cases)\}(?:(?<=array\})\{[^{}]*\})?", re.I)
_HLINE = re.compile(r"\\hline\b")
_ROW_BREAK = re.compile(r"\\\\|&")
# dấu câu chỉ bỏ khi không nằm giữa hai chữ số (giữ `3,5` khác `35`)
_PUNCT = re.compile(r"(?<!\d)[.,;:!?]|[.,;:!?](?!\d)")


@lru_cache(maxsize=None)
def load_abbreviations(path: Path | None = None) -> dict[str, str]:
    return json.loads(Path(path or ABBREVIATIONS_PATH).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _abbr_re() -> re.Pattern:
    keys = sorted(load_abbreviations(), key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, keys)) + r")(?!\w)")


def semantic_key(text: str) -> str:
    text = text or ""
    if _ENV.search(text):
        text = _ROW_BREAK.sub(" ", _HLINE.sub(" ", _ENV.sub(" ", text)))
    t = _PUNCT.sub(" ", equivalence_key(text))
    t = _abbr_re().sub(lambda m: load_abbreviations()[m.group(0)], t)
    return re.sub(r"\s+", " ", t).strip()
