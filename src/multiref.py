"""
Chấm nhiều tham chiếu theo nghĩa: thử mọi tổ hợp cách đọc đã duyệt của ô GT,
so khóa ngữ nghĩa với dự đoán; khớp một cách đọc bất kỳ là đúng.
"""

from __future__ import annotations

import itertools
import math

from rapidfuzz.distance import Levenshtein

from src.metrics import normalize_text
from src.semantic_key import semantic_key


def minimum_variant_edit(segments, hypothesis):
    """Exact Levenshtein distance to a finite acyclic reference lattice.

    No beam, sampling, cap or prediction-dependent annotation changes. Every
    model sees exactly the same approved alternatives and lattice algorithm.
    """
    hypothesis = normalize_text(hypothesis)
    n = len(hypothesis)
    states = {(False, False): list(range(n + 1))}
    for choices in segments:
        following = {}
        for (emitted, pending), row in states.items():
            for choice in choices:
                has_text, has_space = emitted, pending
                normalized = []
                for char in choice:
                    if char.isspace():
                        has_space = has_text
                    else:
                        if has_space:
                            normalized.append(" ")
                        normalized.append(char)
                        has_text, has_space = True, False
                candidate = row[:]
                for char in normalized:
                    nxt = [candidate[0] + 1]
                    for j, target in enumerate(hypothesis, 1):
                        nxt.append(min(candidate[j] + 1, nxt[j - 1] + 1,
                                       candidate[j - 1] + (char != target)))
                    candidate = nxt
                key = (has_text, has_space)
                old = following.get(key)
                following[key] = candidate if old is None else [min(x, y) for x, y in zip(old, candidate)]
        states = following
    return min(row[-1] for row in states.values())


def semantic_min_edit(segments: list[list[str]], hypothesis: str, max_paths: int = 256) -> tuple[int, int, bool]:
    """Trả (edit nhỏ nhất, độ dài khóa đường chuẩn, đã dùng fallback)."""
    ref_chars = len(semantic_key("".join(s[0] for s in segments)))
    if math.prod(len(s) for s in segments) > max_paths:
        return minimum_variant_edit(segments, hypothesis), ref_chars, True
    hyp = semantic_key(hypothesis)
    edit = min(Levenshtein.distance(semantic_key("".join(p)), hyp) for p in itertools.product(*segments))
    return edit, ref_chars, False
