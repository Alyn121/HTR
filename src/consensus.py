"""Prediction-only consensus with image-supported slot and question checks."""
from __future__ import annotations

from collections import Counter

from rapidfuzz.distance import Levenshtein

from .metrics import equivalence_key
from .structure import split_answers


def medoid(texts):
    keys = [equivalence_key(t) for t in texts]
    costs = [sum(Levenshtein.distance(a, b) for b in keys) for a in keys]
    return texts[min(range(len(texts)), key=costs.__getitem__)]


def merge_answers(primary, candidates, expected):
    """Keep primary unless >=3 complete candidates support an image layout.

    A body can vote only for its own question identity. Unknown B heads may
    repeat. Preambles are not silently discarded by merging.
    """
    parsed = [split_answers(p) for p in candidates]
    if (not expected or len(parsed) < 3 or
            any(preamble or len(cells) != expected for cells, preamble in parsed)):
        return primary, "fallback_structure_or_coverage"
    output = []
    for i in range(expected):
        choices = [cells[i] for cells, _ in parsed]
        head, count = Counter(h for h, _ in choices).most_common(1)[0]
        if count <= len(choices) / 2:
            return primary, "fallback_question_disagreement"
        body = medoid([body for h, body in choices if h == head])
        output.append(f"Câu {head}: {body}".rstrip())
    return "\n".join(output), "question_checked_medoid"
