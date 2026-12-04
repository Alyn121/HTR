"""Conservative OCR structure validation. No ground-truth inputs."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

HEADER = re.compile(r"^[ \t*#>-]*Câu\s*([^:\n]*?)\s*:[ \t*]*", re.M)


def split_answers(text: str) -> tuple[list[tuple[str, str]], str]:
    matches = list(HEADER.finditer(text or ""))
    cells = [(m.group(1).strip(), text[m.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip())
             for i, m in enumerate(matches)]
    return cells, (text[:matches[0].start()] if matches else text).strip()


@dataclass
class StructureResult:
    text: str
    flags: list[str] = field(default_factory=list)
    removed_blocks: int = 0
    expected: int | None = None
    observed: int = 0


def validate_structure(text: str, expected: int | None = None) -> StructureResult:
    """Only remove exact repeated complete groups supported by image crop count.

    Never deduplicate adjacent lines, equal answers in different cells, or near
    matches. An unavailable/untrusted layout must pass expected=None.
    """
    cells, preamble = split_answers(text)
    result = StructureResult(text=text, expected=expected, observed=len(cells))
    if expected and expected > 0 and not preamble and len(cells) > expected and len(cells) % expected == 0:
        first = cells[:expected]
        if all(cells[i:i + expected] == first for i in range(expected, len(cells), expected)):
            result.text = "\n".join(f"Câu {head}: {body}".rstrip() for head, body in first)
            result.removed_blocks = len(cells) - expected
            result.flags.append("exact_group_repeat_removed")
            cells = first
    if preamble:
        result.flags.append("preamble")
    if expected and len(cells) != expected:
        result.flags.append("cell_count_mismatch")
    if not cells:
        result.flags.append("no_answer_headers")
    # Repeated unknown heads are valid on blank B forms.
    known = [h for h, _ in cells if h != "?"]
    if len(set(known)) != len(known):
        result.flags.append("duplicate_known_headers")
    result.observed = len(cells)
    return result
