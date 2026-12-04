"""Secondary metric diagnostics; never change archived CER-eq silently."""
from __future__ import annotations

import re

from .metrics import equivalence_key

# A TeX control word ends before a digit/underscore, unlike a regex \b.
# Thus \times1 and \times 1 contain the same multiplication command.
# Restrict this diagnostic to commands already handled by legacy CER-eq.
_TEX_BOUNDARY = re.compile(r"(\\(?:times|cdot|leq?|geq?|neq?|to|implies|q?quad|displaystyle|ldots|cdots|dots))(?=[0-9_])")


def equivalence_key_tex_boundary(text: str) -> str:
    return equivalence_key(_TEX_BOUNDARY.sub(r"\1 ", text or ""))
