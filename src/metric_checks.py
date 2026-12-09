"""Secondary metric diagnostics; never change archived CER-eq silently."""
from __future__ import annotations

import re

from .metrics import _TONE_OLD_TO_NEW, _TONE_RE, equivalence_key, normalize_text

# A TeX control word ends before a digit/underscore, unlike a regex \b.
# Thus \times1 and \times 1 contain the same multiplication command.
# Restrict this diagnostic to commands already handled by legacy CER-eq.
_TEX_BOUNDARY = re.compile(r"(\\(?:times|cdot|leq?|geq?|neq?|to|implies|q?quad|displaystyle|ldots|cdots|dots))(?=[0-9_])")

_STRUCK_EXT = re.compile(
    r"\\(?:del|sout)\{(?:[^{}]|\{[^{}]*\})*\}|<del>.*?</del>|\\langle\s*del\s*\\rangle.*?\\langle\s*/del\s*\\rangle",
    re.S,
)
_ENV_EXT = re.compile(
    r"\\(?:begin|end)\{(?:[bpvBV]?matrix|cases|aligned?|array|gather\*?|split|smallmatrix)\}(?:\{[lcr| ]*\})?"
)
_FRAC_EXT = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
_STYLE_EXT = re.compile(r"\\(?:displaystyle|textstyle|limits|nolimits|quad|qquad|hline)(?![a-z])")
_WRAP_EXT = re.compile(r"\\(?:text|mathrm|mathbf|mathit|mathbb|mathcal|operatorname|boldsymbol|bf|rm)\{([^{}]*)\}")
_SYMS_EXT = [
    (re.compile(r"\\(?:leqslant|leq|le)(?![a-z])"), "≤"),
    (re.compile(r"\\(?:geqslant|geq|ge)(?![a-z])"), "≥"),
    (re.compile(r"\\(?:neq|ne)(?![a-z])"), "≠"),
    (re.compile(r"\\approx(?![a-z])"), "≈"),
    (re.compile(r"\\(?:ldots|cdots|dots|vdots|ddots)(?![a-z])"), "..."),
    (re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)[lr]?(?![a-z])\.?"), ""),
    (re.compile(r"\^\s*\{?\s*\\prime\s*\}?|\\prime(?![a-z])"), "'"),
    (re.compile(r"\\(?:cdot|times)(?![a-z])|[×·∙*]"), "*"),
    (re.compile(r"\\(?:long)?(?:right|Right|leftright|Leftright)arrow|\\to(?![a-z])|\\implies(?![a-z])|->|=>|→|⇒"), "⇒"),
    (re.compile(r"\\infty(?![a-z])"), "∞"),
    (re.compile(r"\\pm(?![a-z])"), "±"),
    (re.compile(r"\\in(?![a-z])"), "∈"),
    (re.compile(r"\\notin(?![a-z])"), "∉"),
    (re.compile(r"\\forall(?![a-z])"), "∀"),
    (re.compile(r"\\exists(?![a-z])"), "∃"),
    (re.compile(r"\\subseteq(?![a-z])"), "⊆"),
    (re.compile(r"\\subset(?![a-z])"), "⊂"),
    (re.compile(r"\\cup(?![a-z])"), "∪"),
    (re.compile(r"\\cap(?![a-z])"), "∩"),
    (re.compile(r"\\emptyset(?![a-z])|\\varnothing(?![a-z])"), "∅"),
    (re.compile(r"\\nabla(?![a-z])"), "∇"),
    (re.compile(r"\\partial(?![a-z])"), "∂"),
    (re.compile(r"\\sum(?![a-z])"), "∑"),
    (re.compile(r"\\int(?![a-z])"), "∫"),
    (re.compile(r"\\sqrt(?![a-z])"), "√"),
    (re.compile(r"\\mid(?![a-z])"), "|"),
    (re.compile(r"\\[,;:! ]|~|\\\\"), ""),
]
_GREEK_EXT = [
    (re.compile(rf"\\{name}(?![a-z])"), ch)
    for name, ch in [
        ("lambda", "λ"), ("alpha", "α"), ("beta", "β"), ("gamma", "γ"), ("delta", "δ"),
        ("varepsilon", "ε"), ("epsilon", "ε"), ("eta", "η"), ("theta", "θ"), ("mu", "μ"),
        ("pi", "π"), ("rho", "ρ"), ("sigma", "σ"), ("tau", "τ"), ("varphi", "φ"), ("phi", "φ"),
        ("omega", "ω"), ("xi", "ξ"), ("zeta", "ζ"),
    ]
]
_SUP_UNI = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉−–—", "01234567890123456789---")
_SENT_EXT = re.compile(r"(?<!\d)[.,]|[.,](?!\d)|[;:!?…\"“”‘’]")


def equivalence_key_tex_boundary(text: str) -> str:
    return equivalence_key(_TEX_BOUNDARY.sub(r"\1 ", text or ""))


def equivalence_key_extended(text: str, greek_1ch: bool = True) -> str:
    """Extended symmetric LaTeX/formatting diagnostic key (does not alter archived CER-norm)."""
    t = normalize_text(_STRUCK_EXT.sub(" ", text or ""))
    t = t.replace("[không đọc được]", "").replace("$", "")
    t = t.translate(_SUP_UNI)
    for _ in range(3):
        nt = _WRAP_EXT.sub(r"\1", t)
        if nt == t:
            break
        t = nt
    for _ in range(4):
        nt = _FRAC_EXT.sub(r"\1/\2", t)
        if nt == t:
            break
        t = nt
    t = _ENV_EXT.sub(" ", t)
    t = _STYLE_EXT.sub(" ", t)
    for rx, rep in _SYMS_EXT:
        t = rx.sub(rep, t)
    if greek_1ch:
        for rx, rep in _GREEK_EXT:
            t = rx.sub(rep, t)
    t = _SENT_EXT.sub(" ", t)
    t = _TONE_RE.sub(lambda m: _TONE_OLD_TO_NEW[m.group(0)], t)
    t = t.replace("{", "").replace("}", "").replace("&", "")
    return re.sub(r"\s+", "", t)
