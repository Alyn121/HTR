"""Streaming N-gram repetition detector, loop collapse helper, and length anomaly check."""

from __future__ import annotations

import re

_PIPE_RUN_RE = re.compile(r"(?:\|\s*){18,}")
_REPEAT_UNIT_RE = re.compile(r"(.{8,}?)(?:[\s,;|]*\1){2,}", re.S)
_MATRIX_ROW_REPEAT_RE = re.compile(r"([^\n\\]{2,}?\\\\\s*)(?:\1){5,}", re.S)


class StreamingLoopDetector:
    """Detect repetitive decoding loops incrementally on streamed text chunks."""

    def __init__(
        self,
        window_chars: int = 24,
        min_repeats: int = 3,
        min_unit: int = 8,
        max_pipe_run: int = 18,
    ) -> None:
        self.window_chars = window_chars
        self.min_repeats = min_repeats
        self.min_unit = min_unit
        self.max_pipe_run = max_pipe_run
        self._buf: list[str] = []
        self.triggered_reason: str = ""

    def feed(self, chunk: str) -> bool:
        """Append chunk and return True if a repetition loop is detected."""
        if not chunk:
            return bool(self.triggered_reason)
        self._buf.append(chunk)
        text = "".join(self._buf)
        tail = text[-max(600, self.window_chars * self.min_repeats * 8) :]

        pipe_m = re.search(rf"(?:\|\s*){{{self.max_pipe_run},}}", tail)
        if pipe_m:
            self.triggered_reason = "markdown_pipe_loop"
            return True

        if _MATRIX_ROW_REPEAT_RE.search(tail):
            self.triggered_reason = "matrix_row_loop"
            return True

        rep_m = re.search(
            rf"(.{{{self.min_unit},}}?)(?:[\s,;|]*\1){{{self.min_repeats - 1},}}",
            tail,
            re.S,
        )
        if rep_m:
            self.triggered_reason = "ngram_repeat_loop"
            return True

        return False

    def clean_text(self) -> str:
        """Return accumulated text with any detected trailing loop collapsed."""
        _, cleaned, _ = detect_and_collapse_loop("".join(self._buf))
        return cleaned


def detect_and_collapse_loop(text: str) -> tuple[bool, str, str]:
    """Check a completed string for repetition loops and collapse them cleanly.

    Returns (had_loop, cleaned_text, reason).
    """
    src = text or ""
    if not src:
        return False, "", ""

    reason = ""
    out = src

    if _PIPE_RUN_RE.search(out):
        reason = reason or "markdown_pipe_loop"
        out = _PIPE_RUN_RE.sub("| |", out)

    if _MATRIX_ROW_REPEAT_RE.search(out):
        reason = reason or "matrix_row_loop"
        out = _MATRIX_ROW_REPEAT_RE.sub(lambda m: m.group(1), out)

    if _REPEAT_UNIT_RE.search(out):
        reason = reason or "ngram_repeat_loop"
        out = _REPEAT_UNIT_RE.sub(lambda m: m.group(1), out)

    return bool(reason), out.strip(), reason


def length_anomaly(
    pred_len: int,
    expected_len: float | None,
    low_ratio: float = 0.40,
    high_ratio: float = 1.90,
    min_expected: float = 35.0,
) -> str | None:
    """Flag severe under-generation ('possible_drop') or over-generation ('possible_over_insert')."""
    if expected_len is None or expected_len < min_expected:
        return None
    if pred_len < low_ratio * expected_len:
        return "possible_drop"
    if pred_len > high_ratio * expected_len:
        return "possible_over_insert"
    return None
