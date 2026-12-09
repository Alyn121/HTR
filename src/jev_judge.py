"""MiniCPM-OCR Jev Judge interface, Best-of-N selector, review queue, and training-pair builder."""

from __future__ import annotations

import json
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.loop_guard import detect_and_collapse_loop
from src.reask_crop_v8 import check_latex_syntax


@dataclass
class JevDecision:
    sample_id: str
    cell_idx: int
    model_name: str
    score: float
    action: str
    is_math: bool = False
    reason: str = ""


def _load_font(size: int = 20):
    for name in ("DejaVuSans.ttf", "arial.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_candidate_image(text: str, width: int = 900, min_height: int = 96) -> Image.Image:
    """Render candidate OCR text onto a clean white RGB image (no browser dependency)."""
    font = _load_font(20)
    raw_lines = (text or "[BLANK]").splitlines() or ["[BLANK]"]
    wrapped: list[str] = []
    for ln in raw_lines:
        wrapped.extend(textwrap.wrap(ln, width=72) or [""])

    line_h = 28
    pad_y = 16
    height = max(min_height, pad_y * 2 + len(wrapped) * line_h)
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    y = pad_y
    for ln in wrapped:
        draw.text((16, y), ln, fill=(20, 20, 20), font=font)
        y += line_h
    return im


def route_by_jev_score(score: float, accept_th: float = 0.85, fallback_th: float = 0.45) -> str:
    """Route a cell output to 'accept', 'review', or 'fallback'."""
    if score >= accept_th:
        return "accept"
    if score < fallback_th:
        return "fallback"
    return "review"


def select_best_of_n(candidates: list[dict]) -> dict:
    """Pick the highest effective-score candidate across competing OCR models."""
    if not candidates:
        raise ValueError("candidates must be non-empty")

    best_idx = 0
    best_eff = -1e9
    for idx, cand in enumerate(candidates):
        txt = cand.get("text") or ""
        score = float(cand.get("jev_score", 0.0))
        latex_ok = cand.get("latex_ok")
        if latex_ok is None:
            b_ok, d_ok = check_latex_syntax(txt)
            latex_ok = b_ok and d_ok
        had_loop, _, _ = detect_and_collapse_loop(txt)
        eff = score - (0.08 if not latex_ok else 0.0) - (0.30 if had_loop else 0.0)
        if eff > best_eff:
            best_eff = eff
            best_idx = idx

    chosen = dict(candidates[best_idx])
    chosen["effective_score"] = round(best_eff, 6)
    return chosen


def compute_binary_auroc(labels: list[int], scores: list[float]) -> float | None:
    """Exact ROC-AUC via Mann-Whitney U with average ranks for ties."""
    if len(labels) != len(scores) or not labels:
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    ranks = [0.0] * len(paired)
    i = 0
    while i < len(paired):
        j = i + 1
        while j < len(paired) and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    pos_rank_sum = sum(r for r, (_, y) in zip(ranks, paired) if y == 1)
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def export_review_priority_queue(
    decisions: list[JevDecision],
    out_path: Path,
    top_pct: float = 0.15,
) -> list[dict]:
    """Export lowest-scoring and flagged cells sorted by ascending score."""
    ordered = sorted(decisions, key=lambda d: d.score)
    n_top = max(1, int(round(len(ordered) * top_pct))) if ordered else 0
    keep: list[JevDecision] = []
    seen: set[tuple[str, int, str]] = set()
    for idx, d in enumerate(ordered):
        key = (d.sample_id, d.cell_idx, d.model_name)
        if key in seen:
            continue
        if idx < n_top or d.action in ("review", "fallback"):
            seen.add(key)
            keep.append(d)

    rows = [asdict(d) for d in keep]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows
