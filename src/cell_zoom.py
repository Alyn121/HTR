"""Tier-2 Zoom Tiling for dense/long handwritten math & matrix cells."""

from __future__ import annotations

from PIL import Image
from rapidfuzz.distance import Levenshtein

from src.tiling import TileBox, compute_vertical_tile_boxes


def should_zoom_cell(
    image: Image.Image,
    expected_len: float | None = None,
    min_height: int = 420,
    min_expected: float = 250.0,
) -> bool:
    """Return True for tall or ink-dense cells that benefit from zoom strips."""
    if image.height >= min_height:
        return True
    if expected_len is not None and expected_len >= min_expected:
        return True
    return False


def crop_cell_zoom_tiles(
    image: Image.Image,
    n_tiles: int | None = None,
    overlap_ratio: float = 0.18,
    max_tiles: int = 3,
) -> list[tuple[Image.Image, TileBox]]:
    """Slice a cell into overlapping horizontal strips at full native resolution."""
    if n_tiles is None:
        n_tiles = 3 if image.height >= 720 else 2
    n_tiles = max(2, min(max_tiles, int(n_tiles)))
    boxes = compute_vertical_tile_boxes(
        image.width,
        image.height,
        n_tiles=n_tiles,
        overlap_ratio=overlap_ratio,
    )
    return [(image.crop(box.as_tuple()), box) for box in boxes]


def _norm_line(line: str) -> str:
    return "".join((line or "").split()).lower()


def stitch_tile_transcripts(tile_texts: list[str], sim_threshold: float = 0.78) -> str:
    """Deterministically merge overlapping line transcripts from adjacent tiles."""
    merged: list[str] = []
    for raw in tile_texts:
        lines = [ln.rstrip() for ln in (raw or "").splitlines() if ln.strip()]
        if not lines:
            continue
        if not merged:
            merged.extend(lines)
            continue

        max_ov = min(4, len(merged), len(lines))
        drop_k = 0
        for k in range(max_ov, 0, -1):
            suf = [_norm_line(x) for x in merged[-k:]]
            pre = [_norm_line(x) for x in lines[:k]]
            if all(
                a and b and Levenshtein.normalized_similarity(a, b) >= sim_threshold
                for a, b in zip(suf, pre)
            ):
                drop_k = k
                break
        merged.extend(lines[drop_k:])
    return "\n".join(merged)
