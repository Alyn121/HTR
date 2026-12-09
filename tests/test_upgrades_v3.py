"""Unit tests for v3 upgrades: loop guard, cell zoom tiling, soft erase, block strike, Jev judge, notebooks."""

from __future__ import annotations

import ast
import json
import math
import re
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.cell_zoom import crop_cell_zoom_tiles, should_zoom_cell, stitch_tile_transcripts
from src.jev_judge import (
    JevDecision,
    compute_binary_auroc,
    export_review_priority_queue,
    render_candidate_image,
    route_by_jev_score,
    select_best_of_n,
)
from src.loop_guard import StreamingLoopDetector, detect_and_collapse_loop, length_anomaly
from src.metric_checks import equivalence_key_extended
from src.pipeline_logger import Stage2FlagsTrace
from src.reask_crop_v8 import build_dynamic_page_hint
from src.strike_localize import erase_strikes_soft

ROOT = Path(__file__).resolve().parents[1]


def test_streaming_loop_detector_and_collapse():
    det = StreamingLoopDetector()
    assert not det.feed("Câu 11: Ta có $x = 1 + 2$.\n")
    assert det.feed("| | | | | | | | | | | | | | | | | | | |")
    assert det.triggered_reason == "markdown_pipe_loop"

    had, cleaned, reason = detect_and_collapse_loop("x = 1\n" + ("0 & 0 & 0 \\\\\n" * 8))
    assert had and reason == "matrix_row_loop"
    assert cleaned.count("0 & 0 & 0") == 1

    had2, cleaned2, _ = detect_and_collapse_loop("Đây là lời giải toán bình thường.")
    assert not had2
    assert cleaned2 == "Đây là lời giải toán bình thường."


def test_length_anomaly():
    assert length_anomaly(10, 100.0) == "possible_drop"
    assert length_anomaly(250, 100.0) == "possible_over_insert"
    assert length_anomaly(95, 100.0) is None
    assert length_anomaly(2, 10.0) is None


def test_cell_zoom_and_stitch():
    tall = Image.new("RGB", (800, 760), (255, 255, 255))
    short = Image.new("RGB", (800, 180), (255, 255, 255))
    assert should_zoom_cell(tall)
    assert not should_zoom_cell(short, expected_len=80.0)
    assert should_zoom_cell(short, expected_len=280.0)

    strips = crop_cell_zoom_tiles(tall)
    assert len(strips) == 3
    assert strips[0][1].y0 == 0 and strips[-1][1].y1 == 760

    stitched = stitch_tile_transcripts([
        "dòng 1: x = 1\ndòng 2: y = 2\ndòng 3: z = 3",
        "dòng 2: y = 2\ndòng 3: z = 3\ndòng 4: x + y + z = 6",
    ])
    assert stitched.splitlines() == [
        "dòng 1: x = 1",
        "dòng 2: y = 2",
        "dòng 3: z = 3",
        "dòng 4: x + y + z = 6",
    ]


def test_erase_strikes_soft_preserves_distant_ink():
    im = Image.new("RGB", (200, 100), (250, 250, 250))
    d = ImageDraw.Draw(im)
    d.line((20, 20, 80, 20), fill=(15, 15, 15), width=4)      # strike target
    d.rectangle((150, 70, 170, 85), fill=(15, 15, 15))        # distant clean ink
    pm = np.zeros((100, 200), dtype=np.float32)
    pm[18:23, 18:82] = 0.95
    out = erase_strikes_soft(im, pm, scale=1.0, th=0.5, dilate_px=2, feather_px=1)
    arr = np.asarray(out)
    assert arr[20, 50].mean() > 200
    assert arr[77, 160].mean() < 50


def test_draw_block_strike_multi_line():
    pytest.importorskip("torch")
    from scripts.strike_seg_train import draw_block_strike

    im = Image.new("RGB", (240, 140), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((20, 20), "a = 1 + 2", fill=(20, 20, 20))
    d.text((20, 60), "b = 3 + 4", fill=(20, 20, 20))
    mask = Image.new("L", im.size, 0)
    units = [[10, 20, 10, 60], [30, 40, 10, 60]]
    draw_block_strike(im, mask, oy=0, ox=0, all_units=units, kind="block_X", rnd=random.Random(7))
    assert np.asarray(mask).max() == 255


def test_equivalence_key_extended():
    assert equivalence_key_extended(r"x \leq0") == equivalence_key_extended(r"x ≤ 0")
    assert equivalence_key_extended(r"\frac{1}{2}") == equivalence_key_extended("1/2")
    assert equivalence_key_extended(r"f^\prime(x)") == equivalence_key_extended("f'(x)")
    assert equivalence_key_extended(r"\lambda_1") == equivalence_key_extended("λ_1")
    assert equivalence_key_extended(r"\frac{1}{2}") != equivalence_key_extended(r"\frac{1}{3}")


def test_jev_judge_helpers(tmp_path: Path):
    im = render_candidate_image("Câu 11: $x = 1/2$")
    assert im.size[0] == 900 and im.size[1] >= 96

    assert route_by_jev_score(0.92) == "accept"
    assert route_by_jev_score(0.70) == "review"
    assert route_by_jev_score(0.30) == "fallback"

    best = select_best_of_n([
        {"model": "m1", "text": r"\frac{1}{2", "jev_score": 0.85},  # broken latex -> -0.08 = 0.77
        {"model": "m2", "text": r"\frac{1}{2}", "jev_score": 0.82},
    ])
    assert best["model"] == "m2"

    assert compute_binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_binary_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert compute_binary_auroc([1, 1], [0.9, 0.8]) is None

    q_path = tmp_path / "queue.json"
    rows = export_review_priority_queue(
        [
            JevDecision("s1", 0, "gemma", 0.95, "accept"),
            JevDecision("s1", 1, "gemma", 0.35, "fallback"),
            JevDecision("s2", 0, "gemma", 0.65, "review"),
        ],
        q_path,
        top_pct=0.2,
    )
    assert [r["score"] for r in rows] == [0.35, 0.65]


def test_dynamic_hint_length_flag():
    s2 = [
        Stage2FlagsTrace(expected_log_chars=math.log1p(145.0)),
        Stage2FlagsTrace(expected_log_chars=math.log1p(12.0)),
    ]
    assert build_dynamic_page_hint(s2, include_length_hints=False) == ""
    hint = build_dynamic_page_hint(s2, include_length_hints=True)
    assert "ô #1 (~145 kt)" in hint


def test_generated_colab_notebooks_valid_and_no_drive_id():
    import importlib

    raws = [(ROOT / "notebooks/06_post_defense/g4_dpo_unetv4_ablation_jev.ipynb").read_text(encoding="utf-8")]
    for mod in ("make_jev_a100_notebook", "make_math_upgrade_notebook", "make_grpo_cdm_notebook"):   # bản sinh, không cần file
        raws.append(json.dumps(importlib.import_module(f"tools.colab.{mod}").make_nb(), ensure_ascii=False))
    for raw in raws:
        assert not re.search(r"(?<![A-Za-z0-9_])1[A-Za-z0-9_-]{32}(?![A-Za-z0-9_-])", raw), "notebook còn ID thư mục Drive"
        nb = json.loads(raw)
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                ast.parse("".join(c["source"]))
