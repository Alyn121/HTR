"""Image-supported blank-answer diagnostic, independent of answer labels.

Pixel evidence only; uncertain layout keeps OCR content. Small residual specks
are tolerated. This is a candidate guard, evaluated separately from v5, not a
validated hard-skip policy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .blocks import detect_blocks
from .structure import split_answers


def stroke_signal(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    bg = float(np.percentile(gray, 85))
    ink = gray < min(235, bg - 18)
    # Remove only long border columns at the crop edges. Interior vertical
    # strokes, including digits, must remain evidence of writing.
    vertical = ink.copy()
    for shift in range(1, 3):
        vertical[:, shift:] |= ink[:, :-shift]
        vertical[:, :-shift] |= ink[:, shift:]
    borders = vertical.mean(axis=0) > .7
    borders[20:-20] = False
    ink[:, borders] = False
    # Locate long printed rules, including moderate skew. Fit their centers
    # across narrow strips, then remove a thin band, not whole image rows.
    covered = ink.copy()
    for shift in range(1, 9):
        covered[shift:] |= ink[:-shift]
        covered[:-shift] |= ink[shift:]
    rules = covered.mean(axis=1) > .7
    edges = np.diff(np.r_[False, rules, False].astype(int))
    for y0, y1 in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        xs, ys = [], []
        for x0 in range(0, ink.shape[1], 48):
            piece = ink[y0:y1, x0:x0 + 48]
            projection = piece.sum(axis=1)
            if len(projection) and projection.max() >= piece.shape[1] * .5:
                xs.append(x0 + piece.shape[1] / 2)
                ys.append(y0 + int(projection.argmax()))
        if len(xs) < .7 * (ink.shape[1] / 48):
            continue
        centers = np.interp(np.arange(ink.shape[1]), xs, ys)
        for offset in range(-3, 4):
            y = np.rint(centers).astype(int) + offset
            valid = (y >= 0) & (y < ink.shape[0])
            ink[y[valid], np.flatnonzero(valid)] = False
    coherent = ((ink[:, :-2] & ink[:, 1:-1] & ink[:, 2:]).sum()
                + (ink[:-2] & ink[1:-1] & ink[2:]).sum()
                + (ink[:-2, :-2] & ink[1:-1, 1:-1] & ink[2:, 2:]).sum()
                + (ink[:-2, 2:] & ink[1:-1, 1:-1] & ink[2:, :-2]).sum())
    return {"coherent_strokes": int(coherent), "residual_ink": int(ink.sum()),
            "background": bg, "blank_candidate": int(coherent) <= 24 and int(ink.sum()) <= 60}


def page_evidence(image_path: str | Path, phieu: str):
    boxes = detect_blocks(image_path)
    if len(boxes) != {"A": 5, "B": 3}[phieu]:
        return []
    evidence = []
    with Image.open(image_path) as im:
        for y0, y1 in boxes:
            # Detector already moves inside the horizontal table border. Keep
            # almost all answer width/height to avoid clipping faint writing.
            x0 = int(im.width * (.092 if phieu == "A" else .095)) + 4
            crop = im.crop((x0, y0 + 3, im.width - 5, y1 - 3))
            evidence.append(stroke_signal(crop))
    return evidence


def apply_blank_evidence(text, evidence):
    cells, preamble = split_answers(text)
    if preamble or not evidence or len(cells) != len(evidence):
        return text, []
    changed = []
    output = []
    for i, ((head, body), e) in enumerate(zip(cells, evidence)):
        if e["blank_candidate"] and body:
            body = ""
            changed.append(i)
        output.append(f"Câu {head}: {body}".rstrip())
    return ("\n".join(output), changed) if changed else (text, [])
