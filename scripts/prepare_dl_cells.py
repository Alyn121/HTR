"""Export image-grounded cell examples for DL experiments and annotation.

No labels are assigned to line crops without verified line alignment. All
splits are exploratory: these 721 pages have already informed pipeline design.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, split_cells
from src.blocks import detect_blocks
from src.cells import split as template_split


def split_group(group):
    v = int(hashlib.sha256(("ocr-dl-v1/" + group).encode()).hexdigest()[:8], 16) % 100
    return "train" if v < 70 else "validation" if v < 85 else "test_exploratory"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/baigiai_dl_v1")
    args = ap.parse_args()
    out = ROOT / args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    records, features, targets, splits = [], [], [], []
    for j, (sid, g) in enumerate(sorted(gt.items())):
        source = ROOT / "data/baigiai/images/test" / f"{sid}.png"
        boxes = detect_blocks(source)
        kind = g["loai_phieu"]
        group = sid.rsplit("_", 1)[0]  # exercise/class grouping; not writer identity
        split = split_group(group)
        text_cells, _ = split_cells((ROOT / "data/baigiai/labels/test" / f"{sid}.txt").read_text(encoding="utf-8"))
        trusted = len(boxes) == len(text_cells)
        template = template_split(source, kind)
        with Image.open(source) as im:
            im = im.convert("RGB")
            for i, (_, text) in enumerate(text_cells):
                ann = g["cau"][i]
                crop = im.crop((int(im.width * (.092 if kind == "A" else .095)), boxes[i][0], im.width, boxes[i][1])) if trusted else template[i].image
                key = f"{sid}_c{i + 1}"
                path = out / "images" / f"{key}.jpg"
                crop.save(path, quality=94)
                records.append({"id": key, "sample_id": sid, "cell": i, "group": group, "split": split,
                                "image": str(path.relative_to(out)).replace("\\", "/"), "text": text,
                                "phieu": kind, "blank": not bool(text.strip()),
                                "crossout": bool(ann.get("gach_xoa")), "uncertain": bool(ann.get("khong_chac")),
                                "layout": "detected" if trusted else "template_fallback_requires_review",
                                "recognition_train_eligible": trusted and not ann.get("khong_chac") and bool(text.strip()),
                                "annotation_level": "cell_multiline", "writer_id": None})
                # Image-only coarse features for a small feasibility MLP, not an HTR model.
                a = np.asarray(crop.convert("L"), dtype=np.float32)
                margin = min(12, a.shape[0] // 10)
                a = a[margin:a.shape[0] - margin, 12:a.shape[1] - 12]
                bg = float(np.percentile(a, 85))
                darkness = np.maximum(bg - a, 0) / max(bg, 1)
                # Area-averaged contrast and max-pooled contrast preserve sparse strokes.
                avg = np.asarray(Image.fromarray(darkness).resize((32, 16), Image.Resampling.BOX))
                yy = np.linspace(0, darkness.shape[0], 17).astype(int)
                xx = np.linspace(0, darkness.shape[1], 33).astype(int)
                mx = np.array([[darkness[yy[y]:max(yy[y] + 1, yy[y + 1]), xx[x]:max(xx[x] + 1, xx[x + 1])].max()
                                for x in range(32)] for y in range(16)])
                features.append(np.concatenate([avg.ravel(), mx.ravel()]))
                targets.append(int(not bool(text.strip())))
                splits.append(split)
        if (j + 1) % 100 == 0:
            print(f"exported {j + 1}/{len(gt)} pages", flush=True)
    for split in ["train", "validation", "test_exploratory"]:
        rows = [r for r in records if r["split"] == split]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    np.savez_compressed(out / "blank_features.npz", x=np.array(features, dtype=np.float32),
                        y=np.array(targets, dtype=np.float32), split=np.array(splits), ids=np.array([r["id"] for r in records]))
    summary = {"cells": len(records), "splits": {s: sum(r["split"] == s for r in records) for s in set(splits)},
               "recognition_eligible": sum(r["recognition_train_eligible"] for r in records),
               "unknown_writer_identity": True,
               "caveat": "Grouped by class/exercise, not writer. Entire source was already used for error analysis. No independent test claim.",
               "source_labels_sha256": hashlib.sha256((ROOT / "data/baigiai/ground_truth.jsonl").read_bytes()).hexdigest()}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
