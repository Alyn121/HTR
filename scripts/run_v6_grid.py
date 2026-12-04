"""Task 11: A/B grid on the 60 dev pages (gemini-3.1-flash-lite) plus the v5 control.

Grid: thinking {minimal, high} x temperature {default(None), 0.0} x media_resolution {medium, high}
= 8 configs + control `v5-control` (config_baigiai_v5.yaml, byte-identical copy). Each config runs the
v5 runner sequentially (it resumes: finished pages are skipped) into results_v6_dev/<tag>. Derived YAMLs
live in results_v6_dev/_configs/<tag>.yaml so they never touch a run's manifest guard.

Scoring (offline, frozen GT v2 by default; pass --gt-version for v2.1): scripts.evaluate_gt_v2
evaluate_page/aggregate over the dev IDs only. Missing/error records count as an empty prediction and
are counted in `failures`. Columns: whole_page_cer / content_semantic_cer in percent, blank_filled =
structure empty_answer_filled, tokens = sum(prompt_tokens + output_tokens) over the dev records.

crossout_leak = number of GT cells where some `gach_xoa` item (after normalize_text, non-empty) appears
in the paired postprocessed prediction cell but NOT in the GT `noi_dung`. Cells are paired physically
(scripts.eval_preds.split_cells + align_physical). Runner predictions are already postprocessed.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import align_physical, split_cells
from scripts.evaluate_gt_v2 import aggregate, evaluate_page, load_frozen_gt, load_prediction_run
from src.metrics import normalize_text

MODEL = "gemini-3.1-flash-lite"
THINKING = ["minimal", "high"]
TEMPERATURE = [None, 0.0]
RESOLUTION = ["medium", "high"]
BASE_CONFIG = ROOT / "config_baigiai_v6.yaml"
CONTROL_CONFIG = ROOT / "config_baigiai_v5.yaml"
CONTROL_TAG = "v5-control"
COLUMNS = ["tag", "model", "thinking", "temperature", "media_resolution", "whole_page_cer",
           "content_semantic_cer", "crossout_leak", "blank_filled", "failures", "tokens"]


def grid_configs():
    """[(tag, thinking, temperature, media_resolution)] for the 8 grid cells, then the control."""
    rows = []
    for th, temp, res in itertools.product(THINKING, TEMPERATURE, RESOLUTION):
        tag = f"t-{th}_temp-{'def' if temp is None else temp}_res-{res}"
        rows.append((tag, th, temp, res))
    rows.append((CONTROL_TAG, None, None, None))
    return rows


def write_config(tag, th, temp, res, out_root):
    """Write out_root/_configs/<tag>.yaml; return its path."""
    path = Path(out_root) / "_configs" / f"{tag}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if tag == CONTROL_TAG:
        shutil.copyfile(CONTROL_CONFIG, path)
        return path
    cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    cfg.update(model=MODEL, thinking_level=th, temperature=temp, media_resolution=res)
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=10**6), encoding="utf-8")
    return path


def _rel(path):
    try:
        return os.path.relpath(path, ROOT).replace("\\", "/")
    except ValueError:  # different drive
        return str(path)


def run_command(cfg_path, out_dir, ids_path):
    return [sys.executable, "-X", "utf8", "scripts/run_pipeline_v5.py", "--config", _rel(cfg_path),
            "--ids", _rel(ids_path), "--out", _rel(out_dir)]


def crossout_leak(page, prediction):
    """GT cells whose gach_xoa text leaked into the prediction (see module docstring)."""
    pcells, _ = split_cells(prediction)
    gcells = page["cau"]
    pairs = dict(align_physical([str(c.get("so_cau") or "?") for c in gcells], [h for h, _ in pcells]))
    leaks = 0
    for i, cell in enumerate(gcells):
        pred = normalize_text(pcells[pairs[i]][1]) if i in pairs else ""
        gt = normalize_text(cell.get("noi_dung") or "")
        struck = [s for s in (normalize_text(x) for x in cell.get("gach_xoa") or []) if s]
        leaks += any(s in pred and s not in gt for s in struck)
    return leaks


def score_run(pages, manifest, pred_path, ids):
    """One grid row's metrics from a predictions.jsonl (may be missing) over `ids`."""
    pred_path = Path(pred_path)
    records = load_prediction_run(pred_path, pages, manifest)[0] if pred_path.exists() else {}
    results, leak, failures, tokens = {}, 0, 0, 0
    for sid in ids:
        row = records.get(sid)
        ok = bool(row) and not row.get("error")
        failures += not ok
        pred = (row.get("prediction") or "") if ok else ""
        results[sid] = evaluate_page(pages[sid], pred, sensitivity=False)
        leak += crossout_leak(pages[sid], pred)
        if row:
            tokens += (row.get("prompt_tokens") or 0) + (row.get("output_tokens") or 0)
    agg = aggregate(results, list(ids))
    return {"whole_page_cer": agg["whole_page"]["cer_pct"], "content_semantic_cer": agg["content_semantic"]["cer_pct"],
            "crossout_leak": leak, "blank_filled": agg["structure"].get("empty_answer_filled", 0),
            "failures": failures, "tokens": tokens}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", help="Run/score only this tag (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="Write configs and print commands; no subprocess, no scoring")
    ap.add_argument("--score-only", action="store_true", help="Score existing outputs; run nothing")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results_v6_dev")
    ap.add_argument("--ids", type=Path, default=ROOT / "data/baigiai/dev_ids.txt")
    ap.add_argument("--gt-version", type=Path, default=ROOT / "data/baigiai_gt_v2")
    args = ap.parse_args(argv)
    configs = [c for c in grid_configs() if not args.only or c[0] in args.only]
    unknown = set(args.only or []) - {c[0] for c in configs}
    if unknown:
        raise SystemExit(f"Unknown tag(s): {sorted(unknown)}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, th, temp, res in configs:
        cfg_path = write_config(tag, th, temp, res, args.out_root)
        out_dir = args.out_root / tag
        cmd = run_command(cfg_path, out_dir, args.ids)
        if args.dry_run:
            print(" ".join(cmd))
        elif not args.score_only:
            print(f"== {tag}", flush=True)
            rc = subprocess.run(cmd, cwd=ROOT, check=False).returncode
            if rc:  # 2 = some pages failed/missing; they are scored as failures
                print(f"!! {tag}: runner exit {rc}", flush=True)
        used = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))  # control keeps its own v5 values
        rows.append({"tag": tag, "model": used["model"], "thinking": used.get("thinking_level") or "default",
                     "temperature": "default" if used.get("temperature") is None else used["temperature"],
                     "media_resolution": used.get("media_resolution") or "default"})
    if args.dry_run:
        return 0
    ids = args.ids.read_text(encoding="utf-8").split()
    pages, manifest = load_frozen_gt(args.gt_version)
    print(f"GT: {args.gt_version}  dev pages: {len(ids)}")
    for row in rows:
        row.update(score_run(pages, manifest, args.out_root / row["tag"] / "predictions.jsonl", ids))
    rows.sort(key=lambda r: r["content_semantic_cer"])
    with (args.out_root / "grid.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(" | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) and c.endswith("cer") else str(r[c]) for c in COLUMNS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
