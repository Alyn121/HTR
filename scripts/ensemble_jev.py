"""Best-of-N cell ensemble & review-queue exporter using MiniCPM-OCR Jev scores.

Usage:
  py -3.14 -X utf8 scripts/ensemble_jev.py \
      --scores jev_scores.jsonl \
      --run gemma=results_1026_v8/a100_all_v1/gemma_full/report/merged/predictions.jsonl \
      --run ocria=results_ocr_bench/ocria_1/predictions.jsonl \
      --split test --out-dir results_jev/test
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_gt_v2 import evaluate_page  # noqa: E402
from scripts.revise_baigiai_gt import render  # noqa: E402
from scripts.score_run1453 import load_pages, load_predictions, norm_key  # noqa: E402
from scripts.thesis_final_numbers import words  # noqa: E402
from src.jev_judge import (  # noqa: E402
    JevDecision,
    compute_binary_auroc,
    export_review_priority_queue,
    route_by_jev_score,
    select_best_of_n,
)
from src.metric_checks import equivalence_key_extended  # noqa: E402


def load_jev_scores(path: Path) -> dict[tuple[str, int, str], float]:
    """Load {(sample_id, cell_idx, model_name): score} from JSONL."""
    out: dict[tuple[str, int, str], float] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[(str(row["sample_id"]), int(row["cell_idx"]), str(row["model_name"]))] = float(row["score"])
    return out


def build_jev_training_pairs(
    gt_dir: Path,
    splits_path: Path,
    split: str,
    pred_runs: dict[str, Path],
    cell_img_root: Path,
    out_jsonl: Path,
    cer_ok_th: float = 0.05,
    max_per_cell: int = 4,
) -> dict:
    """Build labeled (image, candidate, y) pairs from a specified GT split (e.g., train/dev)."""
    split_ids = set(json.loads(splits_path.read_text(encoding="utf-8"))["ids"][split])
    pages = load_pages(gt_dir, ids=split_ids)
    preds = {name: load_predictions(path) for name, path in pred_runs.items()}

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    total = pos = neg = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for sid in sorted(pages):
            page = pages[sid]
            seen_per_cell: dict[int, set[str]] = {}
            for model_name, pmap in preds.items():
                raw = pmap.get(sid)
                if raw is None:
                    continue
                ev = evaluate_page(page, raw, sensitivity=False)
                for c in ev["cells"]:
                    ci = int(c["cell"])
                    img_p = cell_img_root / sid / f"b{ci:02d}.png"
                    if not img_p.exists():
                        continue
                    cand_txt = (c["prediction"] if c["kind"] == "matched" else "").strip()
                    gt_txt = (c["reference"] or "").strip()
                    seen_set = seen_per_cell.setdefault(ci, set())
                    if cand_txt in seen_set or len(seen_set) >= max_per_cell:
                        continue
                    seen_set.add(cand_txt)
                    rk, pk = norm_key(gt_txt), norm_key(cand_txt)
                    cer = 0.0 if rk == pk else Levenshtein.distance(rk, pk) / max(1, len(rk))
                    label = 1 if cer <= cer_ok_th else 0
                    total += 1
                    pos += label
                    neg += 1 - label
                    rec = {
                        "sample_id": sid,
                        "cell_idx": ci,
                        "image_path": str(img_p),
                        "candidate_text": cand_txt,
                        "gt_text": gt_txt,
                        "model_name": model_name,
                        "cer": round(cer, 4),
                        "label": label,
                        "is_math": "$" in gt_txt,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"split": split, "total": total, "pos": pos, "neg": neg}


def eval_predictions(pages: dict, preds: dict[str, str], ids: list[str]) -> dict:
    """Compute norm_key CER, extended CER, and normalized syllable WER."""
    ne = nr = ee = er = we = wr = 0
    for sid in ids:
        if sid not in preds or sid not in pages:
            continue
        ref_txt = render(pages[sid])
        hyp_txt = preds[sid]
        rn, pn = norm_key(ref_txt), norm_key(hyp_txt)
        ne += Levenshtein.distance(rn, pn)
        nr += len(rn)
        re_k, pe_k = equivalence_key_extended(ref_txt), equivalence_key_extended(hyp_txt)
        ee += Levenshtein.distance(re_k, pe_k)
        er += len(re_k)
        rw, pw = words(ref_txt), words(hyp_txt)
        we += Levenshtein.distance(rw, pw)
        wr += len(rw)
    return {
        "pages": sum(1 for sid in ids if sid in preds and sid in pages),
        "cer_norm": round(100 * ne / nr, 2) if nr else None,
        "cer_ext": round(100 * ee / er, 2) if er else None,
        "wer_norm": round(100 * we / wr, 2) if wr else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True, help="JSONL with sample_id, cell_idx, model_name, score")
    ap.add_argument("--run", action="append", required=True, metavar="NAME=PREDS_JSONL")
    ap.add_argument("--split", default="test", choices=("train", "dev", "test"))
    ap.add_argument("--gt", type=Path, default=ROOT / "data/gt_v3/final")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/gt_v3/splits.json")
    ap.add_argument("--accept-th", type=float, default=0.85)
    ap.add_argument("--fallback-th", type=float, default=0.45)
    ap.add_argument("--review-pct", type=float, default=0.15)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    runs: dict[str, dict[str, str]] = {}
    for item in args.run:
        name, _, p = item.partition("=")
        if not p:
            raise SystemExit(f"--run expects NAME=PATH, got {item!r}")
        runs[name] = load_predictions(Path(p))

    split_ids = sorted(json.loads(args.splits.read_text(encoding="utf-8"))["ids"][args.split])
    pages = load_pages(args.gt, ids=set(split_ids))
    scores = load_jev_scores(args.scores)

    all_labels: list[int] = []
    all_scores: list[float] = []
    math_labels: list[int] = []
    math_scores: list[float] = []
    text_labels: list[int] = []
    text_scores: list[float] = []

    merged_preds: dict[str, str] = {}
    decisions: list[JevDecision] = []
    chosen_counts: collections.Counter = collections.Counter()

    for sid in split_ids:
        if sid not in pages:
            continue
        page = pages[sid]
        per_model_eval = {
            m: evaluate_page(page, pmap[sid], sensitivity=False)["cells"]
            for m, pmap in runs.items()
            if sid in pmap
        }
        if not per_model_eval:
            continue

        page_lines: list[str] = []
        for ci, cell in enumerate(page["cau"]):
            sc_num = str(cell.get("so_cau") or "?")
            gt_txt = (cell.get("noi_dung") or "").strip()
            is_math = "$" in gt_txt
            rk = norm_key(gt_txt)

            cands: list[dict] = []
            for m, ev_cells in per_model_eval.items():
                if ci >= len(ev_cells):
                    continue
                pred_txt = (ev_cells[ci]["prediction"] if ev_cells[ci]["kind"] == "matched" else "").strip()
                sc = scores.get((sid, ci, m), 0.5)
                pk = norm_key(pred_txt)
                cer_cell = 0.0 if rk == pk else Levenshtein.distance(rk, pk) / max(1, len(rk))
                lbl = 1 if cer_cell <= 0.05 else 0
                if (sid, ci, m) in scores:
                    all_labels.append(lbl)
                    all_scores.append(sc)
                    (math_labels if is_math else text_labels).append(lbl)
                    (math_scores if is_math else text_scores).append(sc)
                cands.append({"model": m, "text": pred_txt, "jev_score": sc})

            best = select_best_of_n(cands)
            chosen_counts[best["model"]] += 1
            page_lines.append(f"Câu {sc_num}: {best['text']}".rstrip())
            decisions.append(
                JevDecision(
                    sample_id=sid,
                    cell_idx=ci,
                    model_name=best["model"],
                    score=float(best["jev_score"]),
                    action=route_by_jev_score(float(best["jev_score"]), args.accept_th, args.fallback_th),
                    is_math=is_math,
                )
            )
        merged_preds[sid] = "\n".join(page_lines)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_out = args.out_dir / "predictions.jsonl"
    with pred_out.open("w", encoding="utf-8") as f:
        for sid in sorted(merged_preds):
            f.write(json.dumps({"sample_id": sid, "model_name": "jev_ensemble", "prediction": merged_preds[sid]}, ensure_ascii=False) + "\n")

    queue = export_review_priority_queue(decisions, args.out_dir / "review_queue.json", top_pct=args.review_pct)
    summary = {
        "split": args.split,
        "auroc": {
            "overall": compute_binary_auroc(all_labels, all_scores),
            "math": compute_binary_auroc(math_labels, math_scores),
            "vn_text": compute_binary_auroc(text_labels, text_scores),
            "n_scored": len(all_scores),
        },
        "chosen_by_model": dict(chosen_counts),
        "review_queue_size": len(queue),
        "metrics": {
            **{m: eval_predictions(pages, pmap, split_ids) for m, pmap in runs.items()},
            "jev_ensemble": eval_predictions(pages, merged_preds, split_ids),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
