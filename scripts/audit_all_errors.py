"""Audit every labelled page and saved final prediction; no API calls.

Produces per-image/per-cell records, image checks, edit taxonomy, paired v5
replay, review pages, and input hashes. Causes requiring visual judgement are
explicitly labelled as hypotheses, not established root causes.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, load_runs, score_records
from src.blocks import detect_blocks
from src.cells import split as split_image, _ink
from src.metrics import equivalence_key, normalize_text, strip_diacritics
from src.postprocess import postprocess
from src.structure import validate_structure, split_answers

MATH = re.compile(r"\\[A-Za-z]+|[=^_≤≥≠√∫∑]|\d\s*[+*/]\s*\d")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover():
    paths = []
    for folder in ("results_baigiai", "results_baigiai_v2", "results_baigiai_v3", "results_baigiai_v4"):
        paths += sorted((ROOT / folder / "raw").glob("*_predictions.jsonl"))
    paths += sorted((ROOT / "results_exp").glob("*/predictions.jsonl"))
    paths += sorted((ROOT / "results_exp").glob("ens_*.jsonl"))
    paths += sorted((ROOT / "results_cells").glob("*_pages.jsonl"))
    return {str(p.relative_to(ROOT)).replace("\\", "/"): p for p in paths}


def edits(ref, pred):
    """Disjoint character edit categories; do not infer visual causes."""
    counts = collections.Counter()
    pairs = collections.Counter()
    for op, i, j in Levenshtein.editops(ref, pred):
        a = ref[i] if op != "insert" else ""
        b = pred[j] if op != "delete" else ""
        if a and b and a != b and strip_diacritics(a) == strip_diacritics(b):
            kind = "diacritic"
        elif any(c.isdigit() for c in a + b):
            kind = "digit"
        elif any(c in "\\=^_{}[]<>≤≥≠√∫∑*/+−" for c in a + b):
            kind = "math_symbol"
        elif any(c.isalpha() for c in a + b):
            kind = "letter_other"
        else:
            kind = "punctuation_space"
        counts[kind] += 1
        counts[op] += 1
        pairs[(a, b, op)] += 1
    return counts, pairs


def stats(frame):
    good = frame[frame.kind.isin(["matched", "missing", "extra", "preamble"])]
    matched = good[good.kind == "matched"]
    clean = matched[~matched.unsure.fillna(False).astype(bool)]
    certain = good[~good.unsure.fillna(False).astype(bool)]
    def cer(d):
        return float(d.dist.sum() / max(d.len.sum(), 1) * 100)
    return {"cer_all_cells": cer(good), "cer_clean_matched": cer(clean),
            "cer_certain_including_structure": cer(certain),
            "missing_cells": int((good.kind == "missing").sum()),
            "extra_cells": int((good.kind == "extra").sum()),
            "wrong_heads": int((~matched.head_ok.astype(bool)).sum()),
            "clean_ref_chars": int(clean.len.sum()), "clean_edit_chars": int(clean.dist.sum())}


def bootstrap(before, after, n=1500):
    def per_page(d):
        d = d[(d.kind == "matched") & ~d.unsure.fillna(False).astype(bool)]
        return d.groupby("sample_id")[["dist", "len"]].sum()
    a, b = per_page(before), per_page(after)
    ids = sorted(set(a.index) & set(b.index))
    a, b = a.loc[ids].to_numpy(), b.loc[ids].to_numpy()
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(n):
        ix = rng.integers(0, len(ids), len(ids))
        aa, bb = a[ix].sum(axis=0), b[ix].sum(axis=0)
        deltas.append(100 * (bb[0] / max(bb[1], 1) - aa[0] / max(aa[1], 1)))
    return [float(x) for x in np.quantile(deltas, [.025, .975])]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_audit_20261015")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "pages").mkdir(exist_ok=True)
    gt = load_gt()
    labels = {s: (ROOT / "data/baigiai/labels/test" / f"{s}.txt").read_text(encoding="utf-8") for s in gt}
    image_rows, layout, manifests, crop_rows = [], {}, [], []
    for ix, (sid, g) in enumerate(sorted(gt.items())):
        path = ROOT / "data/baigiai/images/test" / f"{sid}.png"
        boxes = detect_blocks(path)
        layout[sid] = len(boxes) or None
        with Image.open(path) as im:
            im.load()
            row = {"sample_id": sid, "phieu": g["loai_phieu"], "width": im.width, "height": im.height,
                   "sha256": sha(path), "crop_count": len(boxes), "gt_cells": len(g["cau"]),
                   "crop_count_match": len(boxes) == len(g["cau"]), "readable_image": True}
        image_rows.append(row)
        for i, cell in enumerate(split_image(path, g["loai_phieu"])):
            ann = g["cau"][i]
            crop_rows.append({"sample_id": sid, "cell": i, "phieu": g["loai_phieu"],
                              "ink_pixels_full_crop": _ink(cell.image), "heuristic_empty": cell.empty,
                              "gt_empty": not equivalence_key(ann.get("noi_dung") or ""),
                              "uncertain": bool(ann.get("khong_chac")), "has_crossout": bool(ann.get("gach_xoa"))})
        if (ix + 1) % 100 == 0:
            print(f"Image audit {ix + 1}/{len(gt)}", flush=True)
    pd.DataFrame(image_rows).to_csv(out / "images.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(crop_rows).to_csv(out / "blank_detector_audit.csv", index=False, encoding="utf-8-sig")
    paths = discover()
    runs = load_runs([f"{k}={p}" for k, p in paths.items()])
    allcells, allpages, summaries, confusion = [], [], [], collections.Counter()
    gallery = {s: [] for s in gt}
    paired = []
    for name, records in runs.items():
        raw_count = sum(bool(s.strip()) for s in paths[name].read_text(encoding="utf-8").splitlines())
        manifests.append({"run": name, "sha256": sha(paths[name]), "raw_records": raw_count,
                          "unique_records": len(records), "unknown_ids": sorted(set(records) - set(gt))})
        rs, fixes = [], []
        for sid, g in gt.items():
            record = records.get(sid)
            if record is None or record.get("error"):
                kind = "not_run" if record is None else "api_error"
                allpages.append({"run": name, "sample_id": sid, "status": kind, "flags": kind})
                continue
            r = dict(record, ground_truth=labels[sid])
            r["prediction"] = postprocess(r.get("prediction") or "", "phieu_" + g["loai_phieu"])
            rs.append(r)
            fixed = validate_structure(r["prediction"], layout[sid])
            fixes.append(dict(r, prediction=fixed.text))
            gallery[sid].append({"run": name, "prediction": r["prediction"], "flags": fixed.flags})
        if not rs:
            continue
        rows = score_records(rs, gt)
        by_page = collections.defaultdict(list)
        recmap = {r["sample_id"]: r for r in rs}
        for row in rows:
            sid = row["sample_id"]
            flags = []
            meta = gt[sid]["cau"][int(row["cell"])] if "cell" in row else {}
            if row["kind"] != "matched":
                flags.append(row["kind"])
            else:
                if not row["head_ok"]:
                    flags.append("wrong_question_number")
                if row["gt_empty"] and not row["pred_empty"]:
                    flags.append("blank_filled")
                if not row["gt_empty"] and row["pred_empty"]:
                    flags.append("content_omitted")
                if row["dist"]:
                    flags.append("content_error")
                elif normalize_text(row["gt"]) != normalize_text(row["pred"]):
                    flags.append("format_only")
            if row.get("unsure"):
                flags.append("uncertain_label")
            if MATH.search(row.get("gt", "")):
                flags.append("contains_math")
            if meta.get("gach_xoa"):
                flags.append("crossout_present_in_label")
                pred = equivalence_key(row.get("pred", ""))
                ref = equivalence_key(row.get("gt", ""))
                crossed = [equivalence_key(s) for s in meta["gach_xoa"] if isinstance(s, str)]
                if any(len(s) >= 3 and s in pred and s not in ref for s in crossed):
                    flags.append("possible_crossout_leak")
            ref, pred = equivalence_key(row.get("gt", "")), equivalence_key(row.get("pred", ""))
            counts, swaps = edits(ref, pred)
            if row["kind"] == "matched":
                for (a, b, op), count in swaps.items():
                    confusion[(name, a, b, op)] += count
            detail = {**row, "run": name, "flags": "|".join(flags), **{f"edit_{k}": v for k, v in counts.items()}}
            allcells.append(detail)
            by_page[sid].append(detail)
        for sid, cells in by_page.items():
            r = recmap[sid]
            flags = sorted({f for c in cells for f in c["flags"].split("|") if f})
            raw_cells, _ = split_answers(r["prediction"])
            repair = validate_structure(r["prediction"], layout[sid])
            if repair.removed_blocks:
                flags.append("exact_group_repeat")
            allpages.append({"run": name, "sample_id": sid, "status": "success", "flags": "|".join(flags),
                             "edit_chars": sum(c.get("dist", 0) for c in cells),
                             "reference_chars": sum(c.get("len", 0) for c in cells),
                             "predicted_cells": len(raw_cells), "expected_cells_from_image": layout[sid],
                             "finish_reason": r.get("finish_reason", ""), "latency_ms": r.get("latency_ms")})
        df = pd.DataFrame(rows)
        summaries.append({"run": name, "expected": len(gt), "success": len(rs),
                          "api_error": sum(bool(r.get("error")) for s, r in records.items() if s in gt),
                          "not_run": len(set(gt) - set(records)), **stats(df)})
        if "results_baigiai_v4/raw/" in name:
            fixed_df = pd.DataFrame(score_records(fixes, gt))
            paired.append({"run": name, "n": len(rs), "before": stats(df), "after": stats(fixed_df),
                           "clean_delta_bootstrap_95pp": bootstrap(df, fixed_df),
                           "changed_pages": sum(a["prediction"] != b["prediction"] for a, b in zip(rs, fixes)),
                           "interpretation": "Offline replay; current fresh image layout, historical predictions; not fresh inference"})
        print(f"Scored {name}: {len(rs)} successful pages", flush=True)
    cells = pd.DataFrame(allcells).fillna({c: 0 for c in ["edit_diacritic", "edit_digit", "edit_math_symbol", "edit_letter_other", "edit_punctuation_space"]})
    pages = pd.DataFrame(allpages)
    cells.to_csv(out / "cells.csv", index=False, encoding="utf-8-sig")
    pages.to_csv(out / "pages.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"run": k[0], "reference": k[1], "prediction": k[2], "operation": k[3], "count": n}
                  for k, n in confusion.most_common()]).to_csv(out / "confusions.csv", index=False, encoding="utf-8-sig")
    flag_rows = []
    for name, df in cells.groupby("run"):
        counts = collections.Counter(f for fs in df["flags"] for f in fs.split("|") if f)
        flag_rows += [{"run": name, "category": k, "cells": n} for k, n in counts.items()]
    pd.DataFrame(flag_rows).to_csv(out / "categories.csv", index=False, encoding="utf-8-sig")
    (out / "replay_v5.json").write_text(json.dumps(paired, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"input_runs": manifests, "label_sha256": sha(ROOT / "data/baigiai/ground_truth.jsonl"),
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / "src/structure.py", ROOT / "src/metrics.py", ROOT / "src/postprocess.py", ROOT / "scripts/eval_preds.py", ROOT / "src/blocks.py"]},
        "note": "Automated exhaustive audit, not manual visual adjudication of every image."}, ensure_ascii=False, indent=2), encoding="utf-8")
    style = "<style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f8;padding:12px}img{max-width:100%}summary{cursor:pointer}td,th{padding:8px;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}</style>"
    index = []
    for sid, entries in gallery.items():
        error_n = int(((pages.sample_id == sid) & pages["flags"].fillna("").str.contains("content_error|missing|extra|blank_filled")).sum())
        index.append(f'<tr><td><a href="pages/{sid}.html">{sid}</a></td><td>{gt[sid]["loai_phieu"]}</td><td>{len(entries)}</td><td>{error_n}</td></tr>')
        body = f'<meta charset="utf-8">{style}<a href="../index.html">Danh sách 721 ảnh</a><h1>{sid}</h1><p>Phân loại tự động; chưa xác nhận nguyên nhân thị giác trên mọi ảnh.</p><a href="../../data/baigiai/images/test/{sid}.png">Ảnh gốc</a><img loading="lazy" src="../../data/baigiai/images/test/{sid}.png"><h2>Nhãn hiện tại</h2><pre>{html.escape(labels[sid])}</pre>'
        # From pages/ the project root is two levels up.
        for e in entries:
            body += f'<details><summary>{html.escape(e["run"])} — {html.escape(", ".join(e["flags"]))}</summary><pre>{html.escape(e["prediction"])}</pre></details>'
        (out / "pages" / f"{sid}.html").write_text(body, encoding="utf-8")
    (out / "index.html").write_text('<meta charset="utf-8">' + style + '<h1>Kiểm tra toàn bộ 721 ảnh</h1><p>Mỗi ảnh có nhãn và tất cả dự đoán thành công đã lưu. CSV chứa phân loại từng ô; số run lỗi không phải số lỗi độc lập.</p><input id="q" placeholder="Lọc mã ảnh" oninput="for(const r of document.querySelectorAll(\'tbody tr\'))r.hidden=!r.textContent.includes(this.value)"><table><thead><tr><th>Ảnh</th><th>Phiếu</th><th>Run thành công</th><th>Run có lỗi nội dung/cấu trúc</th></tr></thead><tbody>' + ''.join(index) + '</tbody></table>', encoding="utf-8")
    print(json.dumps({"images": len(gt), "runs": len(runs), "page_run_rows": len(pages), "cell_run_rows": len(cells), "output": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
