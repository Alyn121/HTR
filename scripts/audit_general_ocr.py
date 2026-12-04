"""Exhaustive audit of the older free-form OCR dataset's saved final runs.

Uses current split labels when present; records mismatches with historical
labels. Does not change predictions or import/mutate legacy RawStore files.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import normalize_text, equivalence_key
from scripts.audit_all_errors import edits


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_audit_general_20261015"
    (out / "pages").mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "results/raw").glob("*_predictions.jsonl"))
    files += [p for p in sorted((ROOT / "results/raw").glob("*_predictions.csv")) if not p.with_suffix(".jsonl").exists()]
    runs, manifests = {}, []
    for p in files:
        rows = ([json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()] if p.suffix == ".jsonl"
                else list(csv.DictReader(p.open(encoding="utf-8-sig", newline=""))))
        latest = {}
        for r in rows:
            sid = str(r["sample_id"])
            if sid in latest and r.get("error"):
                continue
            latest[sid] = r
        name = p.name.replace("_predictions.jsonl", "").replace("_predictions.csv", "")
        runs[name] = latest
        manifests.append({"run": name, "input": str(p.relative_to(ROOT)), "sha256": sha(p), "raw_rows": len(rows), "unique_pages": len(latest)})
    allids = sorted(set.union(*(set(r) for r in runs.values())))
    images, labels, metadata = {}, {}, {}
    with (ROOT / "data/train_metadata.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["sample_id"] in allids:
                metadata[row["sample_id"]] = row["content_type"]
    image_rows = []
    for ix, sid in enumerate(allids):
        label = None
        path = None
        for split in ["train", "val"]:
            lp = ROOT / f"data/_output_/Viet-OCR-labels/{split}/{sid}.txt"
            if lp.exists():
                label = lp.read_text(encoding="utf-8")
                for ext in ["jpg", "png", "jpeg"]:
                    ip = ROOT / f"data/_output_/Viet-OCR-images/{split}/{sid}.{ext}"
                    if ip.exists():
                        path = ip
                        break
                break
        labels[sid] = label
        images[sid] = path
        row = {"sample_id": sid, "image_found": path is not None, "label_found": label is not None,
               "content_type": metadata.get(sid, "unknown"), "path": str(path.relative_to(ROOT)) if path else ""}
        if path:
            try:
                with Image.open(path) as im:
                    im.load()
                    row.update(width=im.width, height=im.height, readable=True, sha256=sha(path))
            except (OSError, ValueError) as exc:
                row.update(readable=False, image_error=type(exc).__name__)
        image_rows.append(row)
        if (ix + 1) % 500 == 0:
            print(f"general images {ix + 1}/{len(allids)}", flush=True)
    pd.DataFrame(image_rows).to_csv(out / "images.csv", index=False, encoding="utf-8-sig")
    results, summary, confusions, gallery = [], [], collections.Counter(), collections.defaultdict(list)
    for name, records in runs.items():
        for sid, r in records.items():
            if r.get("error"):
                results.append({"run": name, "sample_id": sid, "status": "api_error", "flags": "api_error", "error": r["error"]})
                continue
            ref = labels[sid] if labels[sid] is not None else (r.get("ground_truth") or "")
            pred = r.get("prediction") or ""
            a, b = normalize_text(ref), normalize_text(pred)
            ae, be = equivalence_key(ref), equivalence_key(pred)
            counts, swaps = edits(a, b)
            for (aa, bb, op), n in swaps.items():
                confusions[(name, aa, bb, op)] += n
            dist, eqdist = Levenshtein.distance(a, b), Levenshtein.distance(ae, be)
            flags = []
            if dist:
                flags.append("content_difference" if eqdist else "format_only")
            if not b and a:
                flags.append("empty_prediction")
            if not a and b:
                flags.append("blank_filled")
            if len(b) > max(len(a) * 1.8, 80):
                flags.append("long_output_review")
            if a and len(b) < len(a) * .5:
                flags.append("short_output_review")
            if r.get("finish_reason") == "MAX_TOKENS":
                flags.append("token_truncation")
            lines = [s.strip() for s in pred.splitlines() if s.strip()]
            if any(x == y for x, y in zip(lines, lines[1:])):
                flags.append("repeated_line_review")
            if re.search(r"\\(?:frac|sqrt|begin)|\$[^$]+\$", pred) and not re.search(r"\\(?:frac|sqrt|begin)|\$[^$]+\$", ref):
                flags.append("latex_format_review")
            row = {"run": name, "sample_id": sid, "status": "success", "flags": "|".join(flags),
                   "content_type": metadata.get(sid, "unknown"), "dist": dist, "ref_chars": len(a),
                   "eq_dist": eqdist, "eq_ref_chars": len(ae), "cer": dist / max(len(a), 1),
                   "prediction": pred, "reference": ref, "label_source": "current" if labels[sid] is not None else "saved_only",
                   "saved_label_differs": ref != (r.get("ground_truth") or ""),
                   "latency_ms": r.get("latency_ms"), **{f"edit_{k}": n for k, n in counts.items()}}
            results.append(row)
            gallery[sid].append(row)
        rr = [r for r in results if r["run"] == name and r["status"] == "success"]
        summary.append({"run": name, "unique_pages": len(records), "success": len(rr),
                        "api_errors": len(records) - len(rr), "strict_cer_pct": (sum(r["dist"] for r in rr) / max(sum(r["ref_chars"] for r in rr), 1) * 100) if rr else None,
                        "eq_cer_pct": (sum(r["eq_dist"] for r in rr) / max(sum(r["eq_ref_chars"] for r in rr), 1) * 100) if rr else None,
                        "exact_normalized_pct": (sum(r["dist"] == 0 for r in rr) / len(rr) * 100) if rr else None,
                        "historical_label_changes": sum(r["saved_label_differs"] for r in rr)})
        print(f"general scored {name}: {len(rr)}", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(out / "pages.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"run": k[0], "reference": k[1], "prediction": k[2], "operation": k[3], "count": n}
                  for k, n in confusions.most_common()]).to_csv(out / "confusions.csv", index=False, encoding="utf-8-sig")
    slices = []
    for (run, kind), group in df[df.status == "success"].groupby(["run", "content_type"]):
        slices.append({"run": run, "content_type": kind, "pages": len(group),
                       "strict_cer_pct": group.dist.sum() / max(group.ref_chars.sum(), 1) * 100,
                       "eq_cer_pct": group.eq_dist.sum() / max(group.eq_ref_chars.sum(), 1) * 100})
    pd.DataFrame(slices).to_csv(out / "slices.csv", index=False, encoding="utf-8-sig")
    # Main model comparison on same successful IDs, not on per-run subsets.
    main = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemma-4-31b-it"]
    sets = [set(df[(df.run == n) & (df.status == "success")].sample_id) for n in main]
    common = set.intersection(*sets)
    paired = []
    for n in main:
        group = df[(df.run == n) & df.sample_id.isin(common) & (df.status == "success")]
        paired.append({"run": n, "pages": len(group), "strict_cer_pct": group.dist.sum() / max(group.ref_chars.sum(), 1) * 100,
                       "eq_cer_pct": group.eq_dist.sum() / max(group.eq_ref_chars.sum(), 1) * 100})
    pd.DataFrame(paired).to_csv(out / "common_comparison.csv", index=False, encoding="utf-8-sig")
    style = '<style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:12px}pre{white-space:pre-wrap;background:#f5f6f8;padding:12px}img{max-width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}summary{cursor:pointer}</style>'
    index = []
    for sid in allids:
        rows = gallery[sid]
        error_runs = sum(r["eq_dist"] > 0 for r in rows)
        index.append(f'<tr><td><a href="pages/{sid}.html">{sid}</a></td><td>{html.escape(metadata.get(sid, "unknown"))}</td><td>{len(rows)}</td><td>{error_runs}</td></tr>')
        path = images[sid]
        image = f'<img loading="lazy" src="../../{path.relative_to(ROOT).as_posix()}">' if path else '<p>Không tìm thấy ảnh nguồn</p>'
        body = f'<meta charset="utf-8">{style}<a href="../index.html">Danh sách</a><h1>{sid}</h1>{image}<h2>Nhãn hiện tại</h2><pre>{html.escape(labels[sid] or "Không có nhãn hiện tại")}</pre>'
        for r in rows:
            body += f'<details><summary>{html.escape(r["run"])}: CER {r["cer"]:.2%} — {html.escape(r["flags"])}</summary><pre>{html.escape(r["prediction"])}</pre></details>'
        (out / "pages" / f"{sid}.html").write_text(body, encoding="utf-8")
    (out / "index.html").write_text('<meta charset="utf-8">' + style + '<h1>Toàn bộ ảnh đã có dự đoán — OCR văn bản tự do</h1><p>Phân loại tự động trên mọi run đã lưu. Lỗi thị giác cần được xác nhận qua ảnh. Các run có tập ảnh khác nhau; xem common_comparison.csv.</p><input placeholder="Lọc" oninput="for(const r of document.querySelectorAll(\'tbody tr\'))r.hidden=!r.textContent.includes(this.value)"><table><thead><tr><th>Ảnh</th><th>Loại</th><th>Run thành công</th><th>Run khác nhãn</th></tr></thead><tbody>' + ''.join(index) + '</tbody></table>', encoding="utf-8")
    report = {"unique_images_with_any_record": len(allids), "page_run_rows": len(df), "input_files": manifests,
              "source_sha256": sha(Path(__file__)), "common_comparison": paired,
              "coverage_note": "Only images with saved predictions; unscheduled images of the 100k dataset are not OCR errors."}
    (out / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(allids), "page_run_rows": len(df), "paired": paired}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
