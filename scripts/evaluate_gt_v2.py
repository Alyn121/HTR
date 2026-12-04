"""Offline re-evaluation of saved predictions against immutable GT v2.

Refuses draft GT. Primary CER uses ALL pages and frozen canonical labels,
including headers, uncertain spans and unreadable markers. Missing/failed
requests produce an empty hypothesis. No API calls, label selection or training.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rapidfuzz.distance import Levenshtein
from scripts.eval_preds import align, align_physical, split_cells
from scripts.revise_baigiai_gt import render, release_quality_issues
from src.metrics import equivalence_key, normalize_text
from src.multiref import minimum_variant_edit, semantic_min_edit
from src.semantic_key import semantic_key
from src.postprocess import postprocess

UNREADABLE = "[không đọc được]"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def case_sensitive_key(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def content_eq_key(text):
    # Legacy equivalence_key deletes unreadable spans. Keep the marker visible
    # here so this diagnostic never quietly drops hard reference characters.
    token = "gtv2unreadablemarker"
    if token in (text or "").lower():
        raise ValueError("Reserved unreadable-marker token appears in input")
    return equivalence_key((text or "").replace(UNREADABLE, token)).replace(token, UNREADABLE)


def load_frozen_gt(version: Path, expected_pages=721, image_dir=None):
    manifest_path = version / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("release_status") != "image_reviewed_with_explicit_ambiguities":
        raise ValueError("GT v2 is not frozen; refusing draft benchmark")
    if manifest.get("policy") != "verbatim":
        raise ValueError("Expected verbatim transcription policy")
    gt_path = version / "release/ground_truth.jsonl"
    if sha256(gt_path) != manifest.get("release_ground_truth_sha256"):
        raise ValueError("Frozen ground_truth.jsonl hash mismatch")
    pages = {}
    for line in gt_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        page = json.loads(line)
        sid = Path(page["file"]).stem
        if sid in pages:
            raise ValueError(f"Duplicate GT page: {sid}")
        states = page.get("_gt_revision", {}).get("review_states", [])
        if len(states) != len(page["cau"]) or any(s not in {"confirmed", "corrected", "ambiguous"} for s in states):
            raise ValueError(f"Incomplete visual review: {sid}")
        pages[sid] = page
    if len(pages) != expected_pages:
        raise ValueError(f"Expected {expected_pages} frozen pages, found {len(pages)}")
    if set(pages) != set(manifest.get("images_sha256", {})):
        raise ValueError("Frozen image set differs from GT page set")
    labels = manifest.get("release_labels_sha256", {})
    if set(labels) != set(pages):
        raise ValueError("Frozen label set differs from GT page set")
    for sid, page in pages.items():
        path = version / "release/labels/test" / f"{sid}.txt"
        if sha256(path) != labels[sid] or path.read_text(encoding="utf-8") != render(page):
            raise ValueError(f"Frozen label hash/serialization mismatch: {sid}")
        if image_dir is not None and sha256(Path(image_dir) / f"{sid}.png") != manifest["images_sha256"][sid]:
            raise ValueError(f"Image hash mismatch: {sid}")
    for filename, expected in manifest.get("reviews_sha256", {}).items():
        if sha256(version / "reviews" / filename) != expected:
            raise ValueError(f"Review changed after freeze: {filename}")
    issues = release_quality_issues(list(pages.values()), {})
    if issues:
        raise ValueError(f"Frozen GT quality blockers: {issues[:3]}")
    return pages, manifest


def load_prediction_run(path: Path, pages, manifest):
    """Last successful record wins; later failures do not erase a success."""
    records, history = {}, Counter()
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row["sample_id"]
        if sid not in pages:
            raise ValueError(f"Prediction ID outside frozen dataset: {sid} ({path}:{line_no})")
        if row.get("image_sha256") and row["image_sha256"] != manifest["images_sha256"][sid]:
            raise ValueError(f"Prediction image hash mismatch: {sid}")
        if row.get("prediction") is not None and not isinstance(row["prediction"], str):
            raise ValueError(f"Prediction must be string or null: {sid}")
        history["records"] += 1
        history["failed_records"] += bool(row.get("error"))
        if sid in records:
            history["duplicate_records"] += 1
            if row.get("error"):
                continue
        # The row's old ground_truth is intentionally never used.
        records[sid] = row
    return records, dict(history)


def nth_occurrence(text, span, n):
    """Start of the n-th (1-based) occurrence of span in text, or -1."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return -1
    pos = -1
    for _ in range(n):
        pos = text.find(span, pos + 1)
        if pos < 0:
            return -1
    return pos


def uncertainty_segments(cell, skipped=None):
    """Approved content-only alternatives, located in normalized canonical text.

    Non-unique spans without `lan_xuat_hien` and overlapping annotations are
    left at the canonical reference and counted. If `skipped` is a list it
    receives (annotation, reason) per unusable annotation, reason in
    no_alternative | unreadable_only | non_unique | overlap.
    """
    canonical = normalize_text(cell.get("noi_dung") or "")
    intervals = []
    located = []
    skipped = [] if skipped is None else skipped
    stats = Counter()
    for item in cell.get("khong_chac") or []:
        field = item.get("truong", "noi_dung")
        if field != "noi_dung":
            stats[f"ignored_{field}_annotations"] += 1
            continue
        stats["content_annotations"] += 1
        approved = []
        unreadable = False
        for alternative in item.get("phuong_an_khac", []):
            if UNREADABLE in alternative:
                unreadable = True
                stats["unreadable_placeholder_alternatives_ignored"] += 1
            else:
                approved.append(normalize_text(alternative))
        choices = list(dict.fromkeys([normalize_text(item["doan"])] + approved))
        if len(choices) < 2:
            stats["no_distinct_normalized_alternative"] += 1
            skipped.append((item, "unreadable_only" if unreadable else "no_alternative"))
            continue
        span = choices[0]
        occurrences = canonical.count(span) if span else 0
        if not occurrences:
            stats["span_not_found_after_normalization"] += 1
            continue
        if "lan_xuat_hien" in item:
            pos = nth_occurrence(canonical, span, item["lan_xuat_hien"])
            if pos < 0:
                stats["span_not_found_after_normalization"] += 1
                continue
        elif occurrences != 1:
            stats["non_unique_span_kept_canonical"] += 1
            skipped.append((item, "non_unique"))
            continue
        else:
            pos = canonical.find(span)
        intervals.append((pos, pos + len(span), choices))
        located.append((item, pos, pos + len(span)))
    # Identical intervals from duplicate annotations do not add separate paths.
    merged = {}
    for start, end, choices in intervals:
        merged.setdefault((start, end), set()).update(choices)
    entries = [(s, e, sorted(c)) for (s, e), c in sorted(merged.items())]
    bad = {i for i, (s, e, _) in enumerate(entries)
           for j, (t, u, _) in enumerate(entries) if i != j and max(s, t) < min(e, u)}
    stats["overlapping_spans_kept_canonical"] = len(bad)
    bad_keys = {entries[i][:2] for i in bad}
    skipped.extend((item, "overlap") for item, s, e in located if (s, e) in bad_keys)
    segments, cursor = [], 0
    for i, (start, end, choices) in enumerate(entries):
        if i in bad:
            continue
        if start > cursor:
            segments.append([canonical[cursor:start]])
        segments.append(choices)
        cursor = end
        stats["branch_spans"] += 1
    if cursor < len(canonical) or not segments:
        segments.append([canonical[cursor:]])
    return segments, dict(stats)


def evaluate_page(page, prediction, sensitivity=True):
    ref = render(page)
    a, b = normalize_text(ref), normalize_text(prediction)
    ac, bc = case_sensitive_key(ref), case_sensitive_key(prediction)
    result = {"whole_page": {"edit_chars": Levenshtein.distance(a, b), "reference_chars": len(a)},
              "whole_page_case_sensitive": {"edit_chars": Levenshtein.distance(ac, bc), "reference_chars": len(ac)}}
    pcells, preamble = split_cells(prediction)
    gcells = [(str(c.get("so_cau") or "?"), c.get("noi_dung") or "") for c in page["cau"]]
    pairs = align([h for h, _ in gcells], [h for h, _ in pcells])
    mapped = dict(pairs)
    used = {j for _, j in pairs}
    structure = Counter(expected_cells=len(gcells), predicted_cells=len(pcells), matched_cells=len(pairs),
                        missing_cells=len(gcells) - len(pairs), extra_cells=len(pcells) - len(used),
                        pages_with_preamble=bool(preamble))
    strict = Counter(edit_chars=0, reference_chars=0)
    eq = Counter(edit_chars=0, reference_chars=0)
    uncertainty = Counter(minimum_edit_chars=0, canonical_reference_chars=0)
    cell_rows = []
    for i, (head, text) in enumerate(gcells):
        ph, pred = pcells[mapped[i]] if i in mapped else (None, "")
        rk, pk = normalize_text(text), normalize_text(pred)
        re_, pe = content_eq_key(text), content_eq_key(pred)
        dist = Levenshtein.distance(rk, pk)
        strict.update(edit_chars=dist, reference_chars=len(rk))
        eq.update(edit_chars=Levenshtein.distance(re_, pe), reference_chars=len(re_))
        structure["wrong_question_numbers"] += ph is not None and ph != head
        structure["empty_answer_filled"] += not rk and bool(pk)
        structure["nonempty_answer_omitted"] += bool(rk) and not pk
        cell = page["cau"][i]
        content_unsure = any(u.get("truong", "noi_dung") == "noi_dung" for u in cell.get("khong_chac") or [])
        content_unsure = content_unsure or UNREADABLE in text
        structure["uncertain_content_cells"] += content_unsure
        minimum = dist
        if sensitivity:
            segments, counts = uncertainty_segments(cell)
            uncertainty.update(counts)
            if counts.get("branch_spans"):
                minimum = minimum_variant_edit(segments, pred)
        uncertainty.update(minimum_edit_chars=minimum, canonical_reference_chars=len(rk))
        cell_rows.append({"cell": i, "gt_head": head, "pred_head": ph, "kind": "matched" if i in mapped else "missing",
                          "reference_chars": len(rk), "edit_chars": dist, "content_uncertain": bool(content_unsure),
                          "minimum_approved_variant_edit_chars": minimum, "reference": text, "prediction": pred})
    # Preserve extra cells and preambles as insertions even for blank GT answers.
    extras = [text for j, (_, text) in enumerate(pcells) if j not in used]
    if preamble:
        extras.append(preamble)
    for text in extras:
        n = len(normalize_text(text))
        strict["edit_chars"] += n
        eq["edit_chars"] += len(content_eq_key(text))
        uncertainty["minimum_edit_chars"] += n
    # Chỉ số theo nghĩa: ghép ô theo vị trí vật lý, khóa semantic_key + mọi phương án đã duyệt. Báo thêm, không thay CER chính.
    ppairs = align_physical([h for h, _ in gcells], [h for h, _ in pcells])
    pmapped = dict(ppairs)
    sem = Counter(edit_chars=0, reference_chars=0, fallback_cells=0)
    for i, (head, _) in enumerate(gcells):
        ph, pred = pcells[pmapped[i]] if i in pmapped else (None, "")
        edit_, ref_chars, fallback = semantic_min_edit(uncertainty_segments(page["cau"][i])[0], pred)
        sem.update(edit_chars=edit_, reference_chars=ref_chars, fallback_cells=fallback)
        structure["question_number_errors_physical"] += ph is not None and ph != head
    pused = {j for _, j in ppairs}
    sem["edit_chars"] += sum(len(semantic_key(t)) for j, (_, t) in enumerate(pcells) if j not in pused)
    if preamble:
        sem["edit_chars"] += len(semantic_key(preamble))
    result.update(content_verbatim=dict(strict), content_eq_diagnostic=dict(eq), content_semantic=dict(sem),
                  uncertainty_sensitivity=dict(uncertainty), structure=dict(structure), cells=cell_rows)
    return result


def aggregate(page_results, ids):
    metrics = {}
    for name in ["whole_page", "whole_page_case_sensitive", "content_verbatim", "content_eq_diagnostic"]:
        edits = sum(page_results[s][name]["edit_chars"] for s in ids)
        chars = sum(page_results[s][name]["reference_chars"] for s in ids)
        metrics[name] = {"edit_chars": edits, "reference_chars": chars,
                         "cer_pct": 100 * edits / chars if chars else None}
    sem = Counter()
    for sid in ids:
        sem.update(page_results[sid]["content_semantic"])
    metrics["content_semantic"] = {**dict(sem), "cer_pct": 100 * sem["edit_chars"] / sem["reference_chars"] if sem["reference_chars"] else None}
    counts = Counter()
    sensitivity = Counter()
    for sid in ids:
        counts.update(page_results[sid]["structure"])
        sensitivity.update(page_results[sid]["uncertainty_sensitivity"])
    denominator = sensitivity.get("canonical_reference_chars", 0)
    metrics.update(pages=len(ids), structure=dict(counts), uncertainty_sensitivity={
        **dict(sensitivity),
        "minimum_content_cer_pct_canonical_denominator": 100 * sensitivity["minimum_edit_chars"] / denominator if denominator else None,
        "interpretation": "Optimistic content-only sensitivity bound, not canonical CER; fixed canonical denominator; headers/OMR unchanged. Overlapping alternatives remain canonical."})
    return metrics


def evaluate_runs(pages, runs, sensitivity=True):
    all_ids = set(pages)
    success = {name: {s for s, row in records.items() if not row.get("error")} for name, records in runs.items()}
    common = set.intersection(*(set(ids) for ids in success.values())) if success else set()
    per_page, summaries = {}, {}
    for name, records in runs.items():
        results = {}
        for sid in sorted(pages):
            row = records.get(sid)
            pred = (row.get("prediction") or "") if row and not row.get("error") else ""
            results[sid] = evaluate_page(pages[sid], pred, sensitivity=sensitivity)
        per_page[name] = results
        summaries[name] = {
            "coverage": {"expected_pages": len(pages), "recorded_pages": len(records), "successful_pages": len(success[name]),
                         "successful_pct": 100 * len(success[name]) / len(pages),
                         "failed_pages": sum(bool(r.get("error")) for r in records.values()),
                         "missing_pages": len(all_ids - set(records)),
                         "successful_empty_predictions": sum(not (records[s].get("prediction") or "").strip() for s in success[name])},
            "all_pages_failed_or_missing_as_empty": aggregate(results, sorted(all_ids)),
            "successful_pages_only": aggregate(results, sorted(success[name])),
            "common_successful_all_runs": aggregate(results, sorted(common)),
            "successful_ids": sorted(success[name]), "failed_ids": sorted(s for s, r in records.items() if r.get("error")),
            "missing_ids": sorted(all_ids - set(records))}
    paired = []
    for a, b in itertools.combinations(runs, 2):
        ids = sorted(success[a] & success[b])
        paired.append({"runs": [a, b], "ids": ids, "pages": len(ids),
                       "scores": {name: aggregate(per_page[name], ids) for name in [a, b]}})
    return {"runs": summaries, "common_successful_ids": sorted(common), "paired_successful": paired}, per_page


def default_run_paths():
    models = ["gemini-3.1-flash-lite", "gemma-4-31b-it", "gemini-3.5-flash-lite"]
    paths = {f"v4/{m}": ROOT / f"results_baigiai_v4/raw/{m}+tiling_predictions.jsonl" for m in models}
    paths.update(baseline_v1_31=ROOT / "results_baigiai/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl",
                 v5_cascade=ROOT / "results_baigiai_v5_cascade/predictions.jsonl",
                 guard_consensus=ROOT / "results_quality_cascade_20261015/v5_guard_consensus.jsonl")
    return paths


# Everything that can change a reported number; content_semantic needs the key, multiref and abbreviation table.
CODE_FILES = ["scripts/evaluate_gt_v2.py", "scripts/eval_preds.py", "scripts/revise_baigiai_gt.py", "src/metrics.py", "src/postprocess.py",
              "src/semantic_key.py", "src/multiref.py", "data/baigiai_gt_v2_1/abbreviations.json"]
COMPARISON_COLUMNS = ["run", "scope", "pages", "successful_pages", "whole_page_cer_pct", "whole_page_edit_chars", "whole_page_reference_chars",
                      "content_verbatim_cer_pct", "content_eq_diagnostic_cer_pct", "uncertainty_minimum_content_cer_pct", "content_semantic_cer_pct",
                      "content_semantic_edit_chars", "content_semantic_reference_chars", "content_semantic_fallback_cells"]
SCOPES = ["all_pages_failed_or_missing_as_empty", "successful_pages_only", "common_successful_all_runs"]


def write_comparison(path, report):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COMPARISON_COLUMNS)
        for name, row in report["runs"].items():
            for scope in SCOPES:
                m = row[scope]
                sem = m["content_semantic"]
                writer.writerow([name, scope, m["pages"], row["coverage"]["successful_pages"], m["whole_page"]["cer_pct"],
                                 m["whole_page"]["edit_chars"], m["whole_page"]["reference_chars"], m["content_verbatim"]["cer_pct"],
                                 m["content_eq_diagnostic"]["cer_pct"], m["uncertainty_sensitivity"]["minimum_content_cer_pct_canonical_denominator"],
                                 sem["cer_pct"], sem["edit_chars"], sem["reference_chars"], sem["fallback_cells"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-version", type=Path, default=ROOT / "data/baigiai_gt_v2")
    parser.add_argument("--images", type=Path, default=ROOT / "data/baigiai/images/test")
    parser.add_argument("--out", type=Path, default=ROOT / "results_gt_v2_benchmark_20261016")
    parser.add_argument("--run", action="append", help="name=predictions.jsonl; omit to evaluate all six historical runs")
    parser.add_argument("--historical-postprocess", action="store_true", help="Also report companion v4/v1 predictions after existing postprocess, separately from stored output")
    args = parser.parse_args()
    pages, manifest = load_frozen_gt(args.gt_version, image_dir=args.images)
    paths = default_run_paths() if not args.run else {}
    for spec in args.run or []:
        name, path = spec.split("=", 1)
        if name in paths:
            raise ValueError(f"Duplicate run label: {name}")
        paths[name] = Path(path)
    runs, provenance = {}, {}
    for name, path in paths.items():
        records, history = load_prediction_run(path, pages, manifest)
        runs[name] = records
        provenance[name] = {"path": str(path.resolve()), "sha256": sha256(path), "history": history,
                            "selection": "Last successful record per image; later error does not replace success", "transform": "none; stored prediction"}
        if args.historical_postprocess and (name.startswith("v4/") or name == "baseline_v1_31"):
            companion = name + "/postprocess"
            runs[companion] = {sid: {**r, "prediction": postprocess(r.get("prediction") or "", "phieu_" + pages[sid]["loai_phieu"])} for sid, r in records.items()}
            provenance[companion] = {**provenance[name], "transform": "src.postprocess.postprocess, frozen GT form type only"}
    report, details = evaluate_runs(pages, runs)
    report.update(created_at_utc=datetime.now(timezone.utc).isoformat(), expected_pages=len(pages),
                  gt_version=str(args.gt_version.resolve()), gt_manifest_sha256=sha256(args.gt_version / "manifest.json"),
                  gt_ground_truth_sha256=manifest["release_ground_truth_sha256"],
                  gt_labels_sha256=manifest["release_labels_sha256"], images_sha256=manifest["images_sha256"],
                  input_runs=provenance,
                  metric_definitions={
                      "primary": "Whole-page corpus CER: sum page edit distances / sum reference characters. NFC, lowercase, collapse whitespace; literal frozen headers, math, ambiguous spans and unreadable markers included. All 721 images; failed/missing predictions empty.",
                      "case_sensitive": "Same whole-page metric with NFC and collapsed whitespace but original case preserved.",
                      "content_verbatim": "All canonical content cells, including uncertain/blank/missing cells; per-cell Levenshtein sum. Number-based sequence alignment with positional replacement fallback, identical for every run. Extra content and preambles counted as insertions; headers assessed separately.",
                      "content_eq": "Secondary symmetric legacy formula/tone equivalences; unreadable marker explicitly preserved. Includes uncertain/missing cells. Merges arrow styles and formula encodings, never replaces primary CER.",
                      "content_semantic": "Theo nghĩa: khóa semantic_key đối xứng + mọi phương án đã duyệt; ghép ô theo vị trí; không thay CER chính. fallback_cells = số ô quá nhiều tổ hợp phải dùng minimum_variant_edit (normalize_text, thận trọng hơn). question_number_errors_physical (structure) counts head mismatches under physical (index) pairing, so it can exceed wrong_question_numbers, which uses diff-aligned pairs.",
                      "sensitivity": "Minimum content edit distance to approved content-only reference lattice; fixed canonical reference denominator; no labels or files changed, no so_cau/omr alternatives applied to answer content. Overlapping spans kept canonical and counted.",
                      "scope": "Saved-output reevaluation, not a new inference run, isolated causal ablation, independent human validation, or unseen test. Old embedded ground_truth fields ignored."},
                  code_sha256={p: sha256(ROOT / p) for p in CODE_FILES})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out / "per_page.jsonl").open("w", encoding="utf-8") as stream:
        for name, samples in details.items():
            for sid, row in samples.items():
                stream.write(json.dumps({"run": name, "sample_id": sid, **row}, ensure_ascii=False) + "\n")
    write_comparison(args.out / "comparison.csv", report)
    for name, row in report["runs"].items():
        primary = row["all_pages_failed_or_missing_as_empty"]["whole_page"]
        print(json.dumps({"run": name, **row["coverage"], **primary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
