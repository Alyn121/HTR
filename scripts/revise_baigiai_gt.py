"""Versioned, image-evidenced GT review. Never overwrite the benchmark GT.

init/status/export operate on a draft. release refuses incomplete reviews or an
unselected transcription policy. Model suggestions cannot count as visual review.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "data/baigiai_gt_v2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def page_hash(page):
    return hashlib.sha256(json.dumps(page, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def render(page):
    # Formatting only: do not fix spelling, expand abbreviations, simplify math,
    # reorder cells, or impose consecutive question numbers.
    return "\n".join(f"Câu {c.get('so_cau') or '?'}: {unicodedata.normalize('NFC', c.get('noi_dung') or '').strip()}".rstrip()
                     for c in page["cau"])


def release_quality_issues(pages, reviews):
    """Mechanical blockers only; this cannot establish transcription accuracy."""
    issues = []
    for page in pages:
        sid = Path(page['file']).stem
        review = reviews.get(sid, {})
        # Encoding damage replaces multiple Vietnamese letters with '?' inside
        # words. A genuine isolated question mark is permitted.
        for scope, value in [('annotation', page), ('review', review)]:
            text = json.dumps(value, ensure_ascii=False)
            if '\ufffd' in text or (text.count('?') >= 4 and len(re.findall(r'\w\?|\?\w', text)) >= 3):
                issues.append({'sample_id': sid, 'issue': 'possible_encoding_damage', 'scope': scope})
        for i, cell in enumerate(page['cau']):
            uncertainties = cell.get('khong_chac') or []
            for j, item in enumerate(uncertainties):
                choices = item.get('phuong_an_khac') or []
                if item.get('doan') in choices or len(choices) != len(set(choices)):
                    issues.append({'sample_id': sid, 'cell': i, 'uncertainty': j,
                                   'issue': 'duplicate_or_primary_alternative'})
            if '[không đọc được]' in (cell.get('noi_dung') or '') and not uncertainties:
                issues.append({'sample_id': sid, 'cell': i, 'issue': 'unreadable_without_uncertainty'})
    return issues


def build_pages(source, reviews, image_hashes, policy, serialization_policy=None):
    if serialization_policy:
        try:
            from .canonicalize_gt_math_syntax import normalize_cell, SERIALIZATION_POLICY
        except ImportError:
            from canonicalize_gt_math_syntax import normalize_cell, SERIALIZATION_POLICY
        if serialization_policy != SERIALIZATION_POLICY:
            raise ValueError(f'Unknown serialization policy: {serialization_policy}')
    pages, changes, states = [], [], []
    for old in source:
        sid = Path(old["file"]).stem
        page = copy.deepcopy(old)
        review = reviews.get(sid)
        if review:
            if review["source_page_sha256"] != page_hash(old) or review["image_sha256"] != image_hashes[sid]:
                raise ValueError(f"Review evidence changed: {sid}")
            if review["reviewer"] not in ["codex_visual", "user_visual"] or not review.get("viewed_image"):
                raise ValueError(f"Only explicit image review can approve GT: {sid}")
        review_cells = review.get("cells", []) if review else []
        decisions = {int(c["cell"]): c for c in review_cells}
        if len(decisions) != len(review_cells):
            raise ValueError(f"Duplicate review cell: {sid}")
        if set(decisions) - set(range(len(page["cau"]))):
            raise ValueError(f"Unknown review cell: {sid}")
        for i, cell in enumerate(page["cau"]):
            decision = decisions.get(i)
            status = "unreviewed"
            if decision:
                if not decision.get("reason"):
                    raise ValueError(f"Missing review rationale: {sid}/{i}")
                updates = dict(decision.get("updates", {}))
                updates.update(decision.get("updates_by_policy", {}).get(policy, {}))
                if updates and not decision.get("reason"):
                    raise ValueError(f"Missing change reason: {sid}/{i}")
                for key, value in updates.items():
                    if key not in {"so_cau", "omr", "noi_dung", "trong", "gach_xoa", "khong_chac", "ghi_chu"}:
                        raise ValueError(f"Unexpected annotation field: {key}")
                    if cell.get(key) != value:
                        cell[key] = value
                status = decision["status"]
                if status not in {"confirmed", "corrected", "ambiguous", "headers_only", "spans_only"}:
                    raise ValueError(f"Invalid review status: {status}")
                if status == "ambiguous" and not cell.get("khong_chac"):
                    raise ValueError(f"Ambiguous review needs explicit annotation: {sid}/{i}")
                if status == "confirmed" and cell.get("khong_chac"):
                    raise ValueError(f"Confirmed cell still has uncertainty: {sid}/{i}")
                if status in {"confirmed", "corrected", "ambiguous"}:
                    for uncertainty in cell.get("khong_chac") or []:
                        field = uncertainty.get("truong", "noi_dung")
                        if field not in {"noi_dung", "so_cau", "omr"}:
                            raise ValueError(f"Invalid uncertainty field: {sid}/{i}/{field}")
                        value = cell.get(field)
                        text = "" if value is None else str(value)
                        if not uncertainty.get("doan") or uncertainty["doan"] not in text:
                            raise ValueError(f"Uncertainty span absent from reviewed {field}: {sid}/{i}")
                        if not uncertainty.get("ly_do") or not isinstance(uncertainty.get("phuong_an_khac"), list):
                            raise ValueError(f"Incomplete uncertainty evidence: {sid}/{i}")
            serialization = None
            if serialization_policy and status in {'confirmed', 'corrected', 'ambiguous'}:
                normalized, serialization = normalize_cell(cell)
                page['cau'][i] = cell = normalized
            if decision:
                for key in sorted(set(old['cau'][i]) | set(cell)):
                    if old['cau'][i].get(key) != cell.get(key):
                        reason = decision['reason']
                        if serialization and serialization['changed']:
                            reason += f' [Formatting only: {serialization_policy}; review approval unchanged.]'
                        changes.append({'sample_id': sid, 'cell': i, 'field': key,
                                        'before': old['cau'][i].get(key), 'after': cell.get(key), 'reason': reason})
            states.append({"sample_id": sid, "cell": i, "status": status,
                           "effective_answer_empty": not bool((cell.get("noi_dung") or "").strip()),
                           "legacy_physical_blank_flag": cell.get("trong"),
                           "uncertain_annotations": len(cell.get("khong_chac") or [])})
        page["_gt_revision"] = {"version": "baigiai_gt_v2", "policy": policy,
                                 "review_states": [r["status"] for r in states[-len(page["cau"]):]]}
        if serialization_policy:
            page['_gt_revision']['serialization_policy'] = serialization_policy
        pages.append(page)
    return pages, changes, states


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["init", "status", "export", "release"])
    ap.add_argument("--policy", choices=["verbatim", "normalized"])
    args = ap.parse_args()
    original = ROOT / "data/baigiai/ground_truth.jsonl"
    manifest_path = VERSION / "manifest.json"
    if not manifest_path.exists():
        if args.action != "init":
            raise ValueError("Initialize revision first")
        (VERSION / "source/labels/test").mkdir(parents=True)
        (VERSION / "reviews").mkdir()
        shutil.copy2(original, VERSION / "source/ground_truth.jsonl")
        labels = ROOT / "data/baigiai/labels/test"
        for path in labels.glob("*.txt"):
            shutil.copy2(path, VERSION / "source/labels/test" / path.name)
        images = ROOT / "data/baigiai/images/test"
        manifest = {"version": "baigiai_gt_v2", "release_status": "draft",
                    "scope": "721 worksheet images; not the separate freeform corpus",
                    "policy": "pending_user_choice", "source_gt_sha256": digest(original),
                    "images_sha256": {p.stem: digest(p) for p in sorted(images.glob("*.png"))},
                    "source_labels_sha256": {p.stem: digest(p) for p in sorted(labels.glob("*.txt"))},
                    "source_page_hash_method": "sha256 of JSON with ensure_ascii=False, sort_keys=True",
                    "note": "Draft carry-over is not revalidated GT. Only explicitly image-reviewed cells count as reviewed. Old benchmark labels remain unchanged."}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = read_json(manifest_path)
    if manifest["release_status"] != "draft" and args.action != "status":
        raise ValueError("Released GT is immutable; create another version")
    if args.policy:
        manifest["policy"] = args.policy
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    source_file = VERSION / "source/ground_truth.jsonl"
    if digest(source_file) != manifest["source_gt_sha256"] or digest(original) != manifest["source_gt_sha256"]:
        raise ValueError("Original or archived GT changed")
    source = [json.loads(line) for line in source_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    reviews = {}
    for path in sorted((VERSION / "reviews").glob("*.json")):
        r = read_json(path)
        if r["sample_id"] in reviews:
            raise ValueError("Duplicate page review")
        reviews[r["sample_id"]] = r
    if set(reviews) - {Path(p["file"]).stem for p in source}:
        raise ValueError("Review refers to unknown image")
    pages, changes, states = build_pages(source, reviews, manifest["images_sha256"], manifest["policy"],
                                       manifest.get('serialization_policy'))
    counts = Counter(s["status"] for s in states)
    approved = {"confirmed", "corrected", "ambiguous"}
    reviewed_ids = {Path(p["file"]).stem for p in pages
                    if all(s["status"] in approved for s in states if s["sample_id"] == Path(p["file"]).stem)}
    fully_reviewed = len(reviewed_ids)
    summary = {"pages": len(pages), "cells": len(states), "fully_reviewed_pages": fully_reviewed,
               "cell_review_states": dict(counts), "changed_fields": len(changes), "policy": manifest["policy"],
               "released": manifest["release_status"] != "draft",
               "pages_with_any_visual_review": len(reviews),
               "partially_reviewed_pages": len(reviews) - fully_reviewed,
               "pending_full_page_reviews": len(pages) - fully_reviewed,
               "updated_at_utc": datetime.now(timezone.utc).isoformat()}
    if args.action == "release":
        if manifest["policy"] == "pending_user_choice" or fully_reviewed != len(pages):
            raise ValueError(f"GT is not ready for release: {summary}")
        quality_issues = release_quality_issues(pages, reviews)
        if quality_issues:
            raise ValueError(f'GT has unresolved mechanical quality issues: {quality_issues}')
        for sid, expected in manifest["images_sha256"].items():
            if digest(ROOT / "data/baigiai/images/test" / f"{sid}.png") != expected:
                raise ValueError(f"Image changed: {sid}")
        for sid, expected in manifest["source_labels_sha256"].items():
            for folder in [ROOT / "data/baigiai/labels/test", VERSION / "source/labels/test"]:
                if digest(folder / f"{sid}.txt") != expected:
                    raise ValueError(f"Original or archived text label changed: {sid}")
    if args.action in {"init", "export", "release"}:
        target = VERSION / ("release" if args.action == "release" else "draft")
        (target / "labels/test").mkdir(parents=True, exist_ok=True)
        for page in pages:
            sid = Path(page["file"]).stem
            (target / "labels/test" / f"{sid}.txt").write_text(render(page), encoding="utf-8")
        (target / "ground_truth.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages), encoding="utf-8")
        for name, rows in [("changes.csv", changes), ("review_states.csv", states)]:
            keys = list(rows[0]) if rows else ["sample_id", "cell"]
            with (VERSION / name).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})
        all_ids = [Path(p["file"]).stem for p in pages]
        for name, ids in [("reviewed_pages.txt", sorted(reviewed_ids)),
                          ("pending_pages.txt", [sid for sid in all_ids if sid not in reviewed_ids])]:
            (VERSION / name).write_text("".join(sid + "\n" for sid in ids), encoding="utf-8")
        if args.action == "release":
            manifest.update(release_status="image_reviewed_with_explicit_ambiguities",
                            released_at_utc=datetime.now(timezone.utc).isoformat(),
                            release_ground_truth_sha256=digest(target / "ground_truth.jsonl"),
                            release_labels_sha256={p.stem: digest(p) for p in sorted((target / "labels/test").glob("*.txt"))},
                            reviews_sha256={p.name: digest(p) for p in sorted((VERSION / "reviews").glob("*.json"))})
            manifest['release_code_sha256'] = {
                name: digest(ROOT / name) for name in ['scripts/revise_baigiai_gt.py',
                                                      'scripts/canonicalize_gt_math_syntax.py']}
            manifest['guidelines_sha256'] = digest(VERSION / 'GUIDELINES.md')
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            summary["released"] = True
    (VERSION / "status.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
