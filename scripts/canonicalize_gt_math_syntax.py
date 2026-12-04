"""Preview reversible TeX script-atom braces; never mutate GT/reviews.

Only ^/_ followed by one literal token or a known argument-free Greek macro
is braced. Already grouped atoms, accents, fractions and unknown macros stay
unchanged. Multi-character runs like x^12 or G_min need visual audit and
remain untouched; this layer cannot decide whether old markup lost grouping.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

GREEK = frozenset("alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split())
SERIALIZATION_POLICY = "tex-script-single-atom-braces-v1"


def brace_atoms(text: str) -> tuple[str, list[str]]:
    """TeX-token-preserving replacement, for a known math fragment only."""
    out: list[str] = []
    flags: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            match = re.match(r"\\(?:[A-Za-z]+|.)", text[i:], re.DOTALL)
            token = match.group(0) if match else ch
            out.append(token)
            i += len(token)
            continue
        if ch not in "^_":
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
        start = i
        while i < len(text) and text[i].isspace():
            i += 1
        out.append(text[start:i])
        if i == len(text):
            flags.append("dangling_script")
            continue
        if text[i] == "{":
            continue
        if text[i] in "}^_$":
            flags.append("malformed_script_atom")
            continue
        if text[i] == "\\":
            match = re.match(r"\\([A-Za-z]+)", text[i:])
            if not match or match.group(1) not in GREEK:
                flags.append("unknown_or_argument_taking_macro_after_script")
                continue
            token = match.group(0)
        else:
            token = text[i]
            if token.isalnum() and i + 1 < len(text) and text[i + 1].isalnum():
                flags.append("multichar_script_needs_visual_audit")
                continue
        out.append("{" + token + "}")
        i += len(token)
    return "".join(out), flags


def math_ranges(text: str) -> tuple[list[tuple[int, int]], list[str]]:
    """Return content ranges inside paired $ or $$; leave malformed text alone."""
    ranges = []
    i = 0
    opening = None
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] != "$":
            i += 1
            continue
        width = 2 if text[i:i + 2] == "$$" else 1
        if opening is None:
            opening = (i + width, width)
        elif width == opening[1]:
            ranges.append((opening[0], i))
            opening = None
        else:
            return [], ["mixed_math_delimiters"]
        i += width
    return ([], ["unclosed_math_delimiter"]) if opening else (ranges, [])


def canonical_text(text: str, fragment: bool = False) -> tuple[str, list[str]]:
    if fragment and "$" not in text:
        return brace_atoms(text)
    ranges, flags = math_ranges(text)
    if flags:
        return text, flags
    for start, end in reversed(ranges):
        replacement, local_flags = brace_atoms(text[start:end])
        text = text[:start] + replacement + text[end:]
        flags.extend(local_flags)
    return text, flags


def canonical_cell(cell: dict) -> tuple[dict, list[str]]:
    """All content/reference fragments together, with atomic span validation."""
    result = copy.deepcopy(cell)
    flags = []
    original = cell.get("noi_dung", "")
    ranges, _ = math_ranges(original)
    result["noi_dung"], local = canonical_text(original)
    flags.extend(local)
    result["gach_xoa"] = []
    for entry in cell.get("gach_xoa", []):
        value, local = canonical_text(entry)
        result["gach_xoa"].append(value)
        flags.extend(local)
    for uncertainty in result.get("khong_chac", []):
        field = uncertainty.get("truong", "noi_dung")
        if field != "noi_dung":
            continue
        span = uncertainty["doan"]
        # A bare span is math only when every occurrence lies inside math.
        starts = [m.start() for m in re.finditer(re.escape(span), original)] if span else []
        fragment = bool(starts) and all(any(a <= pos and pos + len(span) <= b for a, b in ranges) for pos in starts)
        if "$" in span or fragment:
            uncertainty["doan"], local = canonical_text(span, fragment)
            flags.extend(local)
            alternatives = []
            for alternative in uncertainty.get("phuong_an_khac", []):
                value, local = canonical_text(alternative, fragment)
                alternatives.append(value)
                flags.extend(local)
            uncertainty["phuong_an_khac"] = alternatives
        if uncertainty["doan"] not in result["noi_dung"]:
            return copy.deepcopy(cell), flags + ["span_changed_across_math_boundary_cell_skipped"]
    return result, sorted(set(flags))


def preview(pages: list[dict]) -> tuple[list[dict], dict]:
    result = copy.deepcopy(pages)
    changed = []
    flagged = []
    for old_page, new_page in zip(pages, result):
        for idx, old_cell in enumerate(old_page["cau"]):
            new_cell, flags = canonical_cell(old_cell)
            new_page["cau"][idx] = new_cell
            if new_cell != old_cell:
                changed.append({"file": old_page["file"], "cell": idx})
            if flags:
                flagged.append({"file": old_page["file"], "cell": idx, "flags": flags})
    return result, {"changed_pages": len({x["file"] for x in changed}), "changed_cells": len(changed), "changes": changed, "flagged_cells": flagged}


def normalize_cell(cell: dict) -> tuple[dict, dict]:
    """Public pure hook for a release serialization layer, never review approval."""
    result, flags = canonical_cell(cell)
    return result, {"policy": SERIALIZATION_POLICY, "changed": result != cell, "flags": flags}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/baigiai_gt_v2/source/ground_truth.jsonl"))
    parser.add_argument("--reviews", type=Path, default=Path("data/baigiai_gt_v2/reviews"))
    parser.add_argument("--manifest", type=Path, default=Path("data/baigiai_gt_v2/manifest.json"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        from .revise_baigiai_gt import build_pages
    except ImportError:
        from revise_baigiai_gt import build_pages
    source = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    reviews = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in args.reviews.glob("*.json")}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pages, _, _ = build_pages(source, reviews, manifest["images_sha256"], manifest["policy"])
    _, report = preview(pages)
    report["mode"] = "preview_only_no_gt_or_review_mutations"
    report["page_count"] = len(pages)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ["mode", "page_count", "changed_pages", "changed_cells"]}))
    print("flagged_cells", len(report["flagged_cells"]))


if __name__ == "__main__":
    main()
