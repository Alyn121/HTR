import itertools
import json

import pytest
from rapidfuzz.distance import Levenshtein

from scripts.evaluate_gt_v2 import (
    UNREADABLE, aggregate, content_eq_key, evaluate_page, evaluate_runs,
    load_frozen_gt, load_prediction_run, minimum_variant_edit, sha256,
    uncertainty_segments,
)
from scripts.eval_preds import align, align_physical
from scripts.revise_baigiai_gt import render
from src.metrics import normalize_text


def page(sid="a", answers=("abc",)):
    return {"file": f"{sid}.png", "loai_phieu": "A", "cau": [
        {"so_cau": str(11 + i), "omr": None, "noi_dung": text, "khong_chac": []}
        for i, text in enumerate(answers)],
        "_gt_revision": {"review_states": ["confirmed"] * len(answers)}}


def uncertainty(span, alternatives, field="noi_dung"):
    return {"doan": span, "phuong_an_khac": alternatives, "truong": field,
            "ly_do": "Synthetic visual ambiguity"}


def test_all_pages_primary_counts_missing_failed_and_ignores_embedded_old_gt():
    pages = {"a": page("a", ("a",)), "b": page("b", ("abcdefghij",)), "c": page("c", ("xyz",))}
    runs = {"r": {
        "a": {"prediction": "Câu 11: b", "ground_truth": "Câu 11: b"},
        "b": {"prediction": "Câu 11: abcdefghij", "error": "timeout"}},
        "s": {sid: {"prediction": render(p)} for sid, p in pages.items()}}
    report, details = evaluate_runs(pages, runs)
    all_score = report["runs"]["r"]["all_pages_failed_or_missing_as_empty"]["whole_page"]
    lengths = [len(normalize_text(render(p))) for p in pages.values()]
    assert all_score["edit_chars"] == 1 + lengths[1] + lengths[2]
    assert all_score["reference_chars"] == sum(lengths)
    assert all_score["cer_pct"] == pytest.approx(100 * all_score["edit_chars"] / sum(lengths))
    assert report["runs"]["r"]["coverage"]["failed_pages"] == 1
    assert report["runs"]["r"]["coverage"]["missing_pages"] == 1
    assert report["common_successful_ids"] == ["a"]
    assert report["runs"]["r"]["successful_pages_only"]["pages"] == 1
    assert details["r"]["b"]["content_verbatim"]["edit_chars"] == 10
    assert report["paired_successful"][0]["pages"] == 1


def test_content_metric_counts_missing_extra_and_preamble_but_headers_separate():
    p = page(answers=("abc", ""))
    result = evaluate_page(p, "Lời dẫn\nCâu 11: abc\nCâu 12: x\nCâu 13: yz")
    assert result["content_verbatim"] == {"edit_chars": 1 + 2 + len(normalize_text("Lời dẫn")), "reference_chars": 3}
    assert result["structure"]["extra_cells"] == 1
    assert result["structure"]["empty_answer_filled"] == 1
    assert result["structure"]["pages_with_preamble"] == 1
    assert evaluate_page(p, "Câu 21: abc\nCâu 12:")["structure"]["wrong_question_numbers"] == 1


def test_uncertainty_is_never_removed_from_primary_and_header_alts_do_not_change_content():
    p = page(answers=("11 x " + UNREADABLE,))
    p["cau"][0]["khong_chac"] = [uncertainty("11", ["99"], "so_cau"),
                                      uncertainty("x", ["y"]), uncertainty(UNREADABLE, [])]
    result = evaluate_page(p, "Câu 99: 99 y")
    assert result["whole_page"]["edit_chars"] > 0
    assert result["content_verbatim"]["reference_chars"] == len(normalize_text("11 x " + UNREADABLE))
    # Header alt '99' cannot change the literal '11' inside the answer.
    segments, stats = uncertainty_segments(p["cau"][0])
    assert stats["ignored_so_cau_annotations"] == 1
    variants = [normalize_text("".join(xs)) for xs in itertools.product(*segments)]
    assert set(variants) == {"11 x " + UNREADABLE, "11 y " + UNREADABLE}
    assert UNREADABLE in content_eq_key(UNREADABLE)
    assert result["content_eq_diagnostic"]["edit_chars"] > 0


def test_lattice_exact_for_multiple_ambiguities_insert_delete_and_repeated_span():
    segments = [["ab", ""], ["x"], ["yz", "y", "123"], ["cd", "C"]]
    variants = ["".join(xs) for xs in itertools.product(*segments)]
    for hypothesis in ["", "abxycd", "xyz", "0123", "x123c"]:
        expected = min(Levenshtein.distance(v, normalize_text(hypothesis)) for v in variants)
        assert minimum_variant_edit(segments, hypothesis) == expected
    cell = {"noi_dung": "x x", "khong_chac": [uncertainty("x", ["y"])]}
    segments, counts = uncertainty_segments(cell)
    assert counts.get("branch_spans", 0) == 0
    assert counts["non_unique_span_kept_canonical"] == 1
    assert segments == [["x x"]]
    assert minimum_variant_edit(segments, "y x") == 1


def test_repeated_span_after_normalization_keeps_all_occurrences_canonical():
    cell = {"noi_dung": "X   x 1 1", "khong_chac": [
        uncertainty("X", ["y"]), uncertainty("1", ["7"])]}
    segments, counts = uncertainty_segments(cell)
    assert counts["non_unique_span_kept_canonical"] == 2
    assert counts.get("branch_spans", 0) == 0
    assert segments == [["x x 1 1"]]
    assert minimum_variant_edit(segments, "y x 7 1") == 2


def test_overlapping_ambiguities_stay_canonical_without_unreviewed_combinations():
    cell = {"noi_dung": "abc", "khong_chac": [uncertainty("ab", ["x"]), uncertainty("bc", ["y"])]}
    segments, counts = uncertainty_segments(cell)
    assert counts["overlapping_spans_kept_canonical"] == 2
    assert segments == [["abc"]]
    assert minimum_variant_edit(segments, "xc") == 2


def test_lattice_whitespace_normalized_globally_after_empty_or_spaced_choices():
    for segments in [
        [["a "], ["x", ""], [" b"]],
        [[" ", "abc"], [" x ", ""], [" ", " yz"]],
        [["a", ""], [" ", ""], ["b", ""]],
    ]:
        variants = [normalize_text("".join(xs)) for xs in itertools.product(*segments)]
        for hypothesis in variants + ["a b", "abc yz", "", "xy"]:
            expected = min(Levenshtein.distance(v, normalize_text(hypothesis)) for v in variants)
            assert minimum_variant_edit(segments, hypothesis) == expected


def test_unreadable_is_not_an_accepted_alternative_for_legible_text():
    cell = {"noi_dung": "abc", "khong_chac": [uncertainty("abc", [UNREADABLE, "xyz"])]}
    segments, stats = uncertainty_segments(cell)
    assert segments == [["abc", "xyz"]]
    assert stats["unreadable_placeholder_alternatives_ignored"] == 1


def test_non_unique_span_uses_occurrence_index():
    cell = {"noi_dung": "ab x ab", "khong_chac": [{"doan": "ab", "phuong_an_khac": ["cd"], "lan_xuat_hien": 2}]}
    segs, stats = uncertainty_segments(cell)
    assert stats.get("non_unique_span_kept_canonical", 0) == 0
    assert minimum_variant_edit(segs, "ab x cd") == 0
    assert minimum_variant_edit(segs, "cd x ab") > 0


def test_occurrence_index_out_of_range_is_not_found_not_crash():
    for n in (3, 0, "2"):
        cell = {"noi_dung": "ab x ab", "khong_chac": [
            {"doan": "ab", "phuong_an_khac": ["cd"], "lan_xuat_hien": n}]}
        segs, stats = uncertainty_segments(cell)
        assert stats["span_not_found_after_normalization"] == 1
        assert segs == [["ab x ab"]]


def test_skipped_annotations_report_reasons():
    cell = {"noi_dung": "ab x ab q rs tu", "khong_chac": [
        uncertainty("ab", ["cd"]),
        uncertainty("q", ["q"]),
        uncertainty("q", [UNREADABLE]),
        uncertainty("rs", ["r"]),
        uncertainty("st", ["t"]),
    ]}
    skipped = []
    uncertainty_segments(cell, skipped)
    assert sorted(r for _, r in skipped) == ["no_alternative", "non_unique", "unreadable_only"]


def frozen_fixture(tmp_path):
    version = tmp_path / "gt"
    labels = version / "release/labels/test"
    labels.mkdir(parents=True)
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    p = page()
    gt_path = version / "release/ground_truth.jsonl"
    gt_path.write_text(json.dumps(p, ensure_ascii=False) + "\n", encoding="utf-8")
    label = labels / "a.txt"
    label.write_text(render(p), encoding="utf-8")
    image_path = image_dir / "a.png"
    image_path.write_bytes(b"synthetic-image-evidence")
    manifest = {"policy": "verbatim", "release_status": "image_reviewed_with_explicit_ambiguities",
                "release_ground_truth_sha256": sha256(gt_path), "release_labels_sha256": {"a": sha256(label)},
                "images_sha256": {"a": sha256(image_path)}}
    (version / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return version, image_dir, manifest


def test_reject_draft_and_tampered_frozen_gt_labels_images(tmp_path):
    version, images, manifest = frozen_fixture(tmp_path)
    pages, _ = load_frozen_gt(version, expected_pages=1, image_dir=images)
    assert list(pages) == ["a"]
    mp = version / "manifest.json"
    mp.write_text(json.dumps({**manifest, "release_status": "draft"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not frozen"):
        load_frozen_gt(version, expected_pages=1)
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    (images / "a.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Image hash"):
        load_frozen_gt(version, expected_pages=1, image_dir=images)
    (version / "release/labels/test/a.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="label hash"):
        load_frozen_gt(version, expected_pages=1)
    (version / "release/ground_truth.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="ground_truth.jsonl hash"):
        load_frozen_gt(version, expected_pages=1)


def test_prediction_history_and_image_provenance(tmp_path):
    path = tmp_path / "p.jsonl"
    rows = [{"sample_id": "a", "error": "timeout"},
            {"sample_id": "a", "prediction": "first"},
            {"sample_id": "a", "error": "later timeout"},
            {"sample_id": "a", "prediction": "last"}]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    records, history = load_prediction_run(path, {"a": page()}, {"images_sha256": {"a": "hash"}})
    assert records["a"]["prediction"] == "last"
    assert history["duplicate_records"] == 3
    path.write_text(json.dumps({"sample_id": "a", "image_sha256": "wrong"}), encoding="utf-8")
    with pytest.raises(ValueError, match="image hash mismatch"):
        load_prediction_run(path, {"a": page()}, {"images_sha256": {"a": "hash"}})


def test_primary_preserves_case_diagnostic_and_unreadable_marker():
    p = page(answers=("ABC " + UNREADABLE,))
    result = evaluate_page(p, "Câu 11: abc")
    assert result["whole_page_case_sensitive"]["edit_chars"] > result["whole_page"]["edit_chars"]
    assert result["whole_page"]["edit_chars"] > 0
    assert result["content_eq_diagnostic"]["reference_chars"] >= len(UNREADABLE)


def test_align_physical_pairs_by_index_when_counts_match():
    assert align_physical(["12", "11", "14", "13", "15"], ["12", "12", "14", "?", "15"]) == [(i, i) for i in range(5)]


def test_align_physical_falls_back_when_counts_differ():
    assert align_physical(["11", "12", "13"], ["11", "13"]) == align(["11", "12", "13"], ["11", "13"])


def test_semantic_metric_renumbered_page():
    # trang kiểu lop01_bai01_0015: số câu sửa tay đọc sai nhưng nội dung đúng ô
    p = {"file": "x.png", "loai_phieu": "A", "cau": [
        {"so_cau": "14", "omr": None, "noi_dung": "sampling là số hoá", "khong_chac": []},
        {"so_cau": "13", "omr": None, "noi_dung": "r > 127", "khong_chac": []}],
        "_gt_revision": {"review_states": ["confirmed"] * 2}}
    r = evaluate_page(p, "Câu 13: sampling là số hóa\nCâu 14: $r > 127$")
    assert r["content_semantic"] == {"edit_chars": 0, "reference_chars": r["content_semantic"]["reference_chars"], "fallback_cells": 0}
    assert r["content_semantic"]["reference_chars"] > 0
    assert r["structure"]["question_number_errors_physical"] == 2


def test_semantic_metric_extra_cells_and_aggregate_sum():
    r = evaluate_page(page("a", ("abc",)), "Câu 11: abc\nCâu 12: xy")
    assert r["content_semantic"]["edit_chars"] == 2
    agg = aggregate({"a": r, "b": r}, ["a", "b"])["content_semantic"]
    assert agg["edit_chars"] == 4 and agg["fallback_cells"] == 0
    assert agg["cer_pct"] == pytest.approx(100 * 4 / agg["reference_chars"])


def test_code_hash_covers_semantic_metric_inputs():
    from scripts.evaluate_gt_v2 import CODE_FILES, ROOT
    for f in ("src/semantic_key.py", "src/multiref.py", "data/baigiai_gt_v2_1/abbreviations.json"):
        assert f in CODE_FILES and (ROOT / f).exists()


def test_comparison_csv_header_and_semantic_denominators(tmp_path):
    import csv
    from scripts.evaluate_gt_v2 import COMPARISON_COLUMNS, write_comparison
    old = ["run", "scope", "pages", "successful_pages", "whole_page_cer_pct", "whole_page_edit_chars", "whole_page_reference_chars",
           "content_verbatim_cer_pct", "content_eq_diagnostic_cer_pct", "uncertainty_minimum_content_cer_pct", "content_semantic_cer_pct"]
    assert COMPARISON_COLUMNS[:len(old)] == old
    assert COMPARISON_COLUMNS[len(old):] == ["content_semantic_edit_chars", "content_semantic_reference_chars", "content_semantic_fallback_cells"]
    pages = {"a": page("a", ("abc",))}
    report, _ = evaluate_runs(pages, {"r": {"a": {"prediction": "Câu 11: abd"}}})
    write_comparison(tmp_path / "c.csv", report)
    rows = list(csv.DictReader((tmp_path / "c.csv").open(encoding="utf-8-sig")))
    assert list(rows[0]) == COMPARISON_COLUMNS and len(rows) == 3
    assert rows[0]["content_semantic_edit_chars"] == "1" and rows[0]["content_semantic_reference_chars"] == "3"
    assert rows[0]["content_semantic_fallback_cells"] == "0"
