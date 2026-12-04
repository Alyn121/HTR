import copy

import pytest

from scripts.revise_baigiai_gt import build_pages, page_hash, render, release_quality_issues


def test_release_quality_blocks_encoding_damage_but_allows_real_question_marks():
    page = {'file': 'sample.png', 'cau': [{'noi_dung': 'Có mang thẻ hay không?', 'khong_chac': []}]}
    assert release_quality_issues([page], {}) == []
    page['cau'][0]['noi_dung'] = 'T?ch ch?p gi?m s? k?nh'
    assert release_quality_issues([page], {})[0]['issue'] == 'possible_encoding_damage'


def test_release_quality_rejects_nondistinct_alternatives_and_unmarked_missing_text():
    page = {'file': 'sample.png', 'cau': [{'noi_dung': '[không đọc được]', 'khong_chac': []}]}
    assert release_quality_issues([page], {})[0]['issue'] == 'unreadable_without_uncertainty'
    page['cau'][0]['khong_chac'] = [{'doan': 'x', 'phuong_an_khac': ['x', 'y', 'y']}]
    assert release_quality_issues([page], {})[0]['issue'] == 'duplicate_or_primary_alternative'


def example():
    page = {"file": "sample.png", "loai_phieu": "A", "cau": [
        {"so_cau": "13", "noi_dung": "đơn vị", "trong": False, "khong_chac": []},
        {"so_cau": "12", "noi_dung": r"$A \land B$", "trong": False, "khong_chac": []}]}
    review = {"sample_id": "sample", "source_page_sha256": page_hash(page), "image_sha256": "image",
              "reviewer": "codex_visual", "viewed_image": True,
              "cells": [{"cell": 0, "status": "corrected", "updates": {"noi_dung": "đvị"},
                         "reason": "Visible abbreviation, not expanded words."}]}
    return page, review


def test_serialization_is_separate_from_visual_approval_and_preserves_spans():
    source, review = example()
    source['cau'][0]['noi_dung'] = '$x^2$'
    review['source_page_sha256'] = page_hash(source)
    review['cells'][0].update(status='ambiguous', updates={'khong_chac': [
        {'doan': 'x^2', 'phuong_an_khac': ['x^3'], 'ly_do': 'Unclear exponent'}]})
    original = copy.deepcopy(source)
    pages, changes, states = build_pages([source], {'sample': review}, {'sample': 'image'},
                                         'verbatim', 'tex-script-single-atom-braces-v1')
    assert source == original
    assert pages[0]['cau'][0]['noi_dung'] == '$x^{2}$'
    assert pages[0]['cau'][0]['khong_chac'][0]['doan'] == 'x^{2}'
    assert pages[0]['cau'][0]['khong_chac'][0]['phuong_an_khac'] == ['x^{3}']
    assert states[0]['status'] == 'ambiguous'
    assert states[1]['status'] == 'unreviewed'
    assert len({(c['cell'], c['field']) for c in changes}) == len(changes)


def test_review_preserves_original_and_does_not_reorder_or_simplify_math():
    source, review = example()
    original = copy.deepcopy(source)
    pages, changes, states = build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")
    assert source == original
    assert render(pages[0]) == "Câu 13: đvị\nCâu 12: $A \\land B$"
    assert len(changes) == 1
    assert [s["status"] for s in states] == ["corrected", "unreviewed"]


def test_stale_review_or_machine_suggestion_cannot_approve_gt():
    source, review = example()
    with pytest.raises(ValueError, match="evidence changed"):
        build_pages([source], {"sample": review}, {"sample": "different image"}, "verbatim")
    review["reviewer"] = "machine_candidate"
    with pytest.raises(ValueError, match="explicit image review"):
        build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")


def test_policy_dependent_change_is_not_applied_while_policy_is_pending():
    source, review = example()
    review["cells"][0]["updates"] = {}
    review["cells"][0]["updates_by_policy"] = {"verbatim": {"noi_dung": "literal"}, "normalized": {"noi_dung": "normalized"}}
    pages, _, _ = build_pages([source], {"sample": review}, {"sample": "image"}, "pending_user_choice")
    assert pages[0]["cau"][0]["noi_dung"] == source["cau"][0]["noi_dung"]


def test_duplicate_decisions_cannot_silently_replace_an_earlier_review():
    source, review = example()
    review["cells"].append(copy.deepcopy(review["cells"][0]))
    with pytest.raises(ValueError, match="Duplicate review cell"):
        build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")


def test_uncertainty_must_refer_to_text_actually_kept_in_reviewed_answer():
    source, review = example()
    decision = review["cells"][0]
    decision["status"] = "ambiguous"
    decision["updates"]["khong_chac"] = [{"doan": "deleted text", "phuong_an_khac": ["alternative"],
                                         "ly_do": "Visible ambiguous letters"}]
    with pytest.raises(ValueError, match="span absent"):
        build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")


def test_question_number_uncertainty_is_kept_separate_from_answer():
    source, review = example()
    decision = review["cells"][0]
    decision["status"] = "ambiguous"
    decision["updates"]["khong_chac"] = [
        {"truong": "so_cau", "doan": "13", "phuong_an_khac": ["18"],
         "ly_do": "Overwritten digit in the handwritten question number."}]
    pages, _, states = build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")
    assert pages[0]["cau"][0]["noi_dung"] == "đvị"
    assert pages[0]["cau"][0]["khong_chac"][0]["truong"] == "so_cau"
    assert states[0]["status"] == "ambiguous"
    assert render(pages[0]).startswith("Câu 13: đvị")
    decision["updates"]["khong_chac"][0]["doan"] = "18"
    with pytest.raises(ValueError, match="span absent.*so_cau"):
        build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")


@pytest.mark.parametrize("field", ["omr", "ghi_chu", "unrecognized"])
def test_uncertainty_checks_the_selected_field_instead_of_matching_answer_text(field):
    source, review = example()
    decision = review["cells"][0]
    decision["status"] = "ambiguous"
    decision["updates"]["omr"] = "__"
    decision["updates"]["khong_chac"] = [
        {"truong": field, "doan": "đvị", "phuong_an_khac": [], "ly_do": "Test evidence"}]
    with pytest.raises(ValueError, match="span absent|Invalid uncertainty field"):
        build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")
    if field == "omr":
        decision["updates"]["khong_chac"][0]["doan"] = "__"
        pages, _, _ = build_pages([source], {"sample": review}, {"sample": "image"}, "verbatim")
        assert pages[0]["cau"][0]["khong_chac"][0]["truong"] == "omr"
