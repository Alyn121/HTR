from scripts.canonicalize_gt_math_syntax import brace_atoms, canonical_cell, canonical_text


def test_multichar_runs_not_reinterpreted_from_old_markup():
    value, flags = brace_atoms(r"x^12+G_min+G_c+v_\pi")
    assert value == r"x^12+G_min+G_{c}+v_{\pi}"
    assert flags == ["multichar_script_needs_visual_audit"] * 2


def test_escaped_symbols_and_existing_groups_are_idempotent():
    text = r"$x^{2}+G_{c}+\bar p+\hat{x}+\_a$"
    assert canonical_text(text)[0] == text
    first = canonical_text(r"$x^2+G_c$")[0]
    assert canonical_text(first)[0] == first


def test_argument_macros_not_wrapped_or_repaired():
    text = r"$x^\frac12+y^\bar p$"
    actual, flags = canonical_text(text)
    assert actual == text
    assert "unknown_or_argument_taking_macro_after_script" in flags


def test_text_underscores_and_unclosed_math_left_alone():
    assert canonical_text(r"name_field $x^2$")[0] == r"name_field $x^{2}$"
    text = r"lost $x^2"
    assert canonical_text(text) == (text, ["unclosed_math_delimiter"])


def test_all_reference_fields_and_header_uncertainty():
    cell = {"noi_dung": r"$x^2+G_c$", "gach_xoa": [r"$v_\pi$"], "khong_chac": [
        {"doan": "x^2", "phuong_an_khac": ["x^3"]},
        {"truong": "so_cau", "doan": "12", "phuong_an_khac": ["13"]}]}
    new, flags = canonical_cell(cell)
    assert not flags
    assert new["noi_dung"] == r"$x^{2}+G_{c}$"
    assert new["gach_xoa"] == [r"$v_{\pi}$"]
    assert new["khong_chac"][0]["doan"] == "x^{2}"
    assert new["khong_chac"][0]["phuong_an_khac"] == ["x^{3}"]
    assert new["khong_chac"][1] == cell["khong_chac"][1]
    assert cell["noi_dung"] == r"$x^2+G_c$"


def test_ambiguous_fragment_occurring_in_text_and_math_rolls_back_cell():
    cell = {"noi_dung": r"x^2 is written $x^2$", "gach_xoa": [], "khong_chac": [
        {"doan": "is written $x^2", "phuong_an_khac": []}]}
    new, flags = canonical_cell(cell)
    assert new == cell
    assert "span_changed_across_math_boundary_cell_skipped" in flags


def test_literal_decimal_sign_and_incomplete_expression_unchanged():
    assert canonical_text(r"$1,5+10^6+-2+\bar p$ ")[0] == r"$1,5+10^{6}+-2+\bar p$ "
    assert canonical_text(r"$x^$")[0] == r"$x^$"
