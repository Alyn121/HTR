from src.structure import validate_structure
from run_benchmark import _clean_tiling_prediction


def test_repeated_whole_groups_are_removed_with_layout_evidence():
    page = "Câu 37: abc\nCâu 39: 12\nCâu 40:"
    result = validate_structure(page + "\n\n" + page, 3)
    assert result.text == page
    assert result.removed_blocks == 3
    assert result.observed == 3


def test_no_layout_no_repair():
    page = "Câu 11: x\nCâu 12: y"
    assert validate_structure(page + "\n" + page).removed_blocks == 0


def test_valid_blank_cells_survive_runner():
    page = "Câu ?:\nCâu ?:\nCâu ?:"
    assert _clean_tiling_prediction(page, 3) == page
    assert not validate_structure(page, 3).flags


def test_valid_repeated_lines_and_answers_survive():
    page = "Câu 11: x\nx\nCâu 12: x\nx"
    assert _clean_tiling_prediction(page, 2) == page


def test_near_duplicate_requires_review_not_deletion():
    page = "Câu 11: 123\nCâu 12: x\nCâu 11: 128\nCâu 12: x"
    result = validate_structure(page, 2)
    assert result.text == page
    assert "cell_count_mismatch" in result.flags


def test_preamble_blocks_automatic_repair():
    text = "Ghi chú\nCâu 11: x\nCâu 11: x"
    assert validate_structure(text, 1).text == text
