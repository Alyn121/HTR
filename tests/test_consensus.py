from scripts.replay_consensus import choose
from scripts.replay_general_consensus import medoid_text


def test_consensus_has_no_reference_text_input():
    candidates = ["Câu 11: abc\nCâu 12: x", "Câu 11: abc\nCâu 12: y", "Câu 11: abd\nCâu 12: x"]
    result, method = choose(candidates[0], candidates, 2)
    assert result == "Câu 11: abc\nCâu 12: x"
    assert method == "medoid_3models"


def test_disagreement_on_cell_count_keeps_primary():
    primary = "Câu 11: abc\nCâu 12: x"
    result, method = choose(primary, [primary, primary, "Câu 11: other"], 2)
    assert result == primary
    assert method.startswith("fallback")


def test_three_different_question_numbers_require_review():
    result, method = choose("Câu 31: a", ["Câu 31: a", "Câu 32: b", "Câu 33: c"], 1)
    assert result == "Câu 31: a"
    assert method == "fallback_question_disagreement"


def test_freeform_voting_preserves_real_repeated_lines():
    repeated = "M M M\nM M M"
    assert medoid_text([repeated, repeated, "M M M"]) == repeated
