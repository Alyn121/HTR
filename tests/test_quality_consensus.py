from src.consensus import merge_answers


def test_wrong_question_body_cannot_vote_for_majority_question():
    candidates = ["Câu 31: xxxxx", "Câu 32: aaa", "Câu 31: aaa"]
    text, strategy = merge_answers(candidates[0], candidates, 1)
    assert text == "Câu 31: xxxxx"
    assert strategy == "question_checked_medoid"


def test_two_empty_readings_outvote_hallucination_and_preserve_unknown_slots():
    empty = "Câu ?:\nCâu ?:\nCâu ?:"
    bad = "Câu ?: fabricated equation\nCâu ?:\nCâu ?:"
    assert merge_answers(bad, [bad, empty, empty], 3)[0] == empty


def test_preamble_requires_review_instead_of_being_discarded():
    primary = "Câu 11: abc"
    assert merge_answers(primary, [primary, "Explanation\n" + primary, primary], 1) == (
        primary, "fallback_structure_or_coverage")


def test_question_vote_requires_strict_majority():
    candidates = ["Câu 31: a", "Câu 32: b", "Câu 33: c"]
    assert merge_answers(candidates[0], candidates, 1) == (
        candidates[0], "fallback_question_disagreement")
