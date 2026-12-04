from src.metric_checks import equivalence_key_tex_boundary as key


def test_compact_valid_tex_command_matches_spaced_form():
    assert key(r"1\times1") == key(r"1 \times 1")
    assert key(r"x\leq1") == key(r"x \leq 1")


def test_different_control_word_is_not_split():
    assert key(r"\timesfoo1") != key(r"\times foo1")


def test_real_digit_error_survives_normalization():
    assert key(r"1\times2") != key(r"1\times3")
