from scripts.score_reference_alternatives import variants


def test_header_or_omr_uncertainty_does_not_change_matching_content_digits():
    result, flags = variants('33 điểm', [
        {'truong': 'so_cau', 'doan': '33', 'phuong_an_khac': ['63']},
        {'truong': 'omr', 'doan': '33', 'phuong_an_khac': ['__']}])
    assert result == ['33 điểm']
    assert flags == ['non_content_uncertainty_skipped', 'non_content_uncertainty_skipped']


def test_only_recorded_alternatives_are_generated():
    result, flags = variants("số tối đa", [{"doan": "tối đa", "phuong_an_khac": ["tại đó"]}])
    assert result == ["số tối đa", "số tại đó"]
    assert not flags


def test_repeated_fragment_cannot_be_changed_at_arbitrary_position():
    result, flags = variants("a a", [{"doan": "a", "phuong_an_khac": ["b"]}])
    assert result == ["a a"]
    assert "span_not_unique_or_absent" in flags


def test_overlapping_spans_do_not_produce_conflicting_replacements():
    result, flags = variants("abc", [{"doan": "ab", "phuong_an_khac": ["x"]}, {"doan": "bc", "phuong_an_khac": ["z"]}])
    assert result == ["abc", "xc"]
    assert "overlapping_uncertainty" in flags
