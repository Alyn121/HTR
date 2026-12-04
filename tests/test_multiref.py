from src.multiref import semantic_min_edit


def test_any_alternative_counts_as_correct():
    segs = [["lấy mẫu "], ["trình", "trành"], [" ảnh"]]
    assert semantic_min_edit(segs, "lấy mẫu trành ảnh")[0] == 0
    assert semantic_min_edit(segs, "lấy mẫu trình ảnh.")[0] == 0


def test_equivalence_applied_on_whole_path():
    segs = [["$2"], [".15$", " \\cdot 15$"]]
    assert semantic_min_edit(segs, "2*15")[0] == 0


def test_reference_chars_is_canonical_path_length():
    from src.semantic_key import semantic_key
    segs = [["abc "], ["xy", "zzzz"]]
    assert semantic_min_edit(segs, "")[1] == len(semantic_key("abc xy"))


def test_path_explosion_falls_back():
    segs = [["a", "b"]] * 10          # 1024 đường
    edit, _, fb = semantic_min_edit(segs, "a" * 10)
    assert fb is True and edit == 0
