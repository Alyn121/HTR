from src.postprocess import postprocess, strip_markup

_ZERO = {"deleted": [], "unclosed_del": 0, "blank_cells": 0}


def test_del_removed_and_recorded():
    t, info = strip_markup("Câu 11: giá trị <del>sai</del> đúng")
    assert t == "Câu 11: giá trị đúng" and info["deleted"] == ["sai"]


def test_unclosed_del_keeps_text_and_flags():
    t, info = strip_markup("Câu 11: <del>abc def\nCâu 12: x")
    assert "abc def" in t and "Câu 12: x" in t and info["unclosed_del"] == 1
    assert "<del>" not in t and info["deleted"] == []


def test_blank_token_becomes_empty_body():
    t, info = strip_markup("Câu 11: [BLANK]\nCâu 12: 127")
    assert t == "Câu 11:\nCâu 12: 127" and info["blank_cells"] == 1


def test_old_outputs_unchanged():
    s = "Câu 11: $x^2$ và 3"
    assert strip_markup(s) == (s, _ZERO)
    s2 = "Câu 11: a  b\nCâu 12:  \n"  # khoảng trắng gốc không bị đụng khi không có markup
    assert strip_markup(s2) == (s2, _ZERO)


def test_stray_close_tag_removed_and_counted():
    t, info = strip_markup("Câu 11: abc</del> def")
    assert t == "Câu 11: abc def" and info["unclosed_del"] == 1 and info["deleted"] == []


def test_del_does_not_cross_header():
    t, info = strip_markup("Câu 11: <del>abc\nCâu 12: x</del> y")
    assert t == "Câu 11: abc\nCâu 12: x y"
    assert info["deleted"] == [] and info["unclosed_del"] == 2


def test_del_spans_lines_within_a_cell():
    t, info = strip_markup("Câu 11: a <del>b\nc</del> d")
    assert t == "Câu 11: a d" and info["deleted"] == ["b\nc"]


def test_nested_del_pins_behaviour():
    # cặp ngoài cùng (đếm độ sâu) bị xóa trọn; thẻ lồng bên trong đếm vào unclosed_del.
    t, info = strip_markup("Câu 11: x <del>a <del>b</del> c</del> y")
    assert t == "Câu 11: x y"
    assert info["deleted"] == ["a b c"] and info["unclosed_del"] == 2


def test_nested_outer_unclosed_before_header():
    # <del> ngoài không đóng trước header: là thẻ lẻ (giữ chữ, đếm 1); cặp <del>b</del> bên trong xử lý như cặp thường.
    t, info = strip_markup("Câu 11: <del>a <del>b</del> c\nCâu 12: x")
    assert t == "Câu 11: a c\nCâu 12: x"
    assert info["deleted"] == ["b"] and info["unclosed_del"] == 1


def test_blank_only_when_whole_body():
    s = "Câu 11: giá trị [BLANK] này\nCâu 12: x [blank]"  # [blank] viết thường nay cũng là token, nhưng chỉ khi là cả thân ô
    assert strip_markup(s) == (s, _ZERO)
    t, info = strip_markup("Câu ?:   [BLANK]  \nCâu 33: [BLANK]")
    assert t == "Câu ?:\nCâu 33:" and info["blank_cells"] == 2


def test_del_then_blank_and_postprocess_applies_it():
    t, info = strip_markup("Câu 11: <del>12</del> [BLANK]")
    assert t == "Câu 11:" and info["deleted"] == ["12"] and info["blank_cells"] == 1
    assert postprocess("Câu 11: <del>12</del> 13\nCâu 12: [BLANK]", "phieu_A") == "Câu 11: 13\nCâu 12:"


def test_del_does_not_wipe_markdown_header_cell():
    t, info = strip_markup("**Câu 11:** <del>abc\n**Câu 12:** x</del> y")
    assert t == "**Câu 11:** abc\n**Câu 12:** x y"
    assert info["deleted"] == [] and info["unclosed_del"] == 2
    t, info = strip_markup("- Câu 11: <del>abc\n## Câu 12: x</del> y")
    assert "x y" in t and info["unclosed_del"] == 2


def test_del_tag_case_and_whitespace_tolerant():
    t, info = strip_markup("Câu 11: a <DEL>b</Del > c < del >d< / del > e")
    assert t == "Câu 11: a c e" and info["deleted"] == ["b", "d"] and info["unclosed_del"] == 0


def test_self_closing_del_is_stray():
    for tag in ("<del/>", "<del />", "< DEL / >"):
        t, info = strip_markup(f"Câu 11: a {tag} b")
        assert t == "Câu 11: a b" and info["unclosed_del"] == 1 and info["deleted"] == []
    t, info = strip_markup("Câu 11: <del>a <del/> b</del> c")
    assert t == "Câu 11: c" and info["deleted"] == ["a b"] and info["unclosed_del"] == 1


def test_blank_variants():
    assert strip_markup("Câu 11: [blank]\nCâu 12: x") == ("Câu 11:\nCâu 12: x", {**_ZERO, "blank_cells": 1})
    assert strip_markup("Câu 11: [BLANK].\nCâu 12: x")[0] == "Câu 11:\nCâu 12: x"
    assert strip_markup("Câu 11: [ Blank ] \nCâu 12: x")[0] == "Câu 11:\nCâu 12: x"
    t, info = strip_markup("**Câu 11:** [BLANK]\nCâu 12: x")
    assert t == "**Câu 11:**\nCâu 12: x" and info["blank_cells"] == 1
    t, info = strip_markup("Câu 11:\n[BLANK]\nCâu 12: x")
    assert t == "Câu 11:\nCâu 12: x" and info["blank_cells"] == 1
    assert strip_markup("Câu 11:\n[BLANK]")[0] == "Câu 11:"


def test_embedded_blank_never_removed():
    for s in ("Câu 11: abc [BLANK]", "Câu 11: [BLANK] abc", "Câu 11: x\n[BLANK]", "Câu 11: x\n[BLANK]\nCâu 12: y"):
        assert strip_markup(s) == (s, _ZERO), s
