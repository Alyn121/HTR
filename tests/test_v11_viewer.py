from scripts.v11_viewer import diff, lenient


def ops(segs):
    return [s["op"] for s in segs]


def test_lenient_ignores_presentation_only():
    assert lenient("Vì hoá học, $E(A) = 6$.") == lenient("vì  hóa học\n$E(A)=6$")
    assert lenient("0,9") != lenient("09") and lenient("(5))") != lenient("(5)")
    assert lenient("lấy") != lenient("lay")
    assert lenient("3.") == lenient("3") and lenient("x = 5,") == lenient("x = 5")


def test_diff_meaning_hides_format_but_keeps_content_errors():
    ref, pred = "Vì $E(A)=6$ nên đúng", "vì $E(A) = 6$ nên sai"
    strict, meaning = diff(ref, pred, [], False), diff(ref, pred, [], True)
    assert "chg" in ops(strict)
    changed = [s for s in meaning if s["op"] == "chg"]
    assert len(changed) == 1 and changed[0]["a"] == ["đúng"] and changed[0]["b"] == ["sai"]
    assert not changed[0]["fmtcat"]


def test_diff_keeps_newlines_as_tokens():
    segs = diff("a\nb", "a b", [], False)
    assert any("\n" in s["a"] for s in segs)
