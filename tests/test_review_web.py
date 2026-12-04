import json

import pytest

from tools.review_web import server as s


def test_valid_id_blocks_path_tricks():
    assert s.valid_id("lop05_bai02_0008")
    for bad in ("../x", "lop05_bai02_0008/../..", "lop5_bai02_0008", "lop05_bai02_008", "lop05_bai02_0008.png", ""):
        assert not s.valid_id(bad)


def test_diff_tokens_marks_ins_del_rep_and_ignores_dollar_style():
    a, b = s.diff_tokens("Câu 1: $x = 2$ xong", "Câu 1: x = 3 xong thêm")
    assert [t for t, tag in a if tag == "rep"] == ["2"] and [t for t, tag in b if tag == "rep"] == ["3"]
    assert [t for t, tag in b if tag == "ins"] == ["thêm"] and not [1 for _, tag in a if tag == "del"]
    # chỉ khác cách bọc $ → không có khác biệt nào
    a, b = s.diff_tokens("$a+b$", "a+b")
    assert all(tag == "eq" for _, tag in a + b)
    # xuống dòng được giữ làm token riêng
    assert ["\n", "eq"] in s.diff_tokens("a\nb", "a\nb")[0]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "IMG_DIRS", {})
    monkeypatch.setattr(s, "SPLITS", tmp_path / "none.json")
    monkeypatch.setattr(s, "GT_DIR", tmp_path / "gt")
    monkeypatch.setattr(s, "MARKS", tmp_path / "marks.jsonl")
    run = tmp_path / "res" / "runA"
    run.mkdir(parents=True)
    rows = [{"sample_id": "lop01_bai01_0001", "error": "TimeoutError", "prediction": ""},
            {"sample_id": "lop01_bai01_0001", "error": None, "prediction": "Câu 1: ok"},   # bản OK thắng bản lỗi
            {"sample_id": "lop01_bai01_0002", "error": None, "prediction": "Câu 1: cũ"},
            {"sample_id": "lop01_bai01_0002", "error": "TimeoutError", "prediction": ""}]  # lỗi sau OK: giữ OK
    (run / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{dòng ghi dở", encoding="utf-8")
    return s.Store(tmp_path / "res")


def test_read_run_prefers_ok_and_skips_partial_lines(store):
    rows = store.read_run("runA")
    assert rows["lop01_bai01_0001"]["prediction"] == "Câu 1: ok" and not rows["lop01_bai01_0001"]["error"]
    assert rows["lop01_bai01_0002"]["prediction"] == "Câu 1: cũ"
    assert store.read_run("khong_co") == {}


def test_marks_last_write_wins_and_validates(store):
    store.add_mark("lop01_bai01_0001", "nghi", "xem lại", "runA")
    store.add_mark("lop01_bai01_0001", "ok", "", "runA")
    assert store.marks()["lop01_bai01_0001"]["status"] == "ok"
    with pytest.raises(ValueError):
        store.add_mark("lop01_bai01_0001", "hack", "", "runA")
    with pytest.raises(ValueError):
        store.add_mark("../etc", "ok", "", "runA")


def test_page_without_label_has_no_gt_but_diff_against_base(store):
    d = store.page_detail("lop01_bai01_0001", "runA", "runA")
    assert d["gt"] is None and d["split"] == "chưa nhãn" and d["diff"]["ref"] == "cũ"
    lst = store.page_list("runA", "")
    assert [p["id"] for p in lst] == ["lop01_bai01_0001", "lop01_bai01_0002"] and lst[0]["cer_new"] is None
