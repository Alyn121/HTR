import copy
import json

import pytest

from scripts.build_blind_review_queue import build_queue
from scripts import merge_blind_reads as mbr
from scripts.merge_blind_reads import merge_blind_reads

RUNS = ["m1", "m2", "m3"]


def gt_page(sid, cells, states):
    return {"file": f"{sid}.png", "cau": cells, "_gt_revision": {"review_states": states}}


def cell(text, spans=()):
    return {"noi_dung": text, "khong_chac": [{"doan": s, "phuong_an_khac": ["x"]} for s in spans]}


def fixture():
    pages = [
        gt_page("p1", [cell("lấy mẫu trình ảnh", ["trình"]), cell("abc"), cell("zzz", ["zzz"])],
                ["ambiguous", "confirmed", "ambiguous"]),
        gt_page("p2", [cell("hello world", ["world"])], ["ambiguous"]),
    ]
    # p1/0: 2 of 3 models miss "trình" -> queued; p1/2: only 1 differs -> not queued
    preds = {
        "m1": {"p1": {0: "lấy mẫu trành ảnh", 1: "zzz", 2: "zzz"}, "p2": {0: "hello world"}},
        "m2": {"p1": {0: "lấy mẫu chinh ảnh", 1: "zzz", 2: "q"}, "p2": {0: "hello world"}},
        "m3": {"p1": {0: "lấy mẫu trình ảnh", 1: "zzz", 2: "zzz"}, "p2": {0: "hello world"}},
    }
    return pages, preds


def test_queue_hides_text_and_selects():
    pages, preds = fixture()
    unusable = {("p2", 0)}
    crops = {("p1", 0): "images/p1_c1.jpg"}
    q = build_queue(pages, unusable, preds, crops, "pg")
    assert all(set(i) == {"sample_id", "cell", "crop_path", "page_path"} for i in q)
    assert [(i["sample_id"], i["cell"]) for i in q] == [("p1", 0), ("p2", 0)]
    assert q[0]["crop_path"] == "images/p1_c1.jpg" and q[1]["crop_path"] is None
    assert q[0]["page_path"] == "pg/p1.png"


def test_missing_predictions_do_not_vote():
    pages, preds = fixture()
    for r in ("m1", "m2"):
        preds[r]["p1"].pop(0)
    assert build_queue(pages, set(), preds, {}, "pg") == []


def test_merge_adds_alternative_only_inside_uncertain_span():
    page = {"cau": [{"noi_dung": "lấy mẫu trình ảnh",
                     "khong_chac": [{"doan": "trình", "phuong_an_khac": []}]}]}
    orig = copy.deepcopy(page)
    new, rep = merge_blind_reads(page, {0: "lấy mẫu trành ảnh"})
    assert page == orig
    ann = new["cau"][0]["khong_chac"][0]
    assert ann["phuong_an_khac"] == ["trành"]
    assert ann["nguon_phuong_an"] == {"trành": "blind_read_2"}
    assert not rep["can_phan_xu"]
    new, rep = merge_blind_reads(page, {0: "lấy mẩu trình ảnh"})
    assert rep["can_phan_xu"] and new == page


def test_merge_outside_diff_blocks_whole_cell_and_dedupes():
    page = {"cau": [{"noi_dung": "a trình b",
                     "khong_chac": [{"doan": "trình", "phuong_an_khac": ["trành"]}]}]}
    new, rep = merge_blind_reads(page, {0: "a trành b"})
    assert new == page and not rep["can_phan_xu"]  # already present, no tag
    new, rep = merge_blind_reads(page, {0: "c trình d"})
    assert new == page and rep["can_phan_xu"][0] == {"cell": 0, "gt": "a trình b", "blind": "c trình d",
                                     "reason": "outside_span"}


def test_merge_multiword_span_gives_full_replacement_and_ignores_identical():
    page = {"cau": [{"noi_dung": "đi tới Hà Nội",
                     "khong_chac": [{"doan": "tới Hà", "phuong_an_khac": []}]}]}
    new, rep = merge_blind_reads(page, {0: "đi tới Hồ Nội"})
    assert new["cau"][0]["khong_chac"][0]["phuong_an_khac"] == ["tới Hồ"]
    new, rep = merge_blind_reads(page, {0: "đi tới Hà Nam"})
    assert new == page and rep["can_phan_xu"]
    new, rep = merge_blind_reads(page, {0: "ĐI tới hà nội"})  # case/space only
    assert new == page and not rep["can_phan_xu"]


def one(text, doan):
    return {"cau": [{"noi_dung": text, "khong_chac": [{"doan": doan, "phuong_an_khac": []}]}]}


def test_bracket_group_inside_span_merges_clean_reading():
    page = one("lấy mẫu trình ảnh", "trình")
    new, rep = merge_blind_reads(page, {0: "lấy mẫu [?trình|trành] ảnh"})
    assert new["cau"][0]["khong_chac"][0]["phuong_an_khac"] == ["trành"]
    assert not rep["can_phan_xu"] and "[?" not in json.dumps(new, ensure_ascii=False) and "|" not in json.dumps(new)
    page = one("đi tới Hà Nội", "tới Hà")
    new, _ = merge_blind_reads(page, {0: "đi [?tới Hà|tối Hồ] Nội"})
    assert new["cau"][0]["khong_chac"][0]["phuong_an_khac"] == ["tối Hồ"]


def test_bracket_group_outside_span_goes_to_adjudication():
    page = one("lấy mẫu trình ảnh", "trình")
    new, rep = merge_blind_reads(page, {0: "lấy [?mẫu|mẩu] trình ảnh"})
    assert new == page and rep["can_phan_xu"][0]["reason"] == "outside_span"


def test_one_bad_variant_blocks_all_variants():
    page = one("a trình b", "trình")
    new, rep = merge_blind_reads(page, {0: "[?a|c] [?trình|trành] b"})
    assert new == page and rep["can_phan_xu"]


def test_malformed_uncertainty():
    page = one("lấy mẫu trình ảnh", "trình")
    for bad in ("lấy mẫu [?trình ảnh", "lấy mẫu [?trình|] ảnh", "lấy mẫu [?|] ảnh"):
        new, rep = merge_blind_reads(page, {0: bad})
        assert new == page and rep["can_phan_xu"][0]["reason"] == "malformed_uncertainty"


def test_empty_alternative_goes_to_adjudication():
    page = one("a b c d", "b c")
    new, rep = merge_blind_reads(page, {0: "a d"})
    assert new == page and rep["can_phan_xu"][0]["reason"] == "empty_alternative"
    page = one("trình", "trình")
    new, rep = merge_blind_reads(page, {0: ""})
    assert new == page and rep["can_phan_xu"][0]["reason"] == "empty_alternative"


def test_too_many_variants():
    page = one("a", "a")
    new, rep = merge_blind_reads(page, {0: " ".join(["[?a|b]"] * 5)})
    assert new == page and rep["can_phan_xu"][0]["reason"] == "too_many_variants"


def test_cli_refuses_frozen_output(tmp_path):
    with pytest.raises(SystemExit) as e:
        mbr.main([str(tmp_path / "gt.jsonl"), str(tmp_path),
                  str(mbr.FROZEN / "release" / "x.jsonl")])
    assert "refusing" in str(e.value)


def test_leftover_bracket_or_pipe_is_malformed_not_literal_alternative():
    page = one("lấy mẫu trình ảnh", "trình")
    for bad in ("lấy mẫu [b|y] ảnh", "lấy mẫu a|b ảnh", "lấy mẫu b] ảnh", "lấy mẫu [?a|b] x|y"):
        new, rep = merge_blind_reads(page, {0: bad})
        assert new == page and rep["added"] == [], bad
        assert rep["can_phan_xu"][0]["reason"] == "malformed_uncertainty", bad
