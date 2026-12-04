import copy
import json

import pytest

from scripts import apply_adjudication as aa
from scripts.build_adjudication_page import build_page, split_entries
from scripts.evaluate_gt_v2 import uncertainty_segments


def E(sid, cell, gt, blind, reason="outside_span"):
    return {"sample_id": sid, "cell": cell, "gt": gt, "blind": blind, "reason": reason}


def test_page_excludes_semantic_equal_and_has_no_urls(tmp_path):
    entries = [E("p1", 0, "ảnh.", "ảnh"),            # semantic-equal -> auto keep_gt
               E("p1", 1, "thẻ nhớ", "thể nhớ"),
               E("p2", 0, "127", "121 <b>")]
    queue = [{"sample_id": "p1", "cell": 1, "crop_path": "x/c.jpg", "page_path": "x/p.png"}]
    cards, auto = split_entries(entries)
    assert len(cards) == 2 and [a["cell"] for a in auto] == [0]
    out = tmp_path / "d" / "adj.html"
    out.parent.mkdir()
    assert build_page(entries, queue, out, root=tmp_path) == (2, 1)
    page = out.read_text(encoding="utf-8")
    assert page.count('<section class="card"') == 2
    assert "http" not in page
    assert "../x/c.jpg" in page and "&lt;b&gt;" in page
    tmpl = json.loads((tmp_path / "d" / "adjudication_decisions_template.json").read_text(encoding="utf-8"))
    assert {"sample_id": "p1", "cell": 0} .items() <= tmpl[0].items() and tmpl[0]["decision"] == "keep_gt"
    assert [t["decision"] for t in tmpl[1:]] == ["", ""]


def pages():
    return [{"file": "lop/p1.png", "cau": [
        {"so_cau": "1", "noi_dung": "alpha beta gamma", "khong_chac": [], "ghi_chu": ""},
        {"so_cau": "2", "noi_dung": "một hai ba", "khong_chac": [], "ghi_chu": ""},
        {"so_cau": "3", "noi_dung": "x y x", "khong_chac": [], "ghi_chu": ""}],
        "_gt_revision": {"review_states": ["confirmed"] * 3}}]


def run(decisions):
    src = pages()
    snap = copy.deepcopy(src)
    new, log = aa.apply_adjudication(src, decisions)
    assert src == snap  # input untouched
    return new[0], log


def D(cell, decision, **kw):
    return dict(sample_id="p1", cell=cell, decision=decision, **kw)


def test_keep_gt_no_change():
    p, log = run([D(0, "keep_gt")])
    assert p == pages()[0] and log["counts"] == {"keep_gt": 1}


def test_use_blind_first_reading_and_alternative():
    p, _ = run([D(0, "use_blind", blind="alpha [?bêta|beta|bita] gamma")])
    c = p["cau"][0]
    assert c["noi_dung"] == "alpha bêta gamma"
    assert c["khong_chac"] == [{"doan": "bêta", "phuong_an_khac": ["beta", "bita"],
                                "ly_do": "đọc mù lần 2: bêta | beta | bita",
                                "nguon_phuong_an": {"beta": "blind_read_2", "bita": "blind_read_2"}}]
    assert p["_gt_revision"]["review_states"][0] == "corrected"


def test_use_blind_malformed_refused():
    p, log = run([D(0, "use_blind", blind="alpha [?bêta|")])
    assert p["cau"][0]["noi_dung"] == "alpha beta gamma" and log["refused"] == ["p1/0"]


def test_both_span_entry():
    p, _ = run([D(1, "both", blind="một bốn ba")])
    c = p["cau"][1]
    assert c["noi_dung"] == "một hai ba"
    assert [(k["doan"], k["phuong_an_khac"]) for k in c["khong_chac"]] == [("hai", ["bốn"])]
    assert "ảnh mơ hồ" in c["ghi_chu"] and "phuong_an_ca_o" not in c
    assert p["_gt_revision"]["review_states"][1] == "ambiguous"


def located(cell):
    segs, stats = uncertainty_segments(cell)
    return segs, stats


def test_both_nonunique_span_gets_lan_xuat_hien():
    p, _ = run([D(2, "both", blind="z y x")])
    c = p["cau"][2]
    assert c["khong_chac"][0]["lan_xuat_hien"] == 1 and "phuong_an_ca_o" not in c
    segs, stats = located(c)
    assert stats["branch_spans"] == 1 and "non_unique_span_kept_canonical" not in stats
    assert segs[0] == ["x", "z"]
    p, _ = run([D(2, "both", blind="x y z")])
    assert p["cau"][2]["khong_chac"][0]["lan_xuat_hien"] == 2
    segs, stats = located(p["cau"][2])
    assert stats["branch_spans"] == 1 and segs[0] == ["x y "] and segs[1] == ["x", "z"]


def test_both_deletion_and_insertion_are_widened():
    p, _ = run([D(1, "both", blind="một ba")])  # deletes "hai"
    k = p["cau"][1]["khong_chac"]
    assert [(x["doan"], x["phuong_an_khac"]) for x in k] == [("một hai", ["một"])]
    assert located(p["cau"][1])[1]["branch_spans"] == 1
    p, _ = run([D(1, "both", blind="một hai ba bốn")])  # inserts "bốn" at the end -> left neighbour
    k = p["cau"][1]["khong_chac"]
    assert [(x["doan"], x["phuong_an_khac"]) for x in k] == [("ba", ["ba bốn"])]
    assert located(p["cau"][1])[1]["branch_spans"] == 1
    src = pages()
    src[0]["cau"][1]["noi_dung"] = "hai ba"
    new, _ = aa.apply_adjudication(src, [D(1, "both", blind="một hai ba")])  # insert at start -> right neighbour
    k = new[0]["cau"][1]["khong_chac"]
    assert [(x["doan"], x["phuong_an_khac"]) for x in k] == [("hai", ["một hai"])]
    assert located(new[0]["cau"][1])[1]["branch_spans"] == 1


def test_both_whole_cell_fallback_only_when_widening_collides():
    src = pages()
    src[0]["cau"][1]["noi_dung"] = "a b"
    new, _ = aa.apply_adjudication(src, [D(1, "both", blind="x a y b z")])
    c = new[0]["cau"][1]
    assert c["phuong_an_ca_o"] == ["x a y b z"] and c["khong_chac"] == []


@pytest.mark.parametrize("blind", [r"$r \in [0,1]$ alpha", "[-1 ; 1] alpha", r"$[0,+\infty)$ |x| alpha"])
def test_use_blind_keeps_literal_brackets(blind):
    p, log = run([D(0, "use_blind", blind=blind)])
    assert p["cau"][0]["noi_dung"] == blind and log["refused"] == []


def test_use_blind_bracket_group_with_bar_still_refused():
    p, log = run([D(0, "use_blind", blind="alpha [b|y]")])
    assert p["cau"][0]["noi_dung"] == "alpha beta gamma" and log["refused"] == ["p1/0"]


def test_use_blind_and_edit_drop_stale_spans():
    src = pages()
    src[0]["cau"][0]["khong_chac"] = [
        {"doan": "alpha", "phuong_an_khac": ["a"]},
        {"doan": "gamma", "phuong_an_khac": ["g"]},
        {"doan": "alpha", "lan_xuat_hien": 2, "phuong_an_khac": ["a"]}]
    snap = copy.deepcopy(src)
    new, log = aa.apply_adjudication(src, [D(0, "use_blind", blind="alpha delta")])
    assert src == snap
    assert [k["doan"] for k in new[0]["cau"][0]["khong_chac"]] == ["alpha"]
    assert sorted(d["entry"]["doan"] for d in log["dropped_khong_chac"]) == ["alpha", "gamma"]
    assert log["dropped_khong_chac"][0]["sample_id"] == "p1" and log["dropped_khong_chac"][0]["cell"] == 0
    new, log = aa.apply_adjudication(src, [D(0, "edit", text="delta")])
    assert new[0]["cau"][0]["khong_chac"] == [] and len(log["dropped_khong_chac"]) == 3


def test_edit_empty_or_identical_refused():
    p, log = run([D(0, "edit", text="alpha beta gamma"), D(1, "edit", text="  ")])
    assert p == pages()[0] and sorted(log["refused"]) == ["p1/0", "p1/1"]


def test_page_blob_escapes_every_lt(tmp_path):
    out = tmp_path / "adj.html"
    build_page([E("p1", 0, "<!--<script> a", "b")], [], out, root=tmp_path)
    page = out.read_text(encoding="utf-8")
    assert page.count("<script") == 2 and "<!--" not in page.split('type="application/json">')[1].split("</script>")[0]


def test_edit_and_skip_and_undecided():
    p, log = run([D(0, "edit", text="alpha delta"), D(1, "skip"), D(2, "")])
    c = p["cau"][0]
    assert c["noi_dung"] == "alpha delta" and "phân xử thủ công" in c["ghi_chu"]
    assert p["_gt_revision"]["review_states"] == ["corrected", "confirmed", "confirmed"]
    assert log["skipped"] == ["p1/1"] and log["undecided"] == ["p1/2"]


def test_frozen_path_refused(tmp_path):
    gt, dec = tmp_path / "gt.jsonl", tmp_path / "d.json"
    gt.write_text(json.dumps(pages()[0]) + "\n", encoding="utf-8")
    dec.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit):
        aa.main([str(gt), str(dec), str(aa.FROZEN / "out.jsonl")])
    aa.main([str(gt), str(dec), str(tmp_path / "out.jsonl")])
    assert (tmp_path / "out.jsonl.adjudication_log.json").exists()


def _with_spans(text, spans):
    src = pages()
    src[0]["cau"][1]["noi_dung"] = text
    src[0]["cau"][1]["khong_chac"] = [{"doan": d, "phuong_an_khac": list(a), "ly_do": r} for d, a, r in spans]
    return src


def test_both_overlapping_existing_span_is_merged():
    src = _with_spans("do equalization cục bộ có thể", [("equalization cục bộ có", ["equalization cục bộ"], "cũ")])
    new, log = aa.apply_adjudication(src, [D(1, "both", blind="do equalization cục bộ. có thể")])
    c = new[0]["cau"][1]
    assert len(c["khong_chac"]) == 1
    k = c["khong_chac"][0]
    assert k["doan"] == "equalization cục bộ có" and k["ly_do"] == "cũ"
    assert k["phuong_an_khac"] == ["equalization cục bộ", "equalization cục bộ. có"]
    assert k["nguon_phuong_an"] == {"equalization cục bộ. có": "blind_read_2"}
    segs, stats = located(c)
    assert stats["branch_spans"] == 1 and stats.get("overlapping_spans_kept_canonical", 0) == 0
    assert sorted(segs[1]) == sorted(["equalization cục bộ", "equalization cục bộ. có", "equalization cục bộ có"])


def test_both_overlapping_two_existing_spans_merges_into_one():
    src = _with_spans("a b c d", [("a b", ["a"], "r1"), ("c d", ["c"], "r2")])
    new, _ = aa.apply_adjudication(src, [D(1, "both", blind="a x y d")])
    ks = new[0]["cau"][1]["khong_chac"]
    assert len(ks) == 1 and ks[0]["doan"] == "a b c d" and ks[0]["ly_do"] == "r1; r2"
    assert ks[0]["phuong_an_khac"] == ["a c d", "a b c", "a x y d"]
    segs, stats = located(new[0]["cau"][1])
    assert stats["branch_spans"] == 1 and stats.get("overlapping_spans_kept_canonical", 0) == 0


def test_both_unreadable_alternative_skipped():
    p, log = run([D(0, "both", blind="alpha [không đọc được] gamma")])
    assert p["cau"][0] == pages()[0]["cau"][0] and log["refused"] == ["p1/0"]
    assert log["unreadable_only_skipped"][0]["alternatives"] == ["[không đọc được]"]
