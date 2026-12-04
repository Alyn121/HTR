import json

from scripts import score_run1453 as sc


def page(*cells):
    return {"cau": [{"so_cau": s, "noi_dung": t, **({"vung": v} if v else {})} for s, t, v in cells]}


def test_cer_norm_ignores_dollar_latex_style_and_struck_text():
    p = page(("1", "tổng 1+1=2 và $\\frac{1}{2}$", None))
    pred = "Câu 1: tổng $1 + 1 = 2$ \\del{xoá rồi} và $\\dfrac{1}{2}$"
    r = sc.score({"a": p}, {"a": pred})
    assert r["cer_norm"] == 0 and r["math_cer"] > 0


def test_cer_norm_still_counts_real_misreads():
    p = page(("1", "$x_{1} = 3$ đúng", None))
    assert sc.score({"a": p}, {"a": "Câu 1: $x_1 = 8$ đúng"})["cer_norm"] > 0


def test_identical_prediction_scores_zero():
    p = page(("1", "x = 2", None), ("2", "abc", None))
    r = sc.score({"a": p}, {"a": "Câu 1: x = 2\nCâu 2: abc"})
    assert r["pages"] == 1 and r["whole_page"] == 0 and r["semantic"] == 0 and r["omitted"] == 0


def test_wrong_text_scores_positive_and_omitted_counted():
    p = page(("1", "abcdef", None), ("2", "xyz", None))
    r = sc.score({"a": p}, {"a": "Câu 1: abcxef"})            # ô 1 sai 1 ký tự, ô 2 bị bỏ sót
    assert r["whole_page"] > 0 and r["omitted"] == 1


def test_out_of_frame_cell_excluded_from_in_frame_score():
    p = page(("1", "abc", None), (None, "ngoài khung", "ngoai_khung"))
    pred = "Câu 1: abc"
    assert sc.score({"a": p}, {"a": pred})["semantic"] > 0           # ô ngoài khung bị tính là thiếu
    assert sc.score({"a": p}, {"a": pred})["semantic_khung"] == 0     # bỏ ô ngoài khung thì khớp hoàn toàn
    assert len(sc.in_frame(p)["cau"]) == 1


def test_margin_text_written_into_previous_cell_is_not_penalised_under_flex():
    # pipeline --merge-margin ghép chữ lề vào câu trên; nhãn tách thành `Câu ?` riêng
    p = page(("1", "abc", None), (None, "ngoài khung", "ngoai_khung"))
    merged_pred, split_pred = "Câu 1: abc\nngoài khung", "Câu 1: abc\nCâu ?: ngoài khung"
    assert sc.score({"a": p}, {"a": merged_pred})["semantic"] == 0                     # flex (mặc định)
    assert sc.score({"a": p}, {"a": split_pred})["semantic"] == 0                      # ghi riêng cũng không bị phạt
    assert sc.score({"a": p}, {"a": merged_pred}, margin="split")["semantic"] > 0      # cách chấm cũ phạt oan
    assert sc.score({"a": p}, {"a": split_pred}, margin="merge")["semantic"] > 0


def test_load_predictions_last_ok_wins_and_errors_ignored(tmp_path):
    rows = [{"sample_id": "a", "prediction": "old", "error": None},
            {"sample_id": "a", "prediction": "new", "error": None},
            {"sample_id": "a", "prediction": "", "error": "HTTP_429"},
            {"sample_id": "b", "prediction": "", "error": "HTTP_503"}]
    f = tmp_path / "predictions.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n{dòng ghi dở", encoding="utf-8")
    assert sc.load_predictions(f) == {"a": "new"}


def test_split_text_and_math():
    text, math = sc.split_text_math("Ta có $x_1 = 2$ và $y$ nên")
    assert "x_1" not in text and "ta có" in text.lower()
    assert "x_1" in math and "y" in math


def test_text_math_columns_separate_errors():
    p = page(("1", "Ta có $x = 2$", None))
    r = sc.score({"a": p}, {"a": "Câu 1: Ta có $x = 3$"})       # chỉ sai trong công thức
    assert r["text_cer"] == 0 and r["math_cer"] > 0
    r = sc.score({"a": p}, {"a": "Câu 1: Ta cò $x = 2$"})       # chỉ sai phần chữ
    assert r["text_cer"] > 0 and r["math_cer"] == 0


def test_score_only_counts_common_pages():
    p = page(("1", "abc", None))
    r = sc.score({"a": p, "b": p}, {"a": "Câu 1: abc", "b": "Câu 1: abc"}, ids=["a"])
    assert r["pages"] == 1
