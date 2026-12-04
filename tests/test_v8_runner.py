import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_pipeline_v8 as rp8  # noqa: E402
from src.pipeline_logger import Stage2FlagsTrace  # noqa: E402


def test_deleted_spans_stay_with_their_cell():
    raw = "Câu 1: a <del>b</del> c\nCâu 2: d\nCâu 3: <del>e</del> f"
    assert rp8.per_cell_deleted(raw, ["1", "2", "3"]) == [["b"], [], ["e"]]


def test_deleted_spans_when_postprocess_dropped_a_cell():
    raw = "Câu 1: a\nCâu 2: <del>x</del> y\nCâu 3: z"
    assert rp8.per_cell_deleted(raw, ["2", "3"]) == [["x"], []]


def test_pass2_maps_by_region_number_not_order():
    out = rp8.parse_pass2("Câu 3: ba\nCâu 1: <del>xoá</del> một", [0, 2])
    assert out == {2: ("ba", []), 0: ("một", ["xoá"])}


def test_pass2_falls_back_to_order_and_blank():
    out = rp8.parse_pass2("Câu ?: [BLANK]\nCâu ?: hai", [1, 4])
    assert out == {1: ("", []), 4: ("hai", [])}


def test_length_flag_uses_flag_cell():
    class Reg:  # đúng API của CrossoutAwareLengthRegressor (không có .flag)
        def flag_cell(self, ink_px, ink_ratio, prob, span, n):
            return 3.0, "ngan" if n < 5 else ""

    s2 = Stage2FlagsTrace(ink_pixels=500, ink_ratio=0.05, crossout_prob=0.1)
    assert rp8.cell_length_flag(s2, 2, Reg(), None) == "ngan"
    assert rp8.cell_length_flag(Stage2FlagsTrace(), 2, Reg(), None) == ""


def test_trim_repetition_collapses_loop_only():
    import run_pipeline_1026 as rp1026
    loop = "Câu 1: $x = 1$ " + "và $y = 2$ " * 40
    out, n = rp1026.trim_repetition(loop)
    assert n == 1 and out.count("và $y = 2$") == 1
    assert rp1026.trim_repetition("Câu 1: 2.\nCâu 2: 12.")[1] == 0


def test_leaked_struck_needs_cer_gain():
    from inspect_v8_trace import leaked_struck
    struck = ["a. r_P bằng một phần năm"]
    # chép dòng gạch vào trước phần viết lại → lọt
    assert leaked_struck("b. kết quả đúng", struck, "a. r_P bang mot phan nam b. kết quả đúng") == struck
    # học sinh gạch rồi viết lại gần y hệt; model chỉ chép bản viết lại → không lọt
    assert leaked_struck("a. r_P bằng một phần năm", struck, "a. r_P bằng một phần năm") == []


def test_synth_crossout_mask_and_lines():
    import numpy as np
    from make_synth_crossout import ink_region, long_runs, text_lines
    g = np.full((120, 1000), 255, np.uint8)
    g[:, 150] = 0                     # vạch dọc cột nhãn
    g[60, 160:990:3] = 0              # dòng kẻ chấm
    g[20:40, 200:400:6] = 0           # dòng chữ 1 (nét dọc ngắn, như chữ viết)
    g[80:100, 200:600:6] = 0          # dòng chữ 2
    assert long_runs(np.array([[0, 1, 1, 1, 0, 1]], bool), 3).tolist() == [[False, True, True, True, False, False]]
    m, x0, _ = ink_region(g)
    assert x0 > 150 and not m[60].any()            # bỏ cột nhãn và dòng kẻ chấm
    assert [(a, b) for a, b, _, _ in text_lines(m)] == [(20, 40), (80, 100)]


def test_target_tag_whole_cell_strike():
    from build_ft_dataset import target_text
    page = {"cau": [{"so_cau": "1", "noi_dung": "", "gach_xoa": ["x = 2"]}, {"so_cau": "2", "noi_dung": "ok"}]}
    assert target_text(page, del_mode="tag") == "Câu 1: <del>x = 2</del>\nCâu 2: ok"
