import numpy as np
from PIL import Image

from src.cell_flags import _line_open, crossout_features, fit_length, length_flag


def _cell(strike=False):
    a = np.full((120, 600), 250, np.uint8)
    for x0 in range(60, 420, 30):  # các "chữ" ngắn
        a[50:75, x0:x0 + 4] = 20
        a[50:53, x0:x0 + 18] = 20
    if strike:
        a[62:65, 50:300] = 20  # nét gạch ngang qua chữ (< 60% bề rộng, không bị coi là dòng kẻ in sẵn)
    return Image.fromarray(a)


def test_line_open_keeps_long_stroke_only():
    m = np.zeros((20, 200), bool)
    m[5, 10:150] = True
    m[12, 10:20] = True
    o = _line_open(m, 0, 1, 64)
    assert o[5, 10:150].all() and not o[12].any()


def test_strike_through_raises_long_horizontal_features():
    plain, struck = crossout_features(_cell()), crossout_features(_cell(True))
    assert struck[[2, 4, 6]].min() > plain[[2, 4, 6]].max()  # log số pixel nét ngang dài 16/32/64
    assert struck[19] > plain[19]  # nét ngang có chữ cả trên lẫn dưới


def test_length_flag_directions():
    ink = np.array([100, 200, 400, 800, 1600] * 20)
    lm = fit_length(ink, ink // 20)
    assert length_flag(lm, 800, 40) == ""
    assert length_flag(lm, 800, 0) == "ngan"
    assert length_flag(lm, 800, 2000) == "dai"


def test_v2_and_dl_features_match_precomputed_gray():
    from src.cell_flags_v2 import extract_cell_features_v2
    from src.dl_models_v8 import extract_dl_cell_features

    blank = Image.fromarray(np.full((120, 600), 250, np.uint8))
    for img in (_cell(False), _cell(True), blank):
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        f_a, info_a = extract_cell_features_v2(img)
        f_b, info_b = extract_cell_features_v2(img, gray=gray)
        assert np.array_equal(f_a, f_b)
        assert info_a == info_b

        dl_f, dl_info = extract_dl_cell_features(img)
        assert dl_f.shape == (65,) and dl_f.dtype == np.float32 and np.isfinite(dl_f).all()
        assert np.array_equal(dl_f[:29], f_a)
        assert dl_info == info_a
