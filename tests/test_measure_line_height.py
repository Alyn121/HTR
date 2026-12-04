import numpy as np

from scripts.measure_line_height import gemma4_target, heights_and_pitches, line_bands


def test_gemma4_target_upscales_cell_and_keeps_page():
    # ô cắt 2141x218 → phóng ~2,2 lần, cạnh chia hết 48, không vượt 1120 token
    w, h = gemma4_target(2141, 218)
    assert (w, h) == (4992, 480) and (w // 48) * (h // 48) <= 1120
    w, h = gemma4_target(2141, 1194)
    assert h % 48 == 0 and (w // 48) * (h // 48) <= 1120 and abs(h - 1194) < 60


def test_line_bands_ignores_ruling_and_finds_lines():
    g = np.full((300, 400), 255, np.uint8)
    g[0:3, :] = 0                       # đường kẻ bảng
    g[40:70, 50:180] = 0                # dòng 1: 30px (mực < 50% bề rộng, không bị coi là đường kẻ)
    g[70:80, 60:64] = 0                 # đuôi chữ mảnh: không tính vào lõi
    g[120:165, 60:190] = 0              # dòng 2: 45px
    g[:, 395:398] = 0                   # vạch dọc
    bands = line_bands(g)
    assert bands == [(40, 69), (120, 164)]
    hs, ps = heights_and_pitches(bands)
    assert hs == [30, 45] and ps == [87.5]
