"""Tín hiệu ảnh cấp ô cho hai cờ RÀ SOÁT — chỉ gắn cờ để chạy lại / người duyệt, không sửa hay bỏ nội dung OCR.

  - crossout_features: nét thẳng dài (ngang, chéo) đè lên chữ + vùng tô kín → đặc trưng cho bộ phân loại ô có gạch xóa.
  - length_flag: số ký tự OCR lệch xa so với lượng mực trong ô → nghi bỏ sót (quá ngắn) hoặc bịa thêm (quá dài).

Chỉ dùng numpy + PIL (môi trường không có torch/opencv). Ảnh vào là crop ô của data/baigiai_dl_v1.
"""
from __future__ import annotations

import math

import numpy as np

DIRS = ((0, 1), (1, 1), (1, -1))  # ngang, chéo xuống, chéo lên
LENGTHS = (16, 32, 64)  # pixel ở nửa độ phân giải, lũy thừa 2 để co/giãn bằng nhân đôi


def ink_from_gray(gray: np.ndarray) -> np.ndarray:
    """Mask mực ở nửa độ phân giải từ mảng xám float32 (cắt lề, bỏ dòng kẻ in sẵn)."""
    m = min(12, gray.shape[0] // 10)
    a = gray[m:gray.shape[0] - m, 12:gray.shape[1] - 12]
    bg = float(np.percentile(a, 85))
    k = a < min(235, bg - 30)
    k[k.mean(axis=1) > .6] = False
    h, w = k.shape[0] // 2 * 2, k.shape[1] // 2 * 2
    return k[:h, :w].reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))


def ink(image) -> np.ndarray:
    """Mask mực ở nửa độ phân giải. Cắt lề như prepare_dl_cells để bỏ viền bảng; bỏ hàng gần như kín mực (dòng kẻ in sẵn)."""
    return ink_from_gray(np.asarray(image.convert("L"), dtype=np.float32))


def _shift(m, dy, dx):
    """out[y, x] = m[y - dy, x - dx], ngoài biên là False."""
    out = np.zeros_like(m)
    h, w = m.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = m[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _line_open(m, dy, dx, n):
    """Mở hình thái bằng đoạn thẳng dài n theo hướng (dy, dx): giữ pixel thuộc nét thẳng dài >= n."""
    e, s = m, 1
    while s < n:  # co: e_2s = e_s & e_s dời s bước
        e, s = e & _shift(e, -s * dy, -s * dx), s * 2
    o, s = e, 1
    while s < n:  # giãn lại cùng độ dài
        o, s = o | _shift(o, s * dy, s * dx), s * 2
    return o


_SAVED_OPEN_MASKS = {(0, 1, 32), (1, 1, 16), (1, -1, 16)}


def _crossout_features_from_ink(m: np.ndarray) -> tuple[np.ndarray, dict[tuple[int, int, int], np.ndarray]]:
    """Tính 25 đặc trưng gạch xóa từ mask mực `m` và giữ lại 3 mask mở hình thái hay dùng lại ở v2."""
    n = max(int(m.sum()), 1)
    # nét tay hơi lượn: làm dày 1 pixel để đoạn thẳng không bị đứt
    t = m | _shift(m, 1, 0) | _shift(m, -1, 0) | _shift(m, 0, 1) | _shift(m, 0, -1)
    f = [m.mean()]
    masks: dict[tuple[int, int, int], np.ndarray] = {}
    for dy, dx in DIRS:
        for L in LENGTHS:
            opened = _line_open(t, dy, dx, L) & m
            if (dy, dx, L) in _SAVED_OPEN_MASKS:
                masks[(dy, dx, L)] = opened
            c = int(opened.sum())
            f += [c / n, math.log1p(c)]
    # nét ngang dài có mực cả phía trên lẫn phía dưới = gạch ngang qua chữ (gạch phân số cũng vậy — để model cân)
    long_h = masks[(0, 1, 32)]
    above, below = np.zeros_like(m), np.zeros_like(m)
    for k in range(3, 7):
        above, below = above | _shift(m, k, 0), below | _shift(m, -k, 0)
    through = int((long_h & above & below).sum())
    f += [through / n, math.log1p(through)]
    # vùng tô kín (gạch xóa kiểu bôi đen): mật độ mực trong cửa sổ 8x8
    c = np.pad(m.astype(np.float32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    d = (c[8:, 8:] - c[:-8, 8:] - c[8:, :-8] + c[:-8, :-8])[::4, ::4] / 64
    f += [d.max(initial=0), float(np.percentile(d, 99)) if d.size else 0.0,
          math.log1p((d > .5).sum()), math.log1p((d > .7).sum())]
    return np.asarray(f, dtype=np.float32), masks


def crossout_features(image) -> np.ndarray:
    return _crossout_features_from_ink(ink(image))[0]


def fit_logreg(x, y, epochs=3000, lr=.1, l2=1e-3):
    """Hồi quy logistic có cân bằng lớp. Trả dict để lưu/áp lại."""
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    z = (x - mean) / scale
    w, b = np.zeros(z.shape[1]), 0.0
    sw = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max((y == 0).sum(), 1)))
    for _ in range(epochs):
        g = sw * (1 / (1 + np.exp(-(z @ w + b))) - y) / len(y)
        w -= lr * (z.T @ g + l2 * w)
        b -= lr * g.sum()
    return {"mean": mean, "scale": scale, "w": w, "b": b}


def predict_logreg(model, x):
    return 1 / (1 + np.exp(-(((x - model["mean"]) / model["scale"]) @ model["w"] + model["b"])))


def fit_length(ink_px, chars, q=(.02, .98)):
    """log1p(ký tự) ≈ a + b·log1p(mực); dải chấp nhận = phân vị phần dư trên dữ liệu huấn luyện."""
    x, y = np.log1p(ink_px), np.log1p(chars)
    b, a = np.polyfit(x, y, 1)
    r = y - (a + b * x)
    return {"a": float(a), "b": float(b), "lo": float(np.quantile(r, q[0])), "hi": float(np.quantile(r, q[1]))}


def length_flag(model, ink_px, n_chars) -> str:
    """'ngan' = OCR ngắn bất thường so với mực (nghi bỏ sót); 'dai' = dài bất thường (nghi bịa); '' = bình thường."""
    r = math.log1p(n_chars) - (model["a"] + model["b"] * math.log1p(ink_px))
    return "ngan" if r < model["lo"] else "dai" if r > model["hi"] else ""
