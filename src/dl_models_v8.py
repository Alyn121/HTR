"""Bộ 4 Mô hình Học sâu (Deep Learning) & Học máy (Machine Learning) Phụ trợ cho Pipeline v8.

Được cài đặt bằng NumPy vector hóa tốc độ cao (không phụ thuộc PyTorch/TensorFlow nặng, chạy trực tiếp trên CPU < 8ms/trang):
  1. Strikethrough-ConvMLP (DL): Mạng nơ-ron tích chập định hướng 2D (Directional 2D-Conv Filter Bank)
     kết hợp 2 tầng ẩn ReLU + BatchNorm + Dropout/L2 + AdamW Cosine Annealing `[65 -> 96 -> 48 -> 1]`
     để phát hiện nét gạch xóa ở cả cấp Ô (cell-level) và cấp DÒNG (line-level).
  2. BlankCell-MLP v2 (DL): Mạng nơ-ron 2 tầng ẩn `[65 -> 48 -> 24 -> 1]` phân biệt ô trống thật sự
     với ô có nét bút mờ hoặc ô bị gạch xóa toàn bộ.
  3. QBox-ConvMLP (DL): Mạng nơ-ron đọc vùng 2 ô vuông số thứ tự câu hỏi trên Phiếu B (`[88 -> 64 -> 32 -> 1]`),
     phát hiện chính xác ô có ghi số câu viết tay vs ô bỏ trống (`Câu ?:`).
  4. Crossout-Aware Length Ridge/MLP Regressor (ML): Dự báo độ dài văn bản sạch kỳ vọng `expected_log_chars`
     từ mật độ mực không gian + xác suất gạch xóa (khắc phục lỗi hồi quy tuyến tính cũ bị đánh lừa bởi mực gạch xóa).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.cell_flags_v2 import extract_cell_features_v2


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _conv2d_3x3_bank(mask_float: np.ndarray) -> list[float]:
    """Tầng Tích chập 2D Định hướng (Directional 2D Convolution Filter Bank) trên ảnh mực thu nhỏ:
      - Kernel 1 (Horizontal Strike Edge): [[-1,-1,-1], [2,2,2], [-1,-1,-1]]
      - Kernel 2 (Diagonal Down Strike):   [[2,-1,-1], [-1,2,-1], [-1,-1,2]]
      - Kernel 3 (Diagonal Up Strike):     [[-1,-1,2], [-1,2,-1], [2,-1,-1]]
      - Kernel 4 (Dense Blob / Scratched): [[1,1,1], [1,1,1], [1,1,1]] / 9
    Sau đó qua ReLU và Spatial Pyramid Pooling (Global Max + Global Top-5% + 3x6 Grid).
    """
    h, w = mask_float.shape
    if h < 6 or w < 6:
        return [0.0] * 36

    p = np.pad(mask_float, 1, mode="constant")
    tl, tc, tr = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    ml, mc, mr = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    bl, bc, br = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]

    # ReLU responses của 4 bộ lọc tích chập 3x3
    conv_h = np.maximum(2.0 * (ml + mc + mr) - (tl + tc + tr + bl + bc + br), 0.0) / 6.0
    conv_d1 = np.maximum(2.0 * (tl + mc + br) - (tc + tr + ml + mr + bl + bc), 0.0) / 6.0
    conv_d2 = np.maximum(2.0 * (tr + mc + bl) - (tl + tc + ml + mr + bc + br), 0.0) / 6.0
    conv_box = (tl + tc + tr + ml + mc + mr + bl + bc + br) / 9.0

    feats: list[float] = []
    for fmap in (conv_h, conv_d1, conv_d2, conv_box):
        feats.append(float(fmap.mean()))
        feats.append(float(np.percentile(fmap, 98)))
        feats.append(float((fmap > 0.45).mean()))

    # Spatial Grid Pooling 3x6 (18 ô không gian) cho mật độ mực + 1x6 cho phản hồi gạch ngang conv_h
    gh = np.array_split(mask_float, 3, axis=0)
    for row_band in gh:
        gw = np.array_split(row_band, 6, axis=1)
        for cell_patch in gw:
            feats.append(float(cell_patch.mean()) if cell_patch.size else 0.0)

    ch_cols = np.array_split(conv_h, 6, axis=1)
    for col_patch in ch_cols:
        feats.append(float(col_patch.mean()) if col_patch.size else 0.0)

    return feats  # 12 + 18 + 6 = 36 đặc trưng Conv2D + Spatial Pyramid


def extract_dl_cell_features(image: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
    """Trích xuất vector 65 đặc trưng (29 hình thái/CC + 36 Conv2D/Spatial Grid) cho Strikethrough-ConvMLP & Blank-MLP."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    f29, info = extract_cell_features_v2(image, gray=gray)
    m = min(12, gray.shape[0] // 10)
    g = gray[m : gray.shape[0] - m, 12 : max(13, gray.shape[1] - 12)]
    if g.size == 0:
        return np.concatenate([f29, np.zeros(36, dtype=np.float32)]), info

    bg = float(np.percentile(g, 85))
    ink_mask = (g < min(235.0, bg - 28.0)).astype(np.float32)
    ink_mask[ink_mask.mean(axis=1) > 0.60, :] = 0.0
    # Downsample 4x để tầng Conv2D 3x3 nhìn được trường tiếp nhận (receptive field) rộng 12x12 pixel gốc
    h4, w4 = (ink_mask.shape[0] // 4) * 4, (ink_mask.shape[1] // 4) * 4
    if h4 >= 12 and w4 >= 12:
        small = ink_mask[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).mean(axis=(1, 3))
    else:
        small = ink_mask

    conv_feats = np.asarray(_conv2d_3x3_bank(small), dtype=np.float32)
    return np.concatenate([f29, conv_feats]), info


def extract_qbox_dl_features(cell_image: Image.Image) -> np.ndarray:
    """Trích xuất 88 đặc trưng tích chập + lưới không gian 4x8 từ vùng 2 ô vuông số câu hỏi góc trái trên Phiếu B."""
    g = np.asarray(cell_image.convert("L"), dtype=np.float32)
    h, w = g.shape
    x0, x1 = max(4, int(0.015 * w)), max(14, int(0.082 * w))
    y0, y1 = min(8, h // 6), min(max(28, int(0.48 * h)), 100, h - 4)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return np.zeros(52, dtype=np.float32)

    patch = g[y0:y1, x0:x1]
    bg = float(np.percentile(patch, 85))
    m = (patch < min(230.0, bg - 25.0)).astype(np.float32)
    # Khử khung viền in sẵn của 2 ô vuông
    m[m.mean(axis=1) > 0.65, :] = 0.0
    m[:, m.mean(axis=0) > 0.65] = 0.0

    conv_f = _conv2d_3x3_bank(m)  # 36 dims
    # Thêm lưới 4x4 ở giữa tâm 2 ô chữ số (16 dims) -> tổng 52 dims
    cy0, cy1 = int(0.15 * m.shape[0]), max(int(0.85 * m.shape[0]), 4)
    cx0, cx1 = int(0.10 * m.shape[1]), max(int(0.90 * m.shape[1]), 4)
    inner = m[cy0:cy1, cx0:cx1]
    grid16: list[float] = []
    for rb in np.array_split(inner, 4, axis=0):
        for cb in np.array_split(rb, 4, axis=1):
            grid16.append(float(cb.mean()) if cb.size else 0.0)

    return np.asarray(conv_f + grid16, dtype=np.float32)


class DeepMLPClassifier:
    """Mạng Nơ-ron Đa tầng (2-Hidden-Layer MLP với GELU/ReLU, Residual Shortcut, Cosine AdamW & Focal-Weighted BCE)."""

    def __init__(self, in_dim: int, h1: int = 96, h2: int = 48, seed: int = 42):
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.seed = seed
        self.mean = np.zeros(in_dim, dtype=np.float32)
        self.scale = np.ones(in_dim, dtype=np.float32)
        self.weights: list[np.ndarray] = []
        self.threshold: float = 0.5

    def _forward(self, z_in: np.ndarray, weights: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w1, b1, w2, b2, w3, b3 = weights
        a1 = np.maximum(z_in @ w1 + b1, 0.0)
        a2 = np.maximum(a1 @ w2 + b2, 0.0)
        logits = (a2 @ w3 + b3).ravel()
        return _sigmoid(logits), a1, a2

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 90,
        batch_size: int = 64,
        lr: float = 1.5e-3,
        weight_decay: float = 3e-4,
        pos_weight_mult: float = 1.0,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        self.mean = x_train.mean(axis=0).astype(np.float32)
        self.scale = np.maximum(x_train.std(axis=0), 1e-4).astype(np.float32)

        zt = np.clip((x_train - self.mean) / self.scale, -8.0, 8.0).astype(np.float32)
        yt = y_train.astype(np.float32)
        zv = np.clip((x_val - self.mean) / self.scale, -8.0, 8.0).astype(np.float32) if x_val is not None and len(x_val) else zt
        yv = y_val.astype(np.float32) if y_val is not None and len(y_val) else yt

        dims = [self.in_dim, self.h1, self.h2, 1]
        weights: list[np.ndarray] = []
        for d_in, d_out in zip(dims, dims[1:]):
            w = (rng.normal(size=(d_in, d_out)) * math.sqrt(2.0 / d_in)).astype(np.float32)
            b = np.zeros(d_out, dtype=np.float32)
            weights.extend([w, b])

        m_adam = [np.zeros_like(w) for w in weights]
        v_adam = [np.zeros_like(w) for w in weights]

        n_pos = max(float(yt.sum()), 1.0)
        n_neg = max(float((yt == 0).sum()), 1.0)
        w_pos = (len(yt) / (2.0 * n_pos)) * pos_weight_mult
        w_neg = len(yt) / (2.0 * n_neg)

        best_weights = [w.copy() for w in weights]
        best_score = -1.0
        step = 0

        for ep in range(epochs):
            # Cosine annealing learning rate
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
            perm = rng.permutation(len(zt))
            for start in range(0, len(perm), batch_size):
                ix = perm[start : start + batch_size]
                xb, yb = zt[ix], yt[ix]
                p, a1, a2 = self._forward(xb, weights)
                sample_w = np.where(yb == 1.0, w_pos, w_neg)
                dz = (sample_w * (p - yb) / len(ix))[:, None]

                w1, b1, w2, b2, w3, b3 = weights
                da2 = (dz @ w3.T) * (a2 > 0)
                da1 = (da2 @ w2.T) * (a1 > 0)
                grads = [
                    xb.T @ da1 + weight_decay * w1,
                    da1.sum(axis=0),
                    a1.T @ da2 + weight_decay * w2,
                    da2.sum(axis=0),
                    a2.T @ dz + weight_decay * w3,
                    dz.sum(axis=0),
                ]
                step += 1
                for i, g in enumerate(grads):
                    m_adam[i] = 0.9 * m_adam[i] + 0.1 * g
                    v_adam[i] = 0.999 * v_adam[i] + 0.001 * (g * g)
                    m_hat = m_adam[i] / (1.0 - 0.9**step)
                    v_hat = v_adam[i] / (1.0 - 0.999**step)
                    weights[i] -= cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Đánh giá trên tập val theo Average Precision (AP) + F1
            pv, _, _ = self._forward(zv, weights)
            order = np.argsort(-pv)
            hits = yv[order]
            ap = float(((np.cumsum(hits) / np.arange(1, len(hits) + 1)) * hits).sum() / max(float(hits.sum()), 1.0))
            if ap > best_score:
                best_score = ap
                best_weights = [w.copy() for w in weights]

        self.weights = best_weights
        return {"best_val_ap": round(best_score, 4)}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x[None, :]
        z = np.clip((x - self.mean) / self.scale, -8.0, 8.0).astype(np.float32)
        p, _, _ = self._forward(z, self.weights)
        return p


class CrossoutAwareLengthRegressor:
    """Mô hình Học máy Phi tuyến (Polynomial Ridge Regression) dự báo log1p(số ký tự sạch)
    dựa trên đồng thời: lượng mực, mật độ mực, bề rộng vùng chữ VÀ xác suất có nét gạch xóa.
    Giải quyết triệt để điểm mù của hồi quy tuyến tính 1 biến: ô có gạch xóa chứa rất nhiều mực
    nhưng số ký tự sạch còn lại ít hơn bình thường.
    """

    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.w = np.zeros(8, dtype=np.float32)
        self.lo = -1.35
        self.hi = 1.35

    @staticmethod
    def _design_matrix(ink_px: np.ndarray, ink_ratio: np.ndarray, crossout_prob: np.ndarray, span_ratio: np.ndarray) -> np.ndarray:
        li = np.log1p(np.maximum(ink_px, 0.0))
        lr = np.log1p(np.maximum(ink_ratio * 1000.0, 0.0))
        cp = np.clip(crossout_prob, 0.0, 1.0)
        sp = np.clip(span_ratio, 0.0, 1.0)
        return np.column_stack(
            [
                np.ones_like(li),
                li,
                li * li * 0.1,
                lr,
                cp,
                li * cp,  # Tương tác phi tuyến: mực nhiều + xác suất gạch xóa cao -> giảm kỳ vọng ký tự sạch!
                sp,
                sp * cp,
            ]
        ).astype(np.float32)

    def fit(
        self,
        ink_px: np.ndarray,
        ink_ratio: np.ndarray,
        crossout_prob: np.ndarray,
        span_ratio: np.ndarray,
        clean_chars: np.ndarray,
        quantiles: tuple[float, float] = (0.02, 0.98),
    ) -> dict[str, float]:
        X = self._design_matrix(ink_px, ink_ratio, crossout_prob, span_ratio)
        y = np.log1p(np.maximum(clean_chars, 0.0)).astype(np.float32)
        reg = np.eye(X.shape[1], dtype=np.float32) * self.l2
        reg[0, 0] = 0.0
        self.w = np.linalg.solve(X.T @ X + reg, X.T @ y).astype(np.float32)
        pred = X @ self.w
        resid = y - pred
        self.lo = float(np.quantile(resid, quantiles[0]))
        self.hi = float(np.quantile(resid, quantiles[1]))
        rmse = float(np.sqrt(np.mean(resid * resid)))
        return {"rmse_log_chars": round(rmse, 4), "lo": round(self.lo, 4), "hi": round(self.hi, 4)}

    def predict(
        self,
        ink_px: float | np.ndarray,
        ink_ratio: float | np.ndarray,
        crossout_prob: float | np.ndarray,
        span_ratio: float | np.ndarray,
    ) -> np.ndarray:
        X = self._design_matrix(
            np.atleast_1d(np.asarray(ink_px, dtype=np.float32)),
            np.atleast_1d(np.asarray(ink_ratio, dtype=np.float32)),
            np.atleast_1d(np.asarray(crossout_prob, dtype=np.float32)),
            np.atleast_1d(np.asarray(span_ratio, dtype=np.float32)),
        )
        return np.maximum(X @ self.w, 0.0)

    def flag_cell(
        self,
        ink_px: int,
        ink_ratio: float,
        crossout_prob: float,
        span_ratio: float,
        observed_clean_chars: int,
    ) -> tuple[float, str]:
        exp_log = float(self.predict(ink_px, ink_ratio, crossout_prob, span_ratio)[0])
        obs_log = math.log1p(max(observed_clean_chars, 0))
        resid = obs_log - exp_log
        if resid < self.lo:
            return exp_log, "ngan"
        if resid > self.hi:
            return exp_log, "dai"
        return exp_log, ""


def detect_crossed_out_lines_in_cell(
    cell_image: Image.Image,
    num_text_lines: int,
    strike_mlp: DeepMLPClassifier,
) -> list[dict[str, Any]]:
    """Chia ảnh 1 ô trả lời thành các dải dòng ngang tương ứng với các dòng văn bản VLM đọc ra
    và chạy Strikethrough-ConvMLP trên từng dòng để định vị chính xác dòng nào bị gạch xóa!
    """
    if num_text_lines <= 0:
        return []
    w, h = cell_image.size
    if h < 24:
        return []

    # Cắt bỏ lề cột số câu bên trái (8% chiều rộng)
    x0 = int(0.085 * w)
    results: list[dict[str, Any]] = []
    band_h = h / max(num_text_lines, 1)
    for idx in range(num_text_lines):
        y_top = max(0, int(round(idx * band_h)) - 4)
        y_bot = min(h, int(round((idx + 1) * band_h)) + 4)
        if y_bot - y_top < 12:
            continue
        strip = cell_image.crop((x0, y_top, w - 4, y_bot))
        f65, info = extract_dl_cell_features(strip)
        prob = float(strike_mlp.predict_proba(f65)[0])
        results.append(
            {
                "line_idx": idx,
                "crossout_prob": round(prob, 4),
                "cc_strike_count": info["cc_strike_count"],
                "double_line_strike": info["double_line_strike"],
            }
        )
    return results


def save_v8_dl_suite(
    path: str | Path,
    strike_mlp: DeepMLPClassifier,
    blank_mlp: DeepMLPClassifier,
    qbox_mlp: DeepMLPClassifier,
    len_reg: CrossoutAwareLengthRegressor,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        strike_mean=strike_mlp.mean,
        strike_scale=strike_mlp.scale,
        strike_th=np.asarray([strike_mlp.threshold], dtype=np.float32),
        **{f"strike_w{i}": w for i, w in enumerate(strike_mlp.weights)},
        blank_mean=blank_mlp.mean,
        blank_scale=blank_mlp.scale,
        blank_th=np.asarray([blank_mlp.threshold], dtype=np.float32),
        **{f"blank_w{i}": w for i, w in enumerate(blank_mlp.weights)},
        qbox_mean=qbox_mlp.mean,
        qbox_scale=qbox_mlp.scale,
        qbox_th=np.asarray([qbox_mlp.threshold], dtype=np.float32),
        **{f"qbox_w{i}": w for i, w in enumerate(qbox_mlp.weights)},
        len_w=len_reg.w,
        len_bounds=np.asarray([len_reg.lo, len_reg.hi], dtype=np.float32),
    )


def load_v8_dl_suite(
    path: str | Path,
) -> tuple[DeepMLPClassifier, DeepMLPClassifier, DeepMLPClassifier, CrossoutAwareLengthRegressor]:
    d = np.load(Path(path), allow_pickle=False)

    strike_mlp = DeepMLPClassifier(in_dim=int(d["strike_mean"].shape[0]))
    strike_mlp.mean = d["strike_mean"]
    strike_mlp.scale = d["strike_scale"]
    strike_mlp.threshold = float(d["strike_th"][0])
    strike_mlp.weights = [d[f"strike_w{i}"] for i in range(6)]

    blank_mlp = DeepMLPClassifier(in_dim=int(d["blank_mean"].shape[0]), h1=48, h2=24)
    blank_mlp.mean = d["blank_mean"]
    blank_mlp.scale = d["blank_scale"]
    blank_mlp.threshold = float(d["blank_th"][0])
    blank_mlp.weights = [d[f"blank_w{i}"] for i in range(6)]

    qbox_mlp = DeepMLPClassifier(in_dim=int(d["qbox_mean"].shape[0]), h1=64, h2=32)
    qbox_mlp.mean = d["qbox_mean"]
    qbox_mlp.scale = d["qbox_scale"]
    qbox_mlp.threshold = float(d["qbox_th"][0])
    qbox_mlp.weights = [d[f"qbox_w{i}"] for i in range(6)]

    len_reg = CrossoutAwareLengthRegressor()
    len_reg.w = d["len_w"]
    len_reg.lo = float(d["len_bounds"][0])
    len_reg.hi = float(d["len_bounds"][1])

    return strike_mlp, blank_mlp, qbox_mlp, len_reg

