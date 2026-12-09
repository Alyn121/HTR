"""Tự nhận loại phiếu A/B từ ảnh trang (web demo không bắt người dùng chọn).

Phiếu B có cột ô tròn tô số "Câu số" ở mép trái; phiếu A chỉ in nhãn "Câu 11.." trong cột trái hẹp. Đặc trưng: dải trái
(0–14% chiều rộng) thu về lưới 8×64 (độ sáng trung bình) + 4 dải mật độ mực; hồi quy logistic (numpy) học trên các trang
có loại phiếu trong metadata.csv của hai bộ dữ liệu.

Huấn luyện + kiểm định chéo 5 phần (cwd = gốc repo):  python -X utf8 demo_web/form_kind.py   → models/form_kind_ab.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/form_kind_ab.npz"


def feat(im: Image.Image) -> np.ndarray:
    g = im.convert("L")
    w, h = g.size
    g = g.resize((1000, max(1, round(1000 * h / w))))
    strip = g.crop((0, 0, 140, g.height))
    grid = np.asarray(strip.resize((8, 64), Image.BOX), dtype=np.float32) / 255
    a = np.asarray(strip, dtype=np.float32) / 255
    dens = [(a[:, x0:x1] < 0.75).mean() for x0, x1 in ((0, 35), (35, 70), (70, 105), (105, 140))]
    return np.concatenate([grid.ravel(), dens])


_W = None


def predict(im: Image.Image) -> tuple[str, float]:
    """("A" | "B", xác suất là phiếu B)."""
    global _W
    if _W is None:
        _W = dict(np.load(WEIGHTS))
    z = (feat(im) - _W["mu"]) / _W["sd"]
    p = float(1 / (1 + np.exp(-(z @ _W["w"] + _W["b"]))))
    return ("B" if p >= 0.5 else "A"), p


def _fit(X, y, lam=1e-2, steps=3000, lr=0.5):
    w, b = np.zeros(X.shape[1]), 0.0
    pos = y.mean()
    sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))        # cân lớp: B chỉ ~16% số trang
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = sw * (p - y)
        w -= lr * (X.T @ g / len(y) + lam * w)
        b -= lr * g.mean()
    return w, b


if __name__ == "__main__":
    import csv
    rows = []
    for ds in ("data/baigiai_2026_10_26_run1453", "data/baigiai"):
        for r in csv.DictReader((ROOT / ds / "metadata.csv").open(encoding="utf-8-sig")):
            p = ROOT / ds / "images/test" / f"{r['sample_id']}.png"
            if p.exists():
                rows.append((p, r["content_type"].endswith("B")))
    X = np.stack([feat(Image.open(p)) for p, _ in rows])
    y = np.array([k for _, k in rows], dtype=np.float64)
    print(f"{len(y)} trang, {int(y.sum())} phiếu B")
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(y)) % 5
    wrong = []
    for f in range(5):
        tr, te = fold != f, fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        w, b = _fit((X[tr] - mu) / sd, y[tr])
        pred = ((X[te] - mu) / sd @ w + b) >= 0
        wrong += [rows[i][0].name for i in np.flatnonzero(te)[pred != (y[te] == 1)]]
    acc = 1 - len(wrong) / len(y)
    print(f"kiểm định chéo 5 phần: đúng {acc:.2%}, sai {len(wrong)}: {wrong[:10]}")
    assert acc >= 0.99, "dưới 99%: không dùng thay cho người chọn"
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w, b = _fit((X - mu) / sd, y)
    np.savez(WEIGHTS, w=w, b=b, mu=mu, sd=sd)
    print("đã lưu", WEIGHTS)
