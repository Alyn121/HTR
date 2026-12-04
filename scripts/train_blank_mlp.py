"""Two-hidden-layer image MLP feasibility baseline using NumPy, runnable on CPU.

This predicts blank/nonblank only, never text. Select the threshold on validation
data; report untouched grouped exploratory test separately. No automatic OCR skip.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def forward(x, weights):
    w1, b1, w2, b2, w3, b3 = weights
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return sigmoid(h2 @ w3 + b3).ravel(), h1, h2


def metrics(y, p, threshold):
    guessed = p >= threshold
    return {"cells": len(y), "blank_cells": int(y.sum()),
            "nonblank_cells": int((y == 0).sum()), "skipped_nonblank": int(((y == 0) & guessed).sum()),
            "blank_correct": int(((y == 1) & guessed).sum()),
            "blank_left_for_ocr": int(((y == 1) & ~guessed).sum()),
            "accuracy": float((guessed == y).mean()), "threshold": float(threshold)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/baigiai_dl_v1")
    ap.add_argument("--epochs", type=int, default=70)
    args = ap.parse_args()
    out = Path(args.data)
    d = np.load(out / "blank_features.npz")
    x, y, split = d["x"], d["y"], d["split"]
    train, val, test = (split == s for s in ["train", "validation", "test_exploratory"])
    rng = np.random.default_rng(42)
    mean, scale = x[train].mean(axis=0), np.maximum(x[train].std(axis=0), .03)
    x = np.clip((x - mean) / scale, -8, 8)
    widths = [x.shape[1], 48, 24, 1]
    weights = []
    for a, b in zip(widths, widths[1:]):
        weights += [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype(np.float32), np.zeros(b, np.float32)]
    mm, vv = [np.zeros_like(w) for w in weights], [np.zeros_like(w) for w in weights]
    best, best_loss, history, step = None, float("inf"), [], 0
    for epoch in range(args.epochs):
        order = rng.permutation(np.where(train)[0])
        for start in range(0, len(order), 64):
            ix = order[start:start + 64]
            xx, yy = x[ix], y[ix]
            p, h1, h2 = forward(xx, weights)
            dz = ((p - yy) / len(ix))[:, None]
            w1, b1, w2, b2, w3, b3 = weights
            dh2 = (dz @ w3.T) * (h2 > 0)
            dh1 = (dh2 @ w2.T) * (h1 > 0)
            grads = [xx.T @ dh1 + .0001 * w1, dh1.sum(0), h1.T @ dh2 + .0001 * w2, dh2.sum(0), h2.T @ dz + .0001 * w3, dz.sum(0)]
            step += 1
            for i, grad in enumerate(grads):
                mm[i] = .9 * mm[i] + .1 * grad
                vv[i] = .999 * vv[i] + .001 * grad * grad
                weights[i] -= .001 * (mm[i] / (1 - .9 ** step)) / (np.sqrt(vv[i] / (1 - .999 ** step)) + 1e-8)
        pv, _, _ = forward(x[val], weights)
        clipped = np.clip(pv, 1e-6, 1 - 1e-6)
        loss = float(-(y[val] * np.log(clipped) + (1 - y[val]) * np.log(1 - clipped)).mean())
        history.append({"epoch": epoch + 1, "validation_bce": loss})
        if loss < best_loss:
            best, best_loss = [w.copy() for w in weights], loss
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}, validation BCE={loss:.4f}", flush=True)
    p, _, _ = forward(x, best)
    # Select maximum blank savings among thresholds with zero missed content in validation.
    candidates = np.unique(np.concatenate([np.linspace(.01, .999, 300), [1.000001]]))
    safe = [t for t in candidates if not (((y[val] == 0) & (p[val] >= t)).any())]
    threshold = min(safe)
    report = {"architecture": widths, "train_cells": int(train.sum()), "seed": 42,
              "selected_epoch": min(history, key=lambda e: e["validation_bce"])["epoch"],
              "threshold_selection": "minimum threshold with zero nonblank skipped on validation",
              "validation": metrics(y[val], p[val], threshold), "test_exploratory": metrics(y[test], p[test], threshold),
              "all_data_diagnostic_only": metrics(y, p, threshold),
              "validation_threshold_curve": [metrics(y[val], p[val], t) for t in [.5, .9, .99, .999, float(threshold)]],
              "test_threshold_curve": [metrics(y[test], p[test], t) for t in [.5, .9, .99, .999, float(threshold)]],
              "deployment": "NOT enabled for skipping. Small exploratory sample, unknown writers, no independent test.",
              "history": history}
    np.savez_compressed(out / "blank_mlp.npz", **{f"w{i}": w for i, w in enumerate(best)}, mean=mean, scale=scale, threshold=threshold)
    (out / "blank_mlp_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
