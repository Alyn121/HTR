"""Đo nhanh bộ định vị gạch xóa (đợt 2) với nhiều biến thể tham số, chạy song song.

Mẫu giống hệt scripts/eval_strike_localize.py (cùng hạt giống): 300 ô sạch của trang TRAIN được kẻ gạch tổng hợp
(chấm mức từ, recall theo kiểu gạch) + ô thật dev (mức ô, nhãn gach_xoa). Mẫu được lưu cache lần đầu.
Biến thể = dict gán đè hằng số của src.strike_localize, ví dụ '{"SCRIBBLE": true}'. Test chỉ chấm khi --test.
    python -X utf8 scripts/eval_strike_v9.py '{}' '{"SCRIBBLE": true}' [--test]
"""
from __future__ import annotations

import io
import json
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
CACHE = ROOT / "results_v8_trace/strike_v9_cache"


def build_synth(n_cells: int = 300, seed: int = 11) -> list[dict]:
    import eval_strike_localize as E
    from make_synth_crossout import clean_cell
    rnd = random.Random(seed)
    ids = list(E.SPLITS["train"]); rnd.shuffle(ids)
    out = []
    for sid in ids:
        if len(out) >= n_cells:
            break
        cells = E.page_cells(sid)
        cand = [(cp, q) for cp, q in (cells or []) if clean_cell(q)]
        if not cand:
            continue
        cp, _ = rnd.choice(cand)
        im = Image.open(cp).convert("RGB")
        units, oy, ox = E.word_units(im)
        lines = sorted({(a, b) for a, b, _, _ in units})
        multi = [ln for ln in lines if sum((a, b) == ln for a, b, _, _ in units) >= 2]
        if not multi:
            continue
        a, b = rnd.choice(multi)
        lw = [u for u in units if (u[0], u[1]) == (a, b)]
        kind = rnd.choices(["đơn", "kép", "nghiêng", "chéo", "chữ X", "lượn sóng", "zigzag", "tô rối", "tô đen"],
                           [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])[0]
        k = rnd.randint(1, min(2 if kind in ("zigzag", "tô rối", "tô đen", "chéo", "chữ X") else 4, len(lw)))
        s = rnd.randrange(len(lw) - k + 1)
        span = lw[s:s + k]
        struck = im.copy()
        E.draw_strike(struck, oy, ox, a, b, span[0][2], span[-1][3], kind, rnd)
        png = lambda x: (lambda f: (x.save(f, "PNG"), f.getvalue())[1])(io.BytesIO())  # noqa: E731
        out.append({"clean": png(im), "struck": png(struck), "units": units, "oy": oy, "ox": ox,
                    "truth": [u in span for u in units], "kind": kind})
    return out


def real(split: str) -> list[dict]:
    """Ô thật của split + xác suất ConvMLP của lượt v8 (để chấm đúng cách pipeline dùng: khung chỉ vẽ ở ô ConvMLP báo)."""
    import eval_strike_localize as E
    probs = {}
    for ds in E.DS:
        for line in open(E.TRACE / ds / "trace_v8.jsonl", encoding="utf-8"):
            q = json.loads(line)
            if q["sample_id"] in E.SPLITS[split]:
                probs[q["sample_id"]] = [c["stage2"]["crossout_prob"] for c in q["cells"]]
    rows = []
    for sid in sorted(E.SPLITS[split]):
        cells = E.page_cells(sid) or []
        if sid not in probs or len(probs[sid]) != len(cells):
            continue
        for (cp, q), pr in zip(cells, probs[sid]):
            rows.append({"path": str(cp), "y": bool(q.get("gach_xoa")), "mlp": pr})
    return rows


def hint_threshold() -> float:
    from src.dl_models_v8 import load_v8_dl_suite
    return float(load_v8_dl_suite(ROOT / "src/v8_dl_suite.npz")[0].threshold)


def _init(cfg: dict):
    import src.strike_localize as SL
    for k, v in cfg.items():
        setattr(SL, k, v)


def _boxes(item):
    import src.strike_localize as SL
    im = Image.open(io.BytesIO(item) if isinstance(item, bytes) else item).convert("RGB")
    return [b["bbox"] for b in SL.localize_strikes(im)]


def cm(p, y):
    tp = sum(a and b for a, b in zip(p, y)); fp = sum(a and not b for a, b in zip(p, y))
    fn = sum(b and not a for a, b in zip(p, y)); pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"TP": tp, "FP": fp, "FN": fn, "P": round(pr, 3), "R": round(rc, 3), "F1": round(2 * pr * rc / max(1e-9, pr + rc), 3)}


def evaluate(cfg: dict, synth: list[dict], reals: dict[str, list[dict]]) -> dict:
    import eval_strike_localize as E
    jobs = [s["clean"] for s in synth] + [s["struck"] for s in synth] + [r["path"] for rs in reals.values() for r in rs]
    with ProcessPoolExecutor(initializer=_init, initargs=(cfg,)) as ex:
        res = list(ex.map(_boxes, jobs, chunksize=6))
    n = len(synth)
    y, p, kinds = [], [], {}
    for i, s in enumerate(synth):
        wrap = lambda bs: [{"bbox": b} for b in bs]  # noqa: E731
        pc = E.predicted(s["units"], wrap(res[i]), s["oy"], s["ox"])
        ps = E.predicted(s["units"], wrap(res[n + i]), s["oy"], s["ox"])
        y += [False] * len(pc) + s["truth"]; p += pc + ps
        kc = kinds.setdefault(s["kind"], [0, 0]); kc[0] += sum(t and q for t, q in zip(s["truth"], ps)); kc[1] += sum(s["truth"])
    out = {"tu_tong_hop": cm(p, y), "recall_kieu": {k: f"{a}/{b}" for k, (a, b) in sorted(kinds.items())}}
    k = 2 * n
    th = hint_threshold()
    for split, rows in reals.items():
        got = [bool(b) for b in res[k:k + len(rows)]]; k += len(rows)
        y = [r["y"] for r in rows]
        out[f"o_{split}"] = cm(got, y)
        # cách pipeline dùng (--strike-mode del): khung ở ô ConvMLP >= ngưỡng gợi ý; "cao" = ConvMLP >= 0,8
        out[f"o_{split}_mlp_goi_y"] = cm([g and r["mlp"] >= th for g, r in zip(got, rows)], y)
        out[f"o_{split}_mlp_cao"] = cm([g and r["mlp"] >= 0.8 for g, r in zip(got, rows)], y)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "synth.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps(build_synth()))
    synth = pickle.loads(f.read_bytes())
    reals = {"dev": real("dev")}
    if "--test" in sys.argv:
        reals["test"] = real("test")
    for a in args or ["{}"]:
        r = evaluate(json.loads(a), synth, reals)
        print(a, json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
