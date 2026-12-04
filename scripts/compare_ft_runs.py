"""So hai run trên CÙNG các trang (zero-shot vs fine-tune): cer_norm micro, chênh lệch + khoảng tin cậy 95% bằng
paired bootstrap theo trang, bảng theo lớp, các trang tốt lên / tệ đi nhiều nhất.

python -X utf8 scripts/compare_ft_runs.py --base <dir_run_cũ> --new <dir_run_mới> [--split test] [--csv out.csv]
Mỗi <dir> chứa predictions.jsonl. Chỉ chấm trang mà CẢ HAI run đều OK. Các cột đầy đủ (semantic, CDM…) xem score_run1453.py.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_run1453 import load_pages, load_predictions, norm_edits  # noqa: E402


def micro(rows, ids) -> float:
    e = sum(rows[i][0] for i in ids)
    n = sum(rows[i][1] for i in ids)
    return 100 * e / max(n, 1)


def paired_bootstrap(base: dict, new: dict, ids: list, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """KTC 95% cho (cer_new - cer_base), lấy mẫu lại trang có hoàn lại; cùng mẫu cho cả hai run."""
    rnd, deltas = random.Random(seed), []
    for _ in range(n_boot):
        s = [ids[rnd.randrange(len(ids))] for _ in ids]
        deltas.append(micro(new, s) - micro(base, s))
    deltas.sort()
    return deltas[int(.025 * n_boot)], deltas[int(.975 * n_boot) - 1]


def compare(pages: dict, base_pred: dict, new_pred: dict, n_boot: int = 10000) -> dict:
    ids = sorted(set(pages) & set(base_pred) & set(new_pred))
    base = {i: norm_edits(pages[i], base_pred[i]) for i in ids}
    new = {i: norm_edits(pages[i], new_pred[i]) for i in ids}
    lo, hi = paired_bootstrap(base, new, ids, n_boot) if ids else (0.0, 0.0)
    by_class = collections.defaultdict(list)
    for i in ids:
        by_class[i.split("_")[0]].append(i)
    per_page = sorted(((i, 100 * base[i][0] / max(base[i][1], 1), 100 * new[i][0] / max(new[i][1], 1)) for i in ids),
                      key=lambda r: r[2] - r[1])
    return {"pages": len(ids), "base": micro(base, ids), "new": micro(new, ids), "ci95": (lo, hi),
            "by_class": {c: (len(v), micro(base, v), micro(new, v)) for c, v in sorted(by_class.items())},
            "per_page": per_page}


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--gt", default="data/gt_v3/final")
    ap.add_argument("--split", default="test")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--csv")
    args = ap.parse_args(argv)
    ids = set(json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"][args.split])
    pages = load_pages(ROOT / args.gt, ids)
    r = compare(pages, load_predictions(Path(args.base) / "predictions.jsonl"),
                load_predictions(Path(args.new) / "predictions.jsonl"), args.boot)
    print(f"{r['pages']} trang chung ({args.split}) | cer_norm cũ {r['base']:.2f}% → mới {r['new']:.2f}% | "
          f"chênh {r['new'] - r['base']:+.2f} điểm, KTC95% [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
          + ("  (có ý nghĩa)" if r['ci95'][1] < 0 or r['ci95'][0] > 0 else "  (CHƯA có ý nghĩa thống kê)"))
    print("lớp | trang | cũ | mới")
    for c, (n, b, w) in r["by_class"].items():
        print(f"{c} | {n} | {b:.2f} | {w:.2f}")
    print("tốt lên nhiều nhất:", [(i, round(b, 1), round(w, 1)) for i, b, w in r["per_page"][:10]])
    print("tệ đi nhiều nhất:", [(i, round(b, 1), round(w, 1)) for i, b, w in r["per_page"][-10:][::-1]])
    if args.csv:
        Path(args.csv).write_text("id,base_cer,new_cer,delta\n" + "".join(
            f"{i},{b:.3f},{w:.3f},{w - b:.3f}\n" for i, b, w in r["per_page"]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
