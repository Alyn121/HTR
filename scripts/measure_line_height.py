"""Đo chiều cao dòng chữ viết tay trên đúng các ảnh đã gửi cho mô hình đọc, trước và sau khi Gemma 4 resize.

Gợi ý trên r/LocalLLaMA: mỗi dòng nên cao >= 128px ở độ phân giải mô hình thực sự nhìn. Gemma 4 resize ảnh giữ tỉ lệ sao
cho số mảnh 16px <= max_soft_tokens*9, hai cạnh chia hết cho 48 (= mảnh 16 x gộp 3); một soft token phủ 48x48px.
Công thức resize chép từ vLLM (gemma4_mm._compute_num_soft_tokens): ảnh nhỏ (ô cắt) được PHÓNG TO, trang lớn bị thu nhỏ.

Nguồn ảnh: data/ft_v8/{train,dev,test,synth,ext}.jsonl (ảnh 0 = trang, còn lại = ô cắt / dải tiles; ext = công thức ngoài)
và 410 trang chưa nhãn (trang + ô cắt bằng src.blocks_flex như lượt v8).
Dòng = dải hàng liên tiếp có mực trong vùng nội dung (bỏ cột nhãn trái, bỏ đường kẻ bảng in sẵn).

python -X utf8 scripts/measure_line_height.py          →  results_line_height/{per_image.csv,summary.md,summary.json}
python -X utf8 scripts/measure_line_height.py --limit 30   # chạy thử
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results_line_height"
FT = ROOT / "data/ft_v8"
UNLABELED = ROOT / "data/baigiai_2026_10_26_unlabeled/images/test"
SPLITS = ("train", "dev", "test", "synth", "ext")
BUDGETS = (1120, 280)       # 1120 = cấu hình khóa luận; 280 = mặc định của processor (để so)
THRESHOLDS = (64, 128)      # px sau resize


def gemma4_target(w: int, h: int, max_soft_tokens: int = 1120, patch: int = 16, pool: int = 3) -> tuple[int, int]:
    """(w, h) ảnh sau resize của Gemma 4 — cùng công thức vLLM gemma4_mm._compute_num_soft_tokens."""
    unit = patch * pool
    scale = math.sqrt(max_soft_tokens * pool ** 2 / ((h / patch) * (w / patch)))
    return (max(unit, math.floor(w * scale / unit) * unit), max(unit, math.floor(h * scale / unit) * unit))


def line_bands(gray: np.ndarray, content=(0.0, 1.0)) -> list[tuple[int, int]]:
    """[(y0, y1)] lõi các dòng chữ, sau khi xoá đường kẻ in sẵn.

    Hàng thuộc lõi dòng khi lượng mực >= 15% mức p95 của các hàng có mực: phần đuôi chữ (g, y, dấu) mảnh nên rơi ra ngoài,
    hai dòng viết sát nhau vẫn tách được. Lõi ≈ chiều cao thân chữ; khoảng cách tâm hai lõi liên tiếp = bước dòng."""
    h, w = gray.shape
    ink = gray < min(float(np.median(gray)) - 40, 160)
    ink = ink[:, int(content[0] * w): max(int(content[0] * w) + 1, int(content[1] * w))]
    ink[ink.mean(axis=1) > 0.5] = False          # đường kẻ ngang của bảng
    ink[:, ink.mean(axis=0) > 0.5] = False       # vạch dọc
    cnt = ink.sum(axis=1)
    if not cnt.any():
        return []
    rows = cnt >= max(3, 0.15 * float(np.percentile(cnt[cnt > 0], 95)))
    bands, start = [], None
    for y, v in enumerate(list(rows) + [False]):
        if v and start is None:
            start = y
        elif not v and start is not None:
            bands.append((start, y - 1))
            start = None
    merged: list[tuple[int, int]] = []
    for b in bands:                               # gộp khe <= 2px (nét đứt trong cùng dòng)
        if merged and b[0] - merged[-1][1] <= 3:
            merged[-1] = (merged[-1][0], b[1])
        else:
            merged.append(b)
    return [b for b in merged if b[1] - b[0] + 1 >= 6]   # bỏ vụn (dấu chấm, dòng kẻ chấm, nhiễu)


def heights_and_pitches(bands: list[tuple[int, int]]) -> tuple[list[int], list[float]]:
    """Chiều cao lõi từng dòng; bước dòng = khoảng cách tâm hai dòng liên tiếp (bỏ khoảng > 4 lần lõi: dòng trống giữa)."""
    hs = [b - a + 1 for a, b in bands]
    cs = [(a + b) / 2 for a, b in bands]
    med = float(np.median(hs)) if hs else 0
    ps = [c2 - c1 for c1, c2 in zip(cs, cs[1:]) if c2 - c1 <= 4 * med]
    return hs, ps


def measure(item: tuple[str, str, str, str]) -> dict:
    source, sid, role, path = item
    with Image.open(ROOT / path) as im:
        g = np.asarray(im.convert("L"))
    h, w = g.shape
    # ô cắt / trang có cột nhãn "Câu .." in sẵn bên trái (1–8% bề rộng) → chỉ đo vùng nội dung 12–98%
    hs, ps = heights_and_pitches(line_bands(g, (0.12, 0.98) if role in ("page", "crop", "tile") else (0.0, 1.0)))
    row = {"source": source, "sample_id": sid, "role": role, "path": path, "w": w, "h": h, "n_lines": len(hs),
           "core_h": float(np.median(hs)) if hs else None, "pitch": float(np.median(ps)) if ps else None,
           "hs": hs, "ps": ps}
    for b in BUDGETS:
        tw, th = gemma4_target(w, h, b)
        row[f"scale_{b}"] = th / h
    return row


def items(limit: int | None) -> list[tuple[str, str, str, str]]:
    out = []
    for sp in SPLITS:
        p = FT / f"{sp}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.open(encoding="utf-8")][:limit]
        for r in rows:
            for i, img in enumerate(r["images"]):
                role = "formula" if r.get("mode") == "formula" else "page" if i == 0 else ("tile" if r.get("mode") == "tiles" else "crop")
                out.append((sp, r["id"], role, img))
    if UNLABELED.exists():
        from src.blocks_flex import crop_blocks_flex
        work = OUT / "work_unlabeled"
        for png in sorted(UNLABELED.glob("*.png"))[:limit]:
            out.append(("unlabeled", png.stem, "page", png.relative_to(ROOT).as_posix()))
            for c in crop_blocks_flex(png, work):
                out.append(("unlabeled", png.stem, "crop", Path(c).resolve().relative_to(ROOT).as_posix()))
    return out


def pct(v: list[float], q: float) -> float:
    return float(np.percentile(v, q)) if v else float("nan")


def summarize(rows: list[dict]) -> list[dict]:
    """Thống kê theo (nguồn, vai trò) ở mức DÒNG: mỗi dòng đo được là một quan sát."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["source"], r["role"]), []).append(r)
        groups.setdefault(("ALL", r["role"]), []).append(r)
    out = []
    for (src, role), rs in sorted(groups.items()):
        core = [x * r["scale_1120"] for r in rs for x in r["hs"]]
        raw_p = [x for r in rs for x in r["ps"]]
        eff = [x * r["scale_1120"] for r in rs for x in r["ps"]]
        s = {"source": src, "role": role, "images": len(rs), "lines": len(core), "pitches": len(eff),
             "img_h_p50": pct([r["h"] for r in rs], 50), "scale_1120_p50": pct([r["scale_1120"] for r in rs], 50),
             "core_eff_p50": pct(core, 50), "pitch_raw_p50": pct(raw_p, 50),
             "pitch_eff_p10": pct(eff, 10), "pitch_eff_p50": pct(eff, 50), "pitch_eff_p90": pct(eff, 90),
             "pitch_eff280_p50": pct([x * r["scale_280"] for r in rs for x in r["ps"]], 50),
             "token_rows_p50": pct(eff, 50) / 48}
        for t in THRESHOLDS:
            s[f"pct_lt{t}"] = 100 * sum(e < t for e in eff) / len(eff) if eff else float("nan")
        out.append(s)
    return out


def write(rows: list[dict], summ: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    keys = [k for k in rows[0] if k not in ("hs", "ps")]
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["source", "role", "images", "lines", "pitches", "img_h_p50", "scale_1120_p50", "core_eff_p50",
            "pitch_raw_p50", "pitch_eff_p10", "pitch_eff_p50", "pitch_eff_p90", "pitch_eff280_p50", "token_rows_p50",
            "pct_lt64", "pct_lt128"]
    md = ["# Chiều cao dòng chữ (px) trên ảnh gửi cho mô hình — trước (raw) và sau resize Gemma 4 (eff, 1120 soft token)", "",
          "pitch = bước dòng (tâm dòng → tâm dòng kế, ≈ chiều cao một ảnh cắt dòng); core = thân chữ (bỏ đuôi/dấu mảnh).",
          "eff280 = nếu dùng ngân sách mặc định 280 token. token_rows = pitch_eff/48: số hàng soft token mỗi dòng.",
          "pct_lt64/128 = % bước dòng thấp hơn 64/128px sau resize (gợi ý Reddit: >=128).", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for s in summ:
        md.append("| " + " | ".join(f"{s[c]:.1f}" if isinstance(s[c], float) else str(s[c]) for c in cols) + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="số bản ghi tối đa mỗi nguồn (chạy thử)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    todo = items(a.limit)
    print(f"{len(todo)} ảnh", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(measure, todo, chunksize=16))
    write(rows, summarize(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
