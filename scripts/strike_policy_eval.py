"""Đánh giá ngoại tuyến các luật dùng U-Net gạch xóa (bước 2b) trên ô thật dev/test, KHÔNG cần gọi VLM.

Chạy U-Net trên mọi ô cắt của data/v8_final_inputs (cache theo checkpoint), rồi so các chính sách chọn khung để che:
  - cell_th: ô có điểm U-Net >= ngưỡng thì che mọi khung (pipeline hiện tại: th_high 0,885);
  - box:     ô có điểm >= th (0,67) và khung là NÉT DÀI CHẮC (xác suất trung bình >= box_mean, rộng >= box_w × cao)
             thì che khung đó dù ô dưới th_high (nét gạch mảnh một đường trên chuỗi ngắn có điểm ô 0,74–0,87).
Nhãn: ô có gach_xoa trong gt_v3 = có gạch; ô không gach_xoa = sạch. Báo: recall ô có gạch, số ô sạch bị che (FP).

    python -X utf8 scripts/strike_policy_eval.py [--ckpt models/strike_seg_unet_r18.pt]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.strike_seg import CKPT, StrikeSeg, mask_boxes  # noqa: E402


def cells(splits=("dev", "test")):
    """[(split, sid, -, chỉ số ô, ảnh ô GỐC chưa che, có gạch)] từ results_v8_trace/strike_seg/cells.json
    (scripts/strike_seg_prep.py). KHÔNG dùng data/v8_final_inputs: ảnh ở đó đã bị che gạch (ảnh gửi VLM)."""
    rows = json.loads((ROOT / "results_v8_trace/strike_seg/cells.json").read_text(encoding="utf-8"))
    return [(r["split"], r["sid"], None, r["ci"], Path(r["path"]), bool(r["y"])) for r in rows if r["split"] in splits]


def run_unet(seg: StrikeSeg, rows, cache: Path):
    """{"sid#k": (điểm ô, [khung kèm xác suất trung bình "mean"])}; khung lấy ở ngưỡng th để còn lọc lại."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    res = {}
    for n, (sp, sid, i, k, path, *_) in enumerate(rows):
        score, pm, s = seg.predict(Image.open(path))
        boxes = mask_boxes(pm, s, th=seg.th, min_mean=0.0)
        m = pm >= seg.th
        for b in boxes:
            x0, y0, x1, y1 = [max(0, int(round(v * s))) for v in b["bbox"]]
            sel = pm[y0:y1, x0:x1][m[y0:y1, x0:x1]]
            b["mean"] = round(float(sel.mean()), 4) if sel.size else 0.0
        res[f"{sid}#{k}"] = (round(score, 4), boxes)
        if n % 300 == 0:
            print(f"  U-Net {n}/{len(rows)}", flush=True)
    cache.write_text(json.dumps(res), encoding="utf-8")
    return res


def policy(score, boxes, th, th_high, mode, box_mean=0.9, box_w=3.0):
    """Khung được che theo chính sách (khung mean < 0,85 luôn bỏ, như mask_boxes của pipeline)."""
    if score >= th_high:
        return [b for b in boxes if b["mean"] >= 0.85]
    if mode == "box" and score >= th:
        return [b for b in boxes if b["mean"] >= box_mean
                and (b["bbox"][2] - b["bbox"][0]) >= box_w * (b["bbox"][3] - b["bbox"][1])]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--splits", default="dev,test")
    a = ap.parse_args()
    seg = StrikeSeg.load(Path(a.ckpt))
    rows = cells(tuple(a.splits.split(",")))
    tag = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()[:10]
    res = run_unet(seg, rows, ROOT / f"results_v8_trace/strike_seg/policy_cache_{tag}.json")
    print(f"checkpoint {Path(a.ckpt).name} ({tag}), th {seg.th} / th_high {seg.th_high}, {len(rows)} ô")
    for sp in a.splits.split(","):
        rs = [r for r in rows if r[0] == sp]
        pos, neg = [r for r in rs if r[5]], [r for r in rs if not r[5]]
        print(f"\n[{sp}] ô có gạch {len(pos)}, ô sạch {len(neg)}")
        for name, mode, th_high in [("hiện tại (ô >= th_high)", "cell", seg.th_high),
                                    ("ô >= th", "cell", seg.th),
                                    ("theo khung: ô>=th_high, hoặc ô>=th + nét dài chắc", "box", seg.th_high)]:
            def hit(r):
                return bool(policy(*res[f"{r[1]}#{r[3]}"], seg.th, th_high, mode))
            tp, fp = sum(map(hit, pos)), sum(map(hit, neg))
            print(f"  {name:52s} recall {tp}/{len(pos)} = {100 * tp / max(1, len(pos)):5.1f}%   "
                  f"ô sạch bị che {fp}/{len(neg)} = {100 * fp / max(1, len(neg)):4.1f}%")
        grid = [round(0.5 + 0.025 * i, 3) for i in range(20)]   # quét ngưỡng ô (chọn th_high TRÊN DEV)
        cells_ = [(res[f"{r[1]}#{r[3]}"], r[5]) for r in rs]
        print("  ngưỡng ô : " + " ".join(f"{t:>5}" for t in grid))
        for lab, want in (("recall %", True), ("FP ô %  ", False)):
            vals = [100 * sum(1 for (sc, bx), y in cells_ if y == want and policy(sc, bx, t, t, "cell"))
                    / max(1, sum(1 for _, y in cells_ if y == want)) for t in grid]
            print(f"  {lab}: " + " ".join(f"{v:5.1f}" for v in vals))


if __name__ == "__main__":
    main()
