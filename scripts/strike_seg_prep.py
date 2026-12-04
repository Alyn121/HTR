"""Chuẩn bị dữ liệu cho mô hình phân đoạn nét gạch (scripts/strike_seg_train.py), chạy bằng môi trường của dự án.

Ghi results_v8_trace/strike_seg/cells.json: mọi ô thật của gt_v3 (train/dev/test) có ảnh cắt khớp nhãn, kèm
  y (nhãn có gach_xoa), clean (ô sạch dùng để vẽ gạch tổng hợp: >= 3 ký tự, không gạch, không đoạn chưa chắc),
  unsure (khong_chac), mlp (xác suất ConvMLP lượt v8), units/oy/ox (vị trí từ ở 1/2 độ phân giải, chỉ ô sạch).
    python -X utf8 scripts/strike_seg_prep.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results_v8_trace/strike_seg"


def _units(path: str):
    from PIL import Image
    import eval_strike_localize as E
    u, oy, ox = E.word_units(Image.open(path).convert("RGB"))
    return [list(map(int, x)) for x in u], int(oy), int(ox)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import eval_strike_localize as E
    from make_synth_crossout import clean_cell
    probs = {}
    for ds in E.DS:
        for line in open(E.TRACE / ds / "trace_v8.jsonl", encoding="utf-8"):
            q = json.loads(line)
            probs[q["sample_id"]] = [c["stage2"]["crossout_prob"] for c in q["cells"]]
    rows = []
    for split in ("train", "dev", "test"):
        for sid in sorted(E.SPLITS[split]):
            cells = E.page_cells(sid) or []
            pr = probs.get(sid)
            for i, (cp, q) in enumerate(cells):
                rows.append({"path": str(cp), "split": split, "sid": sid, "ci": i, "y": bool(q.get("gach_xoa")),
                             "clean": clean_cell(q), "unsure": bool(q.get("khong_chac")),
                             "mlp": pr[i] if pr and len(pr) == len(cells) else None})
    todo = [r for r in rows if r["clean"]]
    with ProcessPoolExecutor() as ex:
        for r, (u, oy, ox) in zip(todo, ex.map(_units, [r["path"] for r in todo], chunksize=16)):
            r.update(units=u, oy=oy, ox=ox)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cells.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    for s in ("train", "dev", "test"):
        sub = [r for r in rows if r["split"] == s]
        print(s, len(sub), "ô |", sum(r["y"] for r in sub), "có gạch |", sum(r["clean"] for r in sub), "ô sạch")


if __name__ == "__main__":
    main()
