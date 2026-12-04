"""Đo bước 1 (tách ô) trước/sau đợt 1 xử lý ảnh (src/page_prep.split_page) trên mọi trang có nhãn gt_v3.

Một trang "đúng" khi số ô cắt được nằm trong mẫu phiếu (ALLOWED_BLOCKS) VÀ bằng số câu trong khung của nhãn.
"Sai nguy hiểm" = số ô hợp lệ nhưng khác nhãn (pipeline sẽ tin và căn lệch ô). Chỉ trang bộ cũ hỏng mới chạy lại.
    python -X utf8 scripts/eval_layout_v9.py  -> docs/v8_walkthrough/layout_v9/summary.json + ảnh trang được cứu
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.blocks_flex import ALLOWED_BLOCKS, detect_blocks_flex  # noqa: E402
from src.page_prep import split_page  # noqa: E402

DS = {"run1453": "data/baigiai_2026_10_26_run1453", "baigiai": "data/baigiai"}
OUT = ROOT / "docs/v8_walkthrough/layout_v9"
WORK = ROOT / "results_v8_trace/layout_v9"
SPLITS = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
SPLIT_OF = {sid: s for s, ids in SPLITS.items() for sid in ids}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    stats = collections.defaultdict(collections.Counter)
    rows, seen = [], set()
    for droot in DS.values():
        for r in csv.DictReader(open(ROOT / droot / "metadata.csv", encoding="utf-8-sig")):
            sid, kind = r["sample_id"], r["content_type"].removeprefix("phieu_")
            gt = ROOT / "data/gt_v3/final" / f"{sid}.json"
            img = ROOT / droot / "images/test" / f"{sid}.png"
            if sid in seen or not gt.exists() or not img.exists():
                continue
            seen.add(sid)
            n_gt = sum(q.get("vung") != "ngoai_khung" for q in json.loads(gt.read_text(encoding="utf-8"))["cau"])
            old = detect_blocks_flex(img)
            old_ok = len(old) in ALLOWED_BLOCKS.get(kind, (2, 3, 5))
            if old_ok:
                new, used, info = old, img, {"layout": "flex"}
            else:
                new, used, info = split_page(img, kind, WORK)
            new_ok = len(new) in ALLOWED_BLOCKS.get(kind, (2, 3, 5))
            sp = SPLIT_OF.get(sid, "?")
            for key, val in (("cu_tach_duoc", old_ok), ("cu_dung_so_cau", old_ok and len(old) == n_gt),
                             ("moi_tach_duoc", new_ok), ("moi_dung_so_cau", new_ok and len(new) == n_gt),
                             ("moi_sai_nguy_hiem", new_ok and len(new) != n_gt), ("trang", True)):
                stats[sp][key] += bool(val)
                stats["tat_ca"][key] += bool(val)
            if not old_ok:
                rows.append({"sid": sid, "split": sp, "kind": kind, "n_gt": n_gt, "n_new": len(new),
                             **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}})
                if new_ok:
                    im = Image.open(used).convert("RGB")
                    d = ImageDraw.Draw(im)
                    for y0, y1 in new:
                        d.rectangle((4, y0, im.width - 4, y1), outline=(0, 160, 0) if len(new) == n_gt else (220, 0, 0),
                                    width=6)
                    im.thumbnail((900, 900))
                    im.save(OUT / f"cuu_{sid}.jpg", quality=80)
    summary = {"so_trang": {k: dict(v) for k, v in stats.items()},
               "trang_bo_cu_hong": rows,
               "cach_cuu": dict(collections.Counter(r["layout"] for r in rows)),
               "xoay_180": sum(bool(r.get("flip")) for r in rows)}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in summary["so_trang"].items():
        print(k, v)
    print("cách cứu:", summary["cach_cuu"], "| xoay 180°:", summary["xoay_180"])


if __name__ == "__main__":
    main()
