"""Ảnh ô ĐÚNG như cấu hình cuối của khóa luận (lượt v9_full_erase_20261119, CER chuẩn hóa 7,31%) gửi cho mô hình đọc,
để bench đổi mô hình đọc (tools/colab/ocr_bench.py) chấm trên cùng đầu vào với Gemma.

python -X utf8 scripts/export_v8_final_inputs.py [--splits dev,test] [--limit N]
  → data/v8_final_inputs/<split>.jsonl (cùng định dạng data/ft_v8: id, mode crops|tiles, images=[trang, ô...], target)
    + data/v8_final_inputs/img/<id>/c<i>.png

Phát lại Bước 1 + 2b của scripts/run_pipeline_v8.py theo run_mode của lượt đó (page_prep, merge_margin, strike_mode
erase, U-Net 0,67/0,885), bằng chính các hàm của runner:
  run_stage1(prep=True) (cứu trang) → kéo dài ô cuối tới dòng mực thấp nhất (bottom_handwriting_extent) →
  che chữ trong khung gạch đã lưu ở predictions.jsonl của lượt đó (như --strike-from: không cần torch/U-Net).
Kiểm khớp với lượt thật từng trang: số ô = số khung đã lưu, ô kéo dài = margin_extended_into; lệch → dừng.
Khác lượt thật (cố ý): mỗi ô là một ảnh riêng cho mô hình nhỏ đọc từng ô; không có lời nhắc động / chuẩn hóa Bước 5.

--unet CKPT [--grow]: KHÔNG cần lượt Gemma — chạy U-Net trực tiếp đúng như bước 2b của runner ở chế độ erase
(khung của ô có điểm >= th_high, --grow = --erase-grow) → thử U-Net v2 / nới vùng che cho mô hình đọc từng ô trên mọi tập.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from PIL import Image  # noqa: E402

import run_pipeline_v8 as rp8  # noqa: E402
from build_ft_dataset import SETS, load_sources  # noqa: E402
from src.blocks_v8 import bottom_handwriting_extent  # noqa: E402
from src.strike_localize import erase_strikes, grow_boxes  # noqa: E402

_SEG_LOCK = threading.Lock()   # một U-Net dùng chung cho các luồng

FINAL = ROOT / "results_1026_v8/v9_full_erase_20261119"
EXPECTED_MODE = {"page_prep": True, "merge_margin": True, "strike_mode": "erase", "strike_model": "unet"}


def final_records(final: Path = FINAL) -> dict:
    """{sample_id: bản ghi predictions của lượt cuối} (bản không lỗi cuối cùng thắng, như runner). Khung gạch đã lưu là
    khung SAU khi nới (--erase-grow) và của đúng checkpoint U-Net của lượt đó (v1 hay v2), nên phát lại khớp lượt mới."""
    for name in ("run1453", "baigiai"):
        mode = json.loads((final / name / "run_mode.json").read_text(encoding="utf-8"))
        bad = {k: mode.get(k) for k in EXPECTED_MODE if mode.get(k) != EXPECTED_MODE[k]}
        assert not bad, f"{name}/run_mode.json khác cấu hình cuối: {bad}"
        assert not mode.get("erase_page"), f"{name}: lượt che cả ảnh trang — bench đọc từng ô không phát lại phần này"
    out = {}
    for line in (final / "report/merged/predictions.jsonl").read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        if not r.get("error"):
            out[r["sample_id"]] = r
    return out


def unet_boxes(seg, cell_pils, grow: bool) -> list[list[tuple]]:
    """Bước 2b của runner ở chế độ erase: khung U-Net của ô có điểm >= th_high (trên ô GỐC), tuỳ chọn nới khung nét dài."""
    with _SEG_LOCK:
        seg_out = [seg.cell(im) for im in cell_pils]
    sel = [bs if p >= seg.th_high else [] for p, bs in seg_out]
    if grow:
        sel = [grow_boxes(cell_pils[i], [b for b in bs if b.get("mean", 1.0) >= 0.9])
               + [b for b in bs if b.get("mean", 1.0) < 0.9] if bs else bs for i, bs in enumerate(sel)]
    return [[tuple(b["bbox"]) for b in bs] for bs in sel]


def replay(sid: str, path: Path, kind: str, rec: dict | None, work: Path, img_dir: Path, seg=None,
           grow: bool = False) -> dict:
    crops, boxes, margin, cell_pils = rp8.run_stage1(sid, kind, path, work, prep=True)
    page_path = Path(margin["page_path"])                      # ảnh đã làm thẳng nếu trang được cứu
    rel = lambda p: Path(p).resolve().relative_to(ROOT).as_posix()
    if not crops:                                              # lượt thật gửi trang + tiles; bench đọc nguyên trang
        return {"id": sid, "mode": "tiles", "images": [rel(page_path)], "n_crops": 0}
    cells = [im.convert("RGB") for im in cell_pils]
    margin_into = None
    ext = bottom_handwriting_extent(page_path, boxes)
    if ext["has_ink"]:
        with Image.open(page_path) as page:
            cells[-1] = page.convert("RGB").crop((0, boxes[-1][0], page.width, ext["y_end"]))
        margin_into = len(cells) - 1
    if seg is not None:
        saved = unet_boxes(seg, cell_pils, grow)
    else:
        saved = rec.get("strike_boxes") or []
    if seg is None and (len(saved) != len(cells) or rec.get("margin_extended_into") != margin_into):
        raise SystemExit(f"{sid}: phát lại KHÁC lượt cuối (ô {len(cells)} vs {len(saved)}, kéo dài {margin_into} vs "
                         f"{rec.get('margin_extended_into')}) — không dùng dữ liệu này")
    d = img_dir / sid
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (im, bs) in enumerate(zip(cells, saved)):
        im = erase_strikes(im, [{"bbox": tuple(b)} for b in bs]) if bs else im
        im.save(d / f"c{i}.png")
        paths.append(d / f"c{i}.png")
    return {"id": sid, "mode": "crops", "images": [rel(page_path)] + [rel(p) for p in paths], "n_crops": len(paths),
            "erased_cells": sum(bool(b) for b in saved), "margin_extended_into": margin_into}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--out", default="data/v8_final_inputs")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--final", type=Path, default=FINAL, help="thư mục lượt cuối của Gemma (có report/merged/)")
    ap.add_argument("--unet", default=None, help="checkpoint U-Net: chạy bước 2b trực tiếp thay vì dùng khung đã lưu")
    ap.add_argument("--grow", action="store_true", help="với --unet: nới khung nét dài như --erase-grow của runner")
    a = ap.parse_args(argv)
    seg = None
    if a.unet:
        from src.strike_seg import StrikeSeg
        seg = StrikeSeg.load(ROOT / a.unet)
        assert seg is not None, f"không nạp được U-Net {a.unet} (thiếu torch/torchvision?)"
    assert not a.grow or seg is not None, "--grow cần --unet"
    out = ROOT / a.out
    work, img_dir = out / "work", out / "img"
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    meta, _ = load_sources()
    recs = {} if seg is not None else final_records(a.final if a.final.is_absolute() else ROOT / a.final)
    for split in a.splits.split(","):
        ids = sorted(splits[split])[: a.limit]
        missing = [s for s in ids if s not in recs] if seg is None else []
        assert not missing, f"{split}: {len(missing)} trang không có trong lượt cuối, vd {missing[:3]}"
        # nhãn trang để ghi kèm (không dùng để chấm): data/ft_v8/<split> nếu có; gói Colab chỉ có ft_v8 train/dev nên
        # test lấy từ data/v8_final_inputs/test.jsonl (cùng trường id/target)
        tsrc = next(p for p in (ROOT / f"data/ft_v8/{split}.jsonl", ROOT / f"data/v8_final_inputs/{split}.jsonl") if p.exists())
        targets = {r["id"]: r["target"] for r in map(json.loads, tsrc.open(encoding="utf-8"))}

        def one(sid):
            name, kind = meta[sid]
            return {**replay(sid, SETS[name] / "images/test" / f"{sid}.png", kind, recs.get(sid), work, img_dir, seg, a.grow),
                    "split": split, "kind": kind, "target": targets[sid]}
        with ThreadPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, ids))
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{split}: {len(rows)} trang khớp lượt cuối; crops {sum(r['mode'] == 'crops' for r in rows)}, "
              f"ô bị che gạch {sum(r.get('erased_cells', 0) for r in rows)}, "
              f"ô cuối kéo dài {sum(r.get('margin_extended_into') is not None for r in rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
