"""Chuẩn bị phân xử MÙ các đoạn nhãn không chắc (khong_chac / [không đọc được]) trong gt_v3 cho một run v8.

Mỗi đoạn -> 1 câu hỏi: ảnh ô + ngữ cảnh nhãn với đoạn bị che ⟦?⟧ + các phương án X1..Xn xáo trộn
(cách đọc của nhãn, phuong_an_khac, cách Gemma đọc). Người/agent phân xử không biết phương án nào của ai.

  python -X utf8 scripts/adjudicate_unsure_prep.py --trace <trace_all.jsonl> --out <dir> [--cells-per-batch 60]

Ghi <dir>/img/*.jpg, <dir>/batch_XX.json (đưa cho agent), <dir>/_key.json (nguồn của từng phương án, KHÔNG đưa ra).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import align_physical  # noqa: E402
from scripts.evaluate_gt_v2 import nth_occurrence  # noqa: E402

UNREADABLE = "[không đọc được]"
PUNCT = ".,;:()[]"
IMG_DIRS = [ROOT / "data/baigiai_2026_10_26_run1453/images", ROOT / "data/baigiai/images"]


def find_image(sid: str) -> Path | None:
    for d in IMG_DIRS:
        hits = list(d.glob(f"*/{sid}.png"))
        if hits:
            return hits[0]
    return None


def map_pos(ops, i: int) -> int:
    """Vị trí ký tự i của nhãn -> vị trí tương ứng trong dự đoán (theo opcodes Levenshtein)."""
    for tag, i1, i2, j1, j2 in ops:
        if i1 <= i < i2:
            return j1 + min(i - i1, j2 - j1 - 1) if tag in ("equal", "replace") else j1
    return ops[-1][4] if ops else 0


def pred_segment(gt: str, pred: str, start: int, end: int) -> str:
    """Đoạn Gemma đọc tương ứng gt[start:end], nới ra tới ranh giới từ."""
    if not pred:
        return ""
    ops = Levenshtein.opcodes(gt, pred).as_list()
    a = map_pos(ops, start)
    b = max(map_pos(ops, max(end - 1, start)) + 1, a)
    while a > 0 and start > 0 and not pred[a - 1].isspace() and not gt[start - 1].isspace():
        a -= 1
    while b < len(pred) and end < len(gt) and not pred[b].isspace() and not gt[end].isspace():
        b += 1
    return pred[a:b].strip()


def spans_of(cell: dict) -> list[tuple[int, int, str, list[str]]]:
    """(start, end, cách đọc nhãn, phương án khác) trên noi_dung gốc."""
    text = cell.get("noi_dung") or ""
    out = []
    for it in cell.get("khong_chac") or []:
        if it.get("truong", "noi_dung") != "noi_dung" or not it.get("doan"):
            continue
        n = it.get("lan_xuat_hien", 1)
        pos = nth_occurrence(text, it["doan"], n if isinstance(n, int) and not isinstance(n, bool) else 1)
        if pos < 0:
            continue
        out.append((pos, pos + len(it["doan"]), it["doan"], [a for a in it.get("phuong_an_khac") or [] if a]))
    pos = text.find(UNREADABLE)
    while pos >= 0:
        if not any(s <= pos < e for s, e, _, _ in out):
            out.append((pos, pos + len(UNREADABLE), UNREADABLE, []))
        pos = text.find(UNREADABLE, pos + 1)
    return sorted(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cells-per-batch", type=int, default=60)
    ap.add_argument("--raw-trace", type=Path, action="append", default=[],
                    help="trace_v8.jsonl gốc của run (có bbox; trace của inspect_v8_trace đã xoá bbox). Lặp lại được.")
    ap.add_argument("--pad", type=int, default=40, help="Nới khung ô (px) mỗi phía")
    args = ap.parse_args(argv)
    boxes: dict[tuple[str, int], list] = {}
    for rt in args.raw_trace:
        for line in rt.read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            gt_cau = json.loads((ROOT / "data/gt_v3/final" / f"{p['sample_id']}.json").read_text(encoding="utf-8"))["cau"] \
                if (ROOT / "data/gt_v3/final" / f"{p['sample_id']}.json").exists() else []
            pair = dict(align_physical([str(g.get("so_cau") or "?") for g in gt_cau],
                                       [c["so_cau_final"] for c in p.get("cells") or []]))
            for g_idx, p_idx in pair.items():
                if p_idx is not None and p_idx < len(p["cells"]):
                    boxes[(p["sample_id"], g_idx)] = p["cells"][p_idx]["stage1"].get("bbox")
    (args.out / "img").mkdir(parents=True, exist_ok=True)
    gt_dir = ROOT / "data/gt_v3/final"
    cells, key, no_box = [], {}, 0
    for line in args.trace.read_text(encoding="utf-8").splitlines():
        page = json.loads(line)
        sid = page["sample_id"]
        gt = json.loads((gt_dir / f"{sid}.json").read_text(encoding="utf-8"))
        img_path = find_image(sid)
        for c in page["cells"]:
            idx = c["cell_idx"]
            gcell = gt["cau"][idx]
            spans = spans_of(gcell)
            if not spans or img_path is None:
                continue
            gtext = gcell.get("noi_dung") or ""
            pred = c["stage5"].get("after_canon") or ""
            im = Image.open(img_path).convert("RGB")
            bbox = boxes.get((sid, idx)) or c["stage1"].get("bbox")
            if bbox and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                x0, y0, x1, y1 = bbox
                im = im.crop((max(x0 - args.pad, 0), max(y0 - args.pad, 0),
                              min(x1 + args.pad, im.width), min(y1 + args.pad, im.height)))
            else:
                no_box += 1
            im.thumbnail((1600, 1600))
            cid = f"{sid}_c{idx}"
            im.save(args.out / "img" / f"{cid}.jpg", quality=82)
            items = []
            for k, (s, e, reading, alts) in enumerate(spans):
                seg = pred_segment(gtext, pred, s, e)
                while seg and seg[0] in PUNCT and not reading.startswith(seg[0]):
                    seg = seg[1:].lstrip()
                while seg and seg[-1] in PUNCT and not reading.endswith(seg[-1]):
                    seg = seg[:-1].rstrip()
                sources: dict[str, list[str]] = {}
                for src, txt in [("gt", reading)] + [(f"alt{i}", a) for i, a in enumerate(alts)] + [("gemma", seg)]:
                    if txt and txt != UNREADABLE:
                        sources.setdefault(txt, []).append(src)
                opts = list(sources)
                random.Random(hashlib.md5(f"{cid}_{k}".encode()).hexdigest()).shuffle(opts)
                iid = f"{cid}_s{k}"
                items.append({"item_id": iid, "context": gtext[:s] + "⟦?⟧" + gtext[e:],
                              "options": {f"X{i + 1}": o for i, o in enumerate(opts)}})
                key[iid] = {"sid": sid, "cell": idx, "start": s, "end": e, "gt_reading": reading,
                            "gemma_seg": seg, "options": {f"X{i + 1}": sources[o] for i, o in enumerate(opts)},
                            "texts": {f"X{i + 1}": o for i, o in enumerate(opts)}}
            cells.append({"cell_id": cid, "image": str((args.out / "img" / f"{cid}.jpg").resolve()), "items": items})
    for b in range(0, len(cells), args.cells_per_batch):
        (args.out / f"batch_{b // args.cells_per_batch:02d}.json").write_text(
            json.dumps(cells[b:b + args.cells_per_batch], ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "_key.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print(f"{len(cells)} ô ({no_box} không có khung, dùng cả trang), {len(key)} đoạn, "
          f"{-(-len(cells) // args.cells_per_batch)} lô -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
