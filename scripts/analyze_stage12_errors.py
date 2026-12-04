"""Phân loại lỗi còn lại của bước 1 (xử lý ảnh) và bước 2 (mô hình nhỏ) trên TOÀN BỘ trang có nhãn, kèm nguyên nhân.

Bước 1a  Tách ô: trang nào không tách được (rơi về đọc nguyên trang) và vì sao; tách được nhưng số ô khác số câu trong khung.
Bước 1b  Chữ tràn lề dưới: luật cũ (detect_bottom_margin_overflow) và luật kéo dài khung (bottom_handwriting_extent)
         so với nhãn (trang có câu "ngoai_khung" dưới bảng); nguyên nhân bỏ sót.
Bước 2   ConvMLP gạch xóa và MLP ô trống (giá trị trong trace v8) so với nhãn từng ô; nguyên nhân bỏ sót / báo nhầm.
    python -X utf8 scripts/analyze_stage12_errors.py  -> docs/v8_walkthrough/strike_eval/stage12_errors.json
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.blocks import MAX_RATIO, MIN_BLOCK  # noqa: E402
from src.blocks_flex import ALLOWED_BLOCKS, _line_bands, detect_blocks_flex  # noqa: E402
from src.blocks_v8 import bottom_handwriting_extent, detect_bottom_margin_overflow  # noqa: E402

DS = {"run1453": "data/baigiai_2026_10_26_run1453", "baigiai": "data/baigiai"}
TRACE = ROOT / "results_1026_v8/v8_full_20261114"
OUT = ROOT / "docs/v8_walkthrough/strike_eval/stage12_errors.json"
MATH_RX = re.compile(r"\\frac|\\theta|\\phi|\\emptyset|\\neq|\\sqrt|\\overline|=|\\Rightarrow|\\rightarrow|\^|_")
CLEAN = re.compile(r"\s|\$|\\[a-zA-Z]+|[{}]")


def layout_reason(img: Path, kind: str) -> tuple[str, list]:
    """Lý do tách ô thất bại, đi theo đúng các bước của detect_blocks_flex + ALLOWED_BLOCKS."""
    bands, h, _ = _line_bands(Image.open(img).convert("L"))
    if len(bands) < 2:
        return "không thấy đủ 2 đường kẻ ngang của bảng", []
    spans = [(a + 1, b) for (_, a), (b, _) in zip(bands, bands[1:]) if b - a - 1 >= MIN_BLOCK * h]
    if not spans:
        return "các đường kẻ quá sát nhau (không có ô cao ≥ 6% trang)", []
    boxes = detect_blocks_flex(img)
    if not boxes:
        hs = [b - a for a, b in spans]
        return ("ô cao/thấp chênh > 1,6 lần (dò thiếu hoặc thừa đường kẻ)" if max(hs) > MAX_RATIO * min(hs)
                else "dưới 2 ô hợp lệ"), []
    if len(boxes) not in ALLOWED_BLOCKS.get(kind, (2, 3, 5)):
        return f"số ô {len(boxes)} không đúng mẫu phiếu {kind}", boxes
    return "", boxes


def conf(rows, key):
    tp = sum(r["y"] and r[key] for r in rows); fn = sum(r["y"] and not r[key] for r in rows)
    fp = sum(r[key] and not r["y"] for r in rows)
    return {"TP": tp, "FN": fn, "FP": fp, "TN": len(rows) - tp - fn - fp,
            "recall": round(tp / max(1, tp + fn), 4), "precision": round(tp / max(1, tp + fp), 4)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    gt = lambda sid: ROOT / "data/gt_v3/final" / f"{sid}.json"  # noqa: E731
    # ------------------------------------------------------------------ bước 1a, 1b
    lay, mism, ex = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    mrg, seen = [], set()
    for droot in DS.values():
        for r in csv.DictReader(open(ROOT / droot / "metadata.csv", encoding="utf-8-sig")):
            sid, kind = r["sample_id"], r["content_type"].removeprefix("phieu_")
            img = ROOT / droot / "images/test" / f"{sid}.png"
            if sid in seen or not gt(sid).exists() or not img.exists():
                continue
            seen.add(sid)
            cau = json.loads(gt(sid).read_text(encoding="utf-8"))["cau"]
            inside = [q for q in cau if q.get("vung") != "ngoai_khung"]
            reason, boxes = layout_reason(img, kind)
            if reason:
                lay[reason] += 1; ex[reason].append(sid)
            elif len(boxes) != len(inside):
                c = "cắt THIẾU ô so với nhãn (2 câu chung 1 ô / thiếu đường kẻ)" if len(boxes) < len(inside) \
                    else "cắt THỪA ô so với nhãn (đường kẻ đôi / ô bỏ trống không có câu)"
                mism[c] += 1; ex[c].append(sid)
            nk = [q for q in cau if q.get("vung") == "ngoai_khung"]
            notes = " ".join((q.get("ghi_chu") or "").lower() for q in nk)
            right_only = bool(nk) and "phải" in notes and not any(w in notes for w in ("dưới", "đáy", "cuối"))
            ok_boxes = boxes if not reason else []
            old = detect_bottom_margin_overflow(img, ok_boxes or None)
            new = bottom_handwriting_extent(img, ok_boxes)
            mrg.append(dict(sid=sid, y=bool(nk) and not right_only, right=right_only, table=bool(ok_boxes),
                            old=old["has_margin_bottom_crop"], new=new["has_ink"], rows=new["rows"]))
    fn_cause, fp_cause = collections.Counter(), collections.Counter()
    for r in mrg:
        if r["y"] and not r["new"]:
            c = ("không tách được bảng → không có mốc đáy bảng" if not r["table"] else
                 "không có mực dưới đáy bảng (chữ 'ngoài khung' thật ra nằm lề phải / trong ô)" if r["rows"] == 0 else
                 "mực dưới bảng quá ít (< 3 hàng: chỉ 1 dấu, 1 số)")
            fn_cause[c] += 1; ex["lề · " + c].append(r["sid"])
        if r["new"] and not r["y"]:
            fp_cause["dải mỏng < 15 hàng: dòng kẻ chấm / viền ô in mờ, đứt đoạn (phủ < 55% bề rộng nên lọt lọc dòng kẻ)"
                     if r["rows"] < 15 else "dải ≥ 15 hàng: chữ ký, số trang, vết gấp, ô in tiếp bên dưới bảng"] += 1
    res = {"buoc1a_tach_o": {"so_trang": len(seen), "khong_tach_duoc": dict(lay.most_common()),
                             "tach_duoc_nhung_lech_so_cau": dict(mism.most_common())},
           "buoc1b_le_duoi": {"so_trang": len(mrg), "nhan_ngoai_khung_duoi_bang": sum(r["y"] for r in mrg),
                              "nhan_chi_le_phai": sum(r["right"] for r in mrg),
                              "luat_cu": conf(mrg, "old"), "luat_keo_dai_khung": conf(mrg, "new"),
                              "bo_sot_luat_moi": dict(fn_cause), "bao_nham_luat_moi": dict(fp_cause)}}
    # ------------------------------------------------------------------ bước 2
    cx, bl, n_cells, skipped = collections.Counter(), collections.Counter(), collections.Counter(), 0
    cm = {k: collections.Counter() for k in ("cx", "bl")}
    seen = set()
    for ds in DS:
        for line in open(TRACE / ds / "trace_v8.jsonl", encoding="utf-8"):
            p = json.loads(line)
            sid = p["sample_id"]
            if sid in seen or not gt(sid).exists():
                continue
            seen.add(sid)
            inside = [q for q in json.loads(gt(sid).read_text(encoding="utf-8"))["cau"] if q.get("vung") != "ngoai_khung"]
            if len(inside) != len(p["cells"]):
                skipped += 1
                continue
            for c, q in zip(p["cells"], inside):
                s2, sp = c["stage2"], p.get("split", "?")
                text = q.get("noi_dung") or ""
                gx = q.get("gach_xoa") or []
                legible = [CLEAN.sub("", x) for x in gx if "không đọc được" not in x]
                y, pr = bool(gx), s2["crossout_prob"] >= 0.5
                n_cells[sp] += 1
                cm["cx"][("T" if y == pr else "F") + ("P" if pr else "N")] += 1
                if y and not pr:
                    L = max(map(len, legible)) if legible else 0
                    cx["BỎ SÓT · " + ("chỉ tô đen / không đọc được" if not legible else "gạch ngắn ≤ 3 ký tự" if L <= 3
                                       else "gạch 4–10 ký tự" if L <= 10 else "gạch dài > 10 ký tự")] += 1
                if pr and not y:
                    cx["BÁO NHẦM · " + ("dấu = / mũi tên / gạch phân số" if re.search(r"=|\\Rightarrow|\\rightarrow|\\to|\\frac", text) else
                                         "nét ngang dài không phải gạch (dòng kẻ sót, nét nối, gạch t/đ)"
                                         if s2["strike_span_width_ratio"] >= 0.15 else
                                         "mực dày / chữ tô đậm")] += 1
                yb, pb = bool(q.get("trong")) or not text.strip(), bool(s2.get("blank_candidate"))
                cm["bl"][("T" if yb == pb else "F") + ("P" if pb else "N")] += 1
                if yb and not pb:
                    bl["BỎ SÓT ô trống · " + ("viết rồi gạch hết (nhãn có gach_xoa)" if q.get("gach_xoa") else
                                              "ít mực như ô trống đúng (≤ 0,03) nhưng xác suất < ngưỡng an toàn 0,97"
                                              if s2["ink_ratio"] <= 0.03 else
                                              "nhiều mực: viết rồi tẩy, vết bẩn, nét lấn từ ô bên cạnh")] += 1
                if pb and not yb:
                    bl["BÁO NHẦM ô trống · " + ("chữ rất ngắn (≤ 3 ký tự)" if len(CLEAN.sub("", text)) <= 3 else "ô có chữ")] += 1
    res["buoc2_mo_hinh_nho"] = {"so_o": dict(n_cells), "bo_qua_trang_lech_so_o": skipped,
                                "convmlp_ma_tran": dict(cm["cx"]), "convmlp_loi": dict(cx.most_common()),
                                "blank_ma_tran": dict(cm["bl"]), "blank_loi": dict(bl.most_common())}
    res["vi_du"] = {k: v[:6] for k, v in ex.items()}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "vi_du"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
