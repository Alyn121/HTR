"""Tổng hợp phân xử mù các đoạn nhãn không chắc (adjudicate_unsure_prep.py + verdict_*.jsonl của agent).

  python -X utf8 scripts/adjudicate_unsure_report.py --dir <unsure_adj> --trace <trace_all.jsonl>

Lượt 1 = verdict_XX.jsonl; lượt 2 (tuỳ chọn) = verdict2_XX.jsonl chỉ cho các đoạn lượt 1 không chọn cách đọc của nhãn.
Đoạn có lượt 2 mà hai lượt không khớp -> TRANH_CHAP (giữ nhãn). Ghi <dir>/report.json, <dir>/spans.csv,
<dir>/resolved_cells.jsonl (nhãn ô đã thay các đoạn phân xử được) và in bảng tóm tắt.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_run1453 import norm_key  # noqa: E402
from scripts.inspect_v8_trace import cell_cer, leaked_struck  # noqa: E402
from src.pipeline_logger import (CellEvalAttribution, CellTraceRecord, Stage1CellTrace, Stage2FlagsTrace,  # noqa: E402
                                 Stage3Pass1Trace, Stage4AuditTrace, Stage5PostTrace, classify_remaining_error,
                                 map_cause_to_blame_group)

RESOLVED = ("NHAN_DUNG", "NHAN_DUNG_SAU_LUOT2", "NHAN_SAI", "NHAN_SAI_CHUA_LUOT2")


def load_verdicts(d: Path, prefix: str) -> dict[str, dict]:
    out = {}
    for f in sorted(d.glob(f"{prefix}_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                v = json.loads(line)
            except ValueError:
                continue
            out[v["item_id"]] = v
    return out


def reading_of(v: dict | None, k: dict) -> str | None:
    """Chuỗi agent chọn; '' nếu STRUCK; None nếu không có / UNREADABLE."""
    if not v:
        return None
    c = (v.get("choice") or "").strip()
    if c in k["texts"]:
        return k["texts"][c]
    if c == "OTHER" and (v.get("text") or "").strip():
        return v["text"].strip()
    if c == "STRUCK":
        return ""
    return None


def same(a: str, b: str) -> bool:
    return norm_key(a) == norm_key(b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--trace", required=True, type=Path)
    args = ap.parse_args(argv)
    key = json.loads((args.dir / "_key.json").read_text(encoding="utf-8"))
    v1, v2 = load_verdicts(args.dir, "verdict"), load_verdicts(args.dir, "verdict2")

    span_rows, cnt = [], collections.Counter()
    by_cell: dict[tuple, list] = collections.defaultdict(list)
    unresolved = set()
    for iid, k in key.items():
        r1 = reading_of(v1.get(iid), k)
        final = None
        if iid not in v1:
            status = "CHUA_CHAM"
        elif r1 is None:
            status = "KHONG_DOC_DUOC"
        elif same(r1, k["gt_reading"]):
            status, final = "NHAN_DUNG", k["gt_reading"]
        elif iid in v2:
            r2 = reading_of(v2[iid], k)
            if r2 is not None and same(r1, r2):
                status, final = "NHAN_SAI", r1
            elif r2 is not None and same(r2, k["gt_reading"]):
                status, final = "NHAN_DUNG_SAU_LUOT2", k["gt_reading"]
            else:
                status = "TRANH_CHAP"
        else:
            status, final = "NHAN_SAI_CHUA_LUOT2", r1
        ck = (k["sid"], k["cell"])
        by_cell[ck]  # ô nào có đoạn không chắc đều được chấm lại
        if final is None:
            unresolved.add(ck)
            gem_status = "?"
        else:
            gem_status = "GEMMA_DUNG" if same(k["gemma_seg"], final) else "GEMMA_SAI"
            if status.startswith("NHAN_SAI"):
                by_cell[ck].append((k["start"], k["end"], final))
        cnt[status] += 1
        cnt[(status, gem_status)] += 1
        span_rows.append({"item_id": iid, "sid": k["sid"], "cell": k["cell"], "status": status, "gemma": gem_status,
                          "gt_reading": k["gt_reading"], "final": "" if final is None else final,
                          "gemma_seg": k["gemma_seg"], "conf1": (v1.get(iid) or {}).get("conf", "")})

    # Ô: thay các đoạn nhãn sai bằng cách đọc đã phân xử rồi chấm lại Gemma.
    gt_dir = ROOT / "data/gt_v3/final"
    cell_rows, causes, blames = [], collections.Counter(), collections.Counter()
    ed_old = ed_new = 0
    for line in args.trace.read_text(encoding="utf-8").splitlines():
        page = json.loads(line)
        sid = page["sample_id"]
        cau = None
        for c in page["cells"]:
            ck = (sid, c["cell_idx"])
            if ck not in by_cell:
                continue
            cau = cau or json.loads((gt_dir / f"{sid}.json").read_text(encoding="utf-8"))["cau"]
            orig = cau[c["cell_idx"]].get("noi_dung") or ""
            text, last = orig, len(orig) + 1
            for s, e, rep in sorted(by_cell[ck], reverse=True):
                if e <= last:  # bỏ đoạn chồng lấn
                    text, last = text[:s] + rep + text[e:], s
            pred = c["stage5"].get("after_canon") or ""
            old = Levenshtein.distance(norm_key(orig), norm_key(pred))
            new = Levenshtein.distance(norm_key(text), norm_key(pred))
            ed_old, ed_new = ed_old + old, ed_new + new
            a = c["attribution"]
            rec = CellTraceRecord(cell_idx=c["cell_idx"], so_cau_final=c["so_cau_final"],
                                  stage1=Stage1CellTrace(**{**c["stage1"], "bbox": None}),
                                  stage2=Stage2FlagsTrace(**c["stage2"]), stage3=Stage3Pass1Trace(**c["stage3"]),
                                  stage4=Stage4AuditTrace(**c["stage4"]), stage5=Stage5PostTrace(**c["stage5"]))
            cer3, cer5 = cell_cer(text, rec.stage3.clean_body), cell_cer(text, pred)
            attr = CellEvalAttribution(gt_so_cau=a["gt_so_cau"], gt_noi_dung=text, gt_gach_xoa=a["gt_gach_xoa"],
                                       gt_vung=a["gt_vung"], gt_unsure=ck in unresolved, cer_stage3=cer3,
                                       cer_stage4=cer3, cer_stage5=cer5, delta_cer_stage5=round(cer5 - cer3, 4),
                                       leaked_gach_xoa=leaked_struck(text, a["gt_gach_xoa"], pred))
            cause = classify_remaining_error(rec, attr)
            causes[cause] += 1
            blames[map_cause_to_blame_group(cause)] += 1
            cell_rows.append({"sid": sid, "cell": c["cell_idx"], "old_cause": a["remaining_error_root_cause"],
                              "new_cause": cause, "edits_old": old, "edits_new": new, "resolved_gt": text})

    with (args.dir / "spans.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(span_rows[0]))
        w.writeheader()
        w.writerows(span_rows)
    with (args.dir / "resolved_cells.jsonl").open("w", encoding="utf-8") as f:
        for r in cell_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {"spans": len(key), "span_status": {k: v for k, v in cnt.items() if isinstance(k, str)},
           "span_status_x_gemma": {f"{k[0]}|{k[1]}": v for k, v in cnt.items() if isinstance(k, tuple)},
           "cells": len(cell_rows), "cell_causes_after": dict(causes.most_common()),
           "cell_blame_after": dict(blames.most_common()),
           "edits_vs_old_gt": ed_old, "edits_vs_resolved_gt": ed_new}
    (args.dir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
