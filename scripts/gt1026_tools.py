"""Công cụ GT bộ baigiai_2026_10_26: kiểm tra schema, so hai bản đọc mù, xuất bản phát hành.

  python scripts/gt1026_tools.py ingest <A|B|final> <file_lô.json>  # kiểm tra + tách lô thành từng trang
  python scripts/gt1026_tools.py validate <A|B|final> <id> [<id> ...]
  python scripts/gt1026_tools.py diff <id> [<id> ...]          # in bảng lệch A/B theo ô
  python scripts/gt1026_tools.py status                         # tiến độ đọc/phân xử
  python scripts/gt1026_tools.py export                         # final/ -> ground_truth.jsonl, labels, manifest

Thư mục: data/baigiai_2026_10_26/_work/reads/{A,B}/<id>.json, _work/final/<id>.json
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data" / "baigiai_2026_10_26"
WORK = DS / "_work"
SRC = Path("D:/Data/HTR/htr-anh-bai-lam-2026-10-26/htr-anh-bai-lam-2026-10-26")
CELL_KEYS = {"so_cau", "omr", "noi_dung", "trong", "gach_xoa", "khong_chac", "ghi_chu", "vung"}
UNC_KEYS = {"truong", "doan", "phuong_an_khac", "ly_do", "lan_xuat_hien"}
STATES = {"agreed", "adjudicated", "ambiguous"}
SINGLE_REVIEW = "single_read_image_review"


def kiem_tra_nguon_final(d: dict, sid: str) -> list[str]:
    """Check review provenance; this cannot establish that vision judgments are correct."""
    if d.get('quy_trinh') not in (None, 'double_blind_read+adjudication', SINGLE_REVIEW):
        return ['quy_trinh không hợp lệ']
    if d.get('quy_trinh') != SINGLE_REVIEW:
        return [] if all((WORK/'reads'/k/f'{sid}.json').exists() for k in ('A','B')) else ['final thiếu bản A/B']
    ev = d.get('kiem_anh')
    if not isinstance(ev, dict):
        return ['thiếu metadata kiem_anh']
    errors = []
    kind = ev.get('ban_doc')
    if kind not in ('A', 'B'):
        return ['kiem_anh.ban_doc phải là A/B']
    read = WORK/'reads'/kind/f'{sid}.json'
    src = SRC/d.get('file','')
    if not read.is_file() or ev.get('ban_doc_sha256') != sha(read):
        errors.append('bản đọc thiếu hoặc hash đã thay đổi')
    if not src.is_file() or ev.get('anh_goc_sha256') != sha(src):
        errors.append('ảnh gốc thiếu hoặc hash không khớp')
    expected = {p.name for p in (WORK/'strips').glob(f'{sid}_s*.png')}
    expected.add(f'{sid}_page.png')
    viewed = ev.get('anh_da_xem', [])
    if not isinstance(viewed,list) or not all(isinstance(n,str) for n in viewed) or not expected.issubset(set(viewed)):
        errors.append('metadata chưa ghi đủ page và mọi strip')
    if not ev.get('nguoi_kiem') or not ev.get('ghi_chu'):
        errors.append('thiếu người kiểm hoặc ghi chú kiểm ảnh')
    if 'agreed' in d.get('trang_thai',[]):
        errors.append('một bản đọc không được gán agreed')
    return errors


def norm(s: str | None) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in s.strip().splitlines())


def load(kind: str, sid: str) -> dict:
    sub = WORK / ("final" if kind == "final" else f"reads/{kind}")
    return json.loads((sub / f"{sid}.json").read_text(encoding="utf-8"))


def kiem_tra(d: dict, sid: str, final: bool = False) -> list[str]:
    loi = []
    if d.get("id") != sid:
        loi.append(f"id={d.get('id')!r} khác {sid}")
    lop, bai = sid.split("_")[0], sid.split("_")[1]
    if d.get("file") != f"{lop}/{bai}/{sid}.png":
        loi.append("file sai")
    if d.get("loai_phieu") not in ("A", "B"):
        loi.append("loai_phieu phải là A/B")
    cau = d.get("cau")
    if not isinstance(cau, list) or not cau:
        return loi + ["cau rỗng"]
    if final and len(d.get("trang_thai", [])) != len(cau):
        loi.append("trang_thai phải có đúng một giá trị mỗi ô")
    for i, st in enumerate(d.get("trang_thai", []) if final else []):
        if st not in STATES:
            loi.append(f"ô {i}: trang_thai {st!r} không hợp lệ")
    for i, c in enumerate(cau):
        extra = set(c) - CELL_KEYS
        if extra:
            loi.append(f"ô {i}: trường lạ {sorted(extra)}")
        for k in ("so_cau", "omr"):
            if c.get(k) is not None and not isinstance(c.get(k), str):
                loi.append(f"ô {i}: {k} phải là chuỗi/null")
        if not isinstance(c.get("noi_dung"), str):
            loi.append(f"ô {i}: noi_dung phải là chuỗi")
            continue
        if c["noi_dung"] != unicodedata.normalize("NFC", c["noi_dung"]):
            loi.append(f"ô {i}: noi_dung chưa NFC")
        if c.get("trong") is True and c["noi_dung"].strip():
            loi.append(f"ô {i}: trong=true nhưng có nội dung")
        if d.get("loai_phieu") == "A" and c.get("omr") is not None:
            loi.append(f"ô {i}: phiếu A phải có omr=null")
        if c["noi_dung"].count("$") % 2:
            loi.append(f"ô {i}: số dấu $ lẻ")
        if c.get("vung") not in (None, "o", "ngoai_khung"):
            loi.append(f"ô {i}: vung không hợp lệ")
        if not isinstance(c.get("gach_xoa", []), list):
            loi.append(f"ô {i}: gach_xoa phải là danh sách")
        if final:
            state = d.get("trang_thai", [])[i] if i < len(d.get("trang_thai", [])) else None
            if bool(c.get("khong_chac")) != (state == "ambiguous"):
                loi.append(f"ô {i}: khong_chac không khớp trạng thái ambiguous")
            if "[không đọc được]" in c["noi_dung"] and state != "ambiguous":
                loi.append(f"ô {i}: nội dung không đọc được phải là ambiguous")
        for u in c.get("khong_chac", []):
            if set(u) - UNC_KEYS:
                loi.append(f"ô {i}: khong_chac có trường lạ {sorted(set(u) - UNC_KEYS)}")
            truong = u.get("truong", "noi_dung")
            nguon = c.get(truong) or ""
            if u.get("doan", "") not in nguon or not u.get("doan"):
                loi.append(f"ô {i}: doan {u.get('doan')!r} không nằm trong {truong}")
            if not u.get("phuong_an_khac") and "[không đọc được]" not in u.get("doan", ""):
                loi.append(f"ô {i}: khong_chac thiếu phuong_an_khac")
            if final:
                span = u.get("doan", "")
                count = nguon.count(span) if span else 0
                occurrence = u.get("lan_xuat_hien")
                if count > 1 and occurrence is None:
                    loi.append(f"ô {i}: doan lặp cần lan_xuat_hien")
                if occurrence is not None and (type(occurrence) is not int or not 1 <= occurrence <= count):
                    loi.append(f"ô {i}: lan_xuat_hien ngoài phạm vi")
    if final:
        loi.extend(kiem_tra_nguon_final(d, sid))
    return loi


def cmd_validate(kind: str, ids: list[str]) -> int:
    bad = 0
    for sid in ids:
        try:
            loi = kiem_tra(load(kind, sid), sid, final=kind == "final")
        except FileNotFoundError:
            loi = ["thiếu file"]
        except json.JSONDecodeError as e:
            loi = [f"JSON lỗi: {e}"]
        if loi:
            bad += 1
            print(f"{sid}: " + "; ".join(loi))
    print(f"validate {kind}: {len(ids) - bad}/{len(ids)} hợp lệ")
    return 1 if bad else 0


def chuan_hoa_dau_cau(s: str) -> str:
    """GUIDELINES §5b: bỏ dấu cách trước , . : ; ! ? ) và sau ( — chỉ ngoài vùng $...$."""
    phan = s.split("$")
    for i in range(0, len(phan), 2):  # chỉ số chẵn = ngoài vùng toán
        t = re.sub(r"[ \t]+([,.:;!?)])", r"\1", phan[i])
        phan[i] = re.sub(r"\([ \t]+", "(", t)
    return "$".join(phan)


def cmd_ingest(kind: str, batch: Path) -> int:
    """Đọc file lô (danh sách trang), kiểm tra, ghi từng trang hợp lệ vào reads/<kind>/ hoặc final/."""
    pages = json.loads(batch.read_text(encoding="utf-8"))
    if isinstance(pages, dict):
        pages = pages.get("pages", [pages])
    sub = WORK / ("final" if kind == "final" else f"reads/{kind}")
    sub.mkdir(parents=True, exist_ok=True)
    bad = 0
    for d in pages:
        sid = d.get("id", "?")
        for c in d.get("cau", []):
            if isinstance(c.get("noi_dung"), str):
                cu = unicodedata.normalize("NFC", c["noi_dung"])
                c["noi_dung"] = chuan_hoa_dau_cau(cu)
                for u in c.get("khong_chac", []):
                    # giữ doan khớp noi_dung sau chuẩn hoá
                    if u.get("truong", "noi_dung") == "noi_dung" and u.get("doan"):
                        moi = chuan_hoa_dau_cau(unicodedata.normalize("NFC", u["doan"]))
                        if moi in c["noi_dung"]:
                            u["doan"] = moi
                            u["phuong_an_khac"] = [chuan_hoa_dau_cau(x) for x in u.get("phuong_an_khac", [])]
        loi = kiem_tra(d, sid, final=kind == "final")
        if loi:
            bad += 1
            print(f"{sid}: " + "; ".join(loi))
            continue
        (sub / f"{sid}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ingest {kind}: ghi {len(pages) - bad}/{len(pages)} trang; {bad} trang lỗi (sửa file lô rồi chạy lại)")
    return 1 if bad else 0


def _diff_chuoi(a: str, b: str) -> str:
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            out.append(f"    {op}: A={a[max(0, i1 - 12):i2 + 12]!r}  B={b[max(0, j1 - 12):j2 + 12]!r}")
    return "\n".join(out)


def cmd_diff(ids: list[str]) -> int:
    for sid in ids:
        a, b = load("A", sid), load("B", sid)
        print(f"===== {sid}  loai_phieu A={a.get('loai_phieu')} B={b.get('loai_phieu')}"
              f"  số ô A={len(a['cau'])} B={len(b['cau'])}")
        n = max(len(a["cau"]), len(b["cau"]))
        for i in range(n):
            ca = a["cau"][i] if i < len(a["cau"]) else None
            cb = b["cau"][i] if i < len(b["cau"]) else None
            if ca is None or cb is None:
                print(f"  ô {i}: chỉ có ở {'A' if cb is None else 'B'}: {json.dumps(ca or cb, ensure_ascii=False)}")
                continue
            khac = []
            for k in ("so_cau", "omr", "vung", "trong"):
                if (ca.get(k) or None) != (cb.get(k) or None):
                    khac.append(f"{k}: A={ca.get(k)!r} B={cb.get(k)!r}")
            na, nb = norm(chuan_hoa_dau_cau(ca["noi_dung"])), norm(chuan_hoa_dau_cau(cb["noi_dung"]))
            ga = [norm(x) for x in ca.get("gach_xoa", [])]
            gb = [norm(x) for x in cb.get("gach_xoa", [])]
            if ga != gb:
                khac.append(f"gach_xoa: A={ga} B={gb}")
            if na != nb:
                khac.append("noi_dung khác:\n" + _diff_chuoi(na, nb))
            if khac:
                print(f"  ô {i} (so_cau A={ca.get('so_cau')}): LỆCH")
                for k in khac:
                    print("    " + k)
            else:
                print(f"  ô {i} (so_cau {ca.get('so_cau')}): khớp")
            unc = [u.get("doan") for u in ca.get("khong_chac", []) + cb.get("khong_chac", [])]
            if unc:
                print(f"    khong_chac (A+B): {unc}")
    return 0


def all_ids() -> list[str]:
    dup = set()
    p = DS / "duplicates.csv"
    if p.exists():
        dup = {r["sample_id"] for r in csv.DictReader(p.open(encoding="utf-8"))}
    return [Path(x).stem for x in sorted(SRC.rglob("*.png")) if Path(x).stem not in dup]


def cmd_status() -> int:
    ids = all_ids()
    for kind in ("reads/A", "reads/B", "final"):
        have = {p.stem for p in (WORK / kind).glob("*.json")}
        print(f"{kind}: {len(have & set(ids))}/{len(ids)}")
    return 0


def cmd_todo(n: int) -> int:
    """List per-page work; new pages need one read and image review, not mandatory A/B."""
    ids = all_ids()
    expected = set(ids)
    rounds = json.loads((WORK / "rounds.json").read_text(encoding="utf-8"))
    ordered = list(dict.fromkeys(sid for r in rounds for b in r for sid in b["ids"] if sid in expected))
    seen = set(ordered)
    ordered += [sid for sid in ids if sid not in seen]
    jobs = []
    for sid in ordered:
        final_path = WORK / "final" / f"{sid}.json"
        if final_path.exists() and not kiem_tra(load("final", sid), sid, final=True):
            continue
        reads = [k for k in ("A", "B") if (WORK / "reads" / k / f"{sid}.json").exists()]
        action = "adjudicate" if len(reads) == 2 else "review_image" if reads else "read_A_then_review"
        jobs.append((action, sid))
    priority = {"adjudicate": 0, "review_image": 1, "read_A_then_review": 2}
    jobs.sort(key=lambda job: priority[job[0]])
    for action, sid in jobs[:n]:
        print(action, sid)
    print(f"# remaining pages: {len(jobs)}")
    return 0


def nhan_trang(d: dict) -> str:
    return "\n".join(f"Câu {c.get('so_cau') or '?'}: {(c.get('noi_dung') or '').strip()}".rstrip()
                     for c in d["cau"])


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cmd_export() -> int:
    ids = all_ids()
    thieu = [s for s in ids if not (WORK / "final" / f"{s}.json").exists()]
    if thieu:
        print(f"chưa đủ bản phân xử: thiếu {len(thieu)} trang, vd {thieu[:5]}")
        return 1
    loi = sum(bool(kiem_tra(load("final", s), s, final=True)) for s in ids)
    if loi:
        print(f"{loi} trang final không hợp lệ — chạy validate final trước")
        return 1
    img_dir, lbl_dir = DS / "images" / "test", DS / "labels" / "test"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    rows, lines, img_sha, states = [], [], {}, {"agreed": 0, "adjudicated": 0, "ambiguous": 0}
    for sid in ids:
        d = load("final", sid)
        src = SRC / d["file"]
        dst = img_dir / f"{sid}.png"
        if not dst.exists():
            shutil.copy2(src, dst)
        img_sha[sid] = sha(dst)
        (lbl_dir / f"{sid}.txt").write_text(nhan_trang(d), encoding="utf-8")
        rows.append((sid, f"phieu_{d['loai_phieu']}"))
        for st in d["trang_thai"]:
            states[st] += 1
        rec = {"file": d["file"], "lop": d["lop"], "bai": d["bai"], "loai_phieu": d["loai_phieu"],
               "cau": d["cau"], "ghi_chu_trang": d.get("ghi_chu_trang", ""),
               "_gt_revision": {"version": "baigiai_2026_10_26_v1", "policy": "verbatim",
                                "review_states": d["trang_thai"],
                                "adjudication_notes": d.get("phan_xu", []),
                                "protocol": d.get("quy_trinh", "double_blind_read+adjudication"),
                                "image_review": d.get("kiem_anh")}}
        lines.append(json.dumps(rec, ensure_ascii=False))
    gt = DS / "ground_truth.jsonl"
    gt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(DS / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "content_type"])
        w.writerows(rows)
    manifest = {
        "version": "baigiai_2026_10_26_v1", "policy": "verbatim",
        "source": str(SRC), "pages": len(ids), "cells": sum(states.values()),
        "cell_review_states": states,
        "protocol": "mixed: hai bản độc lập + phân xử cho trang cũ; một bản + kiểm ảnh có provenance cho trang mới; không phải xác minh của con người",
        "ground_truth_sha256": sha(gt), "guidelines_sha256": sha(DS / "GUIDELINES.md"),
        "images_sha256": img_sha,
    }
    (DS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"xuất {len(ids)} trang, {sum(states.values())} ô, trạng thái {states}")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "validate":
        return cmd_validate(rest[0], rest[1:])
    if cmd == "ingest":
        return cmd_ingest(rest[0], Path(rest[1]))
    if cmd == "diff":
        return cmd_diff(rest)
    if cmd == "status":
        return cmd_status()
    if cmd == "todo":
        return cmd_todo(int(rest[0]) if rest else 30)
    if cmd == "export":
        return cmd_export()
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
