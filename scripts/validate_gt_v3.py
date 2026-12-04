"""Cổng kiểm tra trước khi release nhãn v3 (data/gt_v3/GUIDELINES.md). Chỉ đọc, không sửa nhãn.

  python scripts/validate_gt_v3.py            # tóm tắt + vài ví dụ mỗi loại lỗi; exit 1 nếu còn lỗi
  python scripts/validate_gt_v3.py --list LOẠI  # in mọi chỗ của một loại lỗi
  python scripts/validate_gt_v3.py --selftest
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.migrate_labels_v3 import LATEX_CMD, MATH, TEXT_CMD, VN  # noqa: E402

GT = ROOT / "data" / "gt_v3" / "final"
SPLITS = ROOT / "data" / "gt_v3" / "splits.json"
IMAGES = [ROOT / "data" / "baigiai" / "images" / "test", ROOT / "data" / "baigiai_2026_10_26_run1453" / "images" / "test"]
NONCANON = re.compile(r"\\[dt]frac(?![A-Za-z])|\\(?:le|ge|ne|to)(?![A-Za-z])|\\(?:left|right)(?![A-Za-z])"
                      r"|(?<!\\)[\^_](?:[A-Za-z0-9]|\\[A-Za-z]+)|[≤≥≠→⇒×÷·−]")
ENV = re.compile(r"\\(begin|end)\{(\w+\*?)\}")


def braces_ok(s: str) -> bool:
    s = s.replace("\\\\", " ")  # xuống dòng `\\` không phải ngoặc thoát: `\\{}` là `\\` + `{}`
    depth = 0
    for m in re.finditer(r"(?<!\\)[{}]", s):
        depth += 1 if m.group(0) == "{" else -1
        if depth < 0:
            return False
    stack = []
    for kind, name in ENV.findall(s):
        if kind == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            return False
    return depth == 0 and not stack


def check_page(pid: str, page: dict) -> list[tuple[str, str]]:
    out = []
    if not isinstance(page.get("cau"), list):
        return [("schema", "thiếu cau")]
    if page.get("phien_ban_quy_uoc") != "v3":
        out.append(("schema", "phien_ban_quy_uoc != v3"))
    accepted = {(s["cau"], s.get("loai")) for s in page.get("sua_tay") or [] if s["truong"] == "chap_nhan_co"}
    for i, c in enumerate(page["cau"]):
        tag = f"ô {i} (câu {c.get('so_cau')})"
        nd = c.get("noi_dung")
        if not isinstance(nd, str) or not isinstance(c.get("gach_xoa", []), list) \
                or not all(isinstance(c.get(k), (str, type(None))) for k in ("so_cau", "omr")):
            out.append(("schema", tag)); continue
        if len(re.findall(r"(?<!\\)\$", nd)) % 2:
            out.append(("dollar_le", f"{tag}: {nd[:80]}"))
            continue
        outside = MATH.sub(" ", nd)
        if LATEX_CMD.search(outside) or re.search(r"[_^]\{", outside):
            out.append(("latex_ngoai_dollar", f"{tag}: {outside.strip()[:80]}"))
        for m in MATH.finditer(nd):
            body = m.group(0).strip("$")
            if VN.search(TEXT_CMD.sub(" ", body)):  # chữ Việt chỉ được nằm trong \text{}
                out.append(("tieng_viet_trong_math", f"{tag}: {m.group(0)[:80]}"))
            if not braces_ok(body):
                out.append(("ngoac_latex_lech", f"{tag}: {m.group(0)[:80]}"))
            if NONCANON.search(body):
                out.append(("latex_khong_chuan", f"{tag}: {NONCANON.search(body).group(0)} trong {m.group(0)[:60]}"))
        for g in c.get("gach_xoa") or []:
            g = (g or "").strip()
            if len(g) >= 12 and "không đọc" not in g and g in nd \
                    and (i, "gach_xoa_lot_vao_noi_dung") not in accepted:  # đã xem ảnh: gạch rồi viết lại
                out.append(("gach_xoa_lot_vao_noi_dung", f"{tag}: {g[:60]}"))
        for k in c.get("khong_chac") or []:
            field = c.get(k.get("truong", "noi_dung")) or ""
            if str(field).count(k.get("doan") or "\0") < int(k.get("lan_xuat_hien", 1)):
                out.append(("khong_chac_lech", f"{tag}: {str(k.get('doan'))[:60]}"))
    open_flags = (page.get("migrate_v3") or {}).get("can_soat") or []
    if open_flags and not (page.get("kiem_anh") or {}).get("da_soat_v3"):
        out.append(("con_co_chua_soat", f"{len(open_flags)} cờ"))
    if not any((d / f"{pid}.png").exists() for d in IMAGES):
        out.append(("thieu_anh", pid))
    return out


def check_splits(ids: set[str]) -> list[tuple[str, str]]:
    if not SPLITS.exists():
        return [("splits", "chưa có splits.json")]
    sp = json.loads(SPLITS.read_text(encoding="utf-8"))["ids"]
    seen = collections.Counter(i for v in sp.values() for i in v)
    out = [("splits", f"{i} nằm ở {n} tập") for i, n in seen.items() if n > 1]
    out += [("splits", f"{i} không thuộc tập nào") for i in sorted(ids - set(seen))]
    lops = {k: {i[:5] for i in v} for k, v in sp.items()}
    for a in lops:
        for b in lops:
            if a < b and lops[a] & lops[b]:
                out.append(("splits", f"lớp {sorted(lops[a] & lops[b])} ở cả {a} và {b}"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", metavar="LOẠI")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        _selftest(); print("ok"); return 0
    issues, pages_with = collections.defaultdict(list), collections.defaultdict(set)
    files = sorted(GT.glob("*.json"))
    for f in files:
        for kind, msg in check_page(f.stem, json.loads(f.read_text(encoding="utf-8"))):
            issues[kind].append(f"{f.stem}: {msg}")
            pages_with[kind].add(f.stem)
    for kind, msg in check_splits({f.stem for f in files}):
        issues[kind].append(msg)
    if a.list:
        print("\n".join(issues.get(a.list, [])))
        return 0
    print(f"{len(files)} trang trong {GT}")
    for kind, items in sorted(issues.items(), key=lambda kv: -len(kv[1])):
        print(f"  {kind:28s} {len(items):5d} chỗ / {len(pages_with[kind]) or '-'} trang   vd: {items[0][:110]}")
    print("SẴN SÀNG RELEASE" if not issues else "CHƯA release được: còn lỗi ở trên")
    return 1 if issues else 0


def _selftest() -> None:
    good = {"phien_ban_quy_uoc": "v3", "cau": [{"so_cau": "1", "omr": None, "noi_dung": "tổng $1+1=2$ và $x_{1}$",
                                                 "gach_xoa": ["bỏ"], "khong_chac": [{"doan": "tổng"}]}]}
    kinds = lambda p: {k for k, _ in check_page("x", p)} - {"thieu_anh"}
    assert kinds(good) == set()
    bad = {"phien_ban_quy_uoc": "v3", "cau": [{"so_cau": "1", "omr": None,
           "noi_dung": r"$\dfrac{1}{2}$ $đúng$ \frac{1}{2} $\begin{cases} x$ chép lại cả đoạn", "gach_xoa": ["chép lại cả đoạn"],
           "khong_chac": [{"doan": "không có"}]}], "migrate_v3": {"can_soat": [{"loai": "ambig"}]}}
    assert kinds(bad) == {"latex_khong_chuan", "tieng_viet_trong_math", "latex_ngoai_dollar", "ngoac_latex_lech",
                          "gach_xoa_lot_vao_noi_dung", "khong_chac_lech", "con_co_chua_soat"}
    assert kinds({"phien_ban_quy_uoc": "v3", "cau": [{"so_cau": None, "omr": None, "noi_dung": "$x"}]}) == {"dollar_le"}
    assert kinds({"phien_ban_quy_uoc": "v3", "cau": [{"so_cau": None, "omr": None,
                                                     "noi_dung": r"$Q(C, \text{về})$"}]}) == set()
    assert braces_ok(r"\frac{1}{2} \{a\}") and not braces_ok(r"\frac{1}{2")
    assert braces_ok(r"\begin{bmatrix}1\\{}\\2\end{bmatrix}")


if __name__ == "__main__":
    sys.exit(main())
