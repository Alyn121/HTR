"""Chuyển nhãn hai bộ sang quy ước v3 (data/gt_v3/GUIDELINES.md).

Nguồn: 721 trang GT v2 (data/baigiai_gt_v2/release) + 1453 trang baigiai_2026_10_26 (_work/final).
Tất định, KHÔNG ghi đè nguồn. Chỗ máy không quyết được → `migrate_v3.can_soat` cho bước soát AI/người.

  python scripts/migrate_labels_v3.py --dry-run     # thống kê + mẫu diff, không ghi
  python scripts/migrate_labels_v3.py [--force]     # ghi data/gt_v3/final/<id>.json
  python scripts/migrate_labels_v3.py --selftest
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.math_canon import (
    ARROW_ONLY,
    BIN,
    CANON,
    CODE,
    FUNCS,
    LABEL,
    LATEX_CMD,
    LATEX_ENV,
    LEAD_OP,
    LINE_HEAD,
    MATH,
    MATHISH,
    OP_CHARS,
    REL,
    ROW_ENV,
    SYMBOLS,
    TAIL_OP,
    TEXT_CMD,
    TOKEN,
    VN,
    VN_WORD,
    balanced,
    canon_body,
    canon_math,
    classify,
    content_key,
    fix_env_rows,
    has_op,
    has_raw_latex,
    parens_ok,
    raw_count,
    text_vn,
    wrap_math,
)

__all__ = [
    "ARROW_ONLY",
    "BIN",
    "CANON",
    "CODE",
    "FUNCS",
    "LABEL",
    "LATEX_CMD",
    "LATEX_ENV",
    "LEAD_OP",
    "LINE_HEAD",
    "MATH",
    "MATHISH",
    "OP_CHARS",
    "REL",
    "ROW_ENV",
    "SYMBOLS",
    "TAIL_OP",
    "TEXT_CMD",
    "TOKEN",
    "VN",
    "VN_WORD",
    "balanced",
    "canon_body",
    "canon_math",
    "classify",
    "content_key",
    "fix_env_rows",
    "has_op",
    "has_raw_latex",
    "parens_ok",
    "raw_count",
    "text_vn",
    "wrap_math",
]

SRC_V2 = ROOT / "data" / "baigiai_gt_v2" / "release" / "ground_truth.jsonl"
SRC_1026 = ROOT / "data" / "baigiai_2026_10_26" / "_work" / "final"
OUT = ROOT / "data" / "gt_v3" / "final"


# --- 3. Kiểm tra không tự sửa ----------------------------------------------------------------------


def check_cell(cell: dict, flags: list) -> None:
    for m in MATH.finditer(cell.get("noi_dung") or ""):
        if VN.search(TEXT_CMD.sub(" ", m.group(0))):
            flags.append(("tieng_viet_trong_math", m.group(0)[:80]))
    nd = cell.get("noi_dung") or ""
    if has_raw_latex(nd):
        flags.append(("latex_ngoai_dollar", MATH.sub(" ", nd)[:80]))
    for g in cell.get("gach_xoa") or []:
        g = (g or "").strip()
        # từ ngắn bị gạch rồi viết lại đúng từ đó là bình thường; chỉ đoạn dài mới nghi chép nhầm phần gạch
        if len(g) >= 12 and "không đọc" not in g and g in nd:
            flags.append(("gach_xoa_lot_vao_noi_dung", g[:80]))


def fix_uncertain(cell: dict, stats, flags: list) -> None:
    nd = cell.get("noi_dung") or ""
    for k in cell.get("khong_chac") or []:
        if k.get("truong", "noi_dung") != "noi_dung":
            continue
        need = int(k.get("lan_xuat_hien", 1))
        raw = k.get("doan") or ""
        # doan thường thiếu $: thử dạng gốc, dạng chuẩn hoá có $ và không $, lấy dạng đầu tiên còn khớp
        for cand in (canon_math(raw), raw, canon_body(raw).strip(), re.sub(r"(?<!\\)\\ ", r"\\\\ ", raw)):
            if nd.count(cand) >= need:
                k["doan"] = cand
                body_form = cand != raw and cand == canon_body(raw).strip()
                k["phuong_an_khac"] = [canon_body(p).strip() if body_form else canon_math(p)
                                       for p in k.get("phuong_an_khac") or []]
                break
        else:
            k["doan"] = remap_ignoring_dollar(nd, canon_math(raw)) or canon_math(raw)


def remap_ignoring_dollar(nd: str, doan: str) -> str | None:
    """Tìm doan trong nd khi bỏ qua mọi '$' (bọc $ đã chèn vào giữa đoạn) → trả lát cắt tương ứng của nd."""
    want = re.sub(r"\\text\{([^{}]*)\}", r"\1", doan).replace("$", "")
    if not want:
        return None
    drop = {i for i, ch in enumerate(nd) if ch == "$"}
    for m in re.finditer(r"\\text\{[^{}]*\}", nd):  # bỏ qua vỏ \text{ } khi so
        drop |= set(range(m.start(), m.start() + 6)) | {m.end() - 1}
    idx = [i for i in range(len(nd)) if i not in drop]
    pos = "".join(nd[i] for i in idx).find(want)
    if pos < 0:
        return None
    return nd[idx[pos]: idx[pos + len(want) - 1] + 1]


def uncertain_ok(cell: dict, flags: list) -> None:
    for k in cell.get("khong_chac") or []:
        field = str(cell.get(k.get("truong", "noi_dung")) or "")
        if field.count(k.get("doan") or "\0") < int(k.get("lan_xuat_hien", 1)):
            flags.append(("khong_chac_lech", str(k.get("doan"))[:80]))


# --- 4. Sửa tay (data/gt_v3/fixes.jsonl), áp SAU luật tự động để chạy lại --force không mất ------------
FIXES = ROOT / "data" / "gt_v3" / "fixes.jsonl"


def load_fixes(path: Path = FIXES) -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                f = json.loads(line)
                out[f["id"]].append(f)
    return out


def apply_fixes(page: dict, fixes: list[dict]) -> list[tuple[int, str, str]]:
    """Mỗi fix: {id, cau, truong, cu, moi, ly_do, nguoi}. truong: noi_dung/so_cau/omr/ghi_chu/trong,
    gach_xoa (moi là list), hoặc khong_chac.<k>.doan|xoa. cu=null: thay cả trường; ngược lại thay đúng 1 lần chuỗi cu."""
    failed = []
    for f in fixes:
        cell = page["cau"][f["cau"]]
        path = f["truong"].split(".")
        if path[0] == "chap_nhan_co":  # cờ đã xem, nội dung đúng: {truong: chap_nhan_co, cu: <loai>}
            continue
        if path[0] == "khong_chac":
            kc = cell.get("khong_chac") or []
            idx = int(path[1])
            if idx >= len(kc):
                failed.append((f["cau"], "fix_khong_ap_duoc", f["truong"])); continue
            if path[2] == "xoa":
                kc[idx] = None
            else:
                kc[idx][path[2]] = f["moi"]
            cell["khong_chac"] = [k for k in kc if k is not None] if path[2] == "xoa" else kc
            continue
        key = path[0]
        if f.get("cu") is None:
            cell[key] = f["moi"]
        elif isinstance(cell.get(key), str) and cell[key].count(f["cu"]) >= 1:
            cell[key] = cell[key].replace(f["cu"], f["moi"], 1)
        else:
            failed.append((f["cau"], "fix_khong_ap_duoc", f"{key}: {f['cu'][:60]}"))
            continue
    if fixes:
        page["sua_tay"] = [{k: f.get(k) for k in ("cau", "truong", "ly_do", "nguoi")}
                           | ({"loai": f["cu"]} if f["truong"] == "chap_nhan_co" else {}) for f in fixes]
    return failed


def migrate_page(page: dict, fixes: list[dict] | None = None) -> tuple[dict, collections.Counter, list]:
    page = copy.deepcopy(page)
    stats, flags = collections.Counter(), []
    cell_flags = collections.defaultdict(list)
    for i, cell in enumerate(page["cau"]):
        cf = []
        nd0 = cell.get("noi_dung") or ""
        nd = canon_math(nd0, stats)
        # LaTeX trần ngoài $ (bộ lop01 cũ): thử lượt thường rồi lượt force; chỉ nhận khi không còn sót,
        # còn sót thì giữ nguyên để sửa tay qua fixes.jsonl
        for force in (False, True):
            trial_stats, trial_flags = collections.Counter(), []
            wrapped = wrap_math(nd, trial_stats, trial_flags, force)
            if content_key(wrapped) != content_key(nd):  # bất biến: bọc chỉ thêm $ + chuẩn hoá ký hiệu
                cf.append(("boc_hong", wrapped[:80]))
                break
            if not has_raw_latex(wrapped) or not has_raw_latex(nd) or (force and raw_count(wrapped) < raw_count(nd)):
                nd = wrapped
                stats.update(trial_stats)
                cf += trial_flags
                break
        cell["noi_dung"] = nd
        cell["gach_xoa"] = [canon_math(g) for g in cell.get("gach_xoa") or []]
        fix_uncertain(cell, stats, cf)
        cell_flags[i] += cf
    for f in fixes or []:  # thay cả noi_dung: cờ của lượt bọc tự động không còn nghĩa (kiểm tra lại ở dưới)
        if f["truong"] == "noi_dung" and f.get("cu") is None:
            cell_flags[f["cau"]] = []
    for i, kind, msg in apply_fixes(page, fixes or []):
        cell_flags[i].append((kind, msg))
    for i in {f["cau"] for f in fixes or [] if f["truong"] == "noi_dung"}:  # đã soát ảnh ô này: đoạn bất định
        cell = page["cau"][i]                                              # mất khỏi nhãn là đã được giải quyết
        kc = cell.get("khong_chac") or []
        keep = [k for k in kc if str(cell.get(k.get("truong", "noi_dung")) or "").count(k.get("doan") or "\0")
                >= int(k.get("lan_xuat_hien", 1))]
        if len(keep) < len(kc):
            stats["khong_chac_bo_sau_soat_anh"] += len(kc) - len(keep)
            cell["khong_chac"] = keep
    accepted = {(f["cau"], f["cu"]) for f in fixes or [] if f["truong"] == "chap_nhan_co"}
    for i, cell in enumerate(page["cau"]):
        cf = cell_flags[i]
        uncertain_ok(cell, cf)
        check_cell(cell, cf)
        flags += [{"cau": i, "so_cau": cell.get("so_cau"), "loai": a, "doan": b} for a, b in cf if (i, a) not in accepted]
    return page, stats, flags


# --- I/O -------------------------------------------------------------------------------------------
def load_sources() -> list[tuple[str, dict]]:
    pages = []
    for line in SRC_V2.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            p.setdefault("id", Path(p["file"]).stem)
            pages.append(("baigiai_gt_v2_release", p))
    for f in sorted(SRC_1026.glob("*.json")):
        pages.append(("baigiai_2026_10_26_final", json.loads(f.read_text(encoding="utf-8"))))
    ids = [p["id"] for _, p in pages]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    if dup:
        raise SystemExit(f"trùng id giữa hai bộ: {dup[:5]}")
    return pages


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="ghi đè data/gt_v3/final đã có")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        _selftest(); print("ok"); return 0
    pages = load_sources()
    fixes = load_fixes()
    unknown = set(fixes) - {p["id"] for _, p in pages}
    if unknown:
        raise SystemExit(f"fixes.jsonl có id không tồn tại: {sorted(unknown)[:5]}")
    if not a.dry_run and OUT.exists() and any(OUT.iterdir()) and not a.force:
        raise SystemExit(f"{OUT} đã có dữ liệu; thêm --force để ghi đè")
    tot, flag_kinds, flag_pages, changed, diffs = collections.Counter(), collections.Counter(), set(), 0, []
    by_src = collections.Counter()
    for src, page in pages:
        new, stats, flags = migrate_page(page, fixes.get(page["id"]))
        tot.update(stats)
        by_src[src] += 1
        for f in flags:
            flag_kinds[f["loai"]] += 1
            flag_pages.add(page["id"])
        if new["cau"] != page["cau"]:
            changed += 1
            for c0, c1 in zip(page["cau"], new["cau"]):
                if c0.get("noi_dung") != c1.get("noi_dung"):
                    diffs.append((page["id"], c0.get("noi_dung"), c1["noi_dung"]))
        if not a.dry_run:
            new["phien_ban_quy_uoc"] = "v3"
            new["nguon"] = src
            new["migrate_v3"] = {"thay_doi": dict(stats), "can_soat": flags}
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"{page['id']}.json").write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"trang: {len(pages)} {dict(by_src)}; trang có thay đổi: {changed}")
    print("thay đổi theo luật:", dict(tot.most_common()))
    print(f"cờ cần soát: {dict(flag_kinds.most_common())}; số trang có cờ: {len(flag_pages)}")
    random.seed(0)
    for sid, before, after in random.sample(diffs, min(a.samples, len(diffs))):
        for x, y in zip(before.splitlines(), after.splitlines()):
            if x != y:
                print(f"--- {sid}\n  - {x[:160]}\n  + {y[:160]}")
                break
    if not a.dry_run:
        print(f"đã ghi {len(pages)} trang vào {OUT}")
    return 0


def _selftest() -> None:
    def w(s):
        f = []
        return wrap_math(canon_math(s), collections.Counter(), f), [k for k, _ in f]
    assert canon_math(r"$\dfrac{1}{2} \le x \to y$") == r"$\frac{1}{2} \leq x \rightarrow y$"
    assert canon_math(r"$\left( x^2 \right)$") == r"$( x^{2} )$"
    assert canon_math(r"$x_1 + \beta^\alpha$") == r"$x_{1} + \beta^{\alpha}$"
    assert canon_math(r"$a \_ b$") == r"$a \_ b$"
    assert w("khi đó 1+1+1+10=13 nên")[0] == "khi đó $1+1+1+10=13$ nên"
    assert w("chi phí 7")[0] == "chi phí 7"
    assert w("u là -100")[0] == "u là -100"
    assert w("- x = 2")[0] == "- $x = 2$"
    assert w("a) S-A-B-G.")[0] == "a) $S-A-B-G$."
    assert w("$x_{1}$ + 2 = 5")[0] == "$x_{1} + 2 = 5$"
    assert w("y = -1 + 0,8(-6) = -5,8; tiếp")[0] == "$y = -1 + 0,8(-6) = -5,8$; tiếp"
    assert w("x ≤ 5")[0] == r"$x \leq 5$"
    assert w("=> chọn h2")[0] == r"$\Rightarrow$ chọn h2"
    assert w("so_ban + 60")[0] == "so_ban + 60"
    assert w("Q(k,dong)=-10") == ("Q(k,dong)=-10", [])          # tên nhiều chữ cái: giữ dạng chữ
    assert w("x = 2\ny = 3")[0] == "$x = 2$\n$y = 3$"
    assert w("= -20 + 0,4.(-40 + 0,5")[0] == "$= -20 + 0,4.(-40 + 0,5$"  # tràn dòng: ngoặc tròn lẻ vẫn hợp lệ
    assert w("a = 1 + {x")[1] == ["ngoac_lech"]
    assert w("vì (G có f=4) < (B có")[0] == "vì (G có f=4) < (B có"
    assert w("gradient = 5") == ("gradient = 5", [])
    assert w("ta có\n= -19\nnên")[0] == "ta có\n$= -19$\nnên"         # dòng tiếp phép tính
    assert w(r"g = 2f + 3 \rightarrow 8 \times 12")[0] == r"$g = 2f + 3 \rightarrow 8 \times 12$"
    assert canon_math(r"$Q(C, về) + h_{cũ}$") == r"$Q(C, \text{về}) + h_{\text{cũ}}$"
    assert canon_math(r"$x \text{nếu} y$") == r"$x \text{nếu} y$"
    assert canon_math(r"$\frac{3}{[không đọc được]}$") == r"$\frac{3}{[không đọc được]}$"
    assert canon_math(r"$\begin{bmatrix} 6 & 2 \ 2 & 6 \end{bmatrix}$") == r"$\begin{bmatrix} 6 & 2 \\ 2 & 6 \end{bmatrix}$"
    assert canon_math(r"$\begin{cases} a \\ b \end{cases} [5\ 4]$") == r"$\begin{cases} a \\ b \end{cases} [5\ 4]$"
    assert remap_ignoring_dollar(r"$Q(\text{cvè}) = 1$", "Q(cvè)") == r"Q(\text{cvè})"
    fl = []
    check_cell({"noi_dung": "G_{cột} = 1"}, fl)
    assert [k for k, _ in fl] == ["latex_ngoai_dollar"]
    page = {"id": "t", "cau": [{"so_cau": "1", "noi_dung": "a = 1 rồi $đúng$ chép nhầm đoạn dài",
                                "gach_xoa": ["chép nhầm đoạn dài"],
                                "khong_chac": [{"doan": "x_1", "phuong_an_khac": ["x_7"]}]}]}
    new, st, fl = migrate_page(page)
    assert new["cau"][0]["noi_dung"] == r"$a = 1$ rồi $\text{đúng}$ chép nhầm đoạn dài"
    assert {f["loai"] for f in fl} == {"gach_xoa_lot_vao_noi_dung", "khong_chac_lech"}
    assert page["cau"][0]["noi_dung"] == "a = 1 rồi $đúng$ chép nhầm đoạn dài"  # không sửa bản gốc
    new, _, fl = migrate_page({"id": "k", "cau": [{"noi_dung": "$r_{B} = 1$", "khong_chac": [
        {"doan": "r_B", "phuong_an_khac": ["r_8"]}]}]})
    assert new["cau"][0]["khong_chac"][0] == {"doan": "r_{B}", "phuong_an_khac": ["r_{8}"]} and fl == []
    kc_page = {"id": "u", "cau": [{"noi_dung": "a b c", "khong_chac": [{"doan": "b", "phuong_an_khac": ["d"]}]}]}
    new, st, fl = migrate_page(kc_page, [{"id": "u", "cau": 0, "truong": "noi_dung", "cu": "b ", "moi": ""}])
    assert new["cau"][0]["noi_dung"] == "a c" and new["cau"][0]["khong_chac"] == [] and fl == []
    assert st["khong_chac_bo_sau_soat_anh"] == 1
    raw = r"H * P = \begin{bmatrix} -5/2 & 1 \end{bmatrix}"
    new, _, fl = migrate_page({"id": "r", "cau": [{"noi_dung": raw}]})
    assert new["cau"][0]["noi_dung"] == "$" + raw + "$" and fl == []
    glued = r"a) $B\rightarrow A$(hút)$\rightarrow B\rightarrow C$(hút) cần"
    assert w(glued)[0] == glued                                           # cặp $ dính liền: không cắt ngang
    assert w(r"min$_{x \geq 0}$ $[(x-3)^{2}]$ mà")[0].count("$") == 4
    assert w("$a$+$b$ = 2")[0] == "$a+b = 2$"
    assert remap_ignoring_dollar("trả $u = -100$ vì", "trả u = -100") == "trả $u = -100"
    fx = [{"cau": 0, "truong": "noi_dung", "cu": "đoạn dài", "moi": "", "ly_do": "chép phần gạch", "nguoi": "t"},
          {"cau": 0, "truong": "khong_chac.0.xoa", "cu": None, "moi": None, "ly_do": "", "nguoi": "t"},
          {"cau": 0, "truong": "so_cau", "cu": "không có", "moi": "9", "ly_do": "", "nguoi": "t"}]
    new, _, fl = migrate_page(page, fx)
    c = new["cau"][0]
    assert c["noi_dung"].endswith("chép nhầm ") and c["khong_chac"] == [] and new["sua_tay"][0]["ly_do"] == "chép phần gạch"
    assert [f["loai"] for f in fl] == ["fix_khong_ap_duoc"]
    raw3 = "thời gian truyền = \\frac{5}{10^6}\nt_{new} = [-0,61; 0,6]"
    new, _, fl = migrate_page({"id": "r3", "cau": [{"noi_dung": raw3}]})
    assert new["cau"][0]["noi_dung"] == "thời gian truyền $= \\frac{5}{10^{6}}$\n$t_{new} = [-0,61; 0,6]$" and fl == []
    raw2 = r"Đếm: 0 \rightarrow 1 là 3 lần, \frac{a}{b} còn"
    new, _, fl = migrate_page({"id": "r2", "cau": [{"noi_dung": raw2}]})
    assert "$0 \\rightarrow 1$" in new["cau"][0]["noi_dung"] and fl == []
    assert w("500·0,1+1000·0,2=250")[0] == r"$500 \cdot 0,1+1000 \cdot 0,2=250$"


if __name__ == "__main__":
    sys.exit(main())
