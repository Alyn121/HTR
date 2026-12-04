"""Tổng hợp + phân loại lỗi OCR theo từng ảnh từ per_page.jsonl của benchmark GT v2.

python scripts/error_report.py [--run guard_consensus] [--out results_error_report_<run>]
"""
import argparse
import collections
import csv
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import strip_diacritics

PER_PAGE = ROOT / "results_gt_v2_benchmark_20261016/per_page.jsonl"
GT = ROOT / "data/baigiai_gt_v2/release/ground_truth.jsonl"

CATS = [
    ("thieu_o", "Cấu trúc", "Thiếu ô (model không trả ô này)"),
    ("thua_o", "Cấu trúc", "Thừa ô (ô không có trong GT)"),
    ("sai_so_cau", "Cấu trúc", "Sai số câu"),
    ("bo_sot_o", "Cấu trúc", "Bỏ sót cả ô có nội dung"),
    ("bia_o_trong", "Cấu trúc", "Bịa nội dung cho ô trống"),
    ("kieu_bo_dau", "Ký tự", "Khác kiểu bỏ dấu (hoá↔hóa, thuỷ↔thủy)"),
    ("dau_tv", "Ký tự", "Sai dấu tiếng Việt (thanh/mũ/móc, đ)"),
    ("hoa_thuong", "Ký tự", "Sai chữ hoa/thường"),
    ("dau_cau", "Ký tự", "Sai/thiếu/thừa dấu câu"),
    ("khoang_trang", "Ký tự", "Tách/ghép từ, khoảng trắng"),
    ("xuong_dong", "Ký tự", "Sai xuống dòng"),
    ("dinh_dang_tex", "Ký tự", "Chỉ khác định dạng LaTeX ($, {}, \\left/\\right)"),
    ("so", "Nội dung", "Sai chữ số"),
    ("cong_thuc", "Nội dung", "Sai công thức/LaTeX"),
    ("chep_gach_xoa", "Nội dung", "Chép cả phần đã gạch xóa"),
    ("sai_tu", "Nội dung", "Đọc sai từ"),
    ("thieu_chu", "Nội dung", "Thiếu chữ (bỏ sót đoạn)"),
    ("thua_chu", "Nội dung", "Thừa chữ (thêm đoạn không có)"),
]
LABEL = {k: (g, n) for k, g, n in CATS}
MATH = re.compile(r"[$\\^_{}=<>+*/]")
PUNCT = re.compile(r"[^\w\s$\\^_{}=<>+*/-]")
TONE = re.compile(r"([oO])([áàảãạ])|([uU])([ýỳỷỹỵ])")
NEW_STYLE = dict(zip("áàảãạýỳỷỹỵ", "óòỏõọúùủũụ"))


def new_style_tones(s):
    """hoá → hóa, thuỷ → thủy (dấu trên nguyên âm đầu)."""
    def f(m):
        v, t = (m[1], m[2]) if m[1] else (m[3], m[4])
        base = unicodedata.normalize("NFD", NEW_STYLE[t])
        mark = base[1:]
        return unicodedata.normalize("NFC", v + mark) + strip_diacritics(t)
    return TONE.sub(f, s)


TEX_FMT = re.compile(r"\$|\s|\\left|\\right|\\[,;! ]|(?<!\\)[{}]")


def classify(a, b, gach_xoa):
    """a: đoạn GT, b: đoạn OCR. Trả loại đầu tiên khớp theo thứ tự ưu tiên."""
    if not a:
        if any(b in g for g in gach_xoa):
            return "chep_gach_xoa"
        return "thua_chu" if PUNCT.sub("", b) else "dau_cau"
    if not b:
        return "thieu_chu" if PUNCT.sub("", a) else "dau_cau"
    if a.replace(" ", "") == b.replace(" ", ""):
        return "khoang_trang"
    if a.lower() == b.lower():
        return "hoa_thuong"
    if new_style_tones(a) == new_style_tones(b):
        return "kieu_bo_dau"
    if strip_diacritics(a).lower() == strip_diacritics(b).lower():
        return "dau_tv"
    if PUNCT.sub("", a) == PUNCT.sub("", b):
        return "dau_cau"
    if TEX_FMT.sub("", a) == TEX_FMT.sub("", b):
        return "dinh_dang_tex"
    if MATH.search(a) or MATH.search(b):
        return "cong_thuc"
    if re.fullmatch(r"[\d.,\s]+", a) and re.fullmatch(r"[\d.,\s]+", b):
        return "so"
    return "sai_tu"


def diff_cell(ref, pred, gach_xoa):
    out = []
    ta, tb = ref.split(), pred.split()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op != "equal":
            a, b = " ".join(ta[i1:i2]), " ".join(tb[j1:j2])
            out.append((classify(a, b, gach_xoa), a, b))
    if ref.count("\n") != pred.count("\n"):
        out.append(("xuong_dong", f"{ref.count(chr(10)) + 1} dòng", f"{pred.count(chr(10)) + 1} dòng"))
    return out


def page_errors(rec, gt_cells):
    errs = []  # (loại, ô, gt, ocr)
    for c in rec["cells"]:
        lab = f"câu {c['gt_head'] or c['pred_head'] or '?'}"
        ref, pred = c.get("reference", ""), c.get("prediction", "")
        if c["kind"] == "missing":
            errs.append(("thieu_o", lab, ref, ""))
            continue
        if c["kind"] == "extra":
            errs.append(("thua_o", lab, "", pred))
            continue
        if c["gt_head"] != c["pred_head"]:
            errs.append(("sai_so_cau", lab, str(c["gt_head"]), str(c["pred_head"])))
        if ref and not pred.strip():
            errs.append(("bo_sot_o", lab, ref, ""))
        elif not ref and pred.strip():
            errs.append(("bia_o_trong", lab, "", pred))
        elif ref != pred:
            gx = gt_cells[c["cell"]].get("gach_xoa", []) if c["cell"] < len(gt_cells) else []
            errs += [(k, lab, a, b) for k, a, b in diff_cell(ref, pred, gx)]
    return errs


def short(s, n=80):
    s = s.replace("\n", " ⏎ ").replace("|", "\\|")
    return s if len(s) <= n else s[: n - 1] + "…"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="guard_consensus")
    ap.add_argument("--out")
    ap.add_argument("--predictions", help="chấm thẳng file predictions.jsonl theo GT v2 (bỏ qua per_page.jsonl)")
    args = ap.parse_args()
    out = ROOT / (args.out or f"results_error_report_{args.run.replace('/', '_')}")
    out.mkdir(exist_ok=True)

    gt = {Path(r["file"]).stem: r["cau"] for r in map(json.loads, GT.open(encoding="utf-8"))}
    pages = []
    if args.predictions:
        from dashboard.data import extra_cell_rows
        from scripts.evaluate_gt_v2 import evaluate_page, load_frozen_gt, load_prediction_run
        frozen, manifest = load_frozen_gt(ROOT / "data/baigiai_gt_v2")
        recs = load_prediction_run(Path(args.predictions), frozen, manifest)[0]
        for sid in sorted(frozen):
            row = recs.get(sid)
            pred = (row.get("prediction") or "") if row and not row.get("error") else ""
            r = evaluate_page(frozen[sid], pred, sensitivity=False)
            r["cells"] = r["cells"] + extra_cell_rows(frozen[sid], pred)
            pages.append((sid, r["whole_page"], page_errors(r, gt.get(sid, []))))
    for line in (PER_PAGE.open(encoding="utf-8") if not args.predictions else []):
        r = json.loads(line)
        if r["run"] == args.run:
            pages.append((r["sample_id"], r["whole_page"], page_errors(r, gt.get(r["sample_id"], []))))
    if not pages:
        raise SystemExit(f"Không có run {args.run!r}")

    total = collections.Counter(k for _, _, es in pages for k, *_ in es)
    pages_hit = collections.Counter(k for _, _, es in pages for k in {e[0] for e in es})

    with (out / "errors.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "nhom", "loai", "o", "gt", "ocr"])
        for sid, _, es in pages:
            for k, lab, a, b in es:
                w.writerow([sid, *LABEL[k], lab, a, b])

    n_err_pages = sum(1 for _, _, es in pages if es)
    md = [f"# Tổng hợp lỗi OCR — run `{args.run}`", "",
          f"{len(pages)} ảnh, {sum(total.values())} lỗi, {n_err_pages} ảnh có ít nhất 1 lỗi.", "",
          "| Nhóm | Loại lỗi | Số lỗi | Số ảnh |", "|---|---|---:|---:|"]
    md += [f"| {g} | {n} | {total[k]} | {pages_hit[k]} |" for k, g, n in CATS if total[k]]
    md += ["", "Cách phân loại: so khớp theo từ giữa GT v2 (verbatim) và OCR từng ô; mỗi cụm khác nhau "
           "xếp vào loại đầu tiên khớp theo thứ tự: khoảng trắng → hoa/thường → dấu TV → dấu câu "
           "→ định dạng TeX → công thức → số → sai từ. Ô GT có đoạn bất định vẫn tính theo bản chính.", "",
           "# Chi tiết từng ảnh", ""]
    for sid, wp, es in pages:
        cer = 100 * wp["edit_chars"] / max(wp["reference_chars"], 1)
        md.append(f"## {sid} — CER {cer:.1f}% — {len(es)} lỗi")
        md.append(f"[ảnh](../data/baigiai/images/test/{sid}.png)")
        if not es:
            md += ["", "Không lỗi.", ""]
            continue
        order = {k: i for i, (k, _, _) in enumerate(CATS)}
        md += ["", "| Loại | Ô | GT | OCR |", "|---|---|---|---|"]
        for k, lab, a, b in sorted(es, key=lambda e: order[e[0]]):
            md.append(f"| {LABEL[k][1]} | {lab} | {short(a) or '∅'} | {short(b) or '∅'} |")
        md.append("")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"{out}: {len(pages)} ảnh, {sum(total.values())} lỗi, {n_err_pages} ảnh có lỗi")
    for k, g, n in CATS:
        if total[k]:
            print(f"  {g:9} {n:40} {total[k]:5}  ({pages_hit[k]} ảnh)")


def _selftest():
    assert classify("lấy", "lay", []) == "dau_tv"
    assert classify("hoá", "hóa", []) == "kieu_bo_dau"
    assert classify("Toạ", "Tọa", []) == "kieu_bo_dau"
    assert classify("thuỷ", "thủy", []) == "kieu_bo_dau"
    assert classify("toạ", "toa", []) == "dau_tv"
    assert classify("Với", "với", []) == "hoa_thuong"
    assert classify("đó,", "đó", []) == "dau_cau"
    assert classify("$s = 255$", "$s = 256$", []) == "cong_thuc"
    assert classify("$s_{k}", "$s_k", []) == "dinh_dang_tex"
    assert classify("1", "$1$", []) == "dinh_dang_tex"
    assert classify("127", "121", []) == "so"
    assert classify("", "abc", ["abc def"]) == "chep_gach_xoa"
    assert classify("điểm", "", []) == "thieu_chu"
    assert diff_cell("a b\nc", "a b c", []) == [("xuong_dong", "2 dòng", "1 dòng")]


if __name__ == "__main__":
    _selftest()
    main()
