"""Chấm dự đoán THEO TỪNG Ô (câu), tách lỗi bên ngoài / cấu trúc / nhãn không chắc / nội dung.

Vì sao: CER cả trang trộn lẫn nhiều nguồn lỗi khác bản chất. Ở đây mỗi trang được tách thành các ô
"Câu N: ..." ở cả nhãn lẫn dự đoán rồi ghép cặp theo thứ tự số câu:
  - lỗi BÊN NGOÀI (API lỗi/timeout, không có dự đoán) → loại khỏi mọi phép tính, chỉ đếm số lượng;
  - lỗi CẤU TRÚC: ô bị thiếu / thừa / sai số câu → báo riêng;
  - ô mà NHÃN có chỗ "không chắc" hoặc "[không đọc được]" → báo riêng (không trộn vào điểm sạch);
  - CER-eq NỘI DUNG SẠCH = chỉ trên các ô ghép được VÀ nhãn chắc chắn → đo đúng khả năng đọc của model.

Chạy:
  python scripts/eval_preds.py 3.5v2=results_baigiai_v2/raw/gemini-3.5-flash-lite+tiling_predictions.jsonl \
                               3.1v1=results_baigiai/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl \
                               [--ids data/baigiai/dev_ids.txt] [--common] [--cells-csv out.csv]
  python scripts/eval_preds.py --self-check
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml
from jiwer import process_characters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import equivalence_key, estimate_cost  # noqa: E402

HDR = re.compile(r"^[ \t*#>-]*Câu\s*([^:\n]*?)\s*:[ \t*]*", re.M)
GT_JSONL = ROOT / "data/baigiai/ground_truth.jsonl"


def split_cells(text: str) -> tuple[list[tuple[str, str]], str]:
    """→ ([(số câu, nội dung)], phần chữ đứng TRƯỚC ô đầu tiên — thường là lời dẫn thừa)."""
    text = text or ""
    ms = list(HDR.finditer(text))
    cells = [(m.group(1).strip(), text[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(text)].strip())
             for i, m in enumerate(ms)]
    return cells, (text[: ms[0].start()] if ms else text).strip()


def align(gt_heads: list[str], pr_heads: list[str]) -> list[tuple[int, int]]:
    """Ghép ô theo số câu; đoạn lệch thì ghép theo vị trí (đọc sai số câu nhưng vẫn đúng ô)."""
    pairs = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, gt_heads, pr_heads, autojunk=False).get_opcodes():
        if op in ("equal", "replace"):
            pairs += [(i1 + k, j1 + k) for k in range(min(i2 - i1, j2 - j1))]
    return pairs


def align_physical(gt_heads: list[str], pr_heads: list[str]) -> list[tuple[int, int]]:
    """Ghép ô theo vị trí vật lý khi số ô bằng nhau (bỏ qua số câu bị sửa tay); lệch số ô thì dùng align."""
    if len(gt_heads) == len(pr_heads):
        return [(i, i) for i in range(len(gt_heads))]
    return align(gt_heads, pr_heads)


def edit(a: str, b: str) -> int:
    if not a:
        return len(b)
    c = process_characters(a, b)
    return c.substitutions + c.insertions + c.deletions


def load_gt() -> dict:
    out = {}
    for s in GT_JSONL.read_text(encoding="utf-8").splitlines():
        if s.strip():
            d = json.loads(s)
            out[Path(d["file"]).stem] = d
    return out


def _unsure(cau: dict, text: str) -> bool:
    return bool(cau.get("khong_chac")) or "[không đọc được]" in text


def score_records(recs: list[dict], gt: dict) -> list[dict]:
    """Một dòng / ô. Bản ghi lỗi API trả 1 dòng kind='external'."""
    rows = []
    for r in recs:
        sid = r["sample_id"]
        g = gt[sid]
        ph_ = g["loai_phieu"]
        if r.get("error"):
            rows.append({"sample_id": sid, "kind": "external", "phieu": ph_})
            continue
        gcells, _ = split_cells(r["ground_truth"])
        pcells, pre = split_cells(r.get("prediction") or "")
        pairs = align([h for h, _ in gcells], [h for h, _ in pcells])
        got_g, got_p = {i for i, _ in pairs}, {j for _, j in pairs}
        for i, (gh, gc) in enumerate(gcells):
            cau = g["cau"][i] if i < len(g["cau"]) else {}
            ge = equivalence_key(gc)
            base = {"sample_id": sid, "phieu": ph_, "cell": i, "gt_head": gh, "unsure": _unsure(cau, gc),
                    "gt_empty": not ge, "gt": gc, "len": len(ge)}
            if i not in got_g:
                rows.append({**base, "kind": "missing", "dist": len(ge), "pred": "", "pred_empty": True, "head_ok": False})
        for i, j in pairs:
            gh, gc = gcells[i]
            phd, pc = pcells[j]
            cau = g["cau"][i] if i < len(g["cau"]) else {}
            ge, pe = equivalence_key(gc), equivalence_key(pc)
            rows.append({"sample_id": sid, "phieu": ph_, "cell": i, "gt_head": gh, "pred_head": phd, "kind": "matched",
                         "unsure": _unsure(cau, gc), "gt_empty": not ge, "pred_empty": not pe, "head_ok": gh == phd,
                         "gt": gc, "pred": pc, "len": len(ge), "dist": edit(ge, pe)})
        for j, (phd, pc) in enumerate(pcells):
            if j not in got_p:
                rows.append({"sample_id": sid, "phieu": ph_, "kind": "extra", "pred": pc, "pred_head": phd,
                             "len": 0, "dist": len(equivalence_key(pc)), "unsure": False, "gt_empty": True,
                             "pred_empty": False, "head_ok": False})
        if pre:
            rows.append({"sample_id": sid, "phieu": ph_, "kind": "preamble", "pred": pre, "len": 0,
                         "dist": len(equivalence_key(pre)), "unsure": False, "gt_empty": True,
                         "pred_empty": False, "head_ok": False})
    return rows


def summarize(rows: pd.DataFrame, recs: list[dict], pricing: dict, model: str) -> dict:
    cells = rows[rows.kind != "external"]
    m = cells[cells.kind == "matched"]
    clean = m[~m.unsure.astype(bool)]
    gt_cells = cells[cells.kind.isin(["matched", "missing"])]
    nonempty = m[~m.gt_empty.astype(bool)]
    ok = [r for r in recs if not r.get("error")]

    def cer(df):
        return df.dist.sum() / max(df.len.sum(), 1) * 100

    return {
        "ảnh": len(recs), "lỗi bên ngoài (API)": int((rows.kind == "external").sum()),
        "CER-eq tổng (theo ô) %": cer(cells),
        "CER-eq nội dung sạch %": cer(clean),
        "  phiếu A sạch %": cer(clean[clean.phieu == "A"]),
        "  phiếu B sạch %": cer(clean[clean.phieu == "B"]),
        "CER-eq ô nhãn KHÔNG chắc %": cer(m[m.unsure.astype(bool)]),
        "ô ghép được %": len(m) / max(len(gt_cells), 1) * 100,
        "ô thiếu": int((cells.kind == "missing").sum()),
        "ô thừa": int((cells.kind == "extra").sum()),
        "sai số câu (ô ghép được)": int((~m.head_ok.astype(bool)).sum()),
        "ô trống bị điền chữ": int((m.gt_empty.astype(bool) & ~m.pred_empty.astype(bool)).sum()),
        "ô có chữ bị bỏ trống": int((~m.gt_empty.astype(bool) & m.pred_empty.astype(bool)).sum()),
        "ảnh có lời dẫn thừa": int((cells.kind == "preamble").sum()),
        "ô có chữ đúng hoàn toàn %": (nonempty.dist == 0).mean() * 100 if len(nonempty) else 0.0,
        "chi phí $/1k ảnh": sum(estimate_cost(model, r.get("prompt_tokens", 0), r.get("output_tokens", 0), pricing)
                                 for r in ok) / max(len(ok), 1) * 1000,
        "thinking token TB": sum(r.get("thought_tokens", 0) for r in ok) / max(len(ok), 1),
        "độ trễ p50 s": float(pd.Series([r.get("latency_ms", 0) for r in ok]).median() / 1000) if ok else 0.0,
    }


def load_runs(specs: list[str]) -> dict[str, dict[str, dict]]:
    runs = {}
    for spec in specs:
        lab, path = spec.split("=", 1)
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        recs: dict[str, dict] = {}
        for s in p.read_text(encoding="utf-8").splitlines():
            if s.strip():
                r = json.loads(s)
                if r["sample_id"] in recs and r.get("error"):
                    continue  # nhiều lần chạy cùng ảnh: giữ bản không lỗi
                recs[r["sample_id"]] = r
        runs[lab] = recs
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="nhãn=đường_dẫn_predictions.jsonl")
    ap.add_argument("--ids", help="file danh sách sample_id để giới hạn")
    ap.add_argument("--common", action="store_true", help="chỉ chấm ảnh mà MỌI run đều có kết quả không lỗi")
    ap.add_argument("--cells-csv", help="ghi bảng chi tiết từng ô")
    a = ap.parse_args()
    pricing = yaml.safe_load((ROOT / "config_baigiai.yaml").read_text(encoding="utf-8"))["pricing"]
    gt = load_gt()
    runs = load_runs(a.runs)
    ids = set.intersection(*[set(v) for v in runs.values()])
    if a.ids:
        ids &= {x.strip() for x in (ROOT / a.ids).read_text(encoding="utf-8").split() if x.strip()}
    if a.common:
        ids = {i for i in ids if all(not v[i].get("error") for v in runs.values())}
    table, allrows = {}, []
    for lab, recs in runs.items():
        rs = [recs[i] for i in sorted(ids)]
        model = (rs[0].get("model_name") or "").split("+")[0] if rs else ""
        rows = pd.DataFrame(score_records(rs, gt))
        table[lab] = summarize(rows, rs, pricing, model)
        allrows.append(rows.assign(run=lab))
    print(f"{len(ids)} ảnh")
    print(pd.DataFrame(table).map(lambda v: round(v, 2) if isinstance(v, float) else v).to_string())
    if a.cells_csv:
        pd.concat(allrows).to_csv(ROOT / a.cells_csv, index=False, encoding="utf-8-sig")
    return 0


def _self_check():
    cells, pre = split_cells("Dưới đây:\nCâu 11: a b\nc\nCâu 12:\n**Câu 13:** x")
    assert pre == "Dưới đây:" and [h for h, _ in cells] == ["11", "12", "13"], cells
    assert cells[0][1] == "a b\nc" and cells[1][1] == "" and cells[2][1] == "x", cells
    assert align(["?", "?", "?"], ["?"]) == [(0, 0)]
    assert align(["11", "12", "13"], ["11", "21", "13"]) == [(0, 0), (1, 1), (2, 2)]
    assert align(["31", "32"], ["31", "32", "33"]) == [(0, 0), (1, 1)]
    print("eval_preds.py: all checks passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-check"]:
        _self_check()
    else:
        raise SystemExit(main())
