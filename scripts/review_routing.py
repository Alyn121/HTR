"""Chuyển ô/trang rủi ro cho giáo viên duyệt: kiểm tra nhất quán cấu trúc + điểm rủi ro theo ô (offline, $0).

Đọc predictions.jsonl + trace_v8.jsonl của một lượt chạy v8 (không gọi lại mô hình), ghép với nhãn gt_v3 theo thứ tự ô
như scripts/report_ocr_bench.cell_errors, rồi trả lời: "giáo viên duyệt k% ô rủi ro nhất thì CER phần còn lại là bao nhiêu".

  1. Kiểm tra cấu trúc trang (structure_checks): số câu lạ so với đề, trùng số câu, thiếu câu in sẵn (phiếu A),
     lệch số ô, VLM dừng không phải STOP. Danh sách câu của đề lấy từ nhãn split train — khi triển khai thật
     thì lấy từ đề thi.
  2. Điểm rủi ro theo ô: hồi quy logistic (src.cell_flags.fit_logreg) trên tín hiệu SẴN CÓ trong trace
     (cờ hỏi lại Stage 4, xác suất gạch, lệch mực–độ dài, cờ cấu trúc…), học trên train, báo trên dev/test.
     Ô được duyệt coi như sửa đúng nhãn (lỗi = 0). So với thứ tự ngẫu nhiên và thứ tự lý tưởng (oracle).

python -X utf8 scripts/review_routing.py --out results_review_routing \
    --run results_1026_v8/a100_all_v1/gemma_full/baigiai --run results_1026_v8/a100_all_v1/gemma_full/run1453
python -X utf8 scripts/review_routing.py --selftest
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.cell_flags import fit_logreg, predict_logreg  # noqa: E402
from src.structure import split_answers  # noqa: E402

TRIGGERS = ["DEL_MISS", "INK_LEN_SHORT", "INK_LEN_LONG", "BLANK_HALLUCINATION_SUSPECT", "LATEX_BROKEN"]
CHECKS = ["so_cau_la", "trung_so_cau", "thieu_cau", "so_o_lech", "khong_stop"]
BUDGETS = [0, 5, 10, 15, 20, 30, 50]
BAD_CER = 10.0   # ô "hỏng" để học điểm rủi ro: CER ô ≥ 10%


def de_of(sid: str) -> str:
    return sid.rsplit("_", 1)[0]


def num(s) -> str:
    m = re.search(r"\d+", s or "")
    return m.group(0) if m else ""


def exam_info(pages: dict, ids) -> dict:
    """{đề: {"known": tập số câu, "fixed": danh sách câu in sẵn (phiếu A, ≥80% trang giống nhau) hoặc None}}."""
    seen = collections.defaultdict(list)
    for sid in ids:
        if sid in pages:
            seen[de_of(sid)].append(pages[sid])
    info = {}
    for de, ps in seen.items():
        lists = [tuple(num(c.get("so_cau")) for c in p["cau"] if num(c.get("so_cau"))) for p in ps]
        top, n = collections.Counter(lists).most_common(1)[0]
        fixed = sorted(top) if ps[0].get("loai_phieu") == "A" and n >= 0.8 * len(ps) else None
        info[de] = {"known": {x for t in lists for x in t}, "fixed": fixed}
    return info


def structure_checks(pred: dict, exam: dict | None) -> list[str]:
    """Cờ nhất quán cấu trúc của MỘT trang dự đoán. exam=None (đề chưa biết) → chỉ các kiểm tra không cần đề."""
    nums = [num(h) for h, _ in split_answers(pred.get("prediction") or "")[0]]
    given = [x for x in nums if x]
    flags = []
    if exam and any(x not in exam["known"] for x in given):
        flags.append("so_cau_la")
    if len(given) != len(set(given)):
        flags.append("trung_so_cau")
    if exam and exam["fixed"] and set(exam["fixed"]) - set(given):
        flags.append("thieu_cau")
    exp = pred.get("expected_cells")
    if "cell_count_mismatch" in (pred.get("structure_flags") or []) or (exp and len(nums) != exp):
        flags.append("so_o_lech")
    if (pred.get("finish_reason") or "STOP").upper() != "STOP":
        flags.append("khong_stop")
    return flags


FEATURES = TRIGGERS + ["crossout_prob", "unet_strike", "len_gap", "abs_len_gap", "log_len", "empty_with_ink",
                       "has_math", "missing_cell", "n_page_flags"]


def cell_features(tc: dict | None, body: str, strike: float, page_flags: list[str]) -> list[float]:
    """Tín hiệu có sẵn trong trace của một ô, theo thứ tự FEATURES (tc=None: dự đoán thiếu ô này)."""
    if tc is None:
        return [0.0] * (len(FEATURES) - 2) + [1.0, float(len(page_flags))]
    s2, s3, s4 = tc.get("stage2") or {}, tc.get("stage3") or {}, tc.get("stage4") or {}
    trig = s4.get("trigger_reasons") or []
    gap = (s3.get("obs_log_chars") or 0.0) - (s2.get("expected_log_chars") or 0.0)
    empty_ink = float(not body.strip() and not s2.get("blank_candidate") and (s2.get("ink_pixels") or 0) >= 180)
    return [float(t in trig) for t in TRIGGERS] + [
        s2.get("crossout_prob") or 0.0, strike, gap, abs(gap), math.log1p(len(body)), empty_ink,
        float("$" in body), 0.0, float(len(page_flags))]


def review_curve(edits: np.ndarray, ref: np.ndarray, order: np.ndarray, budgets=BUDGETS, cost=None) -> dict:
    """CER (%) phần còn lại khi duyệt theo `order` tới k% ngân sách (ô duyệt → lỗi 0).
    cost=None: ngân sách là số ô; cost=mảng: ngân sách là tổng cost (vd số ký tự giáo viên phải đọc)."""
    total = max(ref.sum(), 1)
    cum = np.cumsum(np.ones(len(order)) if cost is None else cost[order])
    out = {}
    for k in budgets:
        left = edits.copy()
        left[order[: int(np.searchsorted(cum, cum[-1] * k / 100 + 1e-9, side="right"))]] = 0
        out[k] = round(100 * left.sum() / total, 2)
    return out


def load_run(dirs) -> tuple[dict, dict]:
    preds, traces = {}, {}
    for d in dirs:
        for name, store in (("predictions.jsonl", preds), ("trace_v8.jsonl", traces)):
            p = Path(d, name)
            if p.exists():
                for line in p.read_text(encoding="utf-8-sig").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        if name == "trace_v8.jsonl" or (not r.get("error") and isinstance(r.get("prediction"), str)):
                            store[r["sample_id"]] = r
    return preds, traces


def build_rows(pages, preds, traces, ids, info) -> list[dict]:
    from scripts.report_ocr_bench import cell_errors
    rows = []
    for sid in ids:
        pred = preds.get(sid)
        if pred is None or sid not in pages:
            continue
        flags = structure_checks(pred, info.get(de_of(sid)))
        n_pred = len(split_answers(pred["prediction"])[0])
        tcells = {c["cell_idx"]: c for c in (traces.get(sid) or {}).get("cells", [])}
        strikes = pred.get("strike_scores") or []
        for r in cell_errors(pages[sid], pred["prediction"]):
            i = r["idx"]
            tc = tcells.get(i, {}) if i < n_pred else None
            rows.append({"sample_id": sid, "idx": i, "edits": r["edits"], "ref_len": r["ref_len"], "cer": r["cer"],
                         "kind": r["kind"], "page_flags": "|".join(flags),
                         "x": cell_features(tc, r["prediction"], strikes[i] if i < len(strikes) else 0.0, flags)})
    return rows


def page_check_table(rows) -> dict:
    """Mỗi cờ cấu trúc: số trang, CER trang, tỉ lệ trang có ≥1 ô hỏng nặng (CER ô ≥ 50%) — so với trang không cờ."""
    pg = collections.defaultdict(lambda: {"e": 0, "n": 0, "bad": False, "flags": set()})
    for r in rows:
        p = pg[r["sample_id"]]
        p["e"] += r["edits"]
        p["n"] += r["ref_len"]
        p["bad"] |= r["cer"] >= 50
        p["flags"] = set(filter(None, r["page_flags"].split("|")))

    def stat(ps):
        ps = list(ps)
        return {"trang": len(ps), "cer": round(100 * sum(p["e"] for p in ps) / max(sum(p["n"] for p in ps), 1), 2),
                "trang_co_o_hong_%": round(100 * sum(p["bad"] for p in ps) / max(len(ps), 1), 1)}
    out = {f: stat(p for p in pg.values() if f in p["flags"]) for f in CHECKS}
    out["bat_ky_co"] = stat(p for p in pg.values() if p["flags"])
    out["khong_co"] = stat(p for p in pg.values() if not p["flags"])
    return out


def evaluate(rows, model, seed=0) -> dict:
    x = np.array([r["x"] for r in rows])
    e = np.array([r["edits"] for r in rows], float)
    ref = np.array([r["ref_len"] for r in rows], float)
    risk = predict_logreg(model, x)
    for r, p in zip(rows, risk):
        r["risk"] = round(float(p), 4)
    curves = {"rui_ro": review_curve(e, ref, np.argsort(-risk)),
              "ngau_nhien": review_curve(e, ref, np.random.default_rng(seed).permutation(len(e))),
              # mốc khó hơn ngẫu nhiên: ô dài thì nhiều ký tự lỗi hơn — điểm rủi ro phải thắng cả mốc này
              "dai_nhat": review_curve(e, ref, np.argsort(-x[:, FEATURES.index("log_len")])),
              "oracle": review_curve(e, ref, np.argsort(-e))}
    # ngân sách theo KÝ TỰ dự đoán (công đọc của giáo viên ∝ độ dài ô): ở đây ô dài không còn được lợi
    chars = np.maximum(np.expm1(x[:, FEATURES.index("log_len")]), 1)
    curves_chars = {"rui_ro": review_curve(e, ref, np.argsort(-risk), cost=chars),
                    "ngau_nhien": review_curve(e, ref, np.random.default_rng(seed).permutation(len(e)), cost=chars),
                    "oracle": review_curve(e, ref, np.argsort(-e / chars), cost=chars)}
    # cấp trang: duyệt cả trang, xếp theo điểm rủi ro lớn nhất trong trang
    sids = sorted({r["sample_id"] for r in rows})
    pid = {s: i for i, s in enumerate(sids)}
    pr, pe, pn = np.zeros(len(sids)), np.zeros(len(sids)), np.zeros(len(sids))
    for r in rows:
        j = pid[r["sample_id"]]
        pr[j] = max(pr[j], r["risk"])
        pe[j] += r["edits"]
        pn[j] += r["ref_len"]
    clean = pe == 0
    page = {}
    for k in BUDGETS:
        keep = np.argsort(-pr)[int(round(len(sids) * k / 100)):]   # trang không duyệt = tự động chấp nhận
        page[k] = {"cer_con_lai": round(100 * pe[keep].sum() / max(pn.sum(), 1), 2),
                   "trang_tu_dong_dung_hoan_toan_%": round(100 * clean[keep].mean(), 1) if len(keep) else None}
    return {"o": len(rows), "trang": len(sids), "cer_o_micro": curves["rui_ro"][0],
            "trang_dung_hoan_toan_%": round(100 * clean.mean(), 1), "duyet_theo_o": curves, "duyet_theo_ky_tu": curves_chars, "duyet_theo_trang": page}


def selftest() -> None:
    ex = {"known": {"11", "12", "13"}, "fixed": ["11", "12", "13"]}
    p = {"prediction": "Câu 11: a\nCâu 11: b\nCâu 14: c", "expected_cells": 3, "finish_reason": "length"}
    assert structure_checks(p, ex) == ["so_cau_la", "trung_so_cau", "thieu_cau", "khong_stop"]
    ok = {"prediction": "Câu 12: a\nCâu 11: b\nCâu 13: c", "expected_cells": 3, "finish_reason": "STOP"}
    assert structure_checks(ok, ex) == []                       # thứ tự khác vẫn hợp lệ (học sinh làm câu 12 trước)
    assert structure_checks({"prediction": "Câu 11: a", "expected_cells": 2}, None) == ["so_o_lech"]
    e, ref = np.array([0., 5, 10]), np.array([10., 10, 10])
    c = review_curve(e, ref, np.array([2, 1, 0]), budgets=[0, 34, 100])
    assert c == {0: 50.0, 34: 16.67, 100: 0.0}, c
    assert len(cell_features(None, "", 0.0, [])) == len(cell_features({}, "x", 0.0, [])) == len(FEATURES)
    print("selftest OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", type=Path, help="thư mục có predictions.jsonl + trace_v8.jsonl (lặp được)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    if not a.run or not a.out:
        ap.error("cần --run và --out")
    from tools.colab import ocr_bench as ob
    pages = ob.load_pages(str(ROOT))
    splits = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    info = exam_info(pages, splits["train"])
    preds, traces = load_run(a.run)
    rows = {sp: build_rows(pages, preds, traces, splits[sp], info) for sp in ("train", "dev", "test")}
    tr = rows["train"]
    model = fit_logreg(np.array([r["x"] for r in tr]), np.array([r["cer"] >= BAD_CER for r in tr], float))
    summary = {"run": [str(d) for d in a.run], "bad_cer": BAD_CER,
               "trong_so": dict(zip(FEATURES, np.round(model["w"], 3).tolist()))}
    a.out.mkdir(parents=True, exist_ok=True)
    cols = ["sample_id", "idx", "edits", "ref_len", "cer", "kind", "page_flags", "risk"]
    for sp in ("dev", "test"):
        summary[sp] = evaluate(rows[sp], model) | {"kiem_tra_cau_truc": page_check_table(rows[sp])}
        with open(a.out / f"cells_{sp}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, cols + FEATURES)
            w.writeheader()
            for r in rows[sp]:
                w.writerow({k: r[k] for k in cols} | dict(zip(FEATURES, r["x"])))
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for sp in ("dev", "test"):
        t = summary[sp]
        print(f"\n[{sp}] {t['o']} ô / {t['trang']} trang, CER ô micro {t['cer_o_micro']}%, "
              f"trang đúng hoàn toàn {t['trang_dung_hoan_toan_%']}%")
        print("duyệt k% ô   " + "  ".join(f"{k:>5}%" for k in BUDGETS))
        for name, c in t["duyet_theo_o"].items():
            print(f"{name:<12} " + "  ".join(f"{c[k]:>6}" for k in BUDGETS))
        print("duyệt k% ký tự")
        for name, c in t["duyet_theo_ky_tu"].items():
            print(f"{name:<12} " + "  ".join(f"{c[k]:>6}" for k in BUDGETS))
        print("duyệt k% trang:", json.dumps(t["duyet_theo_trang"], ensure_ascii=False))
        print("cờ cấu trúc:", json.dumps(t["kiem_tra_cau_truc"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
