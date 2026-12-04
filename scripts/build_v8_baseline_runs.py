"""Dựng thư mục dự đoán cho Bảng tab:r-v8 (khóa luận): baseline thô (raw_prediction của Gemma 4 gốc), v8 đủ 5 bước, v8 tắt bước 4.

python -X utf8 scripts/build_v8_baseline_runs.py  -> results_1026_v8/thesis_runs/{baseline_raw,v8_full,v8}/predictions.jsonl
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
from src.postprocess_v8 import v3_canon_cell_with_trace
from src.structure import validate_structure

OUT = ROOT / "results_1026_v8/thesis_runs"
V8 = ROOT / "results_1026_v8/v8_full_20261114"
BASE = ROOT / "results_1026_vllm/report_r16a32_lr1e-4_e2_lang/base/predictions.jsonl"


def dump(name, rows):
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    with open(d / "predictions.jsonl", "w", encoding="utf-8") as f:
        for sid, text in rows.items():
            f.write(json.dumps({"sample_id": sid, "prediction": text, "error": None}, ensure_ascii=False) + "\n")
    print(name, len(rows))


# baseline: Gemma 4 31B gốc, đầu ra thô của mô hình (raw_prediction), không hậu xử lý
raw = {}
for l in open(BASE, encoding="utf-8"):
    r = json.loads(l)
    if not r.get("error"):
        raw[r["sample_id"]] = r["raw_prediction"]
dump("baseline_raw", raw)

# v8 đủ 5 bước (baigiai + run1453)
full = {}
expected = {}
for ds in ("run1453", "baigiai"):
    for l in open(V8 / ds / "predictions.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if not r.get("error"):
            full[r["sample_id"]] = r["prediction"]; expected[r["sample_id"]] = r.get("expected_cells")
dump("v8_full", full)

# v8 bỏ Stage 4 (cấu hình mặc định cuối): Pass 1 -> chuẩn hóa Stage 5 -> validate_structure
no4 = {}
for ds in ("run1453", "baigiai"):
    for l in open(V8 / ds / "trace_v8.jsonl", encoding="utf-8"):
        p = json.loads(l)
        if p["sample_id"] not in full:
            continue
        lines = [f"Câu {c['so_cau_final']}: {v3_canon_cell_with_trace(c['stage3']['clean_body'])[0]}".rstrip()
                 for c in p["cells"]]
        no4[p["sample_id"]] = validate_structure("\n".join(lines), expected.get(p["sample_id"])).text
dump("v8", no4)
