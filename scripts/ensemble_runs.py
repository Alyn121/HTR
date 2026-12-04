"""Gộp dự đoán của nhiều model THEO TỪNG Ô thành một "model ảo" trong raw_dir (không dùng nhãn).

Mỗi trang: tách dự đoán từng model thành các ô "Câu N: ..." (theo thứ tự); ô thứ i lấy bản
"trung tâm" (medoid: tổng khoảng cách sửa nhỏ nhất tới các bản khác, sau equivalence_key) và số câu
theo đa số. Lỗi đọc ngẫu nhiên của từng model ít khi trùng nhau nên bản được nhiều bản "đồng ý" nhất
thường đúng hơn. Đã đo trên 721 ảnh (prompt v1): CER-eq nội dung sạch 3,60% (model tốt nhất) → 3,09%.
Cần ≥3 model; số ô của trang lấy theo đa số các model (chế độ crops gần như luôn khớp).

  python scripts/ensemble_runs.py --raw-dir results_baigiai_v4/raw \
      --models gemini-3.1-flash-lite+tiling gemini-3.5-flash-lite+tiling gemma-4-31b-it+tiling
  python run_benchmark.py --config config_baigiai_v4.yaml --report-only --common-only \
      --models ensemble gemini-3.1-flash-lite+tiling gemini-3.5-flash-lite+tiling gemma-4-31b-it+tiling
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import edit, split_cells  # noqa: E402
from src.inference import PredictionResult, RawStore  # noqa: E402
from src.metrics import equivalence_key  # noqa: E402


def medoid(texts: list[str]) -> str:
    keys = [equivalence_key(t) for t in texts]
    cost = [sum(edit(a, b) + edit(b, a) for b in keys) for a in keys]
    return texts[min(range(len(texts)), key=lambda i: cost[i])]


def merge_page(preds: list[str]) -> str:
    split = [split_cells(p)[0] for p in preds]
    n = Counter(len(c) for c in split).most_common(1)[0][0]   # số ô theo đa số
    out = []
    for i in range(n):
        cands = [c[i] for c in split if len(c) > i]
        heads = [h for h, _ in cands if h]
        head = Counter(heads).most_common(1)[0][0] if heads else "?"
        body = medoid([t for _, t in cands]) if cands else ""
        out.append(f"Câu {head}: {body}".rstrip())
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--name", default="ensemble")
    a = ap.parse_args()
    if len(a.models) < 3:
        raise SystemExit("cần ≥3 model để bỏ phiếu")
    store = RawStore(str(ROOT / a.raw_dir))
    by_model = {m: {p.sample_id: p for p in store.load(m) if not p.error} for m in a.models}
    ids = set.intersection(*(set(v) for v in by_model.values()))
    done = store.done_ids(a.name)
    n = 0
    for sid in sorted(ids - done):
        ps = [by_model[m][sid] for m in a.models]
        store.append(PredictionResult(
            sample_id=sid, model_name=a.name, prediction=merge_page([p.prediction for p in ps]),
            ground_truth=ps[0].ground_truth, latency_ms=max(p.latency_ms for p in ps),
            prompt_tokens=sum(p.prompt_tokens for p in ps), output_tokens=sum(p.output_tokens for p in ps),
            thought_tokens=sum(p.thought_tokens for p in ps), total_tokens=sum(p.total_tokens for p in ps),
            finish_reason="ENSEMBLE", variant="ensemble"))
        n += 1
    print(f"{a.name}: thêm {n} ảnh (bỏ qua {len(done)} đã có; cần ảnh mà cả {len(a.models)} model đều có kết quả)")
    return 0


def _self_check():
    p = merge_page(["Câu 11: abc\nCâu 12: x", "Câu 11: abd\nCâu 12: x", "Câu 11: abc\nCâu 21: y"])
    assert p == "Câu 11: abc\nCâu 12: x", p
    print("ensemble_runs.py: all checks passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-check"]:
        _self_check()
    else:
        raise SystemExit(main())
