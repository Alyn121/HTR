"""Wait for bounded source runs, retry unresolved fallback once, export/evaluate.

Run in a hidden background process; no credentials are logged. This driver
does not mix models inside the original single-model benchmark directories.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallback-count", type=int, required=True)
    ap.add_argument("--max-wait-minutes", type=int, default=240)
    args = ap.parse_args()
    out = ROOT / "results_baigiai_v5_cascade"
    out.mkdir(exist_ok=True)
    lock = out / "finalizer.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "started_unix": time.time()}, stream)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    stages = []
    def run(script, *extra, allow_incomplete=False):
        print("Running:", script, *extra, flush=True)
        result = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *extra], cwd=ROOT, env=env)
        stages.append({"script": script, "args": list(extra), "exit_code": result.returncode})
        if result.returncode and not (allow_incomplete and result.returncode == 2):
            raise RuntimeError(f"Stage failed: {script}")
    final = {"stages": stages}
    try:
        deadline = time.monotonic() + args.max_wait_minutes * 60
        next_note = 0
        while True:
            primary_done = (ROOT / "results_baigiai_v5_full/finalization.json").exists()
            fp = ROOT / "results_baigiai_v5_fallback_35/completion.json"
            fallback_done = fp.exists() and json.loads(fp.read_text(encoding="utf-8")).get("expected") == args.fallback_count
            if primary_done and fallback_done:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Source runs have not finalized")
            if time.monotonic() >= next_note:
                print(f"Waiting: primary_finalized={primary_done}, fallback_finalized={fallback_done}", flush=True)
                next_note = time.monotonic() + 60
            time.sleep(10)
        run("combine_v5_fallback.py", allow_incomplete=True)
        current = [json.loads(s) for s in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        missing = [r["sample_id"] for r in current if r.get("error")]
        if missing:
            ids = out / "remaining_ids.txt"
            ids.write_text("\n".join(missing) + "\n", encoding="utf-8")
            print(f"Final bounded fallback retry: {len(missing)} images, workers=2", flush=True)
            time.sleep(60)
            run("run_pipeline_v5.py", "--config", "config_baigiai_v5_35.yaml", "--ids", str(ids),
                "--out", "results_baigiai_v5_fallback_35", "--workers", "2", allow_incomplete=True)
            run("combine_v5_fallback.py", allow_incomplete=True)
        run("evaluate_pipeline_v5.py", "--run", out.name)
        run("build_fresh_review.py", "--run", out.name)
        run("build_fresh_error_report.py", "--run", out.name, "--report", "cascade-errors-analysis.md")
        run("evaluate_quality_variants.py", "--fresh", out.name, "--out", "results_quality_cascade_20261015")
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        evaluation = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
        quality = json.loads((ROOT / "results_quality_cascade_20261015/evaluation.json").read_text(encoding="utf-8"))
        final.update(success=manifest["success"], failed=manifest["failed"],
                     fully_successful=manifest["success"] == 721,
                     source_selection=manifest["selection_counts"])
        now = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S UTC+7")
        source_description = ("Toàn bộ kết quả được chọn cuối cùng đều từ model 3.1. Nhánh fallback 3.5 đã được chạy riêng nhưng không cần dùng trong bộ kết quả cuối."
                              if set(manifest["model_counts"]) == {"gemini-3.1-flash-lite"} else
                              "Đây là pipeline trộn model theo tình trạng API, không phải benchmark riêng 3.1 đủ tập.")
        text = [f"# Kết quả pipeline có fallback 3.1 → 3.5\n\nSnapshot: {now}.\n\n",
                f"**{manifest['success']}/721 ảnh thành công**, {manifest['failed']} ảnh chưa có dự đoán thành công sau các lượt chạy bù có giới hạn. {source_description}\n\n",
                f"Nguồn dự đoán: `{json.dumps(manifest['model_counts'])}`. Ưu tiên 3.1 khi thành công; chỉ dùng 3.5 khi 3.1 chưa có kết quả. Không chọn theo nhãn hay điểm CER.\n\n",
                "**Chỉ số chính: CER toàn trang trên toàn bộ ảnh thành công.** Bao gồm header/số câu, nhãn không chắc và phần thiếu/thừa; không lọc nội dung sạch. CER corpus = tổng edit từng trang / tổng độ dài nhãn. Chuẩn hóa NFC, khoảng trắng và chữ thường; không quy đổi tương đương công thức, không phải CER phân biệt hoa–thường hoặc từng byte. CER-eq theo ô bỏ header và có quy đổi; CER sạch chỉ là chỉ số phụ.\n\n",
                "`v1_baseline` là v1 sau hậu xử lý hiện tại, không phải v4 gần nhất. Báo cáo v4 từng ghi 3.1: 8,85%/594 ảnh, Gemma: 10,67%/694 ảnh, 3.5: 12,32%/545 ảnh. So cũ–mới phải dùng cùng tập ID; xem [đối chiếu CER](cer-reconciliation.md).\n\n",
                "| Biến thể trên cùng tập ảnh thành công | Ảnh | CER toàn trang | CER-eq tổng ô | CER chắc gồm cấu trúc | CER sạch ghép được | Thiếu/thừa/sai số |\n|---|---:|---:|---:|---:|---:|---:|\n"]
        for r in quality["results"]:
            text.append(f"| {r['variant']} | {r['pages']} | {r['strict_page_cer_pct']:.3f}% | {r['cer_all_cells']:.3f}% | {r['cer_certain_including_structure']:.3f}% | {r['cer_clean_matched']:.3f}% | {r['missing_cells']}/{r['extra_cells']}/{r['wrong_heads']} |\n")
        text += ["\nGuard/consensus là replay thăm dò: dùng ngưỡng khảo sát trên tập này và dự đoán lịch sử. Chưa bật hard skip trong inference; cần xác nhận ở dữ liệu mới. CER sạch có thể đổi mẫu số khi căn chỉnh đổi, nên đọc cùng các chỉ số gồm cấu trúc.\n\n",
                 "[Xem lỗi từng nhóm](cascade-errors-analysis.md) · [Hồ sơ toàn bộ 721 ảnh](../../../results_baigiai_v5_cascade/review/index.html) · [Research](research-ocr-handwriting.md).\n\n",
                 "Độ bao phủ, source hashes và tổng token attempt của cả hai nguồn ở `results_baigiai_v5_cascade/manifest.json`. Tổng đó gồm cả request trùng ảnh và thất bại; token thiếu usage chưa biết, không phải hóa đơn. Latency evaluator của cascade chỉ thuộc bản ghi được chọn, không đại diện toàn chi phí/thời gian chạy hai model.\n"]
        (ROOT / "docs/analysis/2026-10-15/cascade-execution-results.md").write_text("".join(text), encoding="utf-8")
    except Exception as exc:
        final["error_type"] = type(exc).__name__
        raise
    finally:
        (out / "finalization.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
        lock.unlink(missing_ok=True)
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
