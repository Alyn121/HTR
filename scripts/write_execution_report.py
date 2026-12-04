"""Write an honest status/results snapshot from completed offline and API work."""
from __future__ import annotations

import collections
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    # Regenerate inexpensive offline summaries after the API evaluator finishes.
    # This also lets the already-running finalizer include later diagnostics.
    if (ROOT / "results_baigiai_v5_full/evaluation.json").exists():
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
        for script in ["build_fresh_review.py", "build_fresh_error_report.py", "evaluate_quality_variants.py"]:
            subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, env=env, check=True)
    out = ROOT / "docs/analysis/2026-10-15/execution-results.md"
    time = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M:%S UTC+7")
    parts = [f"# Kết quả thực nghiệm và trạng thái chạy\n\nSnapshot: {time}.\n",
             "**Phép thử offline đã hoàn tất**\n",
             "- Rà soát 721 phiếu và 9.632 ảnh văn bản có kết quả đã lưu; có 45 bản ảnh trùng hash ngoài lần xuất hiện đầu. Đã tạo hồ sơ riêng từng ảnh và bảng phân loại lỗi.\n",
             "- Replay sửa lặp v4: 3.5 CER-eq tổng theo ô 9,78% → 6,22%; 3.1 7,12% → 6,40%. CER sạch không đổi.\n"]
    for name, label, before, after in [
        ("results_consensus_20261015", "Consensus phiếu, 721 ảnh", "cer_clean_matched", "cer_clean_matched"),
        ("results_consensus_general_20261015", "Consensus văn bản, 3.048 ảnh chung", None, None)]:
        d = load(ROOT / name / "evaluation.json")
        if before:
            values = d["baseline"][before], d["consensus"][after]
            interval = d["clean_cer_delta_95ci_percentage_points"]
        else:
            values = d["common_baseline_strict_cer_pct"], d["common_consensus_strict_cer_pct"]
            interval = d["delta_95ci_percentage_points"]
        parts.append(f"- {label}: CER {values[0]:.3f}% → {values[1]:.3f}%; CI 95% của chênh lệch [{interval[0]:.3f}; {interval[1]:.3f}] điểm %. Đây là replay lịch sử, không phải fresh inference hay tập test độc lập.\n")
    parts.append("- MLP phân loại ô trắng đã train/đánh giá: ngưỡng 0,5 bỏ nhầm 14/1.029 ô có chữ trên validation; ngưỡng ràng buộc không bỏ nhầm không tiết kiệm được ô nào. Chưa bật trong inference.\n")
    parts.append("\n**Fresh inference API**\n\nCác số bên dưới được tính từ JSONL cuối của mỗi ID. Khi còn thiếu ảnh hoặc lỗi API, kết quả chất lượng chỉ áp dụng cho phần thành công và chưa đại diện đầy đủ 721 ảnh.\n")
    parts.append("\n| Run | ID đã có bản ghi | Thành công | Lỗi còn lại | Chưa có bản ghi |\n|---|---:|---:|---:|---:|\n")
    snapshots = []
    for name in ["results_baigiai_v5", "results_baigiai_v5_full", "results_baigiai_v5_35"]:
        folder = ROOT / name
        path = folder / "predictions.jsonl"
        if not path.exists():
            continue
        latest = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error") or r["sample_id"] not in latest:
                latest[r["sample_id"]] = r
        ok = sum(not r.get("error") for r in latest.values())
        parts.append(f"| {name} | {len(latest)} | {ok} | {len(latest) - ok} | {721 - len(latest)} |\n")
        snapshots.append((name, folder, latest))
    parts.append("\n`results_baigiai_v5` là lượt smoke ban đầu; không dự kiến chạy đủ 721 ở thư mục này. `results_baigiai_v5_full` là lượt đủ tập của 3.1. `results_baigiai_v5_35` là nhánh kiểm chứng 3.5 khi 3.1 gặp quá tải.\n")
    for name, folder, latest in snapshots:
        parts.append(f"\n**{name}**\n")
        errors = collections.Counter(r.get("error") for r in latest.values() if r.get("error"))
        if errors:
            parts.append("\nLỗi còn lại: " + ", ".join(f"{k}: {n}" for k, n in errors.items()) + ".\n")
        path = folder / "evaluation.json"
        if path.exists():
            report = load(path)
            parts.append(f"\nBảng đánh giá gần nhất có {report['successful_pages']} ảnh thành công. Phải kiểm tra mẫu số này khớp số mới nhất trong bảng trạng thái trước khi trích dẫn.\n")
            parts.append("\n| Đối chứng | Ảnh chung | CER-eq tổng: trước → sau | CER-eq sạch: trước → sau |\n|---|---:|---:|---:|\n")
            for comp in report["comparisons"]:
                a, b = comp["before"], comp["after"]
                parts.append(f"| {comp['baseline']} | {comp['pages']} | {a['cer_all_cells']:.3f}% → {b['cer_all_cells']:.3f}% | {a['cer_clean_matched']:.3f}% → {b['cer_clean_matched']:.3f}% |\n")
            parts.append(f"\np50 request: {report['latency_p50_s']:.2f}s; p50 wall: {report['wall_p50_s']:.2f}s. Wall gồm chờ quota/retry.\n")
        parts.append(f"\nArtifact: `{name}/predictions.jsonl`, `manifest.json`, `invocations.jsonl`; bảng chấm `evaluation.csv`, `cells.csv`, `remaining_errors.csv` sau khi chạy evaluator.\n")
    quality_path = ROOT / "results_quality_variants_20261015/evaluation.json"
    if quality_path.exists():
        quality = load(quality_path)
        parts.append("\n**Ablation offline trên cùng snapshot ảnh thành công**\n\n")
        parts.append("Các nhánh consensus dùng kết quả API lịch sử; bộ kiểm tra ô trắng dùng ngưỡng đã khảo sát sau khi xem dữ liệu. Đây là thực nghiệm thăm dò, chưa phải xác nhận độc lập và chưa bật trong lượt API v5. Các nhánh cùng dùng tập ID và nhãn. Khi việc ghép ô thay đổi, mẫu số CER sạch có thể khác; dùng thêm CER nhãn chắc gồm cấu trúc, CER tổng và strict CER trang để đánh giá.\n\n")
        parts.append("| Nhánh | Ảnh | CER sạch ghép được | CER chắc gồm cấu trúc | CER tổng ô | Strict CER trang | Thiếu/thừa/sai số câu |\n|---|---:|---:|---:|---:|---:|---:|\n")
        for r in quality["results"]:
            parts.append(f"| {r['variant']} | {r['pages']} | {r['cer_clean_matched']:.3f}% | {r['cer_certain_including_structure']:.3f}% | {r['cer_all_cells']:.3f}% | {r['strict_page_cer_pct']:.3f}% | {r['missing_cells']}/{r['extra_cells']}/{r['wrong_heads']} |\n")
        parts.append("\nBộ kiểm tra ảnh: phát hiện đường kẻ dài, giữ nét viết còn lại; ngưỡng replay là coherent ≤250 và residual ink ≤500. Trên audit hiện có, 202 ô được đề xuất trống và chưa có ô có chữ bị chọn nhầm; 20 trang không đủ tin cậy về layout được giữ nguyên. Kết quả này đã dùng để chọn hướng nghiên cứu nên không chứng minh an toàn trên ảnh mới. MLP thử trước đó chưa đạt yêu cầu không bỏ nhầm nội dung.\n")
        parts.append("\nTrong lỗi mới đã xem ảnh gốc, `lop01_bai06_0066` và `lop01_bai06_0081` là phiếu trắng nhưng v5 tạo công thức/đề hình học. Không sửa nhãn để khớp model. Giữ cả raw và kết quả replay để truy nguyên.\n")
        parts.append("\nHồ sơ từng ảnh của v5: [index 721 ảnh](../../../results_baigiai_v5_full/review/index.html). Có ảnh gốc, nhãn, dự đoán, lỗi từng ô và bộ lọc nhóm lỗi. Trạng thái phân loại tự động không đồng nghĩa đã rà thủ công toàn bộ ảnh. Bảng ablation và provenance: `results_quality_variants_20261015/comparison.csv`, `evaluation.json`.\n")
        parts.append("\n[Phân tích lỗi riêng của lượt v5](fresh-errors-analysis.md) có bảng loại lỗi, edit ký tự, lát cắt độ khó, ca đã đối chiếu ảnh và liên kết tới toàn bộ ô cần rà.\n")
    parts.append("\n**Diễn giải và bước tiếp theo**\n\nModel 3.1 đã có phản hồi 503 thông báo nhu cầu cao, cùng nhiều 429; không đủ thông tin quota để khẳng định tất cả lỗi là hết RPM hoặc hết quota ngày. Retry có giới hạn và ảnh lỗi được giữ để chạy bù. Không đổi model hoặc prompt bên trong cùng manifest.\n\nKhông chọn v5 làm mặc định chỉ vì cấu trúc tốt hơn: phải đánh giá cả nội dung và các ca bịa chữ trên ô trắng. Nhánh consensus lịch sử là đối chứng mạnh; nhánh guard cần dữ liệu xác nhận mới trước khi tự xóa nội dung.\n\nMuốn tái lập trạng thái: chạy evaluator cho từng thư mục có predictions rồi chạy `python scripts/write_execution_report.py`. Tài liệu nghiên cứu và các chỉ số nhóm lỗi ở [phân tích đầy đủ](all-errors-analysis.md), [research](research-ocr-handwriting.md), [quy trình nhãn/đánh giá](annotation-and-evaluation-protocol.md).\n")
    out.write_text("".join(parts), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
