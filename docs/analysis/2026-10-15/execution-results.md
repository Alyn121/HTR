# Kết quả thực nghiệm và trạng thái chạy

> Số liệu lịch sử bên dưới dùng GT cũ. Ngày 16/10 đã rà đủ 721 phiếu, đóng băng GT v2 và chấm lại: CER toàn trang V1 có hậu xử lý **8,151%**, V5 **8,415%**, guard + consensus **7,795%**. [Benchmark GT v2](gt-v2-benchmark.md) · [Quyết định GT](gt-revision.md).

Snapshot: 2026-10-15 12:05:17 UTC+7.
**Phép thử offline đã hoàn tất**
- Rà soát 721 phiếu và 9.632 ảnh văn bản có kết quả đã lưu; có 45 bản ảnh trùng hash ngoài lần xuất hiện đầu. Đã tạo hồ sơ riêng từng ảnh và bảng phân loại lỗi.
- Replay sửa lặp v4: 3.5 CER-eq tổng theo ô 9,78% → 6,22%; 3.1 7,12% → 6,40%. CER sạch không đổi.
- Consensus phiếu, 721 ảnh: CER 3.588% → 3.242%; CI 95% của chênh lệch [-0.574; -0.129] điểm %. Đây là replay lịch sử, không phải fresh inference hay tập test độc lập.
- Consensus văn bản, 3.048 ảnh chung: CER 19.930% → 19.049%; CI 95% của chênh lệch [-1.503; -0.325] điểm %. Đây là replay lịch sử, không phải fresh inference hay tập test độc lập.
- MLP phân loại ô trắng đã train/đánh giá: ngưỡng 0,5 bỏ nhầm 14/1.029 ô có chữ trên validation; ngưỡng ràng buộc không bỏ nhầm không tiết kiệm được ô nào. Chưa bật trong inference.

**Fresh inference API**

Các số bên dưới được tính từ JSONL cuối của mỗi ID. Khi còn thiếu ảnh hoặc lỗi API, kết quả chất lượng chỉ áp dụng cho phần thành công và chưa đại diện đầy đủ 721 ảnh.

| Run | ID đã có bản ghi | Thành công | Lỗi còn lại | Chưa có bản ghi |
|---|---:|---:|---:|---:|
| results_baigiai_v5 | 12 | 12 | 0 | 709 |
| results_baigiai_v5_full | 721 | 721 | 0 | 0 |
| results_baigiai_v5_35 | 8 | 2 | 6 | 713 |

`results_baigiai_v5` là lượt smoke ban đầu; không dự kiến chạy đủ 721 ở thư mục này. `results_baigiai_v5_full` là lượt đủ tập của 3.1. `results_baigiai_v5_35` là nhánh kiểm chứng 3.5 khi 3.1 gặp quá tải.

**results_baigiai_v5**

Bảng đánh giá gần nhất có 12 ảnh thành công. Phải kiểm tra mẫu số này khớp số mới nhất trong bảng trạng thái trước khi trích dẫn.

| Đối chứng | Ảnh chung | CER-eq tổng: trước → sau | CER-eq sạch: trước → sau |
|---|---:|---:|---:|
| v1_31 | 12 | 6.794% → 7.342% | 4.115% → 3.741% |
| v2_31 | 12 | 8.755% → 7.342% | 2.120% → 3.741% |
| v4_31 | 10 | 5.204% → 6.834% | 2.165% → 4.060% |

p50 request: 43.45s; p50 wall: 43.45s. Wall gồm chờ quota/retry.

Artifact: `results_baigiai_v5/predictions.jsonl`, `manifest.json`, `invocations.jsonl`; bảng chấm `evaluation.csv`, `cells.csv`, `remaining_errors.csv` sau khi chạy evaluator.

**results_baigiai_v5_full**

Bảng đánh giá gần nhất có 721 ảnh thành công. Phải kiểm tra mẫu số này khớp số mới nhất trong bảng trạng thái trước khi trích dẫn.

| Đối chứng | Ảnh chung | CER-eq tổng: trước → sau | CER-eq sạch: trước → sau |
|---|---:|---:|---:|
| v1_31 | 721 | 5.673% → 6.020% | 3.588% → 4.056% |
| v2_31 | 721 | 6.850% → 6.020% | 4.330% → 4.056% |
| v4_31 | 594 | 7.117% → 6.242% | 4.137% → 4.183% |

p50 request: 16.52s; p50 wall: 32.34s. Wall gồm chờ quota/retry.

Artifact: `results_baigiai_v5_full/predictions.jsonl`, `manifest.json`, `invocations.jsonl`; bảng chấm `evaluation.csv`, `cells.csv`, `remaining_errors.csv` sau khi chạy evaluator.

**results_baigiai_v5_35**

Lỗi còn lại: HTTP_429: 6.

Artifact: `results_baigiai_v5_35/predictions.jsonl`, `manifest.json`, `invocations.jsonl`; bảng chấm `evaluation.csv`, `cells.csv`, `remaining_errors.csv` sau khi chạy evaluator.

**Ablation offline trên cùng snapshot ảnh thành công**

Các nhánh consensus dùng kết quả API lịch sử; bộ kiểm tra ô trắng dùng ngưỡng đã khảo sát sau khi xem dữ liệu. Đây là thực nghiệm thăm dò, chưa phải xác nhận độc lập và chưa bật trong lượt API v5. Các nhánh cùng dùng tập ID và nhãn. Khi việc ghép ô thay đổi, mẫu số CER sạch có thể khác; dùng thêm CER nhãn chắc gồm cấu trúc, CER tổng và strict CER trang để đánh giá.

| Nhánh | Ảnh | CER sạch ghép được | CER chắc gồm cấu trúc | CER tổng ô | Strict CER trang | Thiếu/thừa/sai số câu |
|---|---:|---:|---:|---:|---:|---:|
| v1_baseline | 721 | 3.588% | 4.005% | 5.673% | 7.652% | 25/17/14 |
| v1_layout | 721 | 3.588% | 4.005% | 5.673% | 7.587% | 25/2/14 |
| v1_consensus | 721 | 3.242% | 3.659% | 5.381% | 7.397% | 25/2/13 |
| v5_fresh | 721 | 4.056% | 4.241% | 6.020% | 7.852% | 1/1/9 |
| v5_blank_guard | 721 | 3.636% | 3.822% | 5.805% | 7.665% | 1/1/9 |
| v5_consensus | 721 | 3.384% | 3.556% | 5.270% | 7.408% | 2/2/6 |
| v5_guard_consensus | 721 | 2.964% | 3.136% | 5.098% | 7.267% | 2/2/6 |

Bộ kiểm tra ảnh: phát hiện đường kẻ dài, giữ nét viết còn lại; ngưỡng replay là coherent ≤250 và residual ink ≤500. Trên audit hiện có, 202 ô được đề xuất trống và chưa có ô có chữ bị chọn nhầm; 20 trang không đủ tin cậy về layout được giữ nguyên. Kết quả này đã dùng để chọn hướng nghiên cứu nên không chứng minh an toàn trên ảnh mới. MLP thử trước đó chưa đạt yêu cầu không bỏ nhầm nội dung.

Trong lỗi mới đã xem ảnh gốc, `lop01_bai06_0066` và `lop01_bai06_0081` là phiếu trắng nhưng v5 tạo công thức/đề hình học. Không sửa nhãn để khớp model. Giữ cả raw và kết quả replay để truy nguyên.

Hồ sơ từng ảnh của v5: [index 721 ảnh](../../../results_baigiai_v5_full/review/index.html). Có ảnh gốc, nhãn, dự đoán, lỗi từng ô và bộ lọc nhóm lỗi. Trạng thái phân loại tự động không đồng nghĩa đã rà thủ công toàn bộ ảnh. Bảng ablation và provenance: `results_quality_variants_20261015/comparison.csv`, `evaluation.json`.

[Phân tích lỗi riêng của lượt v5](fresh-errors-analysis.md) có bảng loại lỗi, edit ký tự, lát cắt độ khó, ca đã đối chiếu ảnh và liên kết tới toàn bộ ô cần rà.

**Diễn giải và bước tiếp theo**

Model 3.1 đã có phản hồi 503 thông báo nhu cầu cao, cùng nhiều 429; không đủ thông tin quota để khẳng định tất cả lỗi là hết RPM hoặc hết quota ngày. Retry có giới hạn và ảnh lỗi được giữ để chạy bù. Không đổi model hoặc prompt bên trong cùng manifest.

Không chọn v5 làm mặc định chỉ vì cấu trúc tốt hơn: phải đánh giá cả nội dung và các ca bịa chữ trên ô trắng. Nhánh consensus lịch sử là đối chứng mạnh; nhánh guard cần dữ liệu xác nhận mới trước khi tự xóa nội dung.

Muốn tái lập trạng thái: chạy evaluator cho từng thư mục có predictions rồi chạy `python scripts/write_execution_report.py`. Tài liệu nghiên cứu và các chỉ số nhóm lỗi ở [phân tích đầy đủ](all-errors-analysis.md), [research](research-ocr-handwriting.md), [quy trình nhãn/đánh giá](annotation-and-evaluation-protocol.md).
