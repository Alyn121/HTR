# Đối chiếu CER cũ và mới

Đã truy lại `results_baigiai_v4/reports/summary.csv` và chấm lại JSONL gốc để xác nhận. Các số khoảng 8%–10%–12% là có thật; không phải ba model đã đồng loạt giảm xuống 2%–5%.

**Lần thử ba model v4**

| Model | Ảnh thành công được chấm | CER toàn trang trong báo cáo cũ | Chấm lại với nhãn và hậu xử lý hiện tại |
|---|---:|---:|---:|
| Gemini 3.1 Flash Lite | 594 | 8,85% | 8,847% |
| Gemma 4 31B | 694 | 10,67% | 10,674% |
| Gemini 3.5 Flash Lite | 545 | 12,32% | 12,321% |

Ba hàng không có cùng tập ảnh. Bộ đầy đủ có 721 ảnh; chưa thể dùng chênh lệch giữa ba hàng như so sánh trên cùng tập. Việc tái tính khớp báo cáo cũ sau làm tròn xác nhận rằng CER toàn trang ở đây là cùng phép đo cơ bản: Unicode NFC, chữ thường, gom khoảng trắng, giữ dấu và markup công thức; tổng edit distance từng trang chia tổng ký tự nhãn.

**So với lần gần nhất trên đúng cùng 594 ảnh của 3.1 v4**

| Nhánh | Ký tự nhãn | Ký tự edit | CER toàn trang |
|---|---:|---:|---:|
| 3.1 v4 — lần gần nhất | 132.994 | 11.766 | 8,847% |
| 3.1 v1 + hậu xử lý hiện tại | 132.994 | 10.458 | 7,863% |
| 3.1 v5 chạy mới | 132.994 | 10.711 | 8,054% |
| V5 + guard + consensus lịch sử | 132.994 | 10.072 | 7,573% |

V5 giảm **0,793 điểm phần trăm** so với v4 trên cùng 594 ảnh, nhưng vẫn kém v1 đã chấm lại trên cùng ảnh. Nhánh kết hợp giảm **1,274 điểm phần trăm** so với v4, song là replay thăm dò dùng ngưỡng đã khảo sát và dự đoán lịch sử; chưa xác nhận độc lập.

**Vì sao những bảng trước nhìn thấp hơn**

1. **Baseline khác run.** Hàng 7,652% trên đủ 721 ảnh là v1 sau hậu xử lý hiện tại, không phải v4 gần nhất. V1 trong báo cáo cũ ghi 8,52%; chấm raw với nhãn hiện tại là 8,515%, sau hậu xử lý là 7,652%. Phần giảm này có hậu xử lý, không phải một model mới tự đọc tốt hơn.
2. **CER-eq khác CER toàn trang.** CER-eq gom một số cách viết công thức/dấu/khoảng trắng; chấm theo ô còn bỏ header khỏi nội dung và báo sai số câu riêng. Vì vậy 5,098% không phải cùng phép đo với CER toàn trang 7,267% của nhánh kết hợp.
3. **CER sạch loại phần không chắc.** Chỉ giữ ô ghép được có nhãn chắc. Có 682 ô không chắc, chứa khoảng 48,7% ký tự CER-eq của nội dung nhãn. Số 2,964% không đại diện toàn bộ chữ.
4. **Tập ảnh khác.** CER 7,852% của v5 tính đủ 721 ảnh; để so với v4 phải giới hạn cùng 594 ảnh, khi đó v5 là 8,054%.
5. **Fresh inference khác replay.** Lượt mới đủ 721 ảnh là 3.1. Chưa có một lượt mới đủ tập cho cả ba model. Guard/consensus kết hợp với dự đoán lịch sử, không phải kết quả của ba model vừa được chạy mới trên đủ 721 ảnh.

**Quy tắc báo cáo từ đây**

Lấy CER toàn trang làm chỉ số chính. Khi so cũ–mới, ghi rõ phiên bản run, model, tập ID giao, nhãn và hậu xử lý. Đặt CER-eq và CER sạch ở phần phụ, không trình bày chúng như mức giảm từ CER toàn trang 8%–12%.

Tái lập bằng `python scripts/reconcile_cer_reports.py`. Kết quả: `results_cer_reconciliation_20261015/v4_saved_report_reproduced.csv`, `paired_594.csv`, `normalization_bridge.csv`, `reconciliation.json`; có số edit, mẫu số, ID và hash dữ liệu/mã nguồn.
