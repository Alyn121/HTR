# Kết quả pipeline có fallback 3.1 → 3.5

> **GT v2 đã đóng băng và đã chấm lại ngày 16/10/2026.** Đủ 721 phiếu / 3.343 ô đã rà bằng GPT, chép nguyên văn và giữ lỗi người viết. Có 676 ô còn bất định ghi rõ trong nhãn. [GT và quyết định rà ảnh](gt-revision.md) · [Benchmark GT v2 đầy đủ](gt-v2-benchmark.md).

**Kết quả hiện tại trên GT v2, đủ 721 ảnh:**

| Phương án | Edit / 164.120 ký tự GT | CER toàn trang |
|---|---:|---:|
| V1 3.1 + hậu xử lý | 13.378 | **8,151%** |
| V5 cascade | 13.810 | **8,415%** |
| V5 + guard + consensus lịch sử | 12.793 | **7,795%** |

Đây là chấm lại dự đoán đã lưu, chưa gọi inference mới. CER gồm header/số câu, nội dung khó và marker không đọc được; không lọc ô sạch. GT SHA-256 `43602b9e913ffcb3485e9ea2a89e94b0eeb154a2df04afddb65e1d39bd3bacd3`. Nguồn GT và dự đoán cũ được giữ nguyên; các batch lỗi mã hóa đã được sửa bằng đọc lại ảnh và lưu lịch sử theo SHA. 68 test đạt, không còn phiếu chưa rà hoặc lỗi kiểm tra cấu trúc GT.

Ba model v4 trên **435 ảnh thành công chung**, cùng GT v2: 3.1 **9,679%**, Gemma **12,756%**, 3.5 **14,399%**. Các run v4 chưa có dự đoán thành công đủ 721 ảnh; bảng CER đủ tập có tính thiếu/lỗi và bảng đối chiếu 8%/10%/12% cũ nằm ở [báo cáo GT v2](gt-v2-benchmark.md).

---

**Phần lưu lịch sử bên dưới dùng GT cũ.** Các số 7,652% / 7,852% / 7,267% và CER sạch 2,964% bên dưới không phải kết quả trên GT v2.

Snapshot: 2026-10-15 12:05:37 UTC+7.

**721/721 ảnh thành công**, 0 ảnh chưa có dự đoán thành công sau các lượt chạy bù có giới hạn. Toàn bộ kết quả được chọn cuối cùng đều từ model 3.1. Nhánh fallback 3.5 đã được chạy riêng nhưng không cần dùng trong bộ kết quả cuối.

Nguồn dự đoán: `{"gemini-3.1-flash-lite": 721}`. Ưu tiên 3.1 khi thành công; chỉ dùng 3.5 khi 3.1 chưa có kết quả. Không chọn theo nhãn hay điểm CER.

**Đối chiếu với lần thử ba model gần nhất (v4)**

| Model trong báo cáo v4 | Ảnh thành công | CER toàn trang |
|---|---:|---:|
| Gemini 3.1 Flash Lite | 594 | 8,85% |
| Gemma 4 31B | 694 | 10,67% |
| Gemini 3.5 Flash Lite | 545 | 12,32% |

Đã tái tính và khớp các số báo cáo cũ sau làm tròn. Các hàng 2%–5% ở phần CER-eq/CER sạch không cùng phép đo với bảng này. Hàng baseline 7,652% bên dưới là **v1 đã hậu xử lý**, không phải v4 gần nhất.

So công bằng trên đúng **594 ảnh chung của 3.1 v4 và v5**: v4 **8,847%** → v5 **8,054%**; nhánh guard + consensus lịch sử **7,573%**. V5 7,852% ở bảng đủ tập bên dưới dùng 721 ảnh nên không trừ trực tiếp với 8,847%. Xem [đối chiếu đầy đủ và nguyên nhân khác số](cer-reconciliation.md).

**Chỉ số chính: CER toàn trang trên toàn bộ 721 ảnh**

Không loại ô khó hoặc nhãn không chắc. Chấm toàn văn gồm nội dung, dòng “Câu…”, số câu và phần thiếu/thừa. CER corpus = tổng edit distance từng trang / tổng ký tự nhãn; cả ba nhánh có cùng **163.047 ký tự tham chiếu**.

| Phương án | Ký tự edit | CER toàn trang | CER-eq tổng nội dung theo ô |
|---|---:|---:|---:|
| V1 + hậu xử lý hiện tại | 12.476 | **7,652%** | 5,673% |
| V5 chạy mới | 12.802 | **7,852%** | 6,020% |
| V5 + guard + consensus | 11.848 | **7,267%** | 5,098% |

CER toàn trang hiện dùng Unicode NFC, gom khoảng trắng và chuyển chữ thường; giữ dấu tiếng Việt, dấu câu và markup công thức, không áp quy đổi tương đương công thức. Vì có chuyển chữ thường/gom khoảng trắng, đây không phải phép so khớp từng byte hoặc có phân biệt hoa–thường.

CER-eq tổng theo ô cũng dùng toàn bộ ô, kể cả nhãn không chắc và lỗi thiếu/thừa, nhưng bỏ header khi chấm nội dung và áp các quy đổi tương đương. Sai số câu được báo riêng. CER sạch chỉ là chỉ số phụ, giới hạn ở ô ghép được có nhãn chắc; **không dùng 2,964% làm CER toàn bộ**.

Kết luận trên đủ 721 ảnh: v5 đơn lẻ tăng lỗi 0,200 điểm phần trăm so với **v1 đã hậu xử lý**; nhánh guard + consensus giảm 0,385 điểm phần trăm. Nhánh kết hợp vẫn là replay thăm dò, chưa phải kiểm chứng độc lập. Số đếm và hash dự đoán được lưu tại `results_quality_cascade_20261015/whole_page_cer.json`.

**Các chỉ số phụ và ablation**

| Biến thể trên cùng tập ảnh thành công | Ảnh | CER tổng ô | CER chắc gồm cấu trúc | CER sạch ghép được | Strict CER trang | Thiếu/thừa/sai số |
|---|---:|---:|---:|---:|---:|---:|
| v1_baseline | 721 | 5.673% | 4.005% | 3.588% | 7.652% | 25/17/14 |
| v1_layout | 721 | 5.673% | 4.005% | 3.588% | 7.587% | 25/2/14 |
| v1_consensus | 721 | 5.381% | 3.659% | 3.242% | 7.397% | 25/2/13 |
| v5_fresh | 721 | 6.020% | 4.241% | 4.056% | 7.852% | 1/1/9 |
| v5_blank_guard | 721 | 5.805% | 3.822% | 3.636% | 7.665% | 1/1/9 |
| v5_consensus | 721 | 5.270% | 3.556% | 3.384% | 7.408% | 2/2/6 |
| v5_guard_consensus | 721 | 5.098% | 3.136% | 2.964% | 7.267% | 2/2/6 |

Guard/consensus là replay thăm dò: dùng ngưỡng khảo sát trên tập này và dự đoán lịch sử. Chưa bật hard skip trong inference; cần xác nhận ở dữ liệu mới. CER sạch có thể đổi mẫu số khi căn chỉnh đổi, nên đọc cùng các chỉ số gồm cấu trúc.

[Xem lỗi từng nhóm](cascade-errors-analysis.md) · [Hồ sơ toàn bộ 721 ảnh](../../../results_baigiai_v5_cascade/review/index.html) · [Research](research-ocr-handwriting.md).

Độ bao phủ, source hashes và tổng token attempt của cả hai nguồn ở `results_baigiai_v5_cascade/manifest.json`. Tổng đó gồm cả request trùng ảnh và thất bại; token thiếu usage chưa biết, không phải hóa đơn. Latency evaluator của cascade chỉ thuộc bản ghi được chọn, không đại diện toàn chi phí/thời gian chạy hai model.
