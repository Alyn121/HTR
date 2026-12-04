# Kế hoạch cải thiện pipeline OCR — cập nhật 15/10/2026

**Cập nhật 16/10:** đã rà đủ **721/721 phiếu, 3.343 ô**, đóng băng GT nguyên văn và chấm lại dự đoán đã lưu. CER toàn trang đủ tập: **V1 có hậu xử lý 8,151%; V5 8,415%; guard + consensus 7,795%**, cùng 164.120 ký tự tham chiếu. Có 676 ô còn bất định ghi rõ; 68 test đạt. [Quyết định GT](gt-revision.md) · [Benchmark GT v2 và giới hạn](gt-v2-benchmark.md). Các số cũ trong phần phân tích ban đầu bên dưới dùng GT v1.

Ưu tiên chất lượng theo yêu cầu: chạy lại đủ 721 phiếu, đánh giá nội dung lẫn cấu trúc, giữ bằng chứng để rà từng ảnh. Phân tích cũng bao phủ 9.632 ảnh văn bản tự do có kết quả lịch sử. Hai miền được chấm riêng vì độ phân giải, quy ước và nguồn lỗi khác nhau.

**Kết luận hiện tại**

Lượt inference v5 đã hoàn tất **721/721 ảnh thành công**, toàn bộ kết quả cuối từ 3.1 sau khi chạy bù. Nhánh [fallback 3.1 → 3.5](cascade-execution-results.md) lưu nguồn riêng nhưng không cần chọn dự đoán 3.5 trong kết quả cuối. Chấm lại trên GT v2 vẫn cho thấy V5 đơn lẻ chưa vượt V1 có hậu xử lý; guard + consensus giảm CER nhưng bỏ 10 ô có nội dung so với 7 ô ở V5, cần xác nhận trên dữ liệu mới trước khi bật hard skip. Các số CER tổng ô 6,020% / 5,673% / 5,098% và CER sạch 2,964% trong [kết quả thực nghiệm lịch sử](execution-results.md) dùng GT cũ, không phải CER toàn bộ hiện tại.

Hai cải thiện offline đã có bằng chứng: gỡ nhóm ô lặp dựa trên số crop ảnh và hợp nhất các dự đoán có nguồn gốc rõ ràng. Bộ kiểm tra ô trắng và các nhánh DL vẫn là thí nghiệm cần xác nhận thêm.

**Tài liệu và dữ liệu để kiểm tra**

| Tài liệu / dữ liệu | Nội dung |
|---|---|
| [Phân tích lỗi đầy đủ](all-errors-analysis.md) | Phạm vi, nhóm lỗi, thống kê và ví dụ đã xem ảnh |
| [Kết quả thực nghiệm](execution-results.md) | Độ bao phủ API, so sánh cùng ID, ablation, giới hạn kết luận |
| [Pipeline có fallback](cascade-execution-results.md) | Độ bao phủ 3.1/3.5, provenance, chạy bù và báo cáo cuối tự động |
| [Lỗi của lượt v5](fresh-errors-analysis.md) | Phân loại lỗi mới, lát cắt độ khó, ký tự edit và đối chiếu ảnh |
| [Research OCR/HTR và DL](research-ocr-handwriting.md) | Paper/repository chính, cách làm, khả năng áp dụng, giới hạn phần cứng |
| [Quy trình nhãn và đánh giá](annotation-and-evaluation-protocol.md) | Nhãn gạch xóa/dòng/công thức, chia tập, phép đo |
| [Hồ sơ 721 phiếu lịch sử](../../../results_audit_20261015/index.html) | Ảnh gốc, nhãn, kết quả từng run và lỗi từng ô |
| [Hồ sơ 721 phiếu v5](../../../results_baigiai_v5_full/review/index.html) | Kết quả mới, lỗi từng ô, trạng thái API, bộ lọc nhóm lỗi |
| [Hồ sơ văn bản tự do](../../../results_audit_general_20261015/index.html) | Từng ảnh trong tập 9.632 ảnh lịch sử |
| [Kế hoạch ban đầu](pipeline-improvement-plan.initial.md) | Snapshot trước triển khai |

Phân loại tự động bao phủ toàn bộ ảnh có dữ liệu; **chưa rà thị giác thủ công từng ô trên toàn bộ ảnh**. Các cờ gạch xóa, bảng, w/omega và nhãn không chắc là tín hiệu cần kiểm tra, không tự động xác nhận nguyên nhân lỗi. Trạng thái rà ảnh được ghi rõ trong các hàng review.

**Phân loại lỗi và hướng xử lý**

| Nhóm | Bằng chứng / vấn đề | Hướng cải thiện | Trạng thái |
|---|---|---|---|
| Lặp nguyên nhóm ô | V4 3.5 có 16 trang lặp; 3.1 có 7 trang | Chỉ gỡ nhóm hoàn toàn trùng khi số crop đáng tin hỗ trợ; giữ dòng và ô trống hợp lệ | Đã triển khai, kiểm thử và replay |
| Thiếu/thừa ô, sai số câu | Phiếu B dễ nhầm số từ OMR; detector không trả layout ở 20/721 trang | Đọc theo crop; báo số ô; fallback tiles; validator; đọc riêng hai ô số B | Layout/validator đã có; recognizer số riêng chưa triển khai |
| Bịa chữ trên ô trắng | Đã xem ảnh gốc 0066 và 0081 của bài 6 lớp 1: trắng nhưng v5 tạo bài toán/công thức | Kiểm tra mực sau loại đường kẻ; gắn cờ và đọc lại; hard skip cần xác nhận mới | Detector và replay riêng; chưa bật trong v5 |
| Bỏ chữ nhạt | Heuristic cũ bỏ nhầm 10 ô có nội dung | Giữ ô nghi ngờ cho OCR; đo số ô có chữ bị bỏ; classifier có calibration | Audit xong; MLP thử chưa đạt yêu cầu |
| Chép chữ bị hủy | Nhãn chắc: CER nhóm có gạch xóa 9,18%, nhóm không gạch 2,09% | Nhãn keep/cancel/uncertain; detector/segmentation; đo xóa nhầm phần còn hiệu lực | Research và quy trình nhãn đã có; chưa train segmentation |
| Sai dấu/chữ/số, tự sửa bài | Nhầm dấu, Latin/Hy Lạp, viết tắt và lỗi người viết | Recognizer dòng tiếng Việt; transcript giữ lỗi; fine-tune dữ liệu đã kiểm tra | Đã xuất dữ liệu cấp ô; chưa có nhãn dòng đủ dùng |
| Công thức, ma trận, bảng | Lẫn lỗi đọc ký hiệu và serialization LaTeX | Tách vùng; thử CoMER/UniMERNet; schema bảng; chấm cấu trúc riêng | Research xong; chưa chạy weights chuyên biệt |
| Phép đo và nhãn không chắc | Regex TeX chấm khác khoảng trắng sau lệnh; gần 49% ký tự nằm trong ô không chắc | Giữ legacy; thêm diagnostic; đa tham chiếu từ annotation | Đã triển khai và chấm lại |
| Miền văn bản tự do | Toàn bộ 9.632 ảnh nguồn đã kiểm tra là 448×448; 45 bản trùng ngoài lần đầu, có xung đột nhãn | Tìm ảnh gốc; rà phạm vi transcript; quản lý trùng ảnh/người viết và phiên bản nhãn | Đã audit; chất lượng nguồn cần xử lý tiếp |
| Vận hành | 429, 503, timeout, lượt chạy bị ngắt | Bounded retry; resume ảnh chưa thành công; manifest; log attempts/tokens; tiến trình nền | Đã triển khai; lượt đủ tập đang chạy bù |

**Pipeline đã có trong mã**

```mermaid
flowchart TD
    A[Ảnh gốc và metadata loại phiếu] --> B[Hash ảnh, nhãn, cấu hình và mã nguồn]
    B --> C[Phát hiện ranh giới ô]
    C -->|Đủ tin cậy| D[Toàn trang và crop từng ô]
    C -->|Không đủ tin cậy| E[Toàn trang và tiles]
    D --> F[OCR với số ô cụ thể]
    E --> F
    F --> G[Lưu raw, attempts, tokens và lỗi API]
    G --> H[Hậu xử lý và kiểm tra cấu trúc]
    H --> I[Kết quả v5 và cờ review]
    I --> J[Chấm cùng ID, nhãn cố định, bootstrap theo trang]
    I -. replay riêng .-> K[Bằng chứng ô trắng từ ảnh]
    I -. replay riêng .-> L[Consensus từ các lần đọc có provenance]
    K -.-> M[Ablation và rà ảnh]
    L -.-> M
```

`scripts/run_pipeline_v5.py` triển khai inference; cấu hình `config_baigiai_v5.yaml`. Manifest khóa cấu hình, ảnh/nhãn/metadata và mã liên quan. Resume được ghi riêng; không trộn prompt/model mới vào cùng run. `src/consensus.py` chỉ cho nội dung bỏ phiếu trong đúng số câu của nó, yêu cầu đa số và layout đủ tin cậy; không dùng nhãn để căn chỉnh hoặc chọn dự đoán.

**Thực nghiệm đã làm và cách diễn giải**

- Replay gỡ lặp v4 giảm CER-eq tổng 3.5 từ 9,78% xuống 6,22%, 3.1 từ 7,12% xuống 6,40%; nội dung sạch giữ nguyên.
- Consensus lịch sử trên đủ 721 phiếu giảm CER sạch 3,588% xuống 3,242%; trên 3.048 ảnh văn bản chung giảm strict CER 19,930% xuống 19,049%. Đây là replay, chưa phải ba lượt inference mới hoặc test độc lập.
- Ablation snapshot v5 ở `results_quality_variants_20261015/comparison.csv`: cùng ID cho baseline, layout, consensus lịch sử, v5, guard, v5 consensus và guard + consensus. Báo thêm strict CER và cấu trúc.
- Guard thăm dò coherent ≤250, residual ink ≤500 đề xuất 202 ô trống và chưa chọn nhầm ô có chữ trong dữ liệu hiện có; 20 trang không tin cậy được giữ nguyên. Ngưỡng đã khảo sát trên toàn tập nên phải xác nhận bằng ảnh mới trước hard skip.
- Đã train MLP NumPy `1024 → 48 → 24 → 1`. Validation accuracy 96,36% ở ngưỡng 0,5 nhưng bỏ nhầm 14/1.029 ô có chữ; ngưỡng không bỏ nhầm không tiết kiệm được ô nào. Không bật trong inference.
- Đã xuất 3.343 crop và transcript cấp ô. Chưa có nhãn dòng để train VietOCR/TrOCR; split hiện chưa đại diện cả A/B và thiếu writer_id. Chưa train recognizer HTR hoặc model công thức.

**Thứ tự công việc tiếp theo**

1. **Kiểm chứng đủ tập đã hoàn tất:** có 721 kết quả thành công, completion/finalization và báo cáo chấm trên toàn bộ ảnh. Các kết quả thăm dò đã được lưu riêng với provenance; bước tiếp theo là chọn cấu hình và xác nhận độc lập.
2. **Chốt pipeline chất lượng:** so đủ tập; giữ baseline/consensus mạnh làm đối chứng. Chưa thay mặc định bằng v5 khi còn hồi quy nội dung. Ô nghi trống hoặc bất đồng chuyển review/đọc lại; chưa hard skip từ ngưỡng hậu nghiệm.
3. **Tập xác nhận mới:** nhóm theo người viết/nguồn; thêm B từ nhiều bài/nguồn; rà độc lập nhãn keep/cancel, dòng, công thức và bảng. Bộ 721 đã dùng chọn hướng nên không còn là test độc lập.
4. **Recognizer chuyên biệt:** pretrained VietOCR/CRNN/TrOCR trên crop dòng, CoMER/UniMERNet trên crop công thức; đo cả detector và thứ tự đọc. Chỉ fine-tune khi nhãn dòng đã đối chiếu.
5. **DL gạch xóa và routing:** detector vùng keep/cancel; classifier đề xuất đọc lại; đo quality–coverage, xóa nhầm nội dung và chi phí/độ trễ. GTX 1650 4 GB phù hợp hơn thử model nhỏ; VLM lớn cần kiểm tra backend hoặc GPU ngoài.

**Lệnh tái lập**

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python scripts/run_pipeline_v5.py --out results_baigiai_v5_full --workers 8
python scripts/evaluate_pipeline_v5.py --run results_baigiai_v5_full
python scripts/evaluate_blank_guard.py
python scripts/write_execution_report.py
python -m pytest tests -q -p no:cacheprovider
```

Chỉ chạy runner khi chưa có runner/finalizer khác ghi cùng thư mục. Trong lượt đang chạy, xem `results_baigiai_v5_full/finalizer.log` và `retry_round_*.log`. `finish_v5_experiment.py` quản lý chạy bù và tạo báo cáo cuối; không cần tự khởi động runner thứ hai.
