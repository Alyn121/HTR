# Đánh giá pipeline OCR và kế hoạch cải thiện — 15/10/2026

> Kế hoạch này là snapshot ban đầu. Phần triển khai tiếp theo đã mở rộng sang toàn bộ kết quả của cả hai bộ dữ liệu: xem [phân tích lỗi đầy đủ](all-errors-analysis.md) và [nghiên cứu phương pháp/DL](research-ocr-handwriting.md). Pipeline fresh inference ở `scripts/run_pipeline_v5.py`; kết quả lượt 721 ảnh ở `results_baigiai_v5_full/`. Các số liệu bên dưới thuộc snapshot trước khi triển khai.

Ưu tiên sửa đầu ra lặp và chuẩn hóa benchmark trước khi tăng thinking hoặc thêm model. Trên dữ liệu hiện có, v4 cải thiện số ô bị thiếu nhưng chưa vượt v1 về khả năng đọc nội dung. Đây là kế hoạch dựa trên kết quả đã lưu; chưa sửa pipeline inference, chưa gọi API mới.

**Phạm vi và cách kiểm chứng**

- Đọc báo cáo và JSONL của `results_baigiai`, `results_baigiai_v2`, `results_baigiai_v3`, `results_baigiai_v4`, `results_exp`, cùng mã chấm điểm, cắt ô, hậu xử lý và ensemble.
- Tập bài giải có 721 ảnh: 590 phiếu A, 131 phiếu B. Báo cáo `results/reports` chỉ có 1 ảnh, `results_baigiai_v3/reports` chỉ có 6 ảnh; không dùng hai báo cáo này để kết luận tổng thể.
- Chấm lại bằng cùng mã hiện tại, nhãn trong `data/baigiai/labels/test`, metadata từ `ground_truth.jsonl`, và cùng hậu xử lý cho mọi phiên bản. Bản ghi được chọn theo quy tắc của `scripts/eval_preds.load_runs`: giữ kết quả thành công, cho phép kết quả thành công mới thay kết quả cũ.
- So sánh model trên giao ảnh có kết quả thành công. Báo riêng độ bao phủ và lỗi API để tránh che mất các ảnh thất bại.
- CER-eq nội dung sạch chỉ tính ô ghép được, nhãn không đánh dấu không chắc chắn; không bao gồm toàn bộ lỗi thiếu/thừa ô. CER-eq tổng theo ô tính cả lỗi cấu trúc. Hai chỉ số không thay thế nhau.
- Một số nhãn v1 khác nhãn hiện tại về định dạng: 18 ảnh trong so sánh 3.1, 15 ảnh trong so sánh 3.5; không ảnh nào còn khác sau `equivalence_key`. Đã dùng nhãn hiện tại thống nhất để chấm lại.

**Kết quả chính**

Độ bao phủ v4:

| Model | Thành công | Lỗi API còn lại | Chưa có bản ghi so với 721 ảnh |
|---|---:|---:|---:|
| gemini-3.1-flash-lite | 594 | 0 | 127 |
| gemini-3.5-flash-lite | 545 | 0 | 176 |
| gemma-4-31b-it | 694 | 27 | 0 |

27 lỗi Gemma được lưu là `Max retries (5) exceeded`; bản ghi này chưa đủ để xác định nguyên nhân gốc. Có thêm một run Gemma 26B trên 60 ảnh, không phải benchmark đầy đủ.

So sánh công bằng v4 trên **435 ảnh chung**, sau hậu xử lý:

| Model | CER-eq nội dung sạch ↓ | CER-eq tổng theo ô ↓ | Ô thiếu / thừa | p50 giây ↓ | USD / 1.000 ảnh (*) |
|---|---:|---:|---:|---:|---:|
| Gemini 3.1 Flash Lite | 4,45% | 7,19% | 4 / 15 | 16,04 | 1,56 |
| Gemini 3.5 Flash Lite | 4,72% | 10,58% | 7 / 41 | 11,61 | 1,43 |
| Gemma 4 31B | 6,70% | 9,85% | 4 / 1 | 120,23 | 2,76 |

(*) Ước tính bằng giá cấu hình nội bộ, không phải xác minh giá nhà cung cấp hay hóa đơn. Chỉ tính token của bản ghi thành công; chưa đại diện toàn bộ chi phí retry. p50 lấy từ `latency_ms` đã lưu, không đồng nhất với thời gian hoàn thành toàn batch.

So sánh phiên bản trên cùng ảnh của từng model, cùng hậu xử lý:

| Model / số ảnh chung | v1: CER sạch | v2: CER sạch | v4: CER sạch |
|---|---:|---:|---:|
| Gemini 3.1 / 594 | 3,89% | 4,63% | 4,14% |
| Gemini 3.5 / 545 | 3,84% | 5,04% | 4,20% |

V4 chưa chứng minh được cải thiện nội dung so với v1. Đây là kết quả quan sát; nhiều yếu tố thay đổi giữa run nên không quy toàn bộ chênh lệch cho một prompt hay thuật toán cắt ảnh. Giữ v1 làm baseline đối chứng cho vòng thử nghiệm tiếp theo.

**Lỗi ưu tiên cao: lặp nguyên nhóm ô**

- Gemini 3.5 có 16 ảnh từ 3 ô thành 6 ô với hai nhóm hoàn toàn giống nhau. Ví dụ `lop01_bai06_0124` lặp toàn bộ Câu 37, 39, 40.
- Gemini 3.1 có 7 ảnh lặp chính xác toàn nhóm, gồm 4 ảnh 3→6 ô và 3 ảnh 5→10 ô.
- Mô phỏng chỉ gỡ nhóm lặp khi số khối đầu ra bằng hai lần số crop hiện có và hai nửa trùng hoàn toàn. Dùng số crop ảnh, không dùng nhãn để quyết định gỡ. Không sửa JSONL gốc.

| Run | CER-eq tổng trước → sau | Ô thừa trước → sau | CER nội dung sạch |
|---|---:|---:|---:|
| 3.5 v4 / 545 ảnh | 9,78% → 6,22% | 50 → 2 | Giữ nguyên 4,20% |
| 3.1 v4 / 594 ảnh | 7,12% → 6,40% | 30 → 3 | Giữ nguyên 4,14% |

Đây là lợi ích offline đã đo được, chưa phải bản sửa đã triển khai. Cache crop hiện tại chưa có hash chứng minh khớp chính xác với ảnh gửi ở từng request; cần xác thực trước khi dùng quy tắc trong vận hành.

`run_benchmark._clean_tiling_prediction` hiện chỉ bỏ dòng liên tiếp giống nhau và cũng được áp dụng cho chế độ crops. Quy tắc này không xử lý nhóm ô lặp và có thể xóa các dòng `Câu ?:` hợp lệ của phiếu trắng. Hậu xử lý sau đó bù lại 3 dòng cho phiếu B, làm che bớt vấn đề. Cần xử lý theo cấu trúc ô và giữ nguyên các ô trắng hợp lệ.

**Thử nghiệm thinking và few-shot chưa cho kết luận ổn định**

- Trên 55 ảnh thành công chung của 5 thử nghiệm 3.5: crops + budget đạt CER sạch 2,98%, crops + high đạt 3,50%, thêm few-shot vào budget tăng lên 4,02%.
- Trên đủ 60 ảnh chung của riêng hai thử nghiệm crops: budget đạt 3,89%, high đạt 3,77%; CER tổng lần lượt 6,61% và 6,26%.
- 5 ảnh bị loại khi lấy giao cả 5 thử nghiệm đủ làm đảo thứ tự hai cấu hình. Không dùng con số 2,98% làm bằng chứng để mặc định budget tốt hơn.
- `config_baigiai_v4.yaml` có chú thích chưa nên đổi budget nhưng cấu hình thực tế đã bật `budget:24576` cho 3.5. Cần lưu cấu hình thực chạy và cập nhật chú thích theo cùng một phiên bản.

**Chất lượng nhãn và ensemble**

Kết quả phân xử đã lưu gồm 48 ô được chọn theo nhóm lỗi, không phải mẫu ngẫu nhiên. Có 6 ô bị đánh dấu nhãn sai; 1 ô trong số này có độ chắc chắn thấp. Nguyên nhân được gán nhiều nhãn trên mỗi ô: gạch xóa 29/48, chữ xấu 22/48, công thức 11/48, dấu thanh 10/48. Cần kiểm tra lại ảnh gốc trước khi sửa nhãn; không suy rộng tỷ lệ 6/48 ra toàn dataset và chưa xác minh độc lập danh tính/phương pháp của người hoặc hệ thống phân xử.

Các file `ens_3models`, `ens_4gemini`, `ens_all5` có CER sạch lần lượt khoảng 3,18%, 3,34%, 3,08% trên 721 ảnh. Tuy nhiên, artifact không ghi đủ thành phần, cấu hình, token và latency để xác minh nguồn gốc/chi phí. `scripts/ensemble_cells.py` nhóm theo ô đã căn chỉnh bằng nhãn; kết quả tạo qua cách này có lợi thế biết trước cấu trúc. Chưa dùng các con số ensemble này làm kết quả triển khai. `scripts/ensemble_runs.py` không dùng nhãn để merge, nhưng ghép theo vị trí nên vẫn cần xử lý lệch ô trước khi bỏ phiếu.

**Kế hoạch triển khai theo thứ tự**

| Ưu tiên | Công việc và vị trí | Đầu ra / điều kiện hoàn thành |
|---|---|---|
| P0 — Khóa phép đo | Bổ sung run manifest trong runner/store: hash ảnh, nhãn, prompt, cấu hình, model, chế độ crops/tiles thực tế, phiên bản crop cache. Xuất expected/completed/failed/missing và tập ID giao. Thống nhất quy tắc chọn bản ghi giữa `RawStore.load` và `eval_preds.load_runs`. | Chạy lại chấm offline ra cùng số liệu; không tái sử dụng checkpoint khi cấu hình khác; báo rõ nhãn, mẫu số, dữ liệu thiếu. |
| P1 — Sửa lặp và bảo toàn ô trắng | Sửa `_clean_tiling_prediction`/hậu xử lý theo nhóm ô; dùng số crop đã xác thực và vị trí ô. Gỡ nhóm lặp hoàn toàn; trường hợp chỉ gần giống thì đánh dấu cần kiểm tra, không tự cắt. Bỏ khử dòng chung cho crops. | Tái lập mức giảm 50→2 và 30→3 ô thừa trên snapshot này, không tăng ô thiếu, không làm mất ô trắng hoặc câu trả lời lặp hợp lệ. Kiểm thử hồi quy bằng ca thật. |
| P2 — Kiểm tra dữ liệu và phép chấm | Rà 6 nhãn nghi sai và các trang trong `*_error_pages.csv`; lưu lịch sử sửa nhãn. Kiểm tra tác động của `equivalence_key` với 1.5, phép nhân, mũi tên một/hai chiều, nhóm công thức; báo CER thô cùng CER-eq. | Quy tắc chuẩn hóa có phản ví dụ kiểm thử, không xóa khác biệt ngữ nghĩa ngoài quy ước nhãn đã công bố. Không tự sửa chính tả/kiến thức của người viết. |
| P3 — Thí nghiệm có đối chứng | Tách từng biến: tiles/crops, prompt v1/v4, high/budget, có/không ảnh toàn trang. Dùng cùng tập ID, cùng nhãn, cùng hậu xử lý và ngân sách. Truyền số ô cụ thể vào prompt như `experiment.py`, thay vì yêu cầu model tự đếm số ảnh. Thử bước này riêng. | Báo CER sạch, CER tổng, ô thiếu/thừa, sai số câu, ô trắng bị điền, coverage, p50/p95, token và chi phí. Bootstrap ghép cặp theo trang; lặp run nếu chênh lệch nhỏ. |
| P4 — Chạy bù và đánh giá độc lập | Snapshot thiếu 127 ảnh của 3.1, 176 của 3.5 và có 27 lỗi Gemma: tối đa 330 trường hợp cần hoàn tất nếu tái lập đầy đủ v4. Chỉ resume với đúng manifest cũ; nếu không khôi phục được cấu hình cũ, tạo run mới riêng. Log status/retry reason, thời gian chờ và mọi lần gọi. | Tách rõ lỗi API khỏi lỗi OCR, không báo hoàn tất khi còn ảnh thiếu. Dùng tập xác nhận mới để chọn cấu hình cuối, không gọi 721 ảnh đã dùng phân tích là test độc lập. |
| P5 — Định tuyến / ensemble có chọn lọc | Chỉ thử sau P0–P4. Dùng model đơn làm mốc; chạy model bổ sung cho trang/ô có tín hiệu bất thường về cấu trúc, bỏ trống hoặc bất đồng. Không dùng nhãn lúc chọn/merge. | So sánh chất lượng–chi phí với model đơn và ensemble toàn bộ; tính tổng chi phí các request thực. Model bổ sung chỉ được giữ nếu cải thiện trên tập xác nhận. |

P0–P2 có thể làm trước bằng dữ liệu đã lưu, không cần API. P3 cần chốt tập dev và ngân sách thực nghiệm trước khi chạy; P4 là bước hoàn thiện benchmark sau khi xác minh cấu hình. Không chạy bù vào cùng thư mục sau khi đã thay prompt/crop algorithm.

**Tiêu chí lựa chọn cấu hình cuối — mục tiêu đề xuất**

- Báo đủ trạng thái cho 100% ảnh được lên lịch; tỷ lệ thành công mục tiêu ≥99%, lỗi còn lại có nguyên nhân và thời gian chờ rõ ràng.
- Chấp nhận bản sửa lặp nếu loại đúng các ca đã xác minh và không làm giảm chất lượng nội dung hoặc mất cấu trúc hợp lệ.
- Chọn cấu hình đọc mới khi giảm CER sạch tương đối ≥10% so với baseline v1 được chạy/chấm cùng điều kiện, CER tổng và lỗi cấu trúc không tăng; dùng khoảng tin cậy ghép cặp 95% để đánh giá độ chắc chắn. Đây là ngưỡng mục tiêu, chưa phải kết quả đạt được.
- Vì 60 ảnh dev nằm trong 721 ảnh đã dùng điều chỉnh pipeline, cần một tập xác nhận mới, tách theo người viết/nguồn nếu có metadata. Nếu chỉ tái chia dữ liệu hiện tại, ghi rõ kết quả vẫn là thăm dò.
- Chưa đặt Gemma 31B làm model mặc định: trong 435 ảnh chung, CER sạch cao hơn và p50 khoảng 120 giây so với 12–16 giây của hai Gemini. Có thể kiểm chứng vai trò model bổ sung cho ca khó.

**Tái lập và artifact**

Chạy từ gốc dự án, hoàn toàn offline:

```powershell
python scripts/analyze_pipeline_snapshot.py
python scripts/adjudicate_report.py
```

- [Bảng chấm lại và các phép so sánh](comparison.csv)
- [Số bản ghi, số ảnh duy nhất và lỗi từng run](inventory.json)
- [Trang đóng góp nhiều lỗi của 3.1 v4](v4_gemini-3.1-flash-lite_error_pages.csv)
- [Trang đóng góp nhiều lỗi của 3.5 v4](v4_gemini-3.5-flash-lite_error_pages.csv)
- [Trang đóng góp nhiều lỗi của Gemma v4](v4_gemma-4-31b-it_error_pages.csv)
- Script: `scripts/analyze_pipeline_snapshot.py`.

Các dòng ensemble có token/latency thiếu sẽ được hàm chấm hiện tại xuất thành 0; đó là dữ liệu thiếu, không phải ensemble miễn phí hoặc không có độ trễ. Các dòng `offline_repeat_ablation` chỉ mô phỏng hậu xử lý trên bản sao trong bộ nhớ. Muốn tái lập đúng snapshot trong tương lai phải giữ nguyên các artifact đầu vào hoặc bổ sung hash manifest như P0.
