# Chấm lại trên GT v2 — 16/10/2026

Đã rà đủ **721 phiếu / 3.343 ô**, đóng băng GT chép nguyên văn và chấm lại 10 biến thể dự đoán đã lưu. **Không có inference hoặc request API mới trong lượt chấm này.** Không dùng trường `ground_truth` cũ nhúng trong file dự đoán.

GT chính thức: [release/ground_truth.jsonl](../../../data/baigiai_gt_v2/release/ground_truth.jsonl). SHA-256:

`43602b9e913ffcb3485e9ea2a89e94b0eeb154a2df04afddb65e1d39bd3bacd3`

GT giữ nguyên lỗi người viết, thứ tự ô, số câu sửa tay và phần còn hiệu lực sau gạch hủy. Có **676 ô còn bất định**, gồm 669 ô bất định nội dung và 7 ô chỉ bất định số câu. Tổng cộng 915 mục bất định nội dung và 11 mục số câu; một ô có thể có nhiều mục. Đây là GT được GPT rà theo ảnh, **chưa có hai người gán nhãn độc lập xác minh**.

## CER toàn bộ 721 ảnh

CER corpus = tổng khoảng cách Levenshtein từng trang / tổng ký tự nhãn. Dùng NFC, chữ thường và gom khoảng trắng cho cả hai phía; giữ header `Câu`, số câu, dấu, markup toán, đoạn bất định và marker không đọc được. **Mẫu số chung: 164.120 ký tự.** Không thay chỉ số này bằng CER trên các ô sạch.

| Phương án đã có dự đoán đủ tập | Thành công | Edit | CER toàn trang |
|---|---:|---:|---:|
| V1 3.1 + hậu xử lý hiện tại | 721/721 | 13.378 | **8,151%** |
| V5 cascade | 721/721 | 13.810 | **8,415%** |
| V5 + guard + consensus lịch sử | 721/721 | 12.793 | **7,795%** |

Trên GT v2, V5 đơn lẻ cao hơn V1 có hậu xử lý **0,263 điểm phần trăm**. Guard + consensus thấp hơn V1 **0,356 điểm phần trăm** và thấp hơn V5 **0,620 điểm phần trăm**. Đây là replay thăm dò trên bộ dữ liệu đã khảo sát, không phải xác nhận trên tập người viết mới hoặc một lượt ensemble inference mới.

## Ba model v4 từng đạt khoảng 8% / 10% / 12%

Bảng dưới dùng nguyên dự đoán đã lưu, chưa áp hậu xử lý bổ sung. Cột thành công riêng có tập ảnh và mẫu số khác nhau, chỉ phục vụ đối chiếu lịch sử. Cột **435 ảnh chung** dùng đúng cùng ID và **97.525 ký tự tham chiếu** cho cả ba model.

| Model v4 | Ảnh thành công | CER trên ảnh thành công riêng | CER trên 435 ảnh chung | CER đủ 721, thiếu/lỗi = rỗng |
|---|---:|---:|---:|---:|
| Gemini 3.1 Flash Lite | 594 | 9,716% | **9,679%** | 26,400% |
| Gemma 4 31B | 694 | 11,952% | **12,756%** | 16,055% |
| Gemini 3.5 Flash Lite | 545 | 13,678% | **14,399%** | 34,681% |

3.1 thiếu 127 bản ghi và 3.5 thiếu 176 bản ghi trong snapshot v4; Gemma có 27 request lỗi. Các con số 26%–35% ở cột cuối bao gồm mất dự đoán, không mô tả riêng khả năng đọc chữ khi request thành công. Không so thứ hạng cột đủ tập với thứ hạng nhận dạng trên tập thành công chung.

Các số cũ **8,85% / 10,67% / 12,32%** dùng GT cũ. Chấm lại cùng đầu ra trên GT v2 cho **9,716% / 11,952% / 13,678%** trên đúng các tập thành công riêng tương ứng. Đầu ra model không đổi; khác biệt đến từ nhãn, quy tắc nguyên văn và cách mã hóa tham chiếu. Không được diễn giải đây là model vừa tốt lên hoặc kém đi.

So riêng **594 ảnh chung của 3.1 v4 và V5**, cùng GT v2 và mẫu số 133.792 ký tự: v4 **9,716%**, V5 **8,563%**, guard + consensus **8,041%**. Các bảng hậu xử lý v4/v1 được lưu riêng trong JSON, không thay âm thầm các kết quả nguyên bản.

## Nội dung, cấu trúc và bất định

| Phương án, đủ 721 ảnh | CER nội dung nguyên văn | CER-eq nội dung, chẩn đoán phụ | Thiếu / thừa / sai số câu |
|---|---:|---:|---:|
| V1 + hậu xử lý | 10,178% | 6,546% | 26 / 18 / 14 |
| V5 | 10,701% | 7,073% | 2 / 2 / 10 |
| Guard + consensus | 9,867% | 6,022% | 3 / 3 / 6 |

CER nội dung vẫn gồm mọi ô, ô khó và thiếu/thừa; mẫu số **135.240 ký tự**. Header được đánh giá riêng nên tỷ lệ có thể cao hơn CER cả trang. CER-eq dùng quy đổi biểu thức/dấu chính tả có đối xứng cho mọi model và **giữ marker không đọc được**, mẫu số 117.638 ký tự; không phải cùng thước đo với CER toàn trang.

V5 còn 11 ô trắng bị điền nội dung và 7 ô có nội dung bị bỏ; nhánh kết hợp có 8 và 10. Nhánh kết hợp giảm CER tổng nhưng vẫn có đánh đổi ở việc bỏ câu trả lời, vì vậy không dùng kết quả này để bật hard skip ô trắng mà không kiểm chứng thêm.

55 ô có phần không đọc được hoặc bị mất mép: 63 marker, tương ứng **1.008 ký tự quy ước**, vẫn nằm trong CER canonical. Marker không phải chữ nhìn thấy trên ảnh. Vì vậy CER chính là mức khớp với **tham chiếu đã đóng băng có ghi bất định**, chưa thể xem là sai số nhận dạng chính xác tuyệt đối ở các phần không thể xác minh. Không tự điền chữ ngoài ảnh để tạo một GT có vẻ chắc chắn.

Phân tích độ nhạy giữ mẫu số nội dung canonical, chỉ thử phương án có trong annotation đã rà từ ảnh, theo cùng thuật toán cho mọi model. Không áp bất định `so_cau`/`omr` vào câu trả lời; 9 placeholder alternative kế thừa bị bỏ qua công khai, không được xem marker là cách đọc khác; 34 đoạn không xác định duy nhất vị trí và 2 đoạn chồng nhau được giữ nguyên. Mức CER nội dung tối ưu theo phương án đã ghi: V1 **9,778%**, V5 **10,256%**, nhánh kết hợp **9,440%**. Đây là cận chẩn đoán lạc quan, không thay CER chính và không đổi bất kỳ nhãn nào.

## Bằng chứng và tái lập

- [evaluation.json](../../../results_gt_v2_benchmark_20261016/evaluation.json): 10 biến thể, CER đủ tập/thành công/chung/từng cặp; ID, mẫu số, edit và hash nguồn.
- [per_page.jsonl](../../../results_gt_v2_benchmark_20261016/per_page.jsonl): điểm từng ảnh và nội dung từng ô, đủ các ô khó.
- [verification_release_20261016.json](../../../results_gt_revision_20261015/verification_release_20261016.json): kiểm tra 721 ảnh, GT nguồn, nhãn nguồn/bản lưu, 721 review và 103 bản lịch sử.
- [serialization_applied_20261016.json](../../../results_gt_revision_20261015/serialization_applied_20261016.json): 85 phiếu / 102 ô chỉ đổi cú pháp atom LaTeX, không thêm lượt duyệt ảnh.
- [GT revision](gt-revision.md): quy tắc, loại lỗi nhãn và giới hạn.

68 test đã qua. Chạy lại phép chấm offline:

```powershell
python -X utf8 scripts/evaluate_gt_v2.py --historical-postprocess
```

Evaluator từ chối GT nháp, kiểm tra hash release/nhãn/ảnh/review, và bỏ qua nhãn cũ nhúng trong dự đoán. GT nguồn và các file dự đoán lịch sử được giữ nguyên.
