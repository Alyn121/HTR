# Phân tích lỗi toàn bộ artifact OCR — 15/10/2026

**Phạm vi đã thực hiện**

Đã đọc và giải mã ảnh cho cả hai bộ có kết quả cuối được lưu: **721 phiếu bài giải**, **9,632 ảnh OCR văn bản tự do**; tổng 10,353 bản ảnh, có 45 bản trùng hash ngoài lần xuất hiện đầu. Dấu phẩy trong các số đếm ở báo cáo này dùng để phân tách hàng nghìn.

Đã chấm mọi bản ghi cuối cùng theo từng run, giữ kết quả thành công khi có retry lỗi: **27 run phiếu + 11 run văn bản**, 40,165 cặp ảnh–run trong bảng theo dõi. Với phiếu có **3.343 ô nhãn** và **38,171 dòng ô–run** được phân loại. Các hàng `not_run` là chưa có dự đoán, không phải lỗi nhận dạng. Tổng các run không phải số thí nghiệm độc lập, và kết quả ensemble cũ có hạn chế nguồn gốc đã ghi ở kế hoạch trước.

Đây là rà soát **tự động đầy đủ**, kèm xem trực tiếp một số ca đại diện được liệt kê bên dưới. Chưa có phân xử thị giác thủ công cho mọi lỗi. Những nhãn như `possible_crossout_leak`, `table_serialization_review`, `long_output_review` là tín hiệu cần xác nhận, không phải kết luận nguyên nhân gốc.

**Phân loại và mẫu số**

| Tầng | Nhãn phân loại | Ý nghĩa và cách xác nhận |
|---|---|---|
| Hạ tầng | API error, not run, token truncation | Dựa trên trạng thái/thông tin lần gọi. Không cộng chung vào CER của ảnh thành công. Báo coverage riêng. |
| Cấu trúc | Missing, extra, duplicate group, wrong question | So danh sách ô và số câu. Việc chấm có dùng nhãn; quyết định sửa trong pipeline chỉ dùng cấu trúc ảnh. |
| Nội dung | Empty prediction, blank filled, omitted content | So nhãn–dự đoán. Ô nhìn có mực nhưng toàn bộ là chữ bị xóa có thể có nhãn nội dung trống hợp lệ. |
| Ký tự | Dấu, chữ số, ký hiệu toán, chữ khác, dấu câu/khoảng trắng | Phân hoạch các edit ký tự tối ưu sau chuẩn hóa CER-eq. Một edit chỉ thuộc một nhóm ký tự; đường căn chỉnh tối ưu có thể không duy nhất. |
| Ngữ cảnh khó | Có gạch xóa, công thức, nhãn không chắc | Lấy thuộc tính từ nhãn có cấu trúc để phân tích; không đưa các thuộc tính này vào inference hoặc dùng làm điều kiện chọn câu trả lời. |
| Định dạng | Format-only, table serialization, w/omega review | Format-only bằng CER-eq; hai loại review còn lại cần nhìn ảnh/quy ước. Không tự xóa khác biệt ký hiệu toán. |
| Chất lượng ảnh/nhãn | Crop mismatch, ảnh nhỏ, label mismatch | Kiểm tra ảnh và phiên bản nhãn. Không tự đổi nhãn theo dự đoán model. |

**Phiếu bài làm: baseline 3.1 v1 trên 721 ảnh**

| Nhóm đo trên ô ghép được | Số ô baseline |
|---|---|
| content_error | 1051 |
| wrong_question_number | 14 |
| blank_filled | 8 |
| content_omitted | 7 |
| format_only | 223 |
| possible_crossout_leak | 55 |

Số ô `content_error` bao gồm cả ô nhãn không chắc. Nhãn gạch xóa hoặc công thức có thể chồng lên các loại lỗi khác; không cộng các hàng của bảng như các tập rời nhau. Còn 25 ô thiếu và 17 ô thừa trong baseline. Queue rà soát gồm **1095 ô**, trong đó **571 ô** không bị đánh dấu nhãn không chắc; một số ô cần xem là lỗi cấu trúc không có nội dung ký tự.

CER-eq sạch toàn baseline là **3,59%** trên 59.787 ký tự tham chiếu của ô ghép được. Các nhóm edit sạch:

| Loại edit ký tự | Số edit |
|---|---:|
| Chữ khác | 1039 |
| Dấu tiếng Việt | 177 |
| Chữ số | 248 |
| Ký hiệu toán | 162 |
| Dấu câu / khoảng trắng | 519 |

Tổng 2.145 edit sạch cũng được chia theo thao tác: 658 thay thế, 1.122 chèn, 365 xóa. Đây là phép phân loại sai khác chuỗi, chưa chứng minh mỗi chữ bị chèn là hallucination: bảng/markup hoặc thứ tự đọc cũng có thể làm tăng edit.

Toàn nhãn có **682 ô không chắc**, chứa **56.831/116.651 ký tự CER-eq**, khoảng **48,7%**. Vì vậy CER sạch chỉ phản ánh phần được giữ lại, không đại diện gần một nửa khối lượng chữ còn lại. Đã chạy thêm multi-reference diagnostic từ các `phuong_an_khac` ghi sẵn trong annotation: với baseline 3.1, 401 edit trong các ô ghép được được giải thích bởi những cách đọc khác đã ghi, CER trên toàn bộ ô ghép 5,460% → 5,116%. Đây không phải CER sạch, không phải tự sửa nhãn bằng model; vẫn cần phân xử các vùng không chắc.

Đã kiểm tra thêm ranh giới lệnh TeX: `\times1` và `\times 1` là cùng lệnh nhưng normalizer cũ có thể chấm khác do dùng regex word-boundary. Phép đo sửa ranh giới TeX được lưu riêng trong `metric_tex_boundary_comparison.csv`; chỉ số legacy không bị thay âm thầm. Một ô fresh v5 có 18 edit chỉ do kiểu viết gọn này.

Trên ô nhãn chắc và ghép được, nhóm có gạch xóa gồm 333 ô, 12.610 ký tự, CER-eq **9,18%**; nhóm không có gạch xóa gồm 2.303 ô, 47.177 ký tự, CER-eq **2,09%**. Nhóm công thức không thể kết luận là khó hơn chỉ từ CER: độ dài, phần chữ và serialization ảnh hưởng mẫu số. Có 16 ô bị gắn cờ kiểm tra serialization bảng/ma trận và 5 ô `w`/`omega` trong baseline.

**Layout và ô trắng**

- Dò đường kẻ từ ảnh tìm đúng số ô trên **701/721 ảnh**: 571 phiếu A và 130 phiếu B. 19 A + 1 B không dò tin cậy, cần fallback. Không có ca trả số crop khác 0 nhưng lệch số ô nhãn trong snapshot này; khớp số lượng không bảo đảm ranh giới không cắt chữ.
- Heuristic ô trắng cũ: bỏ đúng 216/438 ô trống, để 222 ô trống tiếp tục đi OCR, nhưng **bỏ nhầm 10/2.905 ô có nội dung**. Chưa xác minh toàn bộ nhãn; trong mẫu xem trực tiếp, chữ số nhạt là một nguyên nhân có thật.
- V5 không dùng heuristic này để tự bỏ ô. Việc không bỏ ô trống làm tăng số vùng cần đọc, nhưng tránh mất nội dung trước khi recognizer hoạt động.
- Trong v4, gỡ nhóm lặp hoàn toàn có bằng chứng số crop giảm ô thừa 3.5 từ 50 xuống 2, CER tổng theo ô 9,78% → 6,22%; với 3.1: 30 xuống 3, 7,12% → 6,40%. Không thay đổi CER nội dung sạch. Đây là replay offline trên dự đoán lịch sử, không phải kết quả fresh inference v5.

**Bộ văn bản tự do: phát hiện quan trọng**

Tất cả 9,632 ảnh đã có bản ghi đều có độ phân giải **448×448**; ảnh và nhãn hiện tại đều tìm thấy, không có ảnh lỗi giải mã trong tập này. Bộ ảnh nguồn lớn còn nhiều ảnh chưa từng chạy; báo cáo này không gán lỗi OCR cho các ảnh chưa có dự đoán.

So ba model trên đúng **3.048 ảnh thành công chung**:

| Model | Ảnh chung | CER thô % | CER-eq % |
|---|---|---|---|
| gemini-3.1-flash-lite | 3048 | 19.93 | 19.78 |
| gemini-3.5-flash-lite | 3048 | 21.18 | 20.31 |
| gemma-4-31b-it | 3048 | 23.78 | 22.83 |

CER-eq của bộ văn bản này chỉ là chỉ số phụ: một số quy đổi công thức được thiết kế theo quy ước nhãn phiếu bài làm có thể không phù hợp mọi tài liệu. Luôn đọc cùng CER thô và ảnh.

Riêng 3.1 có 6.706 ID đã có bản ghi, trong đó 5.831 thành công và 875 lỗi còn lại. Trong phần thành công có 47 dự đoán rỗng, 65 đầu ra dài bất thường, 116 đầu ra ngắn bất thường và 169 ca có dòng liên tiếp lặp. Các cờ này không loại trừ nhau. Chữ luyện viết có thể lặp hợp lệ; không tự gỡ lặp dòng chung.

Trên các tập riêng của 3.1, CER thô luyện chữ khoảng 44,86%, toán/khoa học 22,89%, hành chính 22,19%, thơ/văn vần 19,51%, bài văn 17,59%. Các nhóm khác nhau về nội dung, độ dài và chất lượng ảnh; không dùng đây như thí nghiệm nhân quả.

Có 55 ảnh trong phần thành công 3.1 khác nhãn lịch sử được nhúng trong JSONL. Đã chấm bằng nhãn hiện tại và lưu `saved_label_differs` để truy nguyên. Các run chỉ có lỗi API được để trống chỉ số CER trong bảng `runs.csv`; không diễn giải CER 0 là hoàn hảo.

Kiểm tra consistency còn tìm thấy **44 nhóm ảnh trùng byte**, tạo 46 cặp; **24 cặp có transcript khác nhau sau chuẩn hóa**. Có 105 nhãn chứa ký tự Cyrillic hoặc replacement character cần rà soát; có thể là nội dung hợp lệ, chưa tự kết luận nhãn sai. Không có cặp trùng byte xuyên train–val trong phần ảnh đã chạy này; kiểm tra chưa bao phủ near-duplicates hoặc toàn bộ 100k nguồn.

**Các ca đã xem trực tiếp**

| Ảnh | Quan sát từ ảnh | Hướng xử lý |
|---|---|---|
| `lop01_bai10_0008`, Câu 13 | Số 20 viết nhạt nhưng còn nhìn thấy; heuristic đánh dấu ô trống | Giữ ô cho OCR; nếu học blank classifier phải ưu tiên không bỏ mất nét nhạt. |
| `lop03_bai01_0018`, Câu 11 | Hai dòng có nhiều nét gạch xóa; baseline chép thêm cả phần đã gạch | Gán nhãn vùng giữ/xóa và thử recognizer/verify tập trung vào gạch xóa. |
| `lop01_bai06_0103`, Câu 33 | Có bảng số viết tay. Dự đoán dạng dấu `|`, nhãn dùng LaTeX array | Đánh giá riêng ô bảng/giá trị và renderer nhất quán; rà số trước khi coi khác markup là lỗi đọc. |
| `lop04_bai01_0041`, Câu 11 | Biến viết tay có nét gần w/omega; nhãn dùng w, model dùng omega | Cần quy ước ký hiệu và phân xử, không thêm phép quy đổi xóa mọi khác biệt w/omega. |
| Bộ 448×448: `964` | Báo tường có nhiều vùng chữ nhỏ; đầu ra dài và có nội dung khó xác minh từ ảnh nhỏ | Tìm ảnh nguồn rõ hơn, gán nhãn vùng không đọc được; không nhận bản chép trôi chảy làm bằng chứng đúng. |
| Bộ 448×448: `5484` | Nhiều cột và vùng chữ rất nhỏ trong cùng ảnh | Tách vùng ở độ phân giải gốc trước khi resize; kiểm tra completeness của nhãn. |

Danh sách trên là mẫu xác minh, không đại diện rằng mọi nguyên nhân của mọi ảnh đã được xác nhận bằng mắt.

**Đã chuyển thành pipeline như thế nào**

1. `scripts/run_pipeline_v5.py` khóa manifest nguồn/config/hash ảnh/nhãn. Resume khác cấu hình bị từ chối; lưu concurrency và ID mỗi lần chạy.
2. `src/blocks.py` xác minh cache bằng hash ảnh và phiên bản detector; v5 dùng crop khi số ô phù hợp metadata loại phiếu, còn lại dùng tiles.
3. Prompt phân vai ảnh toàn trang và ảnh crop, truyền số ô cụ thể. Giữ toàn bộ ô, không lọc trắng bằng ngưỡng mực cũ.
4. Lưu text gốc từ API và token/thời gian/status của mỗi attempt. Có deadline và số lần thử tối đa; không lặp vô hạn khi hết quota.
5. `src/structure.py` bảo toàn các dòng/ô trắng lặp hợp lệ, chỉ loại nhóm trả lời lặp hoàn toàn có bằng chứng từ layout.
6. `scripts/evaluate_pipeline_v5.py` so với v1/v2/v4 trên cùng ID thành công, báo strict CER và CER-eq, coverage, lỗi cấu trúc, khoảng tin cậy ghép cặp theo trang.

V5 thay nhiều yếu tố cùng lúc nên chỉ là so sánh cả pipeline. Muốn xác định đóng góp của prompt, crop hay thinking phải chạy ablation riêng. Kết quả cuối của lượt mới nằm ở `results_baigiai_v5_full/evaluation.*`; không dùng kết quả 12 ảnh smoke để khẳng định chất lượng toàn tập.

Một nhánh consensus offline cũng đã chạy trên đủ **721 ảnh**: chỉ dùng dự đoán lịch sử của 3.1, 3.5 và Gemma, không căn chỉnh theo nội dung nhãn. Khi thiếu 3 model hoặc cấu trúc không khớp thì giữ baseline. Có 602 ảnh được merge; CER-eq sạch giảm **3,59% → 3,24%**, khoảng tin cậy bootstrap 95% cho chênh lệch là **[-0.574; -0.129] điểm phần trăm**. Đây là replay trên dữ liệu đã dùng nghiên cứu lỗi; không phải đánh giá độc lập hoặc fresh inference của ba model. Baseline đối chứng trong nhánh này cũng được sửa nhóm lặp trước khi merge. Chi phí và thời gian của ba model phải cộng từ thành phần, không thể ghi là 0 vì bước merge không gọi API.

**Các hướng cải thiện có căn cứ**

- Ưu tiên cấu trúc, bảo toàn ô trắng và kiểm soát quota: đã có ca lỗi và kiểm thử hồi quy cụ thể.
- Ưu tiên gạch xóa và ký hiệu nhạt cho dữ liệu gán nhãn bổ sung; không chỉ kéo dài prompt hoặc tăng thinking.
- Dùng nhánh recognizer công thức/bảng khi có vùng đủ rõ và schema; giữ phép chấm strict để không che sai ký hiệu.
- Đối với bộ 448×448, ưu tiên ảnh nguồn/nhãn trước fine-tune; không coi upsample là khôi phục thông tin thật.
- Fine-tune mô hình tiếng Việt trên crop dòng đã xác thực; dùng ô nhiều dòng đúng cấp annotation. Có thể nghiên cứu DAN/VLM cho ô nhiều dòng, hoặc detector + VietOCR/TrOCR cho dòng.
- Dữ liệu DL và MLP feasibility đã được chạy riêng, xem tài liệu research. MLP hiện chưa chứng minh bỏ ô trắng an toàn và có ích nên chưa bật trong inference.

**Artifact để kiểm tra từng ảnh, từng lỗi**

- [Toàn bộ phiếu bài làm](../../../results_audit_20261015/index.html), [cells_classified.csv](../../../results_audit_20261015/cells_classified.csv), [review_queue.csv](../../../results_audit_20261015/review_queue.csv), [slices.csv](../../../results_audit_20261015/slices.csv).
- [Toàn bộ ảnh văn bản tự do](../../../results_audit_general_20261015/index.html), [pages.csv](../../../results_audit_general_20261015/pages.csv), [runs.csv](../../../results_audit_general_20261015/runs.csv), [common_comparison.csv](../../../results_audit_general_20261015/common_comparison.csv).
- [Nghiên cứu phương pháp và thiết kế DL](research-ocr-handwriting.md).

Tái lập audit bằng `python scripts/audit_all_errors.py`, `python scripts/summarize_error_audit.py`, `python scripts/audit_general_ocr.py`, rồi `python scripts/build_audit_report.py`. Các script không gọi API, không sửa dự đoán hoặc nhãn gốc; ghi lại artifact báo cáo. Chạy lại sau khi thêm dự đoán có thể làm thay đổi snapshot, cần giữ manifest/hashes tương ứng.
