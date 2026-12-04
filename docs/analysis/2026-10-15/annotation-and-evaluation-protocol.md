# Quy trình nhãn và đánh giá để kiểm chứng cải thiện OCR

Áp dụng cho hai miền riêng: phiếu bài làm độ phân giải cao và văn bản tự do 448×448. Các artifact ngày 15/10/2026 đã được dùng phân tích lỗi, không còn là test độc lập để lựa chọn cấu hình.

**Định nghĩa đầu ra**

Chép đúng nội dung người viết giữ lại. Bỏ phần đã bị gạch hủy, giữ chữ thêm/sửa mà người viết dùng thay thế. Giữ nguyên lỗi chính tả, viết tắt, lỗi kiến thức và công thức sai của người viết. Tách bước chép khỏi bước sửa bài. Không suy ra đáp án từ kiến thức môn học.

Ô trống nghĩa là không có nội dung còn hiệu lực; một ô có nhiều mực nhưng toàn chữ đã gạch có thể có transcript trống. Dấu trừ, đường phân số, gạch chân nhấn mạnh, khoanh đáp án và nét gạch hủy cần được phân biệt. Trường hợp không thể xác định từ ảnh phải đánh dấu không chắc, không ép annotator đoán.

**Dữ liệu cần bổ sung**

| Cấp nhãn | Trường tối thiểu | Dùng cho |
|---|---|---|
| Trang | source_id, writer_id nếu có, loại phiếu, hash ảnh gốc, phiên bản nhãn | Chia tập và truy nguyên dữ liệu |
| Ô | bbox/polygon, thứ tự ô, số câu từ ảnh, transcript, cờ không chắc | OCR ô và kiểm tra cấu trúc |
| Dòng | bbox/polygon, reading_order, transcript đã đối chiếu | Fine-tune VietOCR/TrOCR/CRNN |
| Vùng chữ hủy/giữ | polygon, trạng thái keep/cancel/uncertain, liên kết vùng thay thế | Detector/segmentation gạch xóa |
| Công thức | bbox, LaTeX giữ đúng ký hiệu/giá trị, thứ tự liên kết trong câu | Nhận dạng công thức |
| Bảng/ma trận | Hàng/cột, ô/span, text từng ô, cách serialize | Tách lỗi đọc khỏi lỗi markup |
| Ảnh khó đọc | Nguyên nhân ảnh, phần nào còn đọc được, vùng chưa đọc được | Coverage và giới hạn quan sát |

Dataset DL vừa xuất có nhãn cấp ô; chưa có đủ polygon dòng/từ hay writer_id. Không gán từng dòng transcript vào một crop tự cắt theo cùng số thứ tự nếu chưa kiểm chứng: chữ chèn, công thức nhiều tầng và bảng có thể làm lệch dòng.

**Quy trình rà nhãn**

1. Chọn hai loại mẫu: mẫu ngẫu nhiên đại diện cho phân bố thực và mẫu ưu tiên từ `review_queue.csv`, duplicate label conflicts, chữ nhạt, gạch xóa, bảng/công thức. Báo riêng hai nhóm để tránh suy rộng tỷ lệ lỗi từ mẫu khó.
2. Mỗi người chép độc lập từ ảnh gốc, ẩn tên model và nhãn hiện tại. Cho phép zoom ảnh gốc; giữ nguyên phiên bản ảnh sử dụng. Không dùng ảnh tăng nét do model tạo ra làm bằng chứng duy nhất.
3. So các bản chép; người phân xử giải quyết bất đồng dựa trên nét ảnh và quy ước đã công bố. Nếu vẫn mơ hồ, lưu alternatives/uncertain spans.
4. Sửa nhãn bằng bản mới có lý do, người kiểm tra và thời điểm. Giữ nhãn cũ cùng hash; không ghi đè lặng lẽ vào dữ liệu benchmark cũ.
5. Với ảnh trùng byte nhưng nhãn khác, kiểm tra phạm vi chép có giống nhau không. Cùng ảnh có thể được gán cho các vùng/nhiệm vụ khác nhau; phải xác định scope trước khi gọi là lỗi nhãn.
6. Kiểm tra near-duplicates và ảnh cùng người viết/tờ giấy xuyên các tập. Kiểm tra byte hash hiện tại chỉ là mức đầu tiên.

**Chia dữ liệu**

- Cùng một ảnh, các crop, các bản tăng cường và các ảnh trùng/near-duplicate phải nằm trong cùng tập.
- Ưu tiên group theo người viết và nguồn scan. Khi thiếu writer_id, chỉ được báo chia theo lớp/bài là proxy và nêu hạn chế.
- Phiếu B hiện tập trung trong một nhóm bài. Cần thu thêm B từ nhiều nguồn để có train/validation/test B độc lập; chia một nhóm B ngẫu nhiên ra các tập sẽ không kiểm chứng generalization theo bài.
- Tách tập phát triển dùng chọn prompt/threshold khỏi tập xác nhận cuối. Tập xác nhận không được dùng để chọn ví dụ few-shot, luật sửa, threshold, trọng số voting hoặc epoch.
- Dữ liệu 100k nguồn, nhãn teacher và dữ liệu tổng hợp chỉ dùng train/pretrain sau khi rà nguồn và trùng lặp. Giữ test do người chép độc lập xác nhận.

**Bộ chỉ số**

| Chỉ số | Cách dùng |
|---|---|
| Strict CER / WER | Chấm theo chuẩn hóa Unicode/whitespace được công bố; giữ khác biệt ký hiệu và lỗi thật |
| CER-eq | Chỉ số phụ cho những cách viết tương đương nằm trong quy ước; luôn công bố phép quy đổi |
| CER sạch | Chỉ ô nhãn chắc ghép được; báo mẫu số và số ô bị loại |
| CER có lỗi cấu trúc | Bao gồm missing/extra; tránh cải thiện giả do bỏ các ô khó khỏi mẫu số |
| Cấu trúc | Missing/extra, sai số câu, duplicate groups, đúng số ô |
| Ô trắng | Nonblank recall, blank precision, số ô có chữ bị bỏ; dùng khoảng tin cậy |
| Gạch xóa | Vùng hủy bị chép, vùng giữ bị xóa, CER trong vùng đủ rõ |
| Công thức/bảng | Exact expression, edit ký hiệu, hàng/cột/giá trị; serialization chấm riêng |
| Vận hành | Scheduled/success/failed/not-run, p50/p95 service và wall time, token mọi attempt, cost theo hóa đơn hoặc giá cấu hình ghi rõ |

Một số phép quy đổi hiện tại của `equivalence_key` gom loại mũi tên hoặc dấu chấm giữa số theo quy ước bộ phiếu. Khi mở sang miền khác phải rà lại. Không thêm quy tắc gom w/omega, x/nhân, dấu thập phân/phép nhân chỉ để giảm CER mà chưa kiểm tra ngữ nghĩa và ảnh.

Annotation hiện có còn chứa `doan` và `phuong_an_khac` cho đoạn không chắc. `scripts/score_reference_alternatives.py` đã thử phép chấm đa tham chiếu chỉ từ những phương án này; fragment không duy nhất, chồng lấn hoặc quá nhiều tổ hợp được gắn cờ. Đây là chẩn đoán sai khác với nhãn, không dùng để chọn đầu ra inference. Khi có thể, nên phân xử hoặc gán nhãn theo span để giữ phần chắc của ô; loại toàn bộ 682 ô hiện loại gần 49% tổng ký tự.

**Thiết kế thí nghiệm**

- Giữ nguyên tập ID và phiên bản nhãn khi so hai cấu hình. Báo cả all scheduled và common successful để không che thiên lệch do API failures.
- Bootstrap ghép cặp theo trang; khi có writer_id thì bootstrap theo người viết. Không coi các ô trong một trang là các mẫu độc lập.
- Đo từng thành phần: crop, context ảnh toàn trang, prompt số ô, thinking, cleanup, recognizer chuyên biệt, consensus.
- Lặp lại run khi chênh lệch nhỏ vì API model có thể ngẫu nhiên/thay phiên bản. Khóa version model nếu dịch vụ hỗ trợ; ghi ngày chạy khi không khóa được.
- So sánh chất lượng với chi phí và độ trễ. Cache làm replay rẻ nhưng không khiến inference ban đầu có chi phí hoặc latency bằng 0.
- Chọn threshold bằng validation. Ví dụ MLP blank ở validation đạt accuracy cao vẫn bỏ nhầm nội dung; ưu tiên ràng buộc nonblank recall, sau đó mới xét tiết kiệm request.

**Lộ trình thử DL**

1. Hoàn thiện crop dòng và nhãn giữ/hủy trên một tập nhỏ được hai người xác nhận; ưu tiên các ca chiếm nhiều edit nhưng thêm mẫu ngẫu nhiên.
2. Chạy pretrained VietOCR/recognizer dòng và model công thức trên cùng crop làm baseline; đánh giá cả pipeline gồm detector.
3. Fine-tune mô hình nhỏ trước, giữ vocabulary đủ tiếng Việt; augmentation phải bảo toàn nhãn và không xóa dấu.
4. Dùng classifier/segmentation để đề xuất vùng cần đọc lại, chưa bật hard skip khi chưa chứng minh đủ an toàn trên tập mới.
5. Nếu baseline nhỏ không đủ, thử adapter/LoRA hoặc end-to-end DAN/VLM trên GPU phù hợp. Kiểm chứng lợi ích từng thành phần trước khi mở quy mô.

Nguồn phương pháp và giới hạn phần cứng được ghi ở [bản khảo sát research](research-ocr-handwriting.md). Các bước cần người gán nhãn và GPU bổ sung là công việc tiếp theo, không được coi là đã huấn luyện/xác nhận xong trong lượt benchmark hiện tại.
