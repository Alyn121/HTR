# Rà lại GT theo ảnh bằng GPT

Hoàn tất ngày 16/10/2026: **721/721 phiếu và 3.343 ô đã được kiểm tra trọn vẹn, GT v2 đã đóng băng và đã chấm lại dự đoán lịch sử.** Không còn phiếu chưa rà. Có 676 ô còn bất định được ghi rõ trong bản phát hành. [Kết quả benchmark GT v2](gt-v2-benchmark.md).

GT chính thức: [release/ground_truth.jsonl](../../../data/baigiai_gt_v2/release/ground_truth.jsonl), SHA-256 `43602b9e913ffcb3485e9ea2a89e94b0eeb154a2df04afddb65e1d39bd3bacd3`. Dùng [nhãn văn bản release](../../../data/baigiai_gt_v2/release/labels/test) và [manifest](../../../data/baigiai_gt_v2/manifest.json) cho benchmark tiếp theo.

## Quyết định đã chốt

Người dùng chọn: **chép đúng nét chữ, giữ lỗi chính tả và lỗi bài làm**. Lượt rà dùng GPT trong phiên Codex để xem trực tiếp ảnh gốc và các vùng phóng lớn. Không gắn một tên model API chưa được môi trường xác nhận. Không dùng bản đọc Gemini làm GT mới, không chọn nhãn theo model benchmark hay theo CER thấp nhất.

Phạm vi là 721 phiếu bài giải / 3.343 ô trong `data/baigiai`, không bao gồm bộ 9.632 ảnh freeform riêng. GT nguồn, 721 nhãn văn bản và hash ảnh đã được lưu trước khi sửa. Nguồn gốc nguyên bản vẫn giữ tại `data/baigiai`; các thay đổi nằm ở phiên bản riêng `data/baigiai_gt_v2`.

GT cũ có quy tắc sửa chính tả/dấu theo từ người viết định viết. Quy tắc này khác yêu cầu OCR nguyên văn đã chốt. Vì vậy không thể chỉ chuẩn hóa JSON hoặc bỏ cờ bất định rồi coi là đã rà lại nhãn.

## Tiến độ có bằng chứng

| Hạng mục | Số lượng |
|---|---:|
| Phiếu đã kiểm tra trọn vẹn, kể cả ô ghi rõ bất định | 721 / 721 |
| Phiếu mới kiểm tra một phần | 0 |
| Phiếu còn cần rà toàn trang | 0 |
| Ô đã xem đủ và xác nhận không cần đổi nội dung theo review | 2.493 |
| Ô đã xem đủ, có thay đổi, không ghi bất định | 174 |
| Ô đã xem đủ và ghi rõ bất định | 676 |
| Ô chỉ kiểm tra vài đoạn | 0 |
| Ô chưa có quyết định kiểm tra | 0 |

Đã kiểm tra toàn bộ các nhóm lớp01–06. Bốn phiếu trước đây chỉ rà từng đoạn (`lop01_bai06_0036`, `lop02_bai01_0028`, `lop04_bai01_0021`, `lop06_bai01_0058`) đã được xem lại toàn trang; quyết định cũ được lưu theo hash trong `review_history/`.

Bản phát hành khác nguồn ở **835 trường trên 365 phiếu**: 379 trường nội dung, 327 trường bất định, 51 trường gạch hủy, 68 ghi chú, 4 số câu và 6 OMR. Đây là số trường dữ liệu, **không phải 835 lỗi OCR**; gồm sửa nhãn, ghi bất định và chuẩn hóa cú pháp. Lớp cú pháp riêng đổi cách bọc atom LaTeX ở 85 phiếu / 102 ô; không sửa giá trị công thức, không tạo thêm quyết định xem ảnh và không tăng số ô được duyệt.

Trạng thái cập nhật bằng máy nằm ở [status.json](../../../data/baigiai_gt_v2/status.json); [pending_pages.txt](../../../data/baigiai_gt_v2/pending_pages.txt) rỗng. Agent GPT đã được người dùng cho phép đọc song song; đây vẫn là rà bằng AI, không phải hai người gán nhãn độc lập.

## Các loại lỗi GT đã xác minh

| Loại | Ví dụ từ ảnh | Quyết định |
|---|---|---|
| Bỏ qua số câu sửa tay | `lop01_bai01_0015`: số sửa là 12, 11, 14, 13, 15, nguồn vẫn là 11–15 | Giữ thứ tự ô; sửa bốn trường số câu. Đã phóng lớn cột nhãn. |
| Mở rộng viết tắt | `lop01_bai01_0025`, C12 và C15: `đvị` bị chép thành `đơn vị` | Chép `đvị`. |
| Sửa ký hiệu theo kiến thức | `lop01_bai09_0004`, C13: nét góc ∧/∨ bị diễn giải thành ∩/∪ | Chép `\land`/`\lor`; không sửa công thức IoU cho đúng. |
| Thay từ nhìn thấy | `lop01_bai01_0002`, C12: ảnh là `và tiến`, nguồn là `với tiến` | Sửa theo ảnh phóng lớn. |
| Hoàn tất chữ không có trong ảnh | `lop01_bai01_0007`: cuối dòng chỉ còn phần `histog` trước mép ảnh | Giữ phần thấy được và đánh dấu phần mất; không hoàn tất `histogram`. |
| Chép nhầm từ | `lop01_bai01_0027`, C15: `ô bên cạnh` bị chép `ô điểm cạnh` | Sửa phần có nét rõ; các chữ khác còn khó đọc được ghi bất định. |
| Gạch hủy chỉ được loại một phần | `lop01_bai06_0036`: cả `trực tiếp` bị gạch nhưng nhãn còn `tiếp` | Đã rà toàn trang, loại cả hai từ khỏi nội dung và lưu vào gạch hủy. |
| Nhầm chữ số | `lop01_bai02_0012`, C15: nguồn ghi `178`, nét gốc là `128`; `lop01_bai03_0008`, C14: nguồn `255`, ảnh là `265` | Sửa sau khi phóng lớn chữ số; trường hợp còn viết đè được giữ bất định riêng. |
| Đề xuất sửa lỗi của người viết | `lop01_bai04_0008`, C15: ảnh ghi `tiền ảnh`, nguồn đề xuất thêm `tiền cảnh` theo ý định | Giữ `tiền ảnh`, bỏ cách sửa không có nét c trên ảnh. |
| Đưa bất định của chữ hủy vào đáp án | `lop01_bai04_0016`, C15: nguồn gắn cờ số `11` vì số bị gạch sau đó khó đọc | Xác nhận `11` còn hiệu lực, chuyển bất định của phần hủy sang ghi chú. |
| Chép sai cả cụm từ | `lop01_bai05_0029`, C12: ảnh ghi `khử nguy cơ nhiễu`, nguồn chép `phổ này lọc nhiễu` | Sửa sau khi xem vùng gốc riêng; không dùng câu giải thích của model benchmark. |
| Chuẩn hóa tên tiếng Anh | `lop01_bai05_0021`, C11: người viết ghi `Gaussean`, ghi chú nguồn nói đã sửa thành `Gaussian` | Phục hồi `Gaussean` theo nét. |
| Chuẩn hóa lỗi tiếng Việt | `lop01_bai05_0011`, C12: ảnh là `dựa và`, nguồn chọn `dựa vào` theo ngữ cảnh | Giữ `dựa và`. Các chỗ `giao động` bị đổi `dao động` được rà và ghi bất định nếu nét chưa rõ. |
| Khẳng định quá mức ở chữ bị cắt | `lop06_bai01_0008`: phần sau `điều k` nằm ngoài ảnh | Bỏ phương án đầy đủ `điều khiển` khỏi các cách đọc được nhận là có bằng chứng. |
| Tự điền OMR từ số câu viết tay | `lop01_bai06_0033`: số câu 41, 42 có viết nhưng cả hai cột OMR đều rỗng; `0050`, C33 tương tự | Sửa ba trường OMR về `__`, giữ số câu viết tay. |
| Đọc nhầm chữ số trong công thức | `lop01_bai06_0035`, C32: `f(2,2)=40` bị chép thành `10` | Sửa số có nét rõ; kết quả cuối viết đè 20/30 vẫn lưu bất định, không giải lại để chọn. |
| Đổi dấu toán học | `lop01_bai06_0029`, C45: dấu trước `-6,04` là xấp xỉ, nguồn ghi bằng | Đổi cách mã hoá theo nét ký hiệu. |
| Khôi phục số ngoài ảnh theo phép tính | `lop01_bai06_0041`, C34: giá trị `f(3,3)` cắt ở lề phải, nguồn điền đủ `70` | Ghi phần không đọc được, không lấy số 70 ở dòng dưới để phục hồi đoạn mất. |
| Gộp phạm vi gạch hủy | `lop01_bai06_0051`, C35: gạch dài qua `s0,s1,s2` dừng trước `s3=24,5`, nguồn bỏ cả dòng | Giữ `s3=24,5` có bất định phạm vi xoá; không khẳng định người viết đã huỷ toàn dòng. |

Không phải mọi bất đồng model–GT đều là lỗi nhãn. Ở `lop04_bai01_0021`, từ `đúng` thực sự bị gạch trước `sai`; ảnh phóng lớn xác nhận GT nguồn đúng ở đoạn này dù báo cáo phân xử cũ nói khác. Hai phiếu B trắng `0066` và `0081` được xác nhận trống; nội dung model từng sinh ra là lỗi dự đoán.

## Quy trình xuất GT

[GUIDELINES v2](../../../data/baigiai_gt_v2/GUIDELINES.md) quy định cách giữ từ sai, công thức, chữ chèn, gạch hủy, số câu và bất định. Mỗi quyết định có hash ảnh, hash trang nguồn, phạm vi đã xem và lý do. Các lần nâng từ kiểm tra một phần lên toàn trang có lưu lịch sử quyết định.

`scripts/revise_baigiai_gt.py export` tạo bản nháp, bảng thay đổi và hàng đợi. `release` từ chối khi còn phiếu chưa duyệt, lỗi mã hóa khả nghi hoặc phương án trùng; kiểm tra ảnh và nhãn nguồn chưa bị thay đổi, rồi mới đóng băng bản phát hành và hash. Nó cũng từ chối quyết định ô trùng, bằng chứng sai hash và đoạn bất định không còn trong nội dung. Sau phát hành, helper ghi batch từ chối sửa review. Muốn hiệu chỉnh nhãn cần tạo phiên bản mới.

Bộ kiểm tra hỗ trợ `khong_chac[].truong` với `noi_dung` (mặc định), `so_cau`, `omr`; đoạn bất định phải thuộc đúng trường. Đã rà các ghi chú số câu/OMR của batch cũ, xem lại ảnh cột nhãn và lưu tổng cộng 11 mục bất định số câu. Ô `0045` không bị đếm như đã chốt chắc chỉ vì câu trả lời 8 đọc rõ. Không dùng OMR để xóa bất định chữ số viết tay.

Các batch đều qua kiểm tra schema, hash và đoạn bất định. Bộ test cuối **68 test pass**, gồm helper lưu lịch sử, lớp cú pháp, kiểm tra release và phép chấm đủ tập/độ nhạy. GT nguồn, 721 nhãn gốc/bản lưu và 721 ảnh vẫn khớp hash. 721 review cùng 103 bản lịch sử đã được kiểm tra; [verification_release_20261016.json](../../../results_gt_revision_20261015/verification_release_20261016.json) là bằng chứng cuối. `verification.json` cũ chỉ là snapshot lúc mới rà 203 phiếu.

Các trạng thái duyệt là tự khai có bằng chứng ảnh của GPT, không phải chứng nhận của hai người gán nhãn độc lập. `ambiguous` nghĩa đã xem toàn ô nhưng còn nhiều cách đọc; không phải nhãn chắc chắn. Chữ thật sự mất ngoài ảnh không thể phục hồi chỉ nhờ model lớn.

## Kết quả sau phát hành

Đã hoàn tất kiểm tra cuối danh sách bất định, phần mất mép và cú pháp công thức. Các batch đầu đã xem ảnh và nhãn cùng lượt nên là rà đối chiếu, không được gọi là hai lượt đọc mù độc lập. 55 ô có phần không đọc được/mất mép; không thể phục hồi phần ngoài ảnh chỉ bằng model lớn. Các phần này vẫn có mặt trong GT và báo cáo, không bị loại để làm CER thấp đi.

Đã dùng **cùng hash GT, cùng tập ảnh và cùng hàm tính CER** chấm 10 biến thể đầu ra đã lưu. Đủ 721 ảnh: V1 có hậu xử lý **8,151%**, V5 **8,415%**, guard + consensus **7,795%**; cùng mẫu số 164.120 ký tự. Ba model v4 được báo riêng trên 435 ảnh thành công chung và trên đủ 721 ảnh có tính mất dự đoán. Không dùng CER sạch thay CER toàn bộ. [Xem bảng đầy đủ, độ nhạy và giới hạn](gt-v2-benchmark.md).

Không có tiến trình API GPT chạy nền. Cả 721 ảnh đã được GPT xem và lưu quyết định trực tiếp trong các phiên làm việc. Các bản review bị lỗi mã hóa dấu tiếng Việt được đọc lại từ ảnh, thay thế bằng UTF-8 và lưu nguyên byte bản cũ theo SHA; không tự đoán phục hồi dấu. Lượt benchmark GT v2 là chấm lại offline, chưa phát sinh inference mới.
