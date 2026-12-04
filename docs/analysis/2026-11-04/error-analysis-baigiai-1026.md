# Phân tích lỗi OCR trên bộ baigiai_2026_10_26 (2026-11-04)

Dữ liệu: gemini-3.5-flash-lite, pipeline v6 chế độ `tiles`, 298–371 trang đã chạy (bộ 1453 trang có GT final).
So sánh với cùng model trên bộ 721 trang cũ (GT v2 đóng băng). Nhãn mới là bản đọc một lượt của AI, chưa có người
xác minh: một phần "lỗi" có thể nằm ở nhãn. Mọi con số dưới đây là chẩn đoán, không phải điểm chính thức.

Công cụ: `scripts/score_run1453.py` (chấm ngữ nghĩa), `scripts/error_report.py` (danh mục lỗi).

## 1. Tổng quan

| | Bộ mới | Bộ cũ |
|---|---|---|
| Tổng lỗi theo danh mục (% ký tự nhãn) | 31.3% | 11.7% |
| Ký tự nhãn nằm trong công thức `$...$` | 39% | 12% |
| Lỗi công thức / ký tự công thức | 52.5% | 65.3% |
| Phần lỗi công thức chỉ do khác cách viết LaTeX | 43% | 41% |
| 10% trang tệ nhất chiếm | 52% lỗi | 56% lỗi |

Kết luận chính: bộ mới nặng công thức gấp ~3 lần. Tính trên mỗi ký tự công thức, mô hình KHÔNG đọc tệ hơn.

## 2. Danh mục lỗi (gemini-3.5, % ký tự nhãn)

| Loại | Mới | Cũ |
|---|---|---|
| Sai công thức/LaTeX | 19.1 | 6.2 |
| Thiếu ô | 4.5 | 0.25 |
| Thừa chữ | 2.5 | 0.8 |
| Chỉ khác định dạng LaTeX | 1.8 | 1.3 |
| Đọc sai từ | 1.4 | 1.7 |
| Bịa nội dung cho ô trống | 0.8 | 0.07 |
| Dấu tiếng Việt, chữ số, dấu câu | ≤ bộ cũ | |

## 3. Nguyên nhân, xếp theo mức đóng góp

1. **Nội dung nhiều công thức.** Môn chủ yếu là văn bản (lop11, lop15, lop20, lop08, lop13) có CER ngữ nghĩa 3–6%,
   ngang bộ cũ. Môn nặng công thức (lop05_bai02 85% công thức, lop21, lop02_bai02) có CER 20–60%.
   Lỗi công thức thật (sau khi chuẩn hoá ký hiệu): chữ cái 47%, chữ số 11%, ngoặc nhóm `{}` 10%, toán tử 10%, tức là đọc
   sai tên biến/chỉ số chứ không phải sai cấu trúc phân số/ma trận.
2. **Hình vẽ, sơ đồ, cây tìm kiếm.** 7% số trang gây 18% tổng lỗi (bộ cũ: 2% trang, 8% lỗi). Nhãn chép nhãn nút theo một
   quy ước ("từ trên xuống, trái qua phải"), mô hình chép theo cách khác. Đây cũng là lý do chính phiếu B
   (CER ngữ nghĩa 31.5%) tệ hơn phiếu A (16.6%): phiếu B tập trung ở môn AI (lop06_bai03, lop03_bai03) có nhiều sơ đồ.
3. **Chữ ngoài khung bảng.** Khoảng 46% ký tự của các ô bị thiếu là chữ viết dưới bảng/ở lề. Prompt cũ không yêu cầu chép.
4. **Sinh văn bản không ổn định.** "LaTeX hoá" cả văn bản tiếng Việt (`ch\hphantom{o}n \space phương`) ở 1.3% trang, chiếm
   3% lỗi; rò thẻ định dạng (`<tex>`, `\langle del\rangle`) ở 2% trang, chiếm 3% lỗi. Một trang hỏng kiểu này có thể thêm
   >2000 ký tự lỗi.
5. **Mất tiêu đề ô.** Mô hình viết "Câu 11 ..." thiếu dấu hai chấm thì cả trang không tách được ô (thấy rõ ở chế độ
   `crops`: 4/60 trang).
6. **Trang đáp án ngắn.** Nhãn chỉ vài ký tự (`565`, `-6`); thêm `$...$` hay `^{\circ}` làm CER trang >100%. Ảnh hưởng
   tổng nhỏ nhưng làm số theo trang rất nhiễu.

## 4. Thử nghiệm đã làm

| Thử nghiệm | Kết quả |
|---|---|
| Cắt ô linh hoạt (`src/blocks_flex.py`), 60 trang | Dò đúng số ô 96%, nhưng CER không đổi (ngữ nghĩa 22.0% so với 20.3%). Ưu tiên thấp. |
| Prompt chép cả chữ ngoài khung (`configs_1026/gemini-3.5-flash-lite-margin.yaml`), 26 trang có chữ ngoài khung | CER ngữ nghĩa 52.9% → 36.7%, ô bỏ sót 31 → 21, CER toàn trang giữ nguyên (28.2% → 28.8%). |
| Cùng prompt, 32 trang không có chữ ngoài khung | Không bịa khối lề nào; CER ngữ nghĩa giữ nguyên (11.7%). |

Trong pilot chép lề có 1 trang hỏng kiểu "LaTeX hoá văn bản" (mục 3.4); trang này bị loại khỏi số liệu trên.

## 5. Hướng cải tiến (ưu tiên theo lợi ích/công sức)

1. **Dùng prompt chép lề cho toàn bộ bộ dữ liệu.** Đã kiểm trên 59 trang.
2. **Kiểm tra đầu ra và gọi lại một lần** khi gặp: văn bản bị LaTeX hoá, thẻ định dạng lạ, không có tiêu đề "Câu N:",
   số khối khác số ô dò được. Áp dụng cho khoảng 5–8% trang.
3. **Hậu xử lý:** bỏ thẻ `<tex>`, xử lý `<del>` nằm trong công thức, nhận tiêu đề "Câu 11 ..." thiếu dấu hai chấm.
4. **Bối cảnh đề bài** (`task_context.yaml`) cho các môn nặng công thức: tên biến và ký hiệu chiếm phần lớn lỗi công thức thật.
5. **Hình vẽ/sơ đồ:** thống nhất quy ước chép (đưa vào prompt) hoặc báo CER riêng cho trang có hình.
6. **Cách đo:** báo CER tách văn bản/công thức và theo môn; quyết định có chuẩn hoá ký hiệu LaTeX khi chấm hay không
   (sẽ loại ~40% lỗi công thức trên giấy, nhưng là thay đổi định nghĩa điểm).
7. **Cắt ô:** không đo được lợi ích; chỉ làm lại nếu kết hợp với kiểm tra tiêu đề ở mục 2.

## 6. Đã triển khai (v7) và kết quả sớm

- `scripts/run_pipeline_1026.py --output-fixes`: `pre_fix` (bỏ thẻ lạ, sửa `\langle del\rangle`, thêm `:` cho tiêu đề
  thiếu), `post_fix` (phiếu B trống không bị nở thành 3 khối), gọi lại 1 lần khi văn bản bị LaTeX hoá hoặc mất tiêu đề.
  Đo offline trên 411 trang đã chạy (chỉ hậu xử lý, không gọi lại): ngữ nghĩa 19.2% → 18.1%, trong khung 18.1% → 17.0%.
- `configs_1026/<model>-v7.yaml`: prompt v6 + chép chữ ngoài khung + quy ước hình vẽ/bảng + không bọc `$` cho số đơn lẻ.
- `scripts/score_run1453.py`: thêm cột `text_cer`/`math_cer` và `--by-course`. Lưu ý: tách văn bản/công thức theo `$`
  nên nhạy với chỗ đặt `$`; dùng để so trong cùng một run, thận trọng khi so hai prompt khác nhau.
- Bối cảnh đề bài (mục 5.4) CHƯA làm: không có đề thi đi kèm ảnh; quy định cấm lấy bối cảnh từ nhãn/đầu ra mô hình.

So cặp 61 trang đầu, gemini-3.5 (`tiles` v6 so với v7):

| | v6 | v7 |
|---|---|---|
| CER ngữ nghĩa | 21.5% | 16.7% |
| CER ngữ nghĩa, ô trong khung | 20.8% | 13.6% |
| CER toàn trang | 21.1% | 22.2% |

CER toàn trang tăng nhẹ do khác cách trình bày giữa hai lần chạy (`\cdot`/không, `\to`/`\rightarrow`), tập trung ở 2 trang;
mẫu còn nhỏ, cần chấm lại khi chạy xong.
