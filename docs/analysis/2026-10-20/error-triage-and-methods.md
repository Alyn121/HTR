# Phân loại lỗi OCR theo hướng xử lý và phương pháp từ cộng đồng

Ngày 20/10/2026. Run `guard_consensus` trên GT v2 (721 trang, 164.120 ký tự tham chiếu, CER 7,79%). Danh sách lỗi theo từng ảnh: `results_error_report_guard_consensus/` (sinh bằng `scripts/error_report.py`).

Đơn vị đo là ký tự edit theo `normalize_text` (cùng chuẩn CER chính), cộng ở mức cụm từ khác nhau: tổng 14.112, cao hơn 12.793 của evaluator khoảng 10% do cộng theo cụm. Dùng để so tỷ trọng, không thay CER chính thức.

## 1. Ba tầng lỗi

| Tầng | Ký tự edit | Tỷ trọng | Hướng xử lý |
|---|---:|---:|---|
| A. Khác cách viết, không phải đọc sai | 6.085 | 43% | Sửa ở GT / quy ước / phép đo |
| B. Lỗi thật nằm trong đoạn GT ghi bất định | 3.089 | 22% | Duyệt GT lần hai; phần còn lại là giới hạn |
| C. Lỗi đọc thật, GT chắc chắn | 4.938 | 35% | Cải thiện pipeline / model |

Tầng A = phần edit biến mất khi áp `equivalence_key` (CER-eq). Tầng B = edit thật trùng một `khong_chac.doan` của ô.

Lỗi xuống dòng (698 lần) và hoa/thường (157 lần) có trong danh sách theo ảnh nhưng **đóng góp 0** vào CER chính vì `normalize_text` đã gộp khoảng trắng và bỏ hoa/thường.

## 2. Tầng A — làm ở GT / quy ước / phép đo (43%)

| Nguồn | Edit | Bằng chứng | Việc cần làm |
|---|---:|---|---|
| Công thức viết khác nhưng tương đương: `.`↔`\cdot`, `x`↔`\times`, `\to`↔`\rightarrow`, `x_{k}`↔`x_k` | ~3.900 | 207/718 cụm công thức có edit-eq = 0 | Báo CER-eq song song; nếu muốn CER chính không phạt, chốt một quy ước dấu nhân và mũi tên trong GT **và** prompt |
| Định dạng TeX (`$`, `{}`, `\left`) | ~1.720 | 1.764 → 41 sau quy đổi | Như trên |
| 52 ô lop01_bai06 công thức không có `$...$` | (nằm trong 2 dòng trên) | Prompt B yêu cầu "dòng thuần công thức không bọc $", GT bài 06 theo quy ước đó; `canonicalize_gt_math_syntax.py` bỏ qua các ô này | Thống nhất một quy ước delimiter cho cả A và B |
| Ma trận: GT `\begin{matrix}` vs model lưới số | trong "công thức" | `lop01_bai06_0109` | Chốt quy ước ma trận/bảng; chấm bảng theo ô (hàng/cột/giá trị) thay vì chuỗi markup |
| Khoảng trắng quanh toán tử, tách/ghép từ | ~390 | 495 → 106 | Đã được CER-eq xử lý |
| Kiểu bỏ dấu `hoá`↔`hóa` | 44 | 22 lần | Đã được CER-eq xử lý |
| Số câu sửa tay → ghép ô lệch | 4 ô sai số câu, kéo theo lệch nội dung | `lop01_bai01_0015`: in sẵn 13/14, viết tay 14/13 | Prompt A đang yêu cầu "số in sẵn" trái với GT ("chép số câu đã sửa bằng tay"). Sửa prompt, và ghép ô theo vị trí vật lý; chấm số câu là một chỉ số riêng |

Không phải lỗi GT: "có thẻ" → "có thể" (27 lần, lop02_bai01). Đề bài là robot giữ thẻ khóa (`has-key`), GT đúng; đây là model bị tiên nghiệm ngôn ngữ kéo về cụm phổ biến (tầng C).

## 3. Tầng B — đoạn GT bất định (22%)

676 ô `ambiguous`. Edit thật trong các đoạn này: sai từ 1.439, công thức 835, thiếu chữ 600, bỏ sót ô 110.

- **Làm ở GT:** lấy mẫu các đoạn mà OCR khác GT, cho người thứ hai đọc mù (không xem OCR/GT cũ). Ghi đồng thuận hoặc bất đồng; cập nhật `phuong_an_khac` khi có bằng chứng thị giác.
- **Giới hạn:** phần mà hai người đọc vẫn bất đồng là trần thực tế; báo cáo CER trên ô chắc chắn và ô bất định riêng, kèm độ phủ.

## 4. Tầng C — lỗi đọc thật, cải thiện được (35%)

| Loại | Edit | Phương pháp đề xuất | Mức bằng chứng |
|---|---:|---|---|
| Công thức đọc sai thật | 1.636 | Đưa đề bài + bảng ký hiệu của từng bài vào prompt (vd. `w` là trọng số, không phải `\omega`; `r_k` mức xám). Crop vùng công thức với độ phân giải cao hơn (`media_resolution` riêng cho từng phần). Thử recognizer công thức chuyên biệt (UniMERNet) làm voter | Đề bài trong prompt: [UCI 2603.00895](https://arxiv.org/html/2603.00895) (đã kiểm). Còn lại chưa kiểm chứng trên chữ viết tay |
| Đọc sai từ / tự sửa chính tả | 1.089 | Prompt verbatim ưu tiên cao kèm ví dụ viết tắt sinh viên (`gtrị`, `đvị`, `k°`); đưa đề bài/thuật ngữ; giảm `thinking_level` (hiện `high`); model thứ ba khi hai lượt bất đồng | Thinking tối thiểu tốt hơn tới 75%, 61% lỗi là chuẩn hóa: [Humphries](https://generativehistory.substack.com/p/gemini-3-solves-handwriting-recognition) (đã kiểm). Verbatim giảm nhưng không triệt tiêu: [DAISY](https://daisy.org/activities/projects/ai-special-interest-group/can-a-vision-llm-faithfully-transcribe-two-million-words/) |
| Thêm chữ / bịa ô trống | 835 + 182 | Cho phép trả `[BLANK]`; giữ blank guard; nhãn in sẵn trong ô giúp giảm sinh lời giải; ràng buộc chống lặp | UCI: ô trống/thưa chữ khiến model sinh lời giải (đã kiểm). Chống lặp: [Smus](https://smus.com/notes/2025/local-e-ink-handwriting-recognition-with-on-device-vlms) (5 trang) |
| Thiếu chữ / bỏ ô | 359 + 45 + 139 | So độ dài giữa các lượt, chạy lại lượt ngắn bất thường; ensemble biến thể ảnh (padding, blur nhẹ) rồi gióng hàng | TTA +~4 điểm: [BYU 2509.09722](https://arxiv.org/abs/2509.09722v1) |
| Chép phần gạch xóa | 232 | Yêu cầu **bọc** phần gạch bằng `<del>…</del>` rồi xóa ở hậu xử lý, thay vì yêu cầu bỏ | UCI: prompt "bỏ phần xóa" làm mất cả chữ hợp lệ bên cạnh (đã kiểm). Cách bọc thẻ là suy luận, chưa ai kiểm chứng |
| Dấu tiếng Việt | 113 | Không binarize/denoise mạnh; voter HTR tiếng Việt cấp dòng quyết định ở mức ký tự | Gián tiếp |
| Dấu câu, chữ số | 140 + 32 | Không có hướng riêng | — |

## 5. Xử lý ảnh và deep learning có áp dụng được không

**Xử lý ảnh**
- Không binarize, denoise hay xóa đường kẻ trước khi đưa vào VLM. Các bước này có rủi ro xóa dấu thanh, dấu trừ, gạch phân số. Các benchmark cộng đồng đều đưa scan gốc vào thẳng.
- Biến đổi nhẹ (padding, blur nhẹ, sharpen) có ích khi dùng để **tạo đa dạng cho ensemble**, không phải để làm sạch ảnh.
- Nhiệm vụ hữu ích nhất cho xử lý ảnh cổ điển là đo mực để kiểm tra ô trống và phát hiện vùng gạch xóa (mật độ nét ngang chồng chữ), làm tín hiệu cho prompt hoặc người duyệt.

**Deep learning**
- **Fine-tune VLM nhỏ trên ~3k ô khó vượt CER 7,8%.** Báo cáo cộng đồng ở cấp dòng tiếng Việt chỉ đạt:
  - PaddleOCR-VL full SFT: CER 5,4% trên 201 dòng, 6 người viết ([repo](https://github.com/khanhlinh-innomation/vlm-handwriting-ocr)).
  - DeepSeek-OCR LoRA trên T4: CER 10,7% ([repo](https://github.com/lehngoc/Vietnamese-DeepSeek-OCR-Fine-tuning)).
- **GTX 1650 4 GB không đủ** để fine-tune VLM. Các báo cáo thành công đều dùng Kaggle/Colab T4 kèm Unsloth.
- Vai trò hợp lý cho DL: một **voter khác họ model** (lỗi ít tương quan với Gemini/Gemma) cho dấu tiếng Việt và công thức; một classifier ô trống / vùng gạch xóa; dữ liệu ngoài như [5CD-AI/VietHTR-Line](https://huggingface.co/datasets/5CD-AI/VietHTR-Line) (60k dòng, CC BY-NC-ND, gated) nếu muốn huấn luyện recognizer dòng.
- Giới hạn của voting: lỗi các model thường trùng nhau ở đúng chỗ khó đọc, và đáp án đúng đôi khi thuộc phía thiểu số (HN [43118514](https://news.ycombinator.com/item?id=43118514), [42952605](https://news.ycombinator.com/item?id=42952605)).

## 6. Phép đo

- Báo cáo song song CER raw và CER-eq, nêu rõ quy tắc chuẩn hóa (cùng khuyến nghị của Humphries, [OCR-D](https://ocr-d.de/en/spec/ocrd_eval), các review benchmark của LlamaIndex/Nanonets).
- Với công thức, chuỗi LaTeX là thước đo kém: [CDM](https://github.com/opendatalab/UniMERNet/tree/main/cdm) render hai bên thành ảnh rồi so ký tự, nên không phạt cách viết tương đương. CDM cần TeXLive/Node, nên chạy trong Docker/Linux.

## 7. Thứ tự thử đề xuất

1. **Không tốn API:**
   - Sửa phép ghép ô theo vị trí vật lý.
   - Chốt quy ước delimiter, dấu nhân, mũi tên, ma trận cho GT và prompt.
   - Báo cáo CER chính, CER-eq, CER theo ô chắc/bất định.
2. **Prompt:**
   - Số câu theo chữ viết tay (khớp GT).
   - Đề bài + bảng ký hiệu theo bài.
   - Ví dụ viết tắt; `[BLANK]`; bọc `<del>`.
3. **A/B trên tập dev** (không chọn trên test):
   - `thinking_level` minimal/low/high.
   - Temperature 0 và 1.0 (tài liệu Gemini 3 khuyến nghị 1.0, Humphries dùng 0).
   - `media_resolution` high và ultra_high cho crop.
4. **Duyệt mù lần hai** các đoạn bất định có OCR khác GT.
5. **Voter DL khác họ / TTA** chỉ khi bước 2–3 đã bão hòa.

## Nguồn và giới hạn tra cứu

- Tổng hợp cộng đồng do agent tra cứu ngày 20/10/2026. Reddit bị chặn (chỉ đọc 1 thread qua mirror); X trả 402 (chỉ có snippet); nhóm Facebook không được index.
- Đã mở lại và đối chiếu số liệu với nguồn gốc: UCI 2603.00895 (84% vs 55% Mathpix, prompt "Do not correct", ô trống sinh lời giải, gạch xóa làm mất chữ hợp lệ); Humphries (temperature 0, high resolution, thinking 128, CER 1,67%/0,69%, 61% lỗi chuẩn hóa).
- Các nguồn còn lại chưa mở lại. Phần lớn là giai thoại hoặc benchmark nhỏ trên chữ viết tay tiếng Anh/chữ in; chưa có kết quả công khai nào cho chữ viết tay tiếng Việt cấp trang có công thức. Mọi đề xuất cần đo trên dữ liệu dự án.
