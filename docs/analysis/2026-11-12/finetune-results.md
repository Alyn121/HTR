# Kết quả fine-tune QLoRA Gemma 4 31B (run `r16a32_lr1e-4_e2_lang`)

Ngày: 2026-11-12.

So sánh hai cấu hình trên **cùng trang, cùng prompt v7, cùng ảnh (1120 token/ảnh), cùng vLLM FP8**, nhãn gt_v3 đã rà ảnh. Chỉ khác trọng số:
- **zero-shot**: Gemma 4 31B gốc.
- **LoRA**: gốc cộng adapter, đã gộp vào trọng số.

## 1. Huấn luyện

| | |
|---|---|
| Cấu hình | QLoRA 4-bit, r16/α32, all-linear, chỉ phần ngôn ngữ; LR 1e-4 cosine, warmup 5%; batch hiệu dụng 8 (2 trang cùng số ảnh × tích luỹ 4) |
| Dữ liệu | 1524 trang train (14 lớp), dev 66/132 trang để chọn checkpoint |
| Kiểm tra đầu vào | khoảng 1038 token/ảnh (đúng ngân sách 1120, không bị thu nhỏ ảnh); loss chỉ tính trên phần trả lời; MAX_LEN 7680 |
| Thời gian | 320 bước trong 95 phút (khoảng 18 giây/bước) trên A100 80GB, nạp 4-bit hết 36 GB |
| Loss dev | 0,211 → 0,196 → 0,176 → 0,175 → 0,172 → **0,168 (bước 288, epoch 1,5)** → 0,170 → 0,169. Dừng sớm ở bước 320 |
| Adapter dùng | checkpoint-288 (loss dev tốt nhất) |

## 2. Kết quả trên test (404 trang, 7 lớp chưa thấy khi train)

| Chỉ số | zero-shot | LoRA | Chênh lệch |
|---|---|---|---|
| **cer_norm** (bỏ `$`, chuẩn hoá LaTeX) | 12,50 | **10,63** | −1,87 (KTC95% [−2,67; −0,99], bootstrap ghép cặp 10.000 lần) |
| semantic CER | 14,75 | **11,81** | −2,94 |
| text CER (phần chữ) | 14,33 | **8,66** | −5,67 |
| math CER (phần công thức) | 43,26 | **29,67** | −13,59 |
| CDM (F1 công thức, cao là tốt) | 66,24 | **74,38** | +8,14 |
| whole_page CER | 23,78 | 18,02 | −5,76 |
| ô bỏ sót / ô thừa | 20 / 0 | 16 / 3 | |

Theo lớp (cer_norm): lop04 14,9 → 13,7; lop05 19,5 → 17,6; lop11 7,9 → 6,1; lop14 9,6 → 6,9; lop19 2,9 → 1,8; lop22 5,0 → 3,2; lop23 6,5 → 3,8. **Cả 7 lớp đều tốt lên.**

Theo trang: 214 trang tốt lên, 68 tệ đi, 122 không đổi.

Dev (132 trang): cer_norm 9,85 → 6,98 (KTC95% [−3,88; −1,97]); semantic 11,13 → 7,92; CDM 52,53 → 73,31.

## 3. Phân tích lỗi

| Loại lỗi (test) | zero-shot | LoRA |
|---|---|---|
| Trang dự đoán dài hơn nhãn trên 20% (chép thừa) | 15 | 9 |
| Trang dự đoán ngắn hơn nhãn trên 20% (bỏ sót) | 1 | 1 |
| Đoạn gạch xoá (≥6 ký tự) bị chép lại, trên 174 đoạn | 23 | 20 |
| Khối `Câu ?:` thừa | 0 | 2 |

Các trang tệ đi nhiều nhất cho thấy 3 kiểu lỗi:
1. **Chép phần gạch xoá.** Ví dụ `lop05_bai02_0008` (16% → 69%): cả khối nháp `λ^(1)…λ_C` học sinh đã gạch thì model mới chép đủ. Bản zero-shot ra `$$` rỗng ở đúng chỗ đó, tình cờ "đúng" hơn. Fine-tune chỉ giảm chép gạch từ 23 xuống 20 đoạn, nên **đây là điểm yếu lớn nhất còn lại**. Ứng viên số 1 cho thí nghiệm tiếp theo là mở phần nhìn (`FINETUNE_VISION=True`).
2. **Đảo thứ tự dòng ở trang viết hai cột hoặc có ghi chú bên lề.** Ví dụ `lop04_bai02_0004` (29% → 53%): đủ nội dung nhưng sai thứ tự, kèm một khối `Câu ?:` thừa. `lop05_bai02_0027` (17% → 32%): ghi chú bên lề bị đưa thành khối `Câu ?:` ở cuối. Prompt v7 dặn chữ ngoài khung đặt ở cuối, còn nhãn ghi chú ngay chỗ đó. CER rất nhạy với thứ tự.
3. **Bỏ sót ghi chú bên lề.** Ví dụ `lop05_bai02_0046` (17% → 21%): mất đoạn "c) R và S đã giảm…".

Phần cải thiện chủ yếu đến từ:
- **chính tả và ký hiệu**: text CER giảm 40%;
- **công thức**: math CER giảm 31%, CDM tăng 8 điểm. Model đọc đúng chỉ số, phân số, `\frac`, và viết LaTeX theo đúng quy ước của nhãn.

## 4. Đánh giá

- Fine-tune **có ích thật và có ý nghĩa thống kê** trên các lớp chưa thấy khi train. Nó chỉ thay trọng số; prompt, pipeline và cách chấm giữ nguyên.
- cer_norm test 10,63% vẫn còn xa mục tiêu dưới 5%. Phần lỗi lớn còn lại tập trung ở lớp khó: lop04 13,7 và lop05 17,6, chủ yếu là đề tối ưu và PageRank, dày công thức, nhiều nháp gạch.
- Bước tiếp theo đề xuất, chọn theo dev rồi chỉ chạy test một lần:
  1. `FINETUNE_VISION=True`, nhắm vào lỗi chép phần gạch xoá;
  2. thử LR 2e-4;
  3. thống nhất quy ước ghi chú bên lề giữa prompt và nhãn, vì đây là lỗi thứ tự hiện đang bị phạt.

## Tái lập

```bash
python -X utf8 scripts/compare_ft_runs.py --base results_1026_vllm/gemma-4-31b-it_fp8_soft1120 --new results_1026_vllm/gemma-4-31b-it-r16a32_lr1e-4_e2_lang_fp8_soft1120_test --split test
python -X utf8 scripts/score_run1453.py --run zero_shot=results_1026_vllm/gemma-4-31b-it_fp8_soft1120 --run lora=results_1026_vllm/gemma-4-31b-it-r16a32_lr1e-4_e2_lang_fp8_soft1120_test --common --gt data/gt_v3/final --split test
```

CDM: `scripts/cdm_score.py export --gt data/gt_v3/final ...`, rồi chạy `tools/cdm/run_cdm.sh` trong WSL, rồi `merge`.
