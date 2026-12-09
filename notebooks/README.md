# Notebook thực nghiệm (Colab / Kaggle)

Notebook được xếp theo chức năng. **LOG** = bản tải về sau lượt chạy thật, giữ nguyên đầu ra; các bản còn lại là bản sinh từ code, chưa có log.
Mọi notebook đã được lọc: ID thư mục Google Drive (thay bằng `""` trong code, `<DRIVE_FOLDER_ID>` trong log), đường dẫn Drive cá nhân,
metadata Colab (tên tài khoản, lịch sử chạy). Muốn chạy lại: điền `KLTN_FOLDER_ID` ở ô 0 hoặc tạo Colab Secret `KLTN_FOLDER_ID`.

Notebook có script sinh (`tools/colab/make_*.py`, `tools/kaggle/make_*.py`) sẽ bị **ghi đè** khi chạy lại script đó; bản có log vẫn còn trong lịch sử git.

## 01 — Zero-shot / baseline

| Notebook | Tên cũ | Log | Nội dung |
|---|---|---|---|
| `gemma31b_zeroshot_vllm.ipynb` | `gemma_vllm_colab.ipynb` | — | Gemma 4 31B gốc qua vLLM FP8 (1120 token/ảnh), pipeline v7 |
| `gemma31b_raw_page_baseline.ipynb` | `gemma_baseline_raw.ipynb` | LOG 16/11/2026 | Gọi thẳng Gemma gốc, 1 ảnh trang + 1 câu lệnh; phân loại lỗi baseline. Test 518 trang: CER chuẩn hoá 14,63% |

## 02 — Tinh chỉnh Gemma 4 31B

| Notebook | Tên cũ | Log | Nội dung |
|---|---|---|---|
| `gemma31b_qlora_lang_r16a32.ipynb` | `gemma_lora_train.ipynb` | LOG 11/11/2026 | QLoRA (Unsloth) r16/α32, lr 1e-4, 2 epoch, `r16a32_lr1e-4_e2_lang`: 320 bước, loss 0,0137; gộp adapter, chấm dev/test |
| `gemma31b_qlora_v8_cells.ipynb` | `gemma_lora_train_v8.ipynb` | — | LoRA trên dữ liệu ô cắt v8 (`r16a32_v8tag`) |
| `gemma31b_qlora_v8b_cells.ipynb` | `gemma_lora_train_v8b.ipynb` | — | Như trên, đồng bộ checkpoint qua Drive API |
| `gemma31b_lora_vision_only.ipynb` | `gemma_vision_lora_train.ipynb` | LOG 16/11/2026 | LoRA chỉ phần thị giác trên nền adapter ngôn ngữ (`r16a32_lang_vis`), 176 bước dự kiến; log train tới checkpoint-96 (dùng ở `pipeline_vision_ckpt96_dev`) |

## 03 — Suy luận pipeline

| Notebook | Tên cũ | Log | Nội dung |
|---|---|---|---|
| `gemma31b_lora_infer_all_2174p.ipynb` | `gemma_infer_all.ipynb` | LOG 12/11/2026 | Gemma + LoRA trên 1.453 + 721 trang có nhãn và 410 trang chưa nhãn; chấm theo split, KTC95% |
| `pipeline_v8_full_20261114.ipynb` | `gemma_v8_a100_infer.ipynb` | LOG 14/11/2026 | Pipeline v8 (5 bước) lượt `v8_full_20261114`, 3 bộ dữ liệu, quy lỗi theo bước |
| `pipeline_v10_erase_page_full_20261120.ipynb` | `gemma_v8_a100_infer.ipynb` (lượt khác) | LOG 19–20/11/2026 | Cùng notebook, lượt `v10_full_erase_page_20261120` (che gạch trên trang), có đồ thị chẩn đoán |
| `pipeline_v9_strike_erase_dev.ipynb` | `gemma_v8_strike_dev.ipynb` | — | Thử cách che gạch trên dev (`v9_erase_dev`) |
| `pipeline_v10_erase_page_dev.ipynb` | `gemma_v10_erase_page_dev.ipynb` | — | Che gạch trên trang, dev (`v10_erase_page_dev`) |
| `pipeline_vision_ckpt96_dev.ipynb` | `gemma_vis_ckpt96_dev.ipynb` | — | Adapter thị giác checkpoint 96 trên dev (`v8_vis_ckpt96`) |

## 04 — Benchmark mô hình OCR khác

| Notebook | Tên cũ | Log | Nội dung |
|---|---|---|---|
| `colab_ocr_models_bench.ipynb` | `ocr_models_bench.ipynb` | — | Bench zero-shot + LoRA các mô hình OCR mã nguồn mở trên Colab |
| `colab_ocr_lora_ocria_qwen3vl.ipynb` | `ocr_lora_a100.ipynb` | LOG 28/11/2026 | LoRA OCRia-1 và Qwen3-VL-8B (`kaggle_ocr_v1`); OCRia-1: 6 giờ, loss dev tốt nhất 0,2175 |
| `colab_percell_bench_lora.ipynb` | `pipeline_bench_a100.ipynb` | — | Đọc từng ô bằng adapter LoRA của 3 mô hình so sánh |
| `kaggle/ocr_bench_*.ipynb` (7) | `tools/kaggle/ocr_bench_*.ipynb` | — | Bench trên Kaggle 2×T4: LightOnOCR-3-1B (+HR), MiniCPM-OCR, OCRia-1, OXR, Qwen3.5-0.8B, Qwen3-VL-8B |

## 05 — Phân đoạn nét gạch (U-Net)

| Notebook | Tên cũ | Log | Nội dung |
|---|---|---|---|
| `kaggle_unet_v4_2xt4.ipynb` | `tools/kaggle/kaggle_unet_v4_2xt4.ipynb` | — | Train U-Net v4 trên Kaggle 2×T4 |
| `a100_unet_v3_math_upgrade.ipynb` | `a100_math_upgrade_v3.ipynb` | — | U-Net v3 gạch khối + che mềm + Zoom Tiling + bench |

## 06 — Thực nghiệm sau phản biện

| Notebook | Tên cũ | Log | Nội dung |
|---|---|---|---|
| `a100_rerun_ablation_percell.ipynb` | `a100_all.ipynb` | LOG 30/11/2026 | Chạy lại ablation Gemma (chọn `unet2_grow` + bối cảnh v2: dev 7,23 → 5,63%, test 9,40 → 8,97%) và đọc từng ô 3 mô hình; ô cuối bị ngắt tay |
| `g4_dpo_unetv4_ablation_jev.ipynb` | `a100_grpo_cdm_math.ipynb` | LOG 08/12/2026 | G4 96 GB: DPO 978 cặp (dev 8,16%, không qua cổng so với SFT 5,63%), U-Net v4 ensemble (F1 0,871), ablation v9-ctx, JEV LoRA + Best-of-N (test 518 trang: CER 9,14%) |
| `a100_jev_judge_ensemble.ipynb` | `a100_jev_and_ensemble.ipynb` | — | Bản riêng của thử nghiệm JEV 2B + Best-of-N |
| `a100_vision_encoder_probe.ipynb` | `a100_encoder_probe.ipynb` | — | Soi bộ mã hoá ảnh của 4 mô hình |

## 07 — Chuẩn bị dữ liệu

| Notebook | Tên cũ | Log | Nội dung |
|---|---|---|---|
| `ext_math_filter.ipynb` | `ext_math_filter.ipynb` | — | Lọc dữ liệu toán ngoài bằng mô hình nhỏ (`scripts/external_pool.py`) |

## Còn thiếu bản có log

Có dấu vết đã chạy (thư mục kết quả hoặc mô hình tương ứng) nhưng chưa có bản tải về:

- `gemma31b_zeroshot_vllm` — kết quả `results_1026_vllm/gemma-4-31b-it_fp8_soft1120`
- `pipeline_v8_full_*` lượt `v9_full_20261119` và `v9_full_erase_20261119` (cấu hình cuối của khóa luận)
- `pipeline_v9_strike_erase_dev` (`v9_erase_dev`), `pipeline_vision_ckpt96_dev` (`v8_vis_ckpt96`)
- `a100_unet_v3_math_upgrade` — mô hình `strike_seg_unet_r18_v3`
- 7 notebook `kaggle/ocr_bench_*` — số liệu bench trong khóa luận
