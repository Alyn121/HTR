# Notebook thực nghiệm (bản có log chạy thật)

Chỉ giữ notebook **đã chạy, còn nguyên đầu ra**, xếp theo chức năng. Các bản chưa chạy đã gỡ khỏi cây thư mục:
bản có script sinh thì chạy lại `tools/colab/make_*.py` / `tools/kaggle/make_*.py` để tạo; bản viết tay còn trong lịch sử git
(`tools/colab/*.ipynb`, `tools/kaggle/*.ipynb` ở commit `38a436d`).

Đã lọc: ID thư mục Google Drive (`""` trong code, `<DRIVE_FOLDER_ID>` trong log), đường dẫn Drive cá nhân, metadata Colab
(tên tài khoản, lịch sử chạy). Muốn chạy lại: điền `KLTN_FOLDER_ID` ở ô 0 hoặc tạo Colab Secret `KLTN_FOLDER_ID`.

Ngoại lệ duy nhất chưa có log: **`00_release/push_merged_to_hf.ipynb`** (sinh bởi `tools/colab/make_push_hf_notebook.py`): gộp sẵn LoRA rồi đẩy trọng số lên [huggingface.co/unclelake/HTR](https://huggingface.co/unclelake/HTR).

| Thư mục / notebook | Tên cũ | Ngày chạy | Nội dung, kết quả trong log |
|---|---|---|---|
| **01_zero_shot_baseline/** | | | |
| `gemma31b_zeroshot_vllm_1453p.ipynb` | `gemma_vllm_colab.ipynb` | 09/11/2026 | Gemma 4 31B gốc (chưa tinh chỉnh) qua vLLM FP8, 1120 token/ảnh, pipeline v7 trên 1.453 trang (`gemma-4-31b-it_fp8_soft1120`): 1.451 trang OK, 2 trang hết giờ chờ; chấm ở máy local |
| `gemma31b_raw_page_baseline.ipynb` | `gemma_baseline_raw.ipynb` | 16/11/2026 | Gọi thẳng Gemma 4 31B gốc, 1 ảnh trang + 1 câu lệnh; phân loại lỗi. Test 518 trang: CER chuẩn hoá 14,63% |
| **02_gemma_finetune/** | | | |
| `gemma31b_qlora_lang_r16a32.ipynb` | `gemma_lora_train.ipynb` | 11/11/2026 | QLoRA (Unsloth) r16/α32, lr 1e-4, 2 epoch (`r16a32_lr1e-4_e2_lang`): 320 bước, loss 0,0137; gộp adapter, chấm dev/test |
| `gemma31b_lora_vision_only.ipynb` | `gemma_vision_lora_train.ipynb` | 16/11/2026 | LoRA chỉ phần thị giác trên nền adapter ngôn ngữ (`r16a32_lang_vis`); train tới checkpoint-96 |
| **03_pipeline_inference/** | | | |
| `gemma31b_lora_infer_all_2174p.ipynb` | `gemma_infer_all.ipynb` | 12/11/2026 | Gemma + LoRA trên 1.453 + 721 trang có nhãn và 410 trang chưa nhãn; chấm theo split, KTC95% |
| `pipeline_v8_full_20261114.ipynb` | `gemma_v8_a100_infer.ipynb` | 14/11/2026 | Pipeline v8 (5 bước), lượt `v8_full_20261114`, 3 bộ dữ liệu, quy lỗi theo bước |
| `pipeline_v9_full_20261119.ipynb` | `gemma_v8_a100_infer.ipynb` (lượt khác) | 18/11/2026 | Cùng notebook, lượt `v9_full_20261119`: 1.453 + 721 + 410 trang, không trang lỗi; bảng CER test theo môn/bài |
| `pipeline_v9_full_erase_20261119.ipynb` | `gemma_v8_a100_infer.ipynb` (lượt khác) | 19/11/2026 | **Cấu hình cuối của khóa luận** (`v9_full_erase_20261119`, che nét gạch kiểu erase): 1.453 + 721 + 410 trang, không trang lỗi. Ô chấm điểm chỉ in dòng bắt đầu (phiên dừng); số liệu chấm ở `results_1026_v8/v9_full_erase_20261119/compare_thesis_*.csv` |
| `pipeline_vision_ckpt96_20261117.ipynb` | `gemma_vis_ckpt96_dev.ipynb` | 17/11/2026 | Gemma + LoRA ngôn ngữ + adapter thị giác checkpoint-96 (gộp tay vì peft không nhận `Gemma4ClippableLinear`): dev 7,33% (mốc chưa có adapter thị giác 7,31%), train 6,75%, có bảng test theo môn/bài |
| `pipeline_v10_erase_page_full_20261120.ipynb` | `gemma_v8_a100_infer.ipynb` (lượt khác) | 19–20/11/2026 | Cùng notebook, lượt `v10_full_erase_page_20261120` (che gạch trên trang), có đồ thị chẩn đoán |
| **04_ocr_benchmark/** | | | |
| `colab_ocr_lora_ocria_qwen3vl.ipynb` | `ocr_lora_a100.ipynb` | 28/11/2026 | LoRA OCRia-1 và Qwen3-VL-8B (`kaggle_ocr_v1`); OCRia-1: 6 giờ, loss dev tốt nhất 0,2175 |
| **06_post_defense/** | | | |
| `a100_rerun_ablation_percell.ipynb` | `a100_all.ipynb` | 30/11/2026 | Chạy lại ablation Gemma (chọn `unet2_grow` + bối cảnh v2: dev 7,23 → 5,63%, test 9,40 → 8,97%) và đọc từng ô 3 mô hình; ô cuối bị ngắt tay |
| `g4_dpo_unetv4_ablation_jev.ipynb` | `a100_grpo_cdm_math.ipynb` | 08/12/2026 | G4 96 GB: DPO 978 cặp (dev 8,16%, không qua cổng so với SFT 5,63%), U-Net v4 ensemble (F1 0,871), ablation v9-ctx, JEV LoRA + Best-of-N (test 518 trang: CER 9,14%) |

## Còn thiếu bản có log

Có dấu vết đã chạy (thư mục kết quả hoặc mô hình tương ứng) nhưng chưa tải bản có log về:

- `gemma_v8_strike_dev` (`v9_erase_dev`)
- `a100_math_upgrade_v3` — mô hình `strike_seg_unet_r18_v3`
- 7 notebook Kaggle `ocr_bench_*` — số liệu bench trong khóa luận
