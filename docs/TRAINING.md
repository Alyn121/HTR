# Hướng dẫn Huấn luyện (Train) & Suy luận (Infer) Mới nhất cho Từng Mô hình

Tài liệu này tổng hợp đầy đủ các bước chuẩn bị dữ liệu, huấn luyện, đánh giá và suy luận **mới nhất** cho tất cả 14 mô hình/hệ thống con trong Khóa luận Tốt nghiệp. Toàn bộ thông số được quản lý tập trung tại [src/pipeline/registry.py](../src/pipeline/registry.py) và tra cứu trực tiếp qua:

```bash
python -m src.pipeline.cli models
python -m src.pipeline.cli train <model_key> --dry-run
python -m src.pipeline.cli infer-model <model_key> --dry-run
```

---

## Tổng quan 5 Nhóm Mô hình

| Nhóm | Model Key | Trạng thái Drive (30/11) | Phần cứng | Siêu tham số chính | Checkpoint / Đầu ra |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **CPU Specialist** | `cell_flags_v2` | `completed` | CPU | 29 đặc trưng morph+CC, 3000 epochs | `src/cell_flags_v2_model.json` |
| **CPU Specialist** | `dl_suite_v8` | `completed` | CPU | 65D / 88D ConvMLP + Length Ridge | `src/v8_dl_suite.npz` |
| **Strike U-Net** | `strike_seg_v1` | `completed` | GPU / CPU | ResNet18 U-Net, 12 epochs, `352x928` | `models/strike_seg_unet_r18.pt` |
| **Strike U-Net (Mới nhất)** | `strike_seg_v2` | `completed` | GPU / CPU | Fine-tune từ v1, nét mảnh `2..6px`, `--erase-grow` | `models/strike_seg_unet_r18_v2.pt` |
| **VLM Toàn trang** | `gemma4_31b_qlora` | `completed` | Colab A100 80GB | QLoRA `r=16, alpha=32, lr=1e-4, e=2`, vLLM fp8 (`v9-ctx`: dev `5,63%`, test `8,97%`) | Adapter trên Drive + `results_1026_v8/a100_all_v1/` |
| **API VLM** | `gemini_31_flash_lite`, `gemini_35_flash_lite` | `completed` | Gemini REST API | `temp=0.0, thinking=high`, xoay vòng 2D key-model (test `10,76%`–`11,75%`) | `results_1026_v8/gemini-*` |
| **Cell-Bench LoRA** | `ocria_1`, `qwen3_vl_8b` | `completed` | Kaggle 2xT4 / A100 | LoRA `r=16, alpha=32, lr=1e-4, train_bs=16` (`ocria_1` + `unet2_grow` + ctx: dev `6,63%`) | `ocr_bench/kaggle_ocr_v1/<model>/` |
| **Cell-Bench LoRA** | `lightonocr_3_1b_hr` | `completed` | Colab A100 40/80GB | `lr=2e-4, train_bs=32`, `max_edge=2352` (`grow` + ctx: dev `7,66%`) | `ocr_bench/kaggle_ocr_v1/lightonocr_3_1b_hr/` |
| **Cell-Bench (Baseline)** | `lightonocr_3_1b` | `zeroshot_only` | Kaggle T4 / A100 | `max_edge=1540` (test zeroshot `50,22%`; LoRA thay bằng `_hr`) | `ocr_bench/kaggle_ocr_v1/lightonocr_3_1b/` |
| **Cell-Bench (Baseline)** | `qwen35_0.8b` | `zeroshot_only` | Kaggle T4 / A100 | Zeroshot xong; Kaggle T4 DDP LoRA lỗi `rc=1` | `ocr_bench/kaggle_ocr_v1/qwen35_0.8b/` |
| **Cell-Bench (Mẫu)** | `minicpm_ocr_1.0`, `oxr_1.0` | `experimental` | Kaggle T4 / A100 | Cấu hình sẵn trong `ocr_bench.py` + notebook Kaggle | Chưa chạy trên Drive |

---

## Nhóm 1 — Mô hình phụ trợ CPU (`cell_flags_v2`, `dl_suite_v8`)

1. **Huấn luyện `cell_flags_v2` (29 đặc trưng hình thái + CC):**
   ```bash
   python -X utf8 scripts/train_cell_flags_v2.py --model-out src/cell_flags_v2_model.json
   ```
2. **Huấn luyện bộ 4 mô hình DL/ML CPU (`dl_suite_v8`):**
   ```bash
   python -X utf8 scripts/train_dl_models_v8.py --out-npz src/v8_dl_suite.npz
   ```
   - Đầu ra: `src/v8_dl_suite.npz` và báo cáo `results_v8_trace/dl_models_report.json`.
   - Kiểm chứng trực quan từng bước: `python -X utf8 scripts/build_v8_steps.py --sid lop14_bai01_0014`.

---

## Nhóm 2 — U-Net ResNet18 phân đoạn nét gạch xóa (`strike_seg_v1` & `strike_seg_v2`)

1. **Chuẩn bị dữ liệu ô sạch + ô có gạch từ `gt_v3`:**
   ```bash
   python -X utf8 scripts/strike_seg_prep.py
   ```
2. **Huấn luyện bản v1 (dùng trong cấu hình cuối `v9_full_erase_20261119`):**
   ```bash
   python -X utf8 scripts/strike_seg_train.py train --epochs 12 --ckpt models/strike_seg_unet_r18.pt
   python -X utf8 scripts/strike_seg_train.py eval --split test --ckpt models/strike_seg_unet_r18.pt
   ```
3. **Huấn luyện bản v2 mới nhất (nét mảnh 2px + mẫu âm gạch chân, khởi tạo từ v1):**
   ```bash
   python -X utf8 scripts/strike_seg_train.py train --init models/strike_seg_unet_r18.pt --ckpt models/strike_seg_unet_r18_v2.pt
   python -X utf8 scripts/strike_policy_eval.py --ckpt models/strike_seg_unet_r18_v2.pt
   ```
4. **Áp dụng vào suy luận Pipeline v8 (`--erase-grow`):**
   ```bash
   python -X utf8 scripts/run_pipeline_v8.py \
     --config configs_1026/gemma-4-31b-it-v8.yaml \
     --openai-base http://localhost:8000/v1 \
     --dataset run1453 \
     --strike-mode erase \
     --strike-ckpt models/strike_seg_unet_r18_v2.pt \
     --erase-grow \
     --out results_1026_v8/v9_unet_v2_grow
   ```

---

## Nhóm 3 — Gemma-4-31B-IT QLoRA (`gemma4_31b_qlora`)

1. **Dựng tập dữ liệu fine-tune khớp từng byte với runner:**
   ```bash
   python -X utf8 scripts/build_ft_dataset.py --out data/ft_v8
   ```
   - Kèm dữ liệu gạch xóa tổng hợp ([scripts/make_synth_crossout.py](../scripts/make_synth_crossout.py)) và dữ liệu toán ngoài ([scripts/external_pool.py](../scripts/external_pool.py), [scripts/filter_external_math.py](../scripts/filter_external_math.py)).
2. **Huấn luyện QLoRA trên Colab A100 80GB:**
   - Bản ngôn ngữ chính: [notebooks/02_gemma_finetune/gemma31b_qlora_v8b_cells.ipynb](../notebooks/02_gemma_finetune/gemma31b_qlora_v8b_cells.ipynb) / [gemma_lora_train_v8.ipynb](../notebooks/02_gemma_finetune/gemma31b_qlora_v8_cells.ipynb) / [gemma_lora_train.ipynb](../notebooks/02_gemma_finetune/gemma31b_qlora_lang_r16a32.ipynb).
   - Thử nghiệm tinh chỉnh cả Vision Tower: [notebooks/02_gemma_finetune/gemma31b_lora_vision_only.ipynb](../notebooks/02_gemma_finetune/gemma31b_lora_vision_only.ipynb).
3. **Suy luận mới nhất trên Colab A100 (vLLM fp8 + Pipeline v8/v9):**
   - Notebook hợp nhất mới nhất: [notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb](../notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb) (sinh bởi [make_a100_all_notebook.py](../tools/colab/make_a100_all_notebook.py)) và [gemma_v8_a100_infer.ipynb](../notebooks/03_pipeline_inference/pipeline_v8_full_20261114.ipynb).
   - Hoặc chạy trực tiếp qua CLI `vn-htr`:
     ```bash
     python -m src.pipeline.cli infer-model gemma4_31b_qlora --execute
     ```

---

## Nhóm 4 — Đối chiếu các mô hình OCR mã nguồn mở đọc từng ô (`vlm_cell_bench`)

1. **Xuất đúng ảnh ô đầu vào của cấu hình cuối (kèm tùy chọn U-Net v2 + `--grow`):**
   ```bash
   python -X utf8 scripts/export_v8_final_inputs.py --splits dev,test
   # Hoặc xuất lại bằng U-Net v2 + nới vùng che cho toàn bộ train, dev, test:
   python -X utf8 scripts/export_v8_final_inputs.py --unet models/strike_seg_unet_r18_v2.pt --grow --splits train,dev,test
   ```
2. **Train & Infer từng mô hình (`ocria_1`, `qwen3_vl_8b`, `lightonocr_3_1b_hr`, ...):**
   - Lõi dùng chung: [tools/colab/ocr_bench.py](../tools/colab/ocr_bench.py) & [tools/kaggle/bench_worker.py](../tools/kaggle/bench_worker.py).
   - Notebook Kaggle (2×T4): `tools/kaggle/ocr_bench_<model>.ipynb`.
   - Notebook Colab A100: [notebooks/04_ocr_benchmark/colab_ocr_lora_ocria_qwen3vl.ipynb](../notebooks/04_ocr_benchmark/colab_ocr_lora_ocria_qwen3vl.ipynb), [notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb](../notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb), và [notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb](../notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb) (đọc nguyên trang qua `run_pipeline_v8.py`).
   - Hỗ trợ chọn nguồn code trong các notebook A100 qua biến `CODE_SOURCE = "drive" | "github"` (khi chạy từ GitHub, nhớ chép 2 tệp `models/strike_seg_unet_r18*.pt` vào `models/` hoặc lấy từ Drive `kltn_code.zip`).
   - Ví dụ kiểm tra lệnh chạy đọc từng ô và đọc nguyên trang (`--alt`):
     ```bash
     python -m src.pipeline.cli train lightonocr_3_1b_hr --dry-run
     python -m src.pipeline.cli infer-model ocria_1 --dry-run
     python -m src.pipeline.cli infer-model ocria_1 --alt --dry-run
     ```
3. **Tổng hợp & phân loại lỗi 8 nhóm:**
   ```bash
   python -X utf8 scripts/report_ocr_bench.py
   python -X utf8 scripts/bench_error_report.py
   ```

---

## Nhóm 5 — Gemini Flash-Lite (`gemini_31_flash_lite`, `gemini_35_flash_lite`) & CLI Tổng quát

- **Chạy lại Gemini qua đúng cấu hình cuối Pipeline v8:**
  ```bash
  python -m src.pipeline.cli infer-model gemini_31_flash_lite --execute
  python -X utf8 scripts/gemini_final_numbers.py
  ```
- **Chạy trên ảnh / biểu mẫu bất kỳ với CLI mới (`auto` / `full` / `tile` / `grid`):**
  ```bash
  python -m src.pipeline.cli infer path/to/image_or_dir --strategy auto --signals --strike-mode erase --erase-grow --format markdown
  ```
