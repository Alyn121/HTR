# Hướng dẫn Tái lập Thực nghiệm (Reproducibility Guide)

Tài liệu này tóm tắt các lệnh chính để tái lập bộ kiểm thử và các bảng số liệu thực nghiệm trình bày trong Khóa luận Tốt nghiệp (đối chiếu chi tiết với Phụ lục [docs/thesis/latex/chapters/phuluc.tex](thesis/latex/chapters/phuluc.tex)).

> Xem hướng dẫn đầy đủ về **các bước Train & Infer mới nhất cho toàn bộ 14 mô hình** tại [docs/TRAINING.md](TRAINING.md) hoặc chạy `python -m src.pipeline.cli models`.

## 1. Kiểm thử đơn vị & chất lượng mã nguồn

```bash
pytest
ruff check src dashboard tests run_benchmark.py run_cells.py detect_lines.py classify_train.py check_models.py build_inference_gallery.py
```

## 2. Giai đoạn 1 — Viet-Handwriting

- Chạy benchmark toàn bộ cấu hình (full page / line chunking / multiscale tiling):
  ```bash
  python run_benchmark.py --config config.yaml
  ```
- Kiểm tra API keys khả dụng trước khi chạy:
  ```bash
  python check_models.py --all-keys
  ```

## 3. Giai đoạn 2 — Phiếu bài giải viết tay & Pipeline v8

1. **Baseline gốc (không tiền/hậu xử lý):**
   ```bash
   python -X utf8 scripts/run_baseline_raw.py
   ```
2. **Pipeline v8 cấu hình cuối (`--strike-mode erase`):**
   ```bash
   python -X utf8 scripts/run_pipeline_v8.py \
     --config configs_1026/gemma-4-31b-it-v8.yaml \
     --openai-base http://localhost:8000/v1 \
     --dataset run1453 \
     --strike-mode erase \
     --out results_1026_v8/v9_full_erase
   ```
3. **Huấn luyện & đánh giá U-Net phát hiện nét gạch xóa (`src/strike_seg.py` — v1 & v2):**
   ```bash
   python -X utf8 scripts/strike_seg_prep.py
   python -X utf8 scripts/strike_seg_train.py train --epochs 12 --ckpt models/strike_seg_unet_r18.pt
   python -X utf8 scripts/strike_seg_train.py train --init models/strike_seg_unet_r18.pt --ckpt models/strike_seg_unet_r18_v2.pt
   python -X utf8 scripts/strike_policy_eval.py --ckpt models/strike_seg_unet_r18_v2.pt
   python -X utf8 scripts/eval_strike_localize.py
   ```
4. **Xuất ảnh ô & đối chiếu các mô hình OCR mã nguồn mở (`notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb` / `tools/kaggle/bench_worker.py`):**
   ```bash
   python -X utf8 scripts/export_v8_final_inputs.py --unet models/strike_seg_unet_r18_v2.pt --grow --splits train,dev,test
   python -m src.pipeline.cli models --family vlm_cell_bench
   ```
4. **Chấm điểm, khoảng tin cậy Bootstrap & đối chiếu mô hình:**
   ```bash
   python -X utf8 scripts/score_run1453.py --gt data/gt_v3/final --split test --common
   python -X utf8 scripts/thesis_final_numbers.py
   python -X utf8 scripts/report_ocr_bench.py
   ```
5. **Sinh biểu đồ LaTeX trong luận văn:**
   ```bash
   python -X utf8 scripts/thesis_figures.py
   python -X utf8 scripts/thesis_all_models_charts.py
   ```

## 4. Lưu ý bất biến (Provenance)

- **Không sửa `src/blocks.py` và `src/blocks_flex.py`:** Cả hai mô-đun tính `SHA256` của chính mã nguồn để làm khóa cache cho vùng cắt ô (`crop_cache`). Mọi mở rộng cho v8 được tách riêng tại `src/blocks_v8.py`.
- **Không đổi tên script/config trong `configs_1026/` và `scripts/`:** Các tên tệp được trích dẫn trực tiếp trong Phụ lục khóa luận.
