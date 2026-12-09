# Đánh giá Khả năng Nhận dạng Chữ viết tay Tiếng Việt bằng các Mô hình Ngôn ngữ Lớn

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Linter](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **English Abstract:** This repository contains the source code, evaluation harness, hybrid 5-stage OCR pipeline, and LaTeX thesis manuscript for the graduation thesis *"Evaluating Vietnamese Handwritten Text Recognition with Multimodal Large Language Models"* (University of Engineering and Technology — Vietnam National University, Hanoi, 2026). The proposed hybrid pipeline combines image-based cell segmentation, four lightweight CPU specialist models, a ResNet18 U-Net strikethrough segmenter, dynamic page-level prompting, and QLoRA-tuned Gemma-4-31B, reducing normalized CER on 2,173 handwritten math/science exam sheets from **14.11%** (raw baseline) down to **7.31%** (**9.40%** on 518 unseen-writer test pages).

---

## Thông tin Khóa luận

| Hạng mục | Chi tiết |
| :--- | :--- |
| **Tên đề tài** | Đánh giá khả năng nhận dạng chữ viết tay tiếng Việt bằng các mô hình ngôn ngữ lớn |
| **Sinh viên thực hiện** | Lý Quốc An (MSV: `22022660`) |
| **Giảng viên hướng dẫn** | TS. Trần Quốc Long |
| **Ngành / Đơn vị** | Trí tuệ nhân tạo — Trường Đại học Công nghệ, ĐHQGHN (UET-VNU) |
| **Năm hoàn thành** | 2026 |

---

## Tổng quan & Đóng góp chính

1. **Quy trình đánh giá tái lập dưới ràng buộc hạn mức API:** Bộ điều phối pool đa khóa–đa mô hình (`src/api_router.py`, `src/inference.py`) theo cặp `(key, model)`, ghi nhật ký append-only JSONL hỗ trợ resume an toàn và kiểm toán SHA256.
2. **Bộ độ đo tách lỗi dấu thanh (DES — Diacritic Error Share):** Phân tách `CER`, `CER_no_diac`, `WER` mức âm tiết, `NED`, `Exact Match`, quy đổi tương đương ký hiệu/dấu câu (`equivalence_key`), và phân loại chế độ lỗi (`src/metrics.py`).
3. **Đánh giá 2 giai đoạn quy mô lớn:**
   - **Giai đoạn 1 (`Viet-Handwriting`, 3.048 trang):** So sánh đọc nguyên trang, cắt từng dòng và ghép đa tỉ lệ (`src/tiling.py`); câu lệnh theo 8 thể loại đưa CER xuống **19,93%** với mô hình tốt nhất; ghép đa tỉ lệ trên tập chọn lọc 3.000 ảnh giảm tỷ lệ hỏng nặng xuống **< 2,5%**; lỗi dấu chỉ chiếm **7–15%** tổng lỗi.
   - **Giai đoạn 2 (`Phiếu bài giải viết tay có công thức`, 2.174 trang):** Cải tiến pipeline qua 7 phiên bản, tinh chỉnh **QLoRA** cho `gemma-4-31b-it`, và đề xuất **Pipeline lai 5 bước (v8)**.
4. **Pipeline lai 5 bước (`scripts/run_pipeline_v8.py`):** Kết hợp tách ô & phát hiện tràn lề dưới (`src/blocks_v8.py`), 4 mô hình ML/DL chạy trên CPU (`src/dl_models_v8.py`, `src/cell_flags_v2.py`), mạng U-Net ResNet18 định vị & che nét gạch xóa (`src/strike_seg.py`, `src/strike_localize.py`), suy luận 2 lượt có hỏi lại ô nghi ngờ (`src/reask_crop_v8.py`) và chuẩn hóa LaTeX/tiếng Việt theo luật (`src/postprocess_v8.py`).

---

## Kiến trúc Pipeline lai & Mô-đun hóa (`src/pipeline/`)

Mã nguồn được tổ chức theo 5 tầng thống nhất xoay quanh **`DocumentIR` (`Document → PageIR → Region`)**, cho phép dùng chung trên cả văn bản tự do (GĐ1), phiếu bài giải (GĐ2) và ảnh tài liệu/biểu mẫu bất kỳ (`VlmAutoLayout`):

```mermaid
flowchart LR
    IN["Ảnh đầu vào"] --> S1["1. PagePrep & Quality (page_prep, analyze_image)"]
    S1 --> S2{"2. LayoutStrategy (src/pipeline/layout.py)"}
    S2 -->|"GĐ1: Văn bản tự do"| L1["Full / MultiscaleTile"]
    S2 -->|"GĐ2: Phiếu bài giải"| L2["RuledGrid (blocks_flex + blocks_v8)"]
    S2 -->|"Tổng quát (Mọi case)"| L3["VlmAutoLayout (bbox 0..1000) + XY-Cut"]

    L1 --> IR["PageIR (Regions + BBoxes + Adaptive Crops)"]
    L2 --> IR
    L3 --> IR

    IR --> S3["3. Visual Signals (4 CPU Models, U-Net Strike, 2D SoM)"]
    S3 --> S4["4. Unified VLMBackend (Gemini 2D Pool / OpenAI-vLLM)"]
    S4 --> S5["5. Postprocess + Exporters (Markdown / JSON+BBox / Text / Exam)"]
```

---

## Kết quả Thực nghiệm Chính

### 1. Phương pháp đề xuất so với Baseline trên Phiếu bài giải

| Tập dữ liệu | Cấu hình | CER chuẩn hóa | Ghi chú |
| :--- | :--- | :---: | :--- |
| Toàn bộ có nhãn (2.173 trang) | Baseline (gọi trực tiếp mô hình gốc) | 14,11% | Không tiền/hậu xử lý |
| Toàn bộ có nhãn (2.173 trang) | **Pipeline v8 cấu hình cuối (`--strike-mode erase`)** | **7,31%** | Giảm **48%** (KTC95%: $[-8{,}54;\ -5{,}78]$), WER $26{,}16\% \to 15{,}31\%$, 64,4% trang CER $< 5\%$, 71,8% ô khớp hoàn toàn |
| Tập Test (518 trang, 7 lớp unseen writer) | Baseline | 14,63% | Không có trong tập train |
| Tập Test (518 trang, 7 lớp unseen writer) | **Pipeline v8 cấu hình cuối (`--strike-mode erase`)** | **9,40%** | Kiểm chứng mù bằng Claude Sonnet trên 1.615 đoạn tin cậy cao cho kết quả tương đương (9,39%) |

### 2. Đối chiếu các mô hình trên cùng tập Test (Unseen Writers)

| Mô hình / Hệ thống | Thiết lập | CER Test |
| :--- | :--- | :---: |
| **Gemma-4-31B-IT (QLoRA) + Pipeline v8** | Cấu hình cuối (`--strike-mode erase`) | **9,40%** |
| Gemini 3.1 / 3.5 Flash-Lite | Chạy qua cùng phương pháp v8 | 10,76% – 11,75% |
| OCRia-1 | Tinh chỉnh LoRA trên ảnh ô + dữ liệu gạch xóa & HME100K | 11,73% |
| Qwen3-VL-8B | Tinh chỉnh LoRA trên ảnh ô + dữ liệu gạch xóa & HME100K | 13,65% |

> **Cập nhật mở rộng sau khi chốt số liệu luận văn (`a100_all_v1`, 30/11):** Khi kết hợp **U-Net v2 + `--erase-grow` + bối cảnh đề (`data/task_context_v1.yaml`)**, CER trên tập dev/test tiếp tục giảm: Gemma-4-31B-IT (`configs_1026/gemma-4-31b-it-v9-ctx.yaml`) đạt **5,63%** dev / **8,97%** test; OCRia-1 (đọc từng ô + `unet2_grow` + context) đạt **6,63%** dev; LightOnOCR-3-1B HR (`max_edge=2352` + `grow` + context) đạt **7,66%** dev.

---

## Cấu trúc Thư mục

```text
.
├── src/                        # Thư viện lõi
│   ├── pipeline/               # Kiến trúc 5 tầng thống nhất (ir, layout, signals, backends, postprocess, registry, orchestrator, cli)
│   ├── math_canon.py           # Chuẩn hóa LaTeX/toán dùng chung (không phụ thuộc ngược vào scripts/)
│   ├── blocks.py / blocks_flex.py  # [Bất biến SHA256] Tách ô lịch sử cho các run GĐ2
│   └── ...                     # API router, inference, metrics, DL/U-Net, hậu xử lý v8
├── scripts/                    # Các script chạy pipeline, tinh chỉnh dữ liệu, đánh giá và vẽ biểu đồ
├── configs_1026/               # Cấu hình YAML chuẩn cho GĐ2 (v7, v8, vLLM)
├── config*.yaml                # Cấu hình cho GĐ1 và các phiên bản thử nghiệm v1–v6
├── dashboard/                  # Web dashboard nội bộ (stdlib HTTP + JS) theo dõi tiến độ & xem lỗi từng trang
├── notebooks/                  # Notebook Colab / Kaggle theo chức năng, kèm log lượt chạy thật (xem notebooks/README.md)
├── tools/                      # Script sinh notebook, tiện ích Colab / Kaggle / vast.ai, benchmark OCR
├── tests/                      # Bộ kiểm thử đơn vị & tích hợp (pytest)
├── docs/
│   ├── REPRODUCIBILITY.md      # Hướng dẫn tái lập kết quả thực nghiệm trong khóa luận
│   ├── analysis/               # Nhật ký phân tích lỗi và kiểm toán nhãn
│   └── thesis/latex/           # Mã nguồn LaTeX (XeLaTeX) toàn văn khóa luận tốt nghiệp
├── run_benchmark.py            # CLI chạy benchmark GĐ1 (Viet-Handwriting)
├── run_cells.py                # CLI chạy pipeline OCR theo ô
├── pyproject.toml              # Cấu hình project, pytest và ruff
├── requirements.txt            # Danh sách thư viện Python cốt lõi
└── .env.example                # Mẫu biến môi trường (API keys, vLLM endpoint)
```

---

## Cài đặt & Sử dụng nhanh

### 1. Cài đặt môi trường

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

pip install -r requirements.txt
# Tùy chọn cho U-Net che nét gạch (GPU/CPU) và phát triển:
pip install torch torchvision pytest ruff
```

Tạo tệp `.env` từ mẫu `.env.example` và điền khóa API Gemini (hỗ trợ xoay vòng tự động `GEMINI_API_KEY_1` … `GEMINI_API_KEY_N`):

```bash
cp .env.example .env
```

### 2. Kiểm tra cài đặt & chạy kiểm thử

```bash
ruff check src dashboard tests run_benchmark.py run_cells.py detect_lines.py classify_train.py check_models.py build_inference_gallery.py
pytest
```

### 3. Chạy Pipeline

- **Xem danh mục 14 model & lệnh train/infer mới nhất:**
  ```bash
  python -m src.pipeline.cli info
  python -m src.pipeline.cli models
  python -m src.pipeline.cli train strike_seg_v2 --dry-run
  python -m src.pipeline.cli infer-model lightonocr_3_1b_hr --dry-run
  ```
- **Chạy thử phân vùng layout + U-Net/tín hiệu offline (không cần API key):**
  ```bash
  python -m src.pipeline.cli layout path/to/sheet.jpg --strategy grid --signals --strike-mode erase --erase-grow --save-vis vis.png --save-json layout.json
  ```
- **Chạy Pipeline thống nhất cho mọi loại ảnh (`auto` / `full` / `tile` / `grid`):**
  ```bash
  python -m src.pipeline.cli infer path/to/image_or_dir --strategy auto --format markdown --out output.md
  ```
- **Benchmark Giai đoạn 1 (Viet-Handwriting):**
  ```bash
  python run_benchmark.py --config config.yaml
  ```
- **Pipeline v8 cấu hình cuối (Giai đoạn 2, vLLM local/Colab hoặc Gemini API):**
  ```bash
  python -X utf8 scripts/run_pipeline_v8.py \
    --config configs_1026/gemma-4-31b-it-v8.yaml \
    --openai-base http://localhost:8000/v1 \
    --dataset run1453 \
    --strike-mode erase \
    --out results_1026_v8/v8_run \
    --workers 64
  ```
- **Mở Dashboard theo dõi nội bộ:**
  ```bash
  python scripts/progress_dashboard.py
  ```

---

## Huấn luyện & Tái lập Thực nghiệm

- Hướng dẫn chi tiết quy trình **Train & Infer mới nhất cho toàn bộ 14 mô hình** (CPU specialists, U-Net v1/v2, Gemma-4 QLoRA, OCRia-1, Qwen3-VL-8B, LightOnOCR-3-1B 1540/2352px, Gemini Flash-Lite): [docs/TRAINING.md](docs/TRAINING.md).
- Danh mục lệnh tái lập từng bảng số liệu trong khóa luận: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) và Phụ lục toàn văn tại [docs/thesis/latex/chapters/phuluc.tex](docs/thesis/latex/chapters/phuluc.tex).

---

## Dữ liệu, Quyền riêng tư & Trọng số

- Thư mục `data/` (trừ `data/task_context_v1.yaml` chứa bối cảnh đề & bảng ký hiệu), `results*/`, `inference/`, và trọng số nhị phân `models/*.pt` được loại trừ khỏi Git qua `.gitignore` nhằm bảo vệ quyền riêng tư ảnh phiếu bài giải và tránh đẩy tệp nhị phân lớn (các tệp `models/*.json` vẫn được giữ lại). Khi chạy Colab từ GitHub (`CODE_SOURCE = "github"`), cần đặt thêm 2 tệp `models/strike_seg_unet_r18*.pt` vào `models/`.
- Hai tệp `src/blocks.py` và `src/blocks_flex.py` được giữ nguyên bất biến vì hệ thống dùng `SHA256` nội dung tệp để định danh bộ nhớ đệm vùng cắt ô của các lượt chạy lịch sử.

---

## Trích dẫn

```bibtex
@thesis{lyquocan2026vnhtr,
  author  = {Lý Quốc An},
  title   = {Đánh giá khả năng nhận dạng chữ viết tay tiếng Việt bằng các mô hình ngôn ngữ lớn},
  school  = {Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội},
  year    = {2026},
  type    = {Khóa luận tốt nghiệp đại học}
}
```
