# Đánh giá Khả năng Nhận dạng Chữ viết tay Tiếng Việt bằng các Mô hình Ngôn ngữ Lớn

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Linter](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-unclelake%2FHTR-FFD21E)](https://huggingface.co/unclelake/HTR)

> **English Abstract:** This repository contains the source code, evaluation harness, hybrid 5-stage OCR pipeline, and LaTeX thesis manuscript for the graduation thesis *"Evaluating Vietnamese Handwritten Text Recognition with Multimodal Large Language Models"* (University of Engineering and Technology — Vietnam National University, Hanoi, 2026). The proposed hybrid pipeline combines image-based cell segmentation, four lightweight CPU specialist models, a ResNet18 U-Net strikethrough segmenter, dynamic page-level prompting, and QLoRA-tuned Gemma-4-31B, reducing normalized CER on 518 unseen-writer test pages from **14.63%** (raw baseline) down to **8.97%** (**9.40%** without exam-question context).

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

| Tập dữ liệu | Cấu hình | CER chuẩn hóa | WER chuẩn hóa | Ghi chú |
| :--- | :--- | :---: | :---: | :--- |
| **Test (518 trang, 7 lớp người viết mới)** | Baseline (gọi trực tiếp mô hình gốc) | 14,63% | 29,62% | Không tiền/hậu xử lý |
| | Pipeline v8, không bối cảnh đề (U-Net v1) | 9,40% | 21,22% | Giảm 35,7% so với baseline |
| | **Cấu hình cuối (U-Net v2 + `--erase-grow` + bối cảnh đề)** | **8,97%** | **18,99%** | **Giảm 38,7%** so với baseline (KTC95%: $[-6{,}44;\ -4{,}92]$ điểm), 66,6% trang có CER $< 5\%$ |
| Dev (132 trang) | Baseline → không bối cảnh đề → **cấu hình cuối** | 13,37% → 7,23% → **5,63%** | 23,24% → 14,46% → **11,82%** | Tập dùng để chọn cấu hình |
| Toàn bộ có nhãn (2.174 trang) | Baseline → không bối cảnh đề → **cấu hình cuối** | 14,12% → 7,32% → **7,16%** | 26,16% → 15,32% → **14,79%** | Gồm cả 1.524 trang `train` đã dùng để tinh chỉnh, chỉ để tham khảo |

> **Cách đọc số 8,97%:** Bối cảnh đề ([`data/task_context_v1.yaml`](data/task_context_v1.yaml), không chứa đáp án) được LLM dựng lại từ bài làm của sinh viên ở dev/test vì không có đề gốc, nên 8,97% là ước lượng lạc quan cho trường hợp có sẵn đề thi. Khi không có đề, dùng mốc **9,40%**. Chênh lệch giữa hai mốc trên test là −0,43 điểm (KTC95%: $[-0{,}92;\ +0{,}09]$), chưa có ý nghĩa thống kê; trên dev là −1,60 điểm ($[-2{,}39;\ -0{,}84]$).

### 2. Đối chiếu các mô hình trên cùng tập Test (518 trang)

| Mô hình / Hệ thống | Thiết lập | CER không bối cảnh đề | CER có bối cảnh đề |
| :--- | :--- | :---: | :---: |
| **Gemma-4-31B-IT (QLoRA) + Pipeline v8** | Đọc cả trang | **9,40%** | **8,97%** |
| Gemini 3.1 Flash-Lite | Chạy qua cùng phương pháp v8 | 10,76% | — |
| Gemini 3.5 Flash-Lite | Chạy qua cùng phương pháp v8 | 11,75% | — |
| OCRia-1 | LoRA, đọc từng ô | 11,73% | 11,20% |
| Qwen3-VL-8B | LoRA, đọc từng ô | 13,65% | 12,07% |
| LightOnOCR-3-1B HR | LoRA ở độ phân giải 2.352 px, đọc từng ô | 14,19% | 14,86% |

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
├── demo_web/                   # Web demo thử pipeline + 3 mô hình đọc từng ô + AI Judge JEV (chạy trên vast.ai)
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
- **Pipeline v8 cấu hình cuối, CER test 8,97% (Giai đoạn 2, vLLM local/Colab):**
  ```bash
  python -X utf8 scripts/run_pipeline_v8.py \
    --config configs_1026/gemma-4-31b-it-v9-ctx.yaml \
    --openai-base http://localhost:8000/v1 \
    --dataset run1453 \
    --strike-mode erase \
    --strike-ckpt models/strike_seg_unet_r18_v2.pt \
    --erase-grow \
    --out results_1026_v8/v9_ctx_run \
    --workers 64
  ```
  Mốc không bối cảnh đề (9,40%): dùng `configs_1026/gemma-4-31b-it-v8.yaml`, bỏ `--strike-ckpt` và `--erase-grow`. Tập test nằm ở cả hai bộ dữ liệu, nên cần chạy thêm với `--dataset baigiai` (và `--out` khác) rồi gộp kết quả trước khi chấm.
- **Mở Dashboard theo dõi nội bộ:**
  ```bash
  python scripts/progress_dashboard.py
  ```

---

## Huấn luyện & Tái lập Thực nghiệm

- Hướng dẫn chi tiết quy trình **Train & Infer mới nhất cho toàn bộ 14 mô hình** (CPU specialists, U-Net v1/v2, Gemma-4 QLoRA, OCRia-1, Qwen3-VL-8B, LightOnOCR-3-1B 1540/2352px, Gemini Flash-Lite): [docs/TRAINING.md](docs/TRAINING.md).
- Danh mục lệnh tái lập từng bảng số liệu trong khóa luận: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) và Phụ lục toàn văn tại [docs/thesis/latex/chapters/phuluc.tex](docs/thesis/latex/chapters/phuluc.tex).
- Notebook Colab / Kaggle **kèm log của lượt chạy thật**, xếp theo chức năng: [notebooks/README.md](notebooks/README.md).

---

## Chạy trên vast.ai & Web demo

Notebook trong `notebooks/` viết cho Colab nhưng chạy được trên máy thuê ở [vast.ai](https://vast.ai) mà không phải sửa:
`tools/vast/setup_vast.sh` dựng module `google.colab` giả và kéo thư mục KLTN từ Google Drive về qua `rclone`.
Cùng máy đó chạy được web demo để thử pipeline đề xuất trên ảnh phiếu A/B.

### 1. Thuê máy và dựng demo bằng một lệnh

- **GPU ≥ 80 GB** (A100 / H100 80 GB), **ổ ≥ 200 GB**, template có sẵn PyTorch / Jupyter (Python ở `/venv/main`).
- Trên máy thuê:

  ```bash
  git clone https://github.com/Alyn121/HTR.git /content/KLTN && cd /content/KLTN
  mkdir -p ~/.secrets
  echo hf_xxx > ~/.secrets/HF_TOKEN                    # token Hugging Face (đọc)
  echo <id-thu-muc-KLTN> > ~/.secrets/KLTN_FOLDER_ID   # thư mục KLTN công khai trên Drive: chỉ để lấy dữ liệu demo
  setsid nohup bash tools/vast/bootstrap_demo.sh > /content/bootstrap.log 2>&1 &   # theo dõi: tail -f /content/bootstrap.log
  ```

  [`tools/vast/bootstrap_demo.sh`](tools/vast/bootstrap_demo.sh) làm tuần tự, bước nào xong rồi thì bỏ qua:
  1. cài thư viện (vLLM, peft, FastAPI, gdown);
  2. tải mô hình phụ (U-Net v1–v4, phân loại phiếu A/B) từ [`unclelake/HTR/aux-models`](https://huggingface.co/unclelake/HTR/tree/main/aux-models) vào `models/`;
  3. tải dữ liệu demo (`run1453.zip`, `ft_data.zip`, `infer_extra.zip`) từ thư mục Drive công khai, không cần đăng nhập
     ([`tools/vast/drive_public.py`](tools/vast/drive_public.py));
  4. mô hình nào **chưa có bản gộp sẵn trên HF** thì tải adapter LoRA từ Drive;
  5. bật demo (`demo_web/start_vast.sh`): Gemma đã gộp tải thẳng từ HF, không phải tự gộp;
  6. nếu có `~/.secrets/HF_TOKEN_WRITE`: gộp và **đẩy lên HF** phần còn thiếu (nền, log `/content/hf_release.log`).

  Thời gian: ~25–30 phút khi mọi mô hình đã có trên HF (cài vLLM ~10–15 phút, tải ~62 GB, bật vLLM ~6 phút);
  ~45–60 phút nếu phải tự gộp. Không dùng nữa thì **Stop** thay vì Destroy: lần sau chỉ ~10 phút.
- Cách cũ (rclone đồng bộ hai chiều với Drive, cần đăng nhập Google) vẫn dùng được cho notebook:
  [`tools/vast/setup_vast.sh`](tools/vast/setup_vast.sh) kéo `code data models ft_lora ocr_bench` về `/content/drive/MyDrive/KLTN`
  và đẩy kết quả ngược lên Drive mỗi 10 phút.

### Đẩy trọng số lên Hugging Face

Gộp sẵn LoRA của Gemma, 3 mô hình so sánh và JEV rồi đẩy vào [`unclelake/HTR`](https://huggingface.co/unclelake/HTR)
(mỗi mô hình một thư mục, có kiểm tra trước khi đẩy, chạy lại thì tiếp phần còn thiếu):

- **Colab:** [`notebooks/00_release/push_merged_to_hf.ipynb`](notebooks/00_release/push_merged_to_hf.ipynb), đọc adapter thẳng từ Drive.
  Thêm Colab Secret `HF_TOKEN_WRITE`; Gemma cần A100 80 GB / G4, 4 mô hình còn lại chạy được trên runtime bất kỳ.
- **Dòng lệnh** (vast hoặc máy bất kỳ):
  `HF_TOKEN_WRITE=hf_... python -X utf8 -m tools.hf_release --kltn <thư mục KLTN> [--models gemma,qwen3_vl_8b,ocria_1,lightonocr_3_1b_hr,jev]`

### 2. Chạy notebook

Mở Jupyter của máy vast, chọn notebook trong `notebooks/` rồi *Run all*. Các ô `drive.mount()` / `userdata.get()` dùng bản giả
(đọc khóa từ `~/.secrets/<TÊN>`). Hai notebook cũ gọi thẳng Google Drive API (`gemma_lora_train_v8b`, `gemma_vision_lora_train`)
cần sửa sang `rclone` mới chạy được trên vast.

> Không chạy notebook trên **cùng máy đang bật web demo**: notebook tắt vLLM (`pkill -f "vllm serve"`), xoá
> `/content/merged_gemma_*` mà demo đang dùng và giải nén code đè lên `/content/KLTN`.

### 3. Bật web demo

```bash
cd /content/KLTN && bash demo_web/start_vast.sh
```

Lần đầu script tải **Gemma đã gộp sẵn LoRA** từ [huggingface.co/unclelake/HTR](https://huggingface.co/unclelake/HTR) (~62 GB, vài phút);
không tải được thì gộp LoRA `ft_lora/r16a32_lr1e-4_e2_lang/adapter` vào Gemma 4 31B như cũ (~15–30 phút). Sau đó
bật vLLM FP8 ở cổng 8000 (`GEMMA_UTIL`, mặc định 0,72 VRAM) và web ở cổng 7860. Những lần sau bước nào đã xong thì bỏ qua.
Web chỉ nghe trên `127.0.0.1`, xem từ máy của bạn qua đường hầm SSH:

```bash
ssh -p <cổng> -i ~/.ssh/<khóa_vast> root@<ip> -L 7860:localhost:7860    # rồi mở http://localhost:7860
```

| Lệnh | Khi nào dùng |
|---|---|
| `bash demo_web/restart_web.sh` | Sửa `demo_web/*.py` hoặc giao diện: chỉ bật lại web, vLLM giữ nguyên |
| `bash demo_web/restart_demo.sh` | Bật lại toàn bộ (vLLM + web) |
| `tail -f /content/demo_web.log /content/vllm_demo.log` | Xem log |

Mô hình demo ưu tiên **bản đã gộp sẵn trên HF** (`DEMO_HF_REPO`, mặc định `unclelake/HTR`; đặt `DEMO_HF_REPO=""` để tắt),
thiếu thì nạp adapter từ Drive theo các đường dẫn dưới (đổi được bằng biến môi trường):

| Thành phần | Đường dẫn mặc định | Biến |
|---|---|---|
| Gemma 4 31B + LoRA (pipeline đề xuất) | `ft_lora/r16a32_lr1e-4_e2_lang/adapter` | `TAG` (start_vast.sh), `DEMO_SERVED` |
| U-Net v4 ensemble che nét gạch | `models/strike_seg_unet_v4_ens.json` (+ `_convnext.pt`, `_r34.pt`) | — |
| Qwen3-VL-8B / OCRia-1 / LightOnOCR-3-1B HR + LoRA | `ocr_bench/kaggle_ocr_v1/<mô hình>/lora_train/adapter` | `DEMO_BENCH`, `DEMO_CELL_MODELS` (`""` = tắt) |
| AI Judge JEV 2B (MiniCPM-OCR-Jev + LoRA) | `ft_lora/jev_vi_htr_v2` | `DEMO_JEV` |

### 4. Dùng giao diện thử nghiệm

![Web demo: trạng thái mô hình, tải ảnh, log pipeline và CER của từng mô hình](docs/images/demo_overview.png)

<p align="center">
  <img src="docs/images/demo_cell_compare.png" width="49%" alt="So kết quả từng ô của 4 mô hình với nhãn, tô chỗ lệch">
  <img src="docs/images/demo_prompt.jpg" width="49%" alt="Thẻ CER, đề bài và prompt gửi Gemma">
</p>

*Ảnh chụp ngày 09/12/2026, trước khi thêm JEV; đã cắt bỏ mọi vùng có chữ viết tay của học sinh (ảnh trang, ô cắt, ảnh mẫu).*

1. Chờ các chip trạng thái ở đầu trang chuyển **sẵn sàng** (3 mô hình đọc từng ô + JEV nạp ~3–4 phút sau mỗi lần bật web).
2. **Chọn ảnh mẫu** (ưu tiên tập test, có nhãn) hoặc **tải ảnh phiếu A/B** của bạn lên.
3. Tick các mô hình muốn so với Gemma: Qwen3-VL-8B, OCRia-1, LightOnOCR-3-1B HR, và **AI Judge JEV 2B**.
4. Bấm chạy. Mỗi trang hiện:
   - **Từng bước xử lý**: tách ô theo đường kẻ → U-Net v4 tìm và che nét gạch → Gemma đọc → kiểm tra kết quả;
   - **Kết quả từng ô** của mọi mô hình, tô chỗ lệch và CER nếu ảnh có nhãn;
   - Nếu bật JEV: điểm tin cậy từng ô (*chấp nhận / xem lại / loại*), dấu ★ ở bản được chọn và cột **Best-of-N · JEV chọn**.
5. Khung **Thử JEV** dưới mỗi ô: sửa văn bản (đổi một số, xoá một đoạn, thêm câu bịa…) rồi bấm *Chấm* để xem điểm JEV thay đổi.
   JEV hợp dùng để **xếp hạng ô cần người xem lại**, chưa nên dùng như phán quyết đúng/sai: điểm tuyệt đối chưa hiệu chỉnh,
   và văn bản lệch hẳn khỏi ảnh có thể được điểm cao hơn bản đọc gần đúng.

Đánh giá JEV hàng loạt trên trang test qua chính API của web (AUROC, CER của Best-of-N, hiệu quả hàng đợi xem lại):

```bash
python -X utf8 demo_web/eval_jev.py --n 50      # trên máy vast, web demo đang chạy; kết quả: results_1026_v8/jev_eval_<lượt>.json
```

---

## Dữ liệu, Quyền riêng tư & Trọng số

- **Trọng số đã tinh chỉnh** (Gemma 4 31B, Qwen3-VL-8B, OCRia-1, LightOnOCR-3-1B HR, JEV, mỗi mô hình đã gộp sẵn LoRA) công khai tại [huggingface.co/unclelake/HTR](https://huggingface.co/unclelake/HTR). Bản phái sinh từ OCRia-1 theo giấy phép OpenRAIL-M của LlamaIndex (kèm `LICENSE` trong thư mục của nó); các mô hình còn lại theo Apache-2.0 của mô hình gốc.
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
