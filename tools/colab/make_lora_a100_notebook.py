"""Sinh notebook Colab A100 (40/80 GB) chỉ train LoRA + suy luận lại cho các mô hình nặng của bench OCR.

python -X utf8 tools/colab/make_lora_a100_notebook.py   →  notebooks/04_ocr_benchmark/colab_ocr_lora_ocria_qwen3vl.ipynb

Dùng cùng code (tools/colab/ocr_bench.py, tools/kaggle/bench_worker.py) và CÙNG thư mục Drive với lượt Kaggle
(KLTN/ocr_bench/<RUN_TAG>/<model>): zero-shot đã chạy trên Kaggle được dùng lại (status.json "zeroshot": "ok"),
notebook chỉ train LoRA rồi đọc lại dev + test. Trên A100 ocr_bench tự chọn bf16 + TF32, độ phân giải gốc, không cần
các đường lui dành cho T4 (fp32, trần ảnh). Log từng bước, checkpoint, kết quả đồng bộ Drive mỗi SYNC_MINUTES phút;
bị ngắt thì chạy lại từ ô 0, mọi bước làm tiếp từ chỗ dở (Trainer học tiếp từ checkpoint).
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "notebooks/04_ocr_benchmark/colab_ocr_lora_ocria_qwen3vl.ipynb"

INTRO = """# LoRA trên Colab A100 — OCRia-1 và Qwen3-VL-8B (train → suy luận lại dev + test)

Notebook này chỉ làm **phần LoRA** của bench OCR (`tools/colab/ocr_bench.py`), cho hai mô hình không train được trên
Kaggle T4. **Zero-shot đã có sẵn trên Drive** (lượt Kaggle) và được dùng lại; kết quả LoRA ghi vào **cùng thư mục**
`KLTN/ocr_bench/kaggle_ocr_v1/<model>/` nên bảng so sánh đủ cả hai giai đoạn.

**Cấu hình train** (giống bản Kaggle/Colab gốc): LoRA r16/α32 mọi lớp tuyến tính (cả phần nhìn), 2 epoch, lr 1e-4,
lô hiệu dụng 16 (tích luỹ gradient nếu lô vừa VRAM nhỏ hơn), giữ checkpoint loss dev thấp nhất. Trên A100: **bf16 + TF32,
ảnh ở độ phân giải gốc**; tận dụng VRAM: tắt gradient checkpointing nếu lô ≥ 4 vừa bộ nhớ (nhanh hơn ~30%),
chỉ bật khi buộc phải; trên 80 GB lô sinh khởi đầu gấp đôi. Dữ liệu train = `data/ft_v8` (cùng bộ LoRA của Gemma v8); chấm trên ảnh ô đúng cấu hình cuối
(`data/v8_final_inputs`) + Bước 5, độ đo khóa luận (cer_norm, WER, CER bỏ dấu, CER chữ / công thức).

**Chạy:** Runtime → Change runtime type → **A100 GPU** (40 hoặc 80 GB), rồi Runtime → **Run all**.
Bị ngắt / hết phiên: chạy lại từ ô 0 — kết quả, log, checkpoint nằm trên Drive, mọi bước làm tiếp từ chỗ dở.
**Đừng chạy cùng lúc** notebook Kaggle của cùng mô hình (hai nơi ghi chung một thư mục Drive).

Ước tính trên A100: mỗi mô hình train ~2–4 giờ + đọc lại dev/test ~30–60 phút."""

SETUP = '''# 0. Cấu hình → mount Drive → giải nén code + dữ liệu → cài thư viện → kiểm tra GPU
MODELS_RUN = ["qwen3_vl_8b", "ocria_1"]   # thứ tự chạy; bỏ bớt nếu chỉ muốn một mô hình
RUN_TAG = "kaggle_ocr_v1"                 # cùng thư mục Drive với lượt Kaggle → dùng lại zero-shot
KLTN_FOLDER_ID = ""                        # (tuỳ chọn) dán ID thư mục KLTN nếu dùng lối tắt Drive; để trống sẽ tự tìm trong My Drive
BASE_OVERRIDE = ""                        # không tự tìm được thư mục KLTN: dán đường dẫn
CODE_SOURCE = "drive"                     # "drive" = giải nén code/kltn_code.zip; "github" = git clone GITHUB_REPO
GITHUB_REPO = "https://github.com/Alyn121/HTR.git"
GITHUB_BRANCH = "main"
SPLITS_EVAL = ("dev", "test")
EPOCHS, LORA_R, LORA_ALPHA = 2, 16, 32
USE_SYNTH, USE_EXT, N_EXT = True, True, 1000
BUDGET_H = 23                             # dừng gọn trước khi phiên Colab hết (checkpoint đã lên Drive)
SYNC_MINUTES = 10

import os, sys, glob, json, shutil, subprocess, time
DEADLINE = time.time() + BUDGET_H * 3600
os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="60")
from google.colab import drive
drive.mount("/content/drive")

def find_base():
    if BASE_OVERRIDE:
        return BASE_OVERRIDE
    ok = lambda d: os.path.isfile(os.path.join(d, "code", "kltn_code.zip"))
    if KLTN_FOLDER_ID:
        for d in glob.glob(f"/content/drive/.shortcut-targets-by-id/{KLTN_FOLDER_ID}/*"):
            if ok(d):
                return d
    root = "/content/drive/MyDrive"
    for top, dirs, _ in os.walk(root):
        if top.count(os.sep) - root.count(os.sep) > 4:
            dirs[:] = []
        elif os.path.basename(top) == "KLTN" and ok(top):
            return top
    raise SystemExit("Không thấy thư mục KLTN có code/kltn_code.zip; điền BASE_OVERRIDE.")

BASE, ROOT = find_base(), "/content/KLTN"
if CODE_SOURCE == "github":
    if os.path.isdir(f"{ROOT}/.git"):
        subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=True)
    else:
        shutil.rmtree(ROOT, ignore_errors=True)
        subprocess.run(["git", "clone", "--depth", "1", "-b", GITHUB_BRANCH, GITHUB_REPO, ROOT], check=True)
else:
    os.makedirs(ROOT, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_code.zip", "-d", ROOT], check=True)   # code luôn lấy bản mới
for z, probe in [("run1453.zip", "data/baigiai_2026_10_26_run1453/images/test"), ("ft_data_v8.zip", "data/gt_v3/final"),
                 ("ft_v8_cells.zip", "data/ft_v8/train.jsonl")]:
    if not os.path.exists(f"{ROOT}/{probe}"):
        subprocess.run(["unzip", "-q", "-o", f"{BASE}/data/{z}", "-d", ROOT], check=True)
assert all(os.path.isfile(f"{ROOT}/data/v8_final_inputs/{s}.jsonl") for s in SPLITS_EVAL), "ft_data_v8.zip thiếu data/v8_final_inputs"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr
from tools.colab import ocr_bench as ob

LOCAL_ROOT, REMOTE_ROOT = f"/content/ocr_bench/{RUN_TAG}", f"{BASE}/ocr_bench/{RUN_TAG}"
cr.setup(f"{LOCAL_ROOT}/_colab_a100/logs")
rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.13", "peft", "accelerate",
                    "python-dotenv", "pyyaml", "rapidfuzz", "jiwer", "rich", "pandas"], f"{LOCAL_ROOT}/_colab_a100/logs/pip.log", tail=3)
assert rc == 0, "pip lỗi"
ver = subprocess.run([sys.executable, "-c", "import torch, transformers; print(torch.__version__, transformers.__version__)"],
                     capture_output=True, text=True)
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                              text=True).strip()
cr.log(f"phiên bản: {ver.stdout.strip()} | GPU: {gpu}")
name, mem, cap = [x.strip() for x in gpu.splitlines()[0].split(",")]
assert int(mem) > 39000 and float(cap) >= 8.0, f"Cần A100 (≥ 40 GB, bf16): đang có {name} {mem} MiB — Runtime → Change runtime type"'''

HELPERS = '''# 1. Mẫu đánh giá (CPU, để kiểm đếm + chấm) và các hàm chạy một mô hình
PAGES = ob.load_pages(ROOT)
EVAL = {s: ob.eval_rows(ROOT, s, PAGES) for s in SPLITS_EVAL}
META = {s: ob.page_meta(ROOT, s) for s in SPLITS_EVAL}

def paths(m):
    return f"{LOCAL_ROOT}/{m}", f"{REMOTE_ROOT}/{m}"

def load_status(m):
    p = f"{paths(m)[0]}/status.json"
    return json.load(open(p)) if os.path.exists(p) else {}

def set_status(m, phase, value):
    st = load_status(m)
    st[phase] = value
    json.dump(st, open(f"{paths(m)[0]}/status.json", "w"), ensure_ascii=False, indent=1)
    cr.log(f"[STATUS] {m}/{phase} = {str(value)[:300]}")

def tail(path, n=600):
    return open(path, encoding="utf-8", errors="replace").read()[-n:] if os.path.exists(path) else ""

def infer(m, phase, adapter=None):
    """Đọc mọi ô dev + test (1 tiến trình, A100), gộp → predictions.jsonl (sau Bước 5). True = xong đủ."""
    local = paths(m)[0]
    out, log = f"{local}/{phase}", f"{local}/logs/{phase}_a100.log"
    cmd = [sys.executable, "-m", "tools.kaggle.bench_worker", "infer", "--model", m, "--phase", phase, "--out", out,
           "--shard", "0", "--nshard", "1", "--splits", ",".join(SPLITS_EVAL), "--deadline", str(DEADLINE)]
    with cr.stage(f"{m}/{phase}"):
        rc = cr.run_logged(cmd + (["--adapter", adapter] if adapter else []), log, cwd=ROOT, tail=6)
    if rc in (3, 5):
        set_status(m, phase, ("load_fail: " if rc == 3 else "fp16_overflow: ") + tail(log, 400))
        return False
    complete = True
    for s, (rows, ids) in EVAL.items():
        ob.merge_cells(sorted(glob.glob(f"{out}/{s}/shard*")), f"{out}/{s}")
        n = ob.write_predictions(f"{out}/{s}", PAGES, ids, META[s])
        done = {r["key"] for r in ob.read_jsonl(f"{out}/{s}/cells.jsonl") if not r.get("error")}
        left = sum(f"{r['sid']}#{r['idx']}" not in done for r in rows)
        cr.log(f"[{m}/{phase}/{s}] {n}/{len(ids)} trang, còn {left} mẫu chưa đọc/lỗi")
        complete &= not (left and time.time() > DEADLINE)
    set_status(m, phase, "ok" if complete and rc == 0 else "partial: hết giờ" if rc == 0 else f"fail rc={rc}: " + tail(log))
    return load_status(m).get(phase) == "ok"

def train(m):
    """Train LoRA (bench_worker → ocr_bench.train_lora). True = có adapter."""
    local = paths(m)[0]
    ft_dir, log = f"{local}/lora_train", f"{local}/logs/train_a100.log"
    if os.path.isfile(f"{ft_dir}/adapter/ft_config.json"):
        return True
    cmd = [sys.executable, "-m", "tools.kaggle.bench_worker", "train", "--model", m, "--out", ft_dir, "--epochs", str(EPOCHS),
           "--r", str(LORA_R), "--alpha", str(LORA_ALPHA), "--synth", str(int(USE_SYNTH)), "--ext", str(int(USE_EXT)),
           "--n-ext", str(N_EXT), "--deadline", str(DEADLINE)]
    with cr.stage(f"{m}/train (A100)"):
        rc = cr.run_logged(cmd, log, cwd=ROOT, tail=12)
    if rc != 0:
        set_status(m, "lora", f"train_fail rc={rc}: " + tail(log))
        return False
    if not os.path.isfile(f"{ft_dir}/adapter/ft_config.json"):
        set_status(m, "lora", "partial: train hết giờ, checkpoint đã lên Drive")
        return False
    cfg = json.load(open(f"{ft_dir}/adapter/ft_config.json"))
    cr.log(f"[{m}] train xong: lô {cfg.get('batch')} × tích luỹ {cfg.get('grad_accum')} = {cfg.get('global_batch')}, "
           f"loss dev tốt nhất {cfg.get('best_eval_loss')}, trần ảnh {cfg.get('max_pixels')}, "
           f"{(cfg.get('train_seconds') or 0) / 3600:.1f} giờ, VRAM đỉnh {cfg.get('peak_vram_gb')} GB")
    return True'''

RUN = '''# 2. Từng mô hình: khôi phục từ Drive → (zero-shot nếu chưa có) → train LoRA → đọc lại → đồng bộ Drive
for m in MODELS_RUN:
    local, remote = paths(m)
    os.makedirs(f"{local}/logs", exist_ok=True)
    cr.setup(f"{local}/logs")
    cr.restore(remote, local)                       # zero-shot (Kaggle), checkpoint dở, log cũ
    cr.log(f"===== PHIÊN COLAB A100 {RUN_TAG} / {m}; hạn {time.strftime('%H:%M', time.localtime(DEADLINE))}")
    syncer = cr.Syncer(local, remote, SYNC_MINUTES * 60)
    syncer.start()
    try:
        st = load_status(m)
        if time.time() > DEADLINE:
            cr.log(f"[{m}] hết giờ → chạy lại notebook để làm tiếp")
        elif st.get("zeroshot") != "ok" and not infer(m, "zeroshot"):
            cr.log(f"[{m}] zero-shot chưa xong / lỗi: {load_status(m).get('zeroshot')}")
        elif st.get("lora") != "ok" and train(m) and infer(m, "lora", f"{local}/lora_train/adapter"):
            shutil.rmtree(f"{local}/lora_train/checkpoints", ignore_errors=True)   # giữ adapter tốt nhất
            shutil.rmtree(f"{remote}/lora_train/checkpoints", ignore_errors=True)
    finally:
        syncer.stop()
        syncer.sync_now()
    print(m, json.dumps(load_status(m), ensure_ascii=False)[:500])'''

SUMMARY = '''# 3. Báo cáo (scripts/report_ocr_bench.py) trên MỌI mô hình đã có kết quả trong Drive (kể cả LightOnOCR, Qwen3.5 từ
#    Kaggle) → KLTN/ocr_bench/<RUN_TAG>/_report_a100/: summary.csv, biểu đồ CER/WER, chữ/công thức, phân bố CER theo
#    trang (có đường Gemma cấu hình cuối), cơ cấu lỗi; errors/<model>_<phase>_<split>.csv = log lỗi TỪNG Ô (nhãn, dự đoán,
#    số lỗi thay/thêm/xoá, loại lỗi: empty / loop / diacritic / hallucinated / math / text); confusions.csv.
import pandas as pd
from IPython.display import Image, display
REPORT = f"{REMOTE_ROOT}/_report_a100"
rc = cr.run_logged([sys.executable, "-X", "utf8", "scripts/report_ocr_bench.py", "--root", REMOTE_ROOT, "--out", REPORT,
                    "--gemma", "tools/colab/ref/gemma_final_predictions.jsonl"], f"{LOCAL_ROOT}/_colab_a100/logs/report.log",
                   cwd=ROOT, tail=14)
assert rc == 0, "báo cáo lỗi, xem _colab_a100/logs/report.log"
display(pd.read_csv(f"{REPORT}/summary.csv"))
for s in SPLITS_EVAL:
    for name in ("cer_wer", "text_math", "page_cer", "error_types"):
        if os.path.exists(f"{REPORT}/{name}_{s}.png"):
            display(Image(f"{REPORT}/{name}_{s}.png"))
display(pd.read_csv(f"{REPORT}/error_breakdown.csv"))
for m in MODELS_RUN:   # 15 ô lỗi nặng nhất của LoRA trên test (đủ trong errors/*.csv)
    p = f"{REPORT}/errors/{m}_lora_test.csv"
    if os.path.exists(p):
        print(f"===== {m} · LoRA · test: 15 ô lỗi nặng nhất")
        display(pd.read_csv(p)[["sample_id", "so_cau", "kind", "edits", "cer", "label", "prediction"]].head(15))'''


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


if __name__ == "__main__":
    code = [SETUP, HELPERS, RUN, SUMMARY]
    for src in code:
        ast.parse(src)   # notebook sinh ra phải là Python hợp lệ
    nb = {"cells": [cell("markdown", INTRO)] + [cell("code", c) for c in code],
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(OUT.relative_to(HERE.parents[1]))
