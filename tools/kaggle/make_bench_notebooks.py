"""Sinh notebook Kaggle (GPU T4 x2) cho bench OCR, mỗi mô hình một notebook: zero-shot → LoRA → suy luận lại.

python -X utf8 tools/kaggle/make_bench_notebooks.py   →  tools/kaggle/ocr_bench_<model>.ipynb

Cùng giao thức và cùng code với tools/colab/ocr_models_bench.ipynb (còn trong lịch sử git) (tools/colab/ocr_bench.py), khác ở:
- dữ liệu vào lấy từ Google Drive (thư mục KLTN như Colab) bằng rclone; kết quả, log từng bước, checkpoint được đẩy
  lên Drive KLTN/ocr_bench/<RUN_TAG>/<model> mỗi SYNC_MINUTES phút và sau mỗi bước (bản sao ở Output của Kaggle);
- suy luận dùng cả 2 GPU (mỗi GPU một tiến trình đọc một nửa số ô); train 1 GPU (DDP qua NCCL hỏng trên Kaggle T4). Mô hình 8B chia lên 2 GPU
  thay vì nhân bản (tools/kaggle/bench_worker.py). Notebook không chạm CUDA;
- ocr_bench tự chọn dtype theo GPU (T4: fp32/fp16 theo t4_dtype, autocast fp16 khi train);
- hạn giờ BUDGET_H: gần hết 12 giờ thì dừng gọn (checkpoint / cells.jsonl đã lưu), chạy lại là làm tiếp từ Drive.
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# mô hình → cách chạy trên T4 (cho phần giới thiệu); cấu hình thật nằm ở t4_dtype/t4_multi_gpu trong ocr_bench.MODELS
MODELS = {
    "qwen35_0.8b": "fp32; suy luận 2 GPU song song, train 1 GPU",
    "minicpm_ocr_1.0": "fp32; suy luận 2 GPU song song, train 1 GPU; trust_remote_code — code của tác giả có thể đòi bf16/flash-attn → nạp lỗi trên T4",
    "lightonocr_3_1b": "fp32; suy luận 2 GPU song song, train 1 GPU",
    "lightonocr_3_1b_hr": "fp32, ô giữ cỡ gốc (cạnh dài <= 2352 thay vì 1540, ~2× token ảnh); suy luận 2 GPU song song, train 1 GPU",
    "oxr_1.0": "fp32 (~8 GB/GPU); suy luận 2 GPU song song, train 1 GPU; tác giả chỉ hướng dẫn plugin vLLM riêng → nạp bằng transformers có thể lỗi",
    "ocria_1": "fp16 (~8 GB/GPU); suy luận 2 GPU song song, train 1 GPU; fp16 có thể tràn số → train dừng ngay với thông báo rõ",
    "qwen3_vl_8b": "fp16, một bản mô hình chia lên 2 GPU (~16 GB trọng số); chậm nhất, nhiều khả năng cần 2 lần chạy (tự làm tiếp)",
}

INTRO = """# Bench OCR trên Kaggle T4 x2 — `{model}` (zero-shot → LoRA → suy luận lại)

Cùng giao thức với `tools/colab/ocr_models_bench.ipynb` (còn trong lịch sử git): đọc từng ô cắt v8, ghép trang theo số câu của nhãn,
LoRA r16/α32 mọi lớp tuyến tính (cả phần nhìn), chấm dev (132 trang) + test (518 trang). **Trên T4:** {how}.

**Chuẩn bị (một lần cho mọi notebook):**
1. Trên máy: `python -X utf8 scripts/export_v8_final_inputs.py` (ảnh ô đúng cấu hình cuối để chấm), rồi
   `python -X utf8 scripts/pack_colab.py --ft-v8 --kaggle`; chép `dist/kltn_code.zip` → Drive `KLTN/code/`,
   `dist/ft_data_v8.zip` và `dist/ft_v8_cells.zip` → `KLTN/data/` (`KLTN/data/run1453.zip` đã có sẵn).
2. Cho Kaggle quyền vào Drive bằng rclone: cài rclone trên máy, `rclone config` → tạo remote tên **gdrive**, kiểu `drive`,
   scope `drive` (đọc + ghi), đăng nhập trình duyệt. `rclone config show gdrive` → chép toàn bộ (kể cả dòng `[gdrive]`).
3. Kaggle: Add-ons → Secrets → thêm secret **RCLONE_CONF** = nội dung vừa chép, bật cho notebook này. Secret chứa token
   Drive của bạn: không chia sẻ notebook kèm secret; thu hồi bằng `rclone config reconnect gdrive:`.
4. Settings → Accelerator **GPU T4 x2**, **Internet on** (cần xác minh số điện thoại).

**Chạy:** *Save Version → Save & Run All* (chạy nền tối đa 12 giờ). Sau `BUDGET_H` giờ (mặc định 11) notebook dừng gọn.
**Chạy tiếp** (hết giờ / bị ngắt): chỉ cần chạy lại — ô 0 kéo `KLTN/ocr_bench/{run_tag}/{model}` từ Drive về, mọi bước
làm tiếp từ chỗ dở (cells.jsonl theo từng ô, Trainer học tiếp từ checkpoint mỗi 100 bước).

**Trên Drive** `KLTN/ocr_bench/{run_tag}/{model}/`: `logs/pipeline.log` (mọi bước, [START]/[OK]/[FAIL] + thời gian),
`logs/<giai đoạn>_gpu<k>.log`, `logs/train.log`, `status.json`, `<zeroshot|lora>/<split>/{{cells,predictions}}.jsonl`,
`lora_train/` (checkpoint, adapter + ft_config.json), `summary.csv`. Chấm đủ cột trên máy:
`scripts/score_run1453.py --run {model}_lora=results_ocr_bench/{model}/lora/test` (tải thư mục về `results_ocr_bench/`)."""

SETUP = '''# 0. Cấu hình → rclone (Drive) → tải code + dữ liệu → khôi phục lượt dở từ Drive → cài thư viện → dựng ô cắt
MODEL = "{model}"
RUN_TAG = "{run_tag}"
DRIVE_ROOT_ID = ""   # id thư mục KLTN trên Drive (như notebook Colab); "" = My Drive/KLTN
SPLITS_EVAL = ("dev", "test")
EPOCHS, LORA_R, LORA_ALPHA = 2, 16, 32
USE_SYNTH, USE_EXT, N_EXT = True, True, 1000
BUDGET_H = 11                        # Kaggle dừng phiên ở 12 giờ: dừng gọn trước đó, kịp đẩy kết quả lên Drive
DO_ZEROSHOT = {do_zs}                   # False: bỏ zero-shot, train LoRA ngay (bản _hr: zero-shot đã có ở bản gốc 1540)
SYNC_MINUTES = 10

import os, sys, glob, json, shutil, subprocess, threading, time
DEADLINE = time.time() + BUDGET_H * 3600
ROOT, LOCAL = "/tmp/KLTN", f"/kaggle/working/ocr_bench/{{RUN_TAG}}/{{MODEL}}"
PREFIX = "" if DRIVE_ROOT_ID else "KLTN/"
REMOTE = f"gdrive:{{PREFIX}}ocr_bench/{{RUN_TAG}}/{{MODEL}}"
os.makedirs(f"{{LOCAL}}/logs", exist_ok=True)
os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="60",   # log tiến trình con gọn: 1 dòng/phút
                  NCCL_P2P_DISABLE="1")   # 2 T4 của Kaggle không có P2P: tắt để NCCL (DDP) không treo

import re
from kaggle_secrets import UserSecretsClient
try:
    secret = UserSecretsClient().get_secret("RCLONE_CONF")
except Exception as exc:
    raise SystemExit(f"Không đọc được secret RCLONE_CONF ({{type(exc).__name__}}): Add-ons → Secrets → bật RCLONE_CONF cho notebook")
# Ô Value của Kaggle Secret là một dòng: nội dung `rclone config show gdrive` bị nối dòng → dựng lại file cấu hình
# từ chuỗi JSON token (dán cả khối hay chỉ dán phần token đều được).
tok = re.search(r"\\{{.*\\}}", secret, re.S)
assert tok and "refresh_token" in tok.group(0), "secret RCLONE_CONF không có token rclone (thiếu refresh_token)"
RCLONE_CONF = "/root/.config/rclone/rclone.conf"
os.makedirs(os.path.dirname(RCLONE_CONF), exist_ok=True)
with open(RCLONE_CONF, "w") as f:
    f.write(f"[gdrive]\\ntype = drive\\nscope = drive\\ntoken = {{tok.group(0).strip()}}\\n")
if not shutil.which("rclone"):
    subprocess.run("curl -fsSL https://rclone.org/install.sh | bash > /tmp/rclone_install.log 2>&1", shell=True, check=True)
RC = ["rclone", "--config", RCLONE_CONF] + ([f"--drive-root-folder-id={{DRIVE_ROOT_ID}}"] if DRIVE_ROOT_ID else [])

def rclone(*args):
    r = subprocess.run(RC + list(args), capture_output=True, text=True)
    if r.returncode:
        print(f"rclone {{args[0]}} lỗi {{r.returncode}}: {{r.stderr[-500:]}}")
    return r.returncode

assert rclone("lsf", f"gdrive:{{PREFIX}}code") == 0, \\
    "rclone không vào được Drive: kiểm tra secret RCLONE_CONF (remote tên gdrive) và DRIVE_ROOT_ID"
os.makedirs(ROOT, exist_ok=True)
for rel, probe in [("code/kltn_code.zip", "tools/kaggle/bench_worker.py"),
                   ("data/run1453.zip", "data/baigiai_2026_10_26_run1453/images/test"),
                   ("data/ft_data_v8.zip", "data/gt_v3/final")]:
    if not os.path.exists(f"{{ROOT}}/{{probe}}"):
        assert rclone("copy", f"gdrive:{{PREFIX}}{{rel}}", "/tmp/in", "--transfers", "4") == 0, f"không tải được {{rel}}"
        subprocess.run(["unzip", "-q", "-o", f"/tmp/in/{{os.path.basename(rel)}}", "-d", ROOT], check=True)
        os.remove(f"/tmp/in/{{os.path.basename(rel)}}")
if not os.path.isfile(f"{{ROOT}}/data/ft_v8/train.jsonl"):   # ô train dựng sẵn (bộ LoRA Gemma v8): khỏi dựng bằng CPU
    if rclone("copy", f"gdrive:{{PREFIX}}data/ft_v8_cells.zip", "/tmp/in") == 0 and os.path.isfile("/tmp/in/ft_v8_cells.zip"):
        subprocess.run(["unzip", "-q", "-o", "/tmp/in/ft_v8_cells.zip", "-d", ROOT], check=True)
        os.remove("/tmp/in/ft_v8_cells.zip")
    else:
        print("Drive chưa có data/ft_v8_cells.zip → ô 0 sẽ dựng lại ô train bằng CPU (chậm, vẫn tính quota GPU)")
assert all(os.path.isfile(f"{{ROOT}}/data/v8_final_inputs/{{s}}.jsonl") for s in SPLITS_EVAL), \\
    "ft_data_v8.zip chưa có data/v8_final_inputs: trên máy chạy scripts/export_v8_final_inputs.py rồi pack_colab.py --ft-v8"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr
from tools.colab import ocr_bench as ob

cr.setup(f"{{LOCAL}}/logs")
if subprocess.run(RC + ["lsf", REMOTE], capture_output=True).returncode == 0:   # lượt dở trên Drive → chạy tiếp
    rclone("copy", REMOTE, LOCAL, "--transfers", "8")
cr.log(f"===== PHIÊN MỚI {{RUN_TAG}} / {{MODEL}}; hạn {{time.strftime('%H:%M', time.localtime(DEADLINE))}}")

def sync(note=""):
    rc = rclone("copy", LOCAL, REMOTE, "--transfers", "8")
    cr.log(f"[SYNC{{note}}] → {{REMOTE}} rc={{rc}}")

class DriveSync(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
    def run(self):
        while not self.stop.wait(SYNC_MINUTES * 60):
            sync()

if globals().get("SYNCER"):
    SYNCER.stop.set()
SYNCER = DriveSync()
SYNCER.start()

with cr.stage("install"):
    rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.13", "peft", "accelerate",
                        "python-dotenv", "pyyaml", "rapidfuzz", "jiwer", "rich", "pandas"], f"{{LOCAL}}/logs/pip.log", tail=3)
    assert rc == 0, "pip lỗi, xem logs/pip.log"
    ver = subprocess.run([sys.executable, "-c", "import torch, transformers; print(torch.__version__, transformers.__version__)"],
                         capture_output=True, text=True)
    cr.log(f"phiên bản: {{ver.stdout.strip()}} {{ver.stderr.strip()[-300:]}}")

with cr.stage("download_model"):   # tải trọng số một lần trước khi các tiến trình GPU cùng nạp
    from huggingface_hub import snapshot_download
    snapshot_download(ob.MODELS[MODEL]["id"])

with cr.stage("build_crops"):   # ô TRAIN (+ dev cho loss chọn checkpoint) như dữ liệu LoRA của Gemma; ô CHẤM có sẵn trong zip
    if not all(os.path.isfile(f"{{ROOT}}/data/ft_v8/{{s}}.jsonl") for s in ("train", "dev")):
        rc = cr.run_logged([sys.executable, "-X", "utf8", "scripts/build_ft_dataset.py", "--pipeline", "v8", "--del-mode", "tag",
                            "--out", "data/ft_v8", "--splits", "train,dev", "--workers", "4"],
                           f"{{LOCAL}}/logs/build_ft_dataset.log", cwd=ROOT, tail=4)
        assert rc == 0, "build_ft_dataset lỗi, xem logs/build_ft_dataset.log"
    if USE_SYNTH and not os.path.isfile(f"{{ROOT}}/data/ft_v8/synth.jsonl"):
        rc = cr.run_logged([sys.executable, "-X", "utf8", "scripts/make_synth_crossout.py", "--n", "400", "--out", "data/ft_v8"],
                           f"{{LOCAL}}/logs/make_synth.log", cwd=ROOT, tail=3)
        assert rc == 0, "make_synth_crossout lỗi"

gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True).splitlines()
NGPU = len(gpus)
cr.log(f"GPU: {{gpus}}")
assert int(gpus[0].split(",")[1]) > 14000, "Cần GPU >= 15 GB: Settings → Accelerator → GPU T4 x2"
if ob.MODELS[MODEL].get("t4_multi_gpu"):
    assert NGPU >= 2, "Mô hình này cần 2 GPU: Settings → Accelerator → GPU T4 x2"
sync(" sau ô 0")'''

ROWS = '''# 1. Mẫu đánh giá = ảnh ô đúng cấu hình cuối (data/v8_final_inputs: cứu trang, kéo dài ô cuối, che gạch U-Net)
#    — chỉ để kiểm đếm ở đây (CPU); hàm chạy một giai đoạn suy luận trên mọi GPU
PAGES = ob.load_pages(ROOT)
EVAL = {s: ob.eval_rows(ROOT, s, PAGES) for s in SPLITS_EVAL}
META = {s: ob.page_meta(ROOT, s) for s in SPLITS_EVAL}   # loại phiếu + số ô cho Bước 5 (hậu xử lý như pipeline)
for s, (rows, ids) in EVAL.items():
    cr.log(f"{s}: {len(ids)} trang → {sum(r['idx'] >= 0 for r in rows)} ô + {sum(r['idx'] < 0 for r in rows)} trang đọc nguyên")
SPEC = ob.MODELS[MODEL]
SHARDS = 1 if SPEC.get("t4_multi_gpu") else NGPU   # 8B: một bản chia 2 GPU; còn lại: mỗi GPU một bản, chia đôi số ô
STATUS_PATH = f"{LOCAL}/status.json"
STATUS = json.load(open(STATUS_PATH)) if os.path.exists(STATUS_PATH) else {}

def set_status(phase, value):
    STATUS[phase] = value
    json.dump(STATUS, open(STATUS_PATH, "w"), ensure_ascii=False, indent=1)
    cr.log(f"[STATUS] {phase} = {value}")

def tail(path, n=1500):
    return open(path, encoding="utf-8", errors="replace").read()[-n:] if os.path.exists(path) else ""

def run_phase(phase, adapter=None):
    """Mỗi GPU một tiến trình (bench_worker infer) đọc mảnh k của mọi split; gộp mảnh → predictions.jsonl."""
    out = f"{LOCAL}/{phase}"
    procs = []
    for k in range(SHARDS):
        env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": str(k)} if SHARDS > 1 else {})}
        cmd = [sys.executable, "-m", "tools.kaggle.bench_worker", "infer", "--model", MODEL, "--phase", phase,
               "--out", out, "--shard", str(k), "--nshard", str(SHARDS), "--splits", ",".join(SPLITS_EVAL),
               "--deadline", str(DEADLINE)] + (["--adapter", adapter] if adapter else [])
        lf = open(f"{LOCAL}/logs/{phase}_gpu{k}.log", "a")
        procs.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT), lf, k))
    with cr.stage(f"{MODEL}/{phase} ({SHARDS} tiến trình)"):
        rcs = []
        for p, lf, k in procs:
            rcs.append(p.wait()); lf.close()
            cr.log(f"  gpu{k} thoát mã {rcs[-1]}")
    if 3 in rcs:
        set_status(phase, "load_fail: " + tail(f"{LOCAL}/logs/{phase}_gpu{rcs.index(3)}.log", 400))
        sync(); return False
    if 5 in rcs:   # fp16 tràn số: không đọc ô nào (đầu ra sẽ là rác)
        set_status(phase, "fp16_overflow: " + tail(f"{LOCAL}/logs/{phase}_gpu{rcs.index(5)}.log", 300))
        sync(); return False
    complete = True
    for s, (rows, ids) in EVAL.items():
        ob.merge_cells(sorted(glob.glob(f"{out}/{s}/shard*")), f"{out}/{s}")
        n = ob.write_predictions(f"{out}/{s}", PAGES, ids, META[s])   # prediction = sau Bước 5, prediction_raw = thô
        done = {r["key"] for r in ob.read_jsonl(f"{out}/{s}/cells.jsonl") if not r.get("error")}
        left = sum(f"{r['sid']}#{r['idx']}" not in done for r in rows)
        cr.log(f"[{MODEL}/{phase}/{s}] {n}/{len(ids)} trang, còn {left} mẫu chưa đọc/lỗi")
        complete &= not (left and time.time() > DEADLINE)   # mẫu lỗi không do hết giờ vẫn tính xong, như bản Colab
    bad = [rc for rc in rcs if rc not in (0, 3)]
    set_status(phase, "ok" if complete and not bad else "partial: hết giờ" if not bad else
               f"fail rc={bad}: " + tail(f"{LOCAL}/logs/{phase}_gpu0.log", 400))
    sync(f" sau {phase}")
    return STATUS[phase] == "ok"'''

ZEROSHOT = '''# 2. Zero-shot (câu lệnh gốc của mô hình)
if SPEC.get("note"):
    cr.log(f"[{MODEL}] lưu ý: {SPEC['note']}")
if DO_ZEROSHOT and STATUS.get("zeroshot") != "ok" and time.time() < DEADLINE:
    run_phase("zeroshot")
print(json.dumps(STATUS, ensure_ascii=False, indent=1))'''

LORA = '''# 3. LoRA (1 GPU; 8B: một tiến trình chia 2 GPU) rồi suy luận lại bằng CELL_PROMPT chung
ft_dir, adapter = f"{LOCAL}/lora_train", f"{LOCAL}/lora_train/adapter"
if str(STATUS.get("zeroshot", "")).startswith("load_fail"):
    cr.log(f"[{MODEL}] nạp lỗi ở zero-shot → bỏ LoRA")
elif (DO_ZEROSHOT and STATUS.get("zeroshot") != "ok") or time.time() > DEADLINE:
    cr.log(f"[{MODEL}] zero-shot chưa xong / hết giờ → chạy lại notebook để làm tiếp")
elif STATUS.get("lora") != "ok":
    rc = 0
    if not os.path.isfile(f"{adapter}/ft_config.json"):
        launch = [sys.executable]   # train 1 GPU: DDP qua NCCL hỏng trên 2 T4 của Kaggle (bench_worker tự giới hạn GPU)
        cmd = launch + ["-m", "tools.kaggle.bench_worker", "train", "--model", MODEL, "--out", ft_dir,
                        "--epochs", str(EPOCHS), "--r", str(LORA_R), "--alpha", str(LORA_ALPHA), "--synth", str(int(USE_SYNTH)),
                        "--ext", str(int(USE_EXT)), "--n-ext", str(N_EXT), "--deadline", str(DEADLINE)]
        with cr.stage(f"{MODEL}/train"):
            rc = cr.run_logged(cmd, f"{LOCAL}/logs/train.log", cwd=ROOT, tail=15)
        sync(" sau train")
    if rc != 0:   # chạy lại notebook là train lại (từ checkpoint nếu có)
        set_status("lora", f"train_fail rc={rc}: " + tail(f"{LOCAL}/logs/train.log", 600))
    elif not os.path.isfile(f"{adapter}/ft_config.json"):
        set_status("lora", "partial: train hết giờ, checkpoint đã lên Drive")
    elif run_phase("lora", adapter):
        shutil.rmtree(f"{ft_dir}/checkpoints", ignore_errors=True)   # giữ adapter tốt nhất, bỏ checkpoint trung gian
        rclone("purge", f"{REMOTE}/lora_train/checkpoints")
print(json.dumps(STATUS, ensure_ascii=False, indent=1))'''

SUMMARY = '''# 4. Bảng nhanh (sau Bước 5): cer_norm, WER chuẩn hoá, CER bỏ dấu, DES (% lỗi do dấu), CER phần chữ / công thức
#    + cer_norm trước Bước 5 (raw) và CER toàn trang → summary.csv, đẩy Drive lần cuối. Mốc Gemma cấu hình cuối:
#    test  cer_norm 9,40 · wer_norm 21,22 · cer_norm_nd 8,98 · des 4,5 · cer_text 8,04 · cer_math 29,35
#    dev   cer_norm 7,23 · wer_norm 14,46 · cer_norm_nd 6,64 · des 8,1 · cer_text 10,04 · cer_math 55,47
#    cer_math tách theo dấu $: đặt $ lệch nhãn bị tính lỗi nặng (có thể > 100%), nên đọc kèm cer_norm.
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scripts.revise_baigiai_gt import render

rows = []
for phase in ("zeroshot", "lora"):
    for s, (_, ids) in EVAL.items():
        recs = ob.read_jsonl(f"{LOCAL}/{phase}/{s}/predictions.jsonl")
        if not recs:
            continue
        preds = {r["sample_id"]: r["prediction"] for r in recs}
        raw = {r["sample_id"]: r.get("prediction_raw", r["prediction"]) for r in recs}
        we = wr = 0
        for sid, pred in preds.items():
            ref = render(PAGES[sid]); we, wr = we + Levenshtein.distance(ref, pred), wr + len(ref)
        rows.append({"model": MODEL, "phase": phase, "split": s, "pages": f"{len(preds)}/{len(ids)}",
                     **ob.corpus_metrics(PAGES, preds), "cer_norm_raw": ob.corpus_metrics(PAGES, raw)["cer_norm"],
                     "whole_page_cer": round(100 * we / wr, 2)})
df = pd.DataFrame(rows)
df.to_csv(f"{LOCAL}/summary.csv", index=False)
SYNCER.stop.set()
sync(" cuối")
display(df)
# Dọn tiến trình con còn sót (vd worker kẹt trong NCCL sau lỗi train): Kaggle chờ mọi tiến trình kết thúc mới đóng
# version, nên một tiến trình treo giữ phiên "Running" tới giới hạn 12 giờ và vẫn trừ quota GPU.
left = subprocess.run(["pkill", "-9", "-f", "tools.kaggle.bench_worker|torch.distributed.run"], capture_output=True)
print("đã dọn tiến trình con còn sót" if left.returncode == 0 else "không còn tiến trình con nào")'''


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


NO_ZEROSHOT = {"lightonocr_3_1b_hr"}   # chỉ khác bản gốc ở độ phân giải: so LoRA với LoRA, zero-shot lấy ở bản gốc


def notebook(model: str) -> dict:
    run_tag = "kaggle_ocr_v1"
    code = [SETUP.format(model=model, run_tag=run_tag, do_zs=model not in NO_ZEROSHOT), ROWS, ZEROSHOT, LORA, SUMMARY]
    for src in code:
        ast.parse(src)   # notebook sinh ra phải là Python hợp lệ
    intro = INTRO.format(model=model, run_tag=run_tag, how=MODELS[model])
    return {"cells": [cell("markdown", intro)] + [cell("code", c) for c in code],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
            "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE.parents[1]))
    from tools.colab.ocr_bench import MODELS as SPECS
    assert set(MODELS) == set(SPECS), f"lệch với ocr_bench.MODELS: {set(MODELS) ^ set(SPECS)}"
    for m in MODELS:
        out = HERE.parents[1] / f"notebooks/04_ocr_benchmark/kaggle/ocr_bench_{m}.ipynb"
        out.write_text(json.dumps(notebook(m), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(out.relative_to(HERE.parents[1]))
