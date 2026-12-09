"""Sinh notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb: MỘT notebook Colab A100 (40 hoặc 80 GB) chạy lại toàn bộ phần thực nghiệm còn mở.

  P1 gemma_dev   (80 GB) Gemma cấu hình cuối + các phần mới trên 132 trang dev: U-Net v2, nới vùng che (--erase-grow),
                 bối cảnh đề (đầy đủ v2 / chỉ bảng ký hiệu). Tự chọn biến thể tốt nhất (phải hơn cấu hình cuối
                 ít nhất DEV_MARGIN điểm CER chuẩn hoá trên dev).
  P2 gemma_full  (80 GB) biến thể đã chọn trên 2 bộ có nhãn (train + dev + test) → so với cấu hình cuối cũ.
  P4 train       LoRA cho mô hình chưa có adapter (mặc định LightOnOCR bản độ phân giải cao).
  P5 percell     Qwen3-VL / OCRia / LightOnOCR (1540 + độ phân giải cao) đọc từng ô với cùng các thử nghiệm như Gemma
                 (ảnh ô xuất lại bằng U-Net của pipeline, scripts/export_v8_final_inputs.py --unet [--grow]); chọn trên
                 dev, rồi cấu hình cuối cũ + cấu hình chọn được đọc train + dev + test, có chặn vòng lặp.
  P7 report      bảng tổng hợp → Drive.

python -X utf8 tools/colab/make_a100_all_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

MD = """# Chạy lại toàn bộ trên một Colab A100 (40 hoặc 80 GB)

| Pha | Việc | GPU | Ước tính (A100 80 GB) |
|---|---|---|---|
| P1 | Gemma + phần mới trên 132 trang dev: U-Net v2, nới vùng che, bối cảnh đề (đầy đủ / chỉ ký hiệu); tự chọn biến thể tốt nhất | chỉ 80 GB | ~1,5 giờ |
| P2 | Gemma biến thể đã chọn trên cả train + dev + test (2.174 trang có nhãn; bỏ qua nếu không hơn cấu hình cuối) | chỉ 80 GB | ~3–5 giờ |
| P4 | LoRA LightOnOCR bản độ phân giải cao (và mô hình khác còn thiếu adapter) | 40/80 GB | ~3–4 giờ |
| P5 | Qwen3-VL / OCRia / LightOnOCR (1540 + độ phân giải cao) đọc từng ô, cùng các thử nghiệm như Gemma trên dev: U-Net v2, nới vùng che, bối cảnh đầy đủ / chỉ ký hiệu → cấu hình tốt nhất (và cấu hình cuối cũ) đọc cả train + dev + test, có chặn vòng lặp | 40/80 GB | ~8–12 giờ |
| P7 | Bảng tổng hợp lên Drive | CPU | vài phút |

Ảnh ô cho từng cách che gạch được xuất lại bằng chính U-Net của pipeline (không cần chờ Gemma), lưu ở ổ của phiên
(tất định, thiếu thì xuất lại). Bối cảnh đề chỉ có cho 13 đề dev/test, nên trên train biến thể có bối cảnh = không bối cảnh.
Mô hình đọc từng ô đã LoRA trên chính các trang train, nên số trên train là số "trong mẫu", chỉ để tham khảo.

**Chạy:** Runtime → Change runtime type → **A100 GPU** (High-RAM nếu có) → Runtime → **Run all**.
Cần Colab Secret **HF_TOKEN** (Gemma phải xin quyền tải) cho P1/P2. GPU 40 GB tự bỏ P1/P2 (Gemma 31B không vừa).

**Bị ngắt / hết phiên:** Run all lại. Kết quả, checkpoint và các quyết định chọn biến thể nằm trên Drive
(`KLTN/results_1026_v8/<RUN_ID>/`, `KLTN/ocr_bench/kaggle_ocr_v1/<mô hình>/`); pha đã xong được bỏ qua, pha dở chạy tiếp.
Đổi `RUN_ID` = chạy lại từ đầu (kết quả cũ giữ nguyên). Mô hình đang được nơi khác ghi (vd Kaggle LightOnOCR 1540 chưa
đọc xong dev/test) được tự bỏ qua, không ghi đè.

**Tận dụng A100:** vLLM dùng 92% VRAM (Gemma fp8, 48 lượt song song, 32 luồng gửi, lô prefill 32k token vì mỗi trang
~8k token ảnh). Ảnh ô cho P5 được xuất nền trên CPU ngay từ đầu phiên, trong lúc GPU chạy Gemma. P4 train chạy nền; khi
lượt train đã dò xong lô, P5 đọc các mô hình khác trên phần VRAM còn trống. P5 đọc bằng vLLM (gộp adapter, xếp lô liên
tục) nếu trên dev kết quả lệch HF không quá `VLLM_TOL` điểm CER; không thì đọc bằng HF như cũ. Mọi biến thể của một mô
hình được đọc bằng cùng một cách, nên so sánh giữa các biến thể vẫn công bằng.
"""

CELL0 = r'''# 0. Cấu hình · mount Drive · giải nén · kiểm tra GPU
RUN_ID = "a100_all_v1"                     # đổi = chạy lại từ đầu; giữ nguyên = chạy tiếp
PHASES = {"gemma_dev": True, "gemma_full": True, "train": True, "percell": True, "report": True}
DEV_MARGIN = 0.15                          # điểm CER: biến thể phải tốt hơn mốc ít nhất chừng này trên dev mới được chọn
GEMMA_BASE, GEMMA_TAG = "google/gemma-4-31B-it", "r16a32_lr1e-4_e2_lang"   # adapter cấu hình cuối: KLTN/ft_lora/<tag>/adapter
PERCELL_MODELS = ["qwen3_vl_8b", "ocria_1", "lightonocr_3_1b", "lightonocr_3_1b_hr"]
TRAIN_IF_MISSING = ["lightonocr_3_1b_hr"]  # train ở đây khi chưa có adapter (bản 1540 do Kaggle train)
BENCH_TAG = "kaggle_ocr_v1"                # KLTN/ocr_bench/<tag>/<mô hình>/ (adapter, kết quả đọc từng ô)
CONTEXT_FILE = "data/task_context_v1.yaml" # bối cảnh 13 đề dev/test (chủ đề, dạng câu hỏi, bảng ký hiệu)
EPOCHS, LORA_R, LORA_ALPHA = 2, 16, 32
PERCELL_ENGINE = "auto"                    # auto: thử vLLM trên dev (cấu hình cuối), dùng nếu lệch HF <= VLLM_TOL; "hf" | "vllm"
VLLM_TOL = 0.10                            # điểm CER chuẩn hoá
PARALLEL_TRAIN = True                      # P5 đọc các mô hình khác trong lúc P4 train (cùng GPU, chia VRAM còn trống)
BUDGET_H = 23                              # dừng gọn trước khi phiên Colab hết (checkpoint đã lên Drive)
NUM_WORKERS, SYNC_MINUTES = 32, 5
KLTN_FOLDER_ID = ""                        # (tuỳ chọn) dán ID thư mục KLTN nếu dùng lối tắt Drive; để trống sẽ tự tìm trong My Drive
BASE_OVERRIDE = ""                         # không tự tìm được thư mục KLTN: dán đường dẫn
CODE_SOURCE = "drive"                      # "drive" = giải nén code/kltn_code.zip; "github" = git clone GITHUB_REPO
GITHUB_REPO = "https://github.com/Alyn121/HTR.git"
GITHUB_BRANCH = "main"

import os, sys, glob, json, time, shutil, subprocess, csv
DEADLINE = time.time() + BUDGET_H * 3600
os.environ.update(HF_HOME="/content/hf_cache", PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="60",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
from google.colab import drive
drive.mount("/content/drive")

def find_base():
    """Ưu tiên đường dẫn thật trong My Drive: qua .shortcut-targets-by-id, Drive có lúc không hiện file vừa ghi trong
    phiên nên bộ đồng bộ ghi trùng tên (đã thấy hàng chục bản *.sync.zip / status.json trùng). Không thấy mới dùng lối tắt."""
    if BASE_OVERRIDE:
        return BASE_OVERRIDE
    ok = lambda d: os.path.isfile(os.path.join(d, "code", "kltn_code.zip"))
    root = "/content/drive/MyDrive"
    for top, dirs, _ in os.walk(root):
        if top.count(os.sep) - root.count(os.sep) > 4:
            dirs[:] = []
        elif os.path.basename(top) == "KLTN" and ok(top):
            return top
    if KLTN_FOLDER_ID:
        sc = f"/content/drive/.shortcut-targets-by-id/{KLTN_FOLDER_ID}"
        for d in [sc] + glob.glob(f"{sc}/*"):
            if os.path.isdir(d) and ok(d):
                return d
    raise SystemExit("Không thấy thư mục KLTN có code/kltn_code.zip; điền BASE_OVERRIDE.")

BASE, ROOT = find_base(), "/content/KLTN"
if CODE_SOURCE == "github":
    if os.path.isdir(f"{ROOT}/.git"):
        subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=True)
    else:
        shutil.rmtree(ROOT, ignore_errors=True)
        subprocess.run(["git", "clone", "--depth", "1", "-b", GITHUB_BRANCH, GITHUB_REPO, ROOT], check=True)
    if (not os.path.isfile(f"{ROOT}/models/strike_seg_unet_r18.pt")
            or not os.path.isfile(f"{ROOT}/models/strike_seg_unet_r18_v2.pt")) and os.path.isfile(f"{BASE}/code/kltn_code.zip"):
        subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_code.zip", "models/*", "-d", ROOT], check=True)
else:
    os.makedirs(ROOT, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_code.zip", "-d", ROOT], check=True)   # code luôn lấy bản mới
for z, probe in [("run1453.zip", "data/baigiai_2026_10_26_run1453/images/test"), ("ft_data_v8.zip", "data/v8_final_inputs/test.jsonl"),
                 ("ft_v8_cells.zip", "data/ft_v8/train.jsonl"), ("infer_extra.zip", "data/baigiai/labels/test")]:
    if not os.path.exists(f"{ROOT}/{probe}"):
        subprocess.run(["unzip", "-q", "-o", f"{BASE}/data/{z}", "-d", ROOT], check=True)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr

RUN_REL = f"results_1026_v8/{RUN_ID}"
RUN_LOCAL, RUN_DRIVE = f"{ROOT}/{RUN_REL}", f"{BASE}/{RUN_REL}"
BENCH_LOCAL, BENCH_DRIVE = f"/content/ocr_bench/{BENCH_TAG}", f"{BASE}/ocr_bench/{BENCH_TAG}"
LOGS = f"{RUN_LOCAL}/logs"
cr.restore(RUN_DRIVE, RUN_LOCAL)
cr.setup(LOGS)
DEC_PATH = f"{RUN_LOCAL}/decisions.json"          # biến thể đã chọn, kết quả đã chấm (chạy lại thì đọc lại, không làm lại)
DEC = json.load(open(DEC_PATH)) if os.path.exists(DEC_PATH) else {}
def decide(key, value):
    DEC[key] = value
    json.dump(DEC, open(DEC_PATH, "w"), ensure_ascii=False, indent=1)
    cr.log(f"[GHI] {key} = {json.dumps(value, ensure_ascii=False)[:300]}")

need = ["scripts/run_pipeline_v8.py", "scripts/export_v8_final_inputs.py", "scripts/score_run1453.py", "src/v8_dl_suite.npz",
        "models/strike_seg_unet_r18.pt", "models/strike_seg_unet_r18_v2.pt", "configs_1026/gemma-4-31b-it-v8.yaml",
        CONTEXT_FILE, "tools/colab/ref/gemma_final_predictions.jsonl", "data/gt_v3/splits.json",
        "data/baigiai_2026_10_26_run1453/metadata.csv", "data/baigiai/metadata.csv"]
missing = [p for p in need if not os.path.exists(f"{ROOT}/{p}")]
if "loop_guard" not in open(f"{ROOT}/tools/colab/ocr_bench.py", encoding="utf-8").read():
    missing.append("code/kltn_code.zip là bản cũ (chưa có chặn vòng lặp): đóng gói lại và tải lên Drive")
if missing:
    raise SystemExit("THIẾU:\n  - " + "\n  - ".join(missing))
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                              text=True).strip()
name, mem, cap = [x.strip() for x in gpu.splitlines()[0].split(",")]
assert int(mem) > 39000 and float(cap) >= 8.0, f"Cần A100 (≥ 40 GB, bf16): đang có {name} {mem} MiB"
BIG = int(mem) > 70000
if not BIG and (PHASES["gemma_dev"] or PHASES["gemma_full"]):
    cr.log("GPU 40 GB: Gemma 31B (fp8 ~33 GB + bộ nhớ đệm) không vừa → bỏ P1/P2, giữ cấu hình cuối cũ")
    PHASES.update(gemma_dev=False, gemma_full=False)
SYNC_RUN = cr.Syncer(RUN_LOCAL, RUN_DRIVE, SYNC_MINUTES * 60); SYNC_RUN.start()
cr.log(f"===== A100 ALL {RUN_ID} | {name} {mem} MiB | pha {[k for k, v in PHASES.items() if v]} | DRIVE {BASE}")
'''

CELL1 = r'''# 1. Cài thư viện: vLLM (phục vụ Gemma / mô hình khác qua pipeline) + transformers >= 5.13 (LightOnOCR, Qwen3.5)
#    + torchvision (U-Net bước 2b; thiếu thì pipeline âm thầm quay về luật) → tự kiểm U-Net v1 và v2
with cr.stage("install"):
    rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm", "peft", "accelerate", "torchvision",
                        "python-dotenv", "pyyaml", "rich", "rapidfuzz", "jiwer", "pandas", "pillow", "numpy", "matplotlib"],
                       f"{LOGS}/install.log", tail=5)
    assert rc == 0, f"pip lỗi, xem {LOGS}/install.log"
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    old = subprocess.run([sys.executable, "-c", "import transformers; from packaging.version import Version as V; "
                          "raise SystemExit(V(transformers.__version__) < V('5.13'))"]).returncode
    if old:
        cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.13"], f"{LOGS}/install.log", tail=3)
    cr.run_logged([sys.executable, "-c", "import vllm, transformers, peft, torch, torchvision; print('vllm', vllm.__version__, "
                   "'| transformers', transformers.__version__, '| peft', peft.__version__, '| torch', torch.__version__, "
                   "'| torchvision', torchvision.__version__)"], f"{LOGS}/install.log", tail=1)
with cr.stage("selftest_unet"):
    rc = cr.run_logged([sys.executable, "-c", "from src.strike_seg import StrikeSeg\n"
                        "for c in ('models/strike_seg_unet_r18.pt', 'models/strike_seg_unet_r18_v2.pt'):\n"
                        "    s = StrikeSeg.load(c, device='cpu'); assert s is not None, c; print(c, 'ok, ngưỡng', s.th, s.th_high)"],
                       f"{LOGS}/selftest.log", cwd=ROOT, tail=3)
    assert rc == 0, f"U-Net lỗi, xem {LOGS}/selftest.log"
'''

CELL2 = r'''# 2. Hàm dùng chung: vLLM · pipeline · chấm điểm · đọc từng ô
import urllib.request, base64, yaml
from tools.colab import ocr_bench as ob
SPLITS = json.load(open(f"{ROOT}/data/gt_v3/splits.json", encoding="utf-8"))["ids"]
open(f"{ROOT}/dev_ids.txt", "w").write("\n".join(SPLITS["dev"]))
PAGES = ob.load_pages(ROOT)

def vllm_alive():
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=5); return True
    except Exception:
        return False

def stop_vllm():
    subprocess.run(["pkill", "-f", "vllm serve"], check=False)
    for _ in range(60):
        if not vllm_alive():
            break
        time.sleep(2)
    time.sleep(8)   # chờ GPU được trả

def start_vllm(path, served, args, tag):
    stop_vllm()
    cmd = ["vllm", "serve", path, "--served-model-name", served, "--port", "8000", "--gpu-memory-utilization", "0.92",
           "--enable-prefix-caching", "--limit-mm-per-prompt", json.dumps({"image": 7}), *args]
    with cr.stage(f"vllm_start {served}"):
        log = open(f"{LOGS}/vllm_{tag}.log", "a")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        for _ in range(240):
            if vllm_alive():
                break
            if proc.poll() is not None:
                raise RuntimeError("vLLM thoát:\n" + "".join(open(f"{LOGS}/vllm_{tag}.log").readlines()[-40:]))
            time.sleep(10)
        else:
            raise TimeoutError(f"vLLM chưa sẵn sàng sau 40 phút, xem {LOGS}/vllm_{tag}.log")
        img = sorted(glob.glob(f"{ROOT}/data/baigiai_2026_10_26_run1453/images/test/*.png"))[0]
        body = {"model": served, "max_tokens": 48, "temperature": 0, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(img, "rb").read()).decode()}},
            {"type": "text", "text": "Chép dòng chữ viết tay đầu tiên."}]}]}
        req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        ans = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["message"]["content"]
        cr.log(f"[{served}] trả lời thử: {ans[:100]!r}")

def write_cfg(served, name, context=None):
    """Đúng config của Gemma cấu hình cuối; chỉ đổi tên mô hình và (tuỳ chọn) bối cảnh đề: "v2" | "kyhieu"."""
    cfg = yaml.safe_load(open(f"{ROOT}/configs_1026/gemma-4-31b-it-v8.yaml", encoding="utf-8"))
    cfg.update(model=served, max_concurrency=NUM_WORKERS, enable_pass2_reask=False)
    if context:
        cfg.update(task_context=CONTEXT_FILE, context_prompt=context)
    rel = f"configs_1026/{RUN_ID}_{name}.yaml"
    yaml.safe_dump(cfg, open(f"{ROOT}/{rel}", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False, width=10**6)
    return rel

def run_v8(config_rel, ds, out_rel, flags, extra=()):
    with cr.stage(f"pipeline {ds} -> {out_rel}"):
        rc = cr.run_logged([sys.executable, "-X", "utf8", "scripts/run_pipeline_v8.py", "--config", config_rel,
                            "--openai-base", "http://localhost:8000/v1", "--dataset", ds, "--out", out_rel,
                            "--workers", str(NUM_WORKERS), *flags, *extra],
                           f"{LOGS}/run_{out_rel.replace('/', '_')}.log", cwd=ROOT, tail=5)
    st = cr.status(f"{ROOT}/{out_rel}")
    cr.log(f"  {out_rel}: {st['ok']} trang OK, {st['failed']} lỗi {st['errors'] or ''}")
    return rc

def run_v8_retry(config_rel, ds, out_rel, flags, extra=()):
    for _ in range(2):                         # lượt 2 chỉ chạy lại các trang lỗi của lượt 1
        if run_v8(config_rel, ds, out_rel, flags, extra) == 0:
            break

def merge_preds(dirs, dst):
    os.makedirs(dst, exist_ok=True)
    with open(f"{dst}/predictions.jsonl", "w", encoding="utf-8") as f:
        for d in dirs:
            if os.path.exists(f"{d}/predictions.jsonl"):
                f.write(open(f"{d}/predictions.jsonl", encoding="utf-8").read())
    return dst

def gemma_ref_dir():
    d = f"{RUN_LOCAL}/report/gemma_cuoi_cu"
    os.makedirs(d, exist_ok=True)
    shutil.copy2(f"{ROOT}/tools/colab/ref/gemma_final_predictions.jsonl", f"{d}/predictions.jsonl")
    return d

def score(runs, split, tag):
    """score_run1453 trên các trang chung → {tên: CER chuẩn hoá}; bảng đủ cột ở report/<tag>_<split>.txt/.csv."""
    rep = f"{RUN_LOCAL}/report"
    os.makedirs(rep, exist_ok=True)
    args = sum((["--run", f"{k}={v}"] for k, v in runs.items()), [])
    cr.run_logged([sys.executable, "-X", "utf8", "scripts/score_run1453.py", *args, "--gt", "data/gt_v3/final",
                   "--split", split, "--common", "--csv", f"{rep}/{tag}_{split}.csv"], f"{rep}/{tag}_{split}.txt",
                  cwd=ROOT, tail=len(runs) + 2)
    return {r["run"]: float(r["cer_norm"]) for r in csv.DictReader(open(f"{rep}/{tag}_{split}.csv", encoding="utf-8"))}

# ---- đọc từng ô (bench)
SYNC_BENCH = {}
def lora_ready(m):
    """Có adapter VÀ không còn nơi khác đang ghi: mô hình train ở đây, hoặc lượt bench (Kaggle) đã đọc xong test.
    Tránh đồng bộ đè lên thư mục Kaggle đang ghi (vd LightOnOCR 1540 đang đọc lại dev/test)."""
    for base in (BENCH_LOCAL, BENCH_DRIVE):
        if os.path.isfile(f"{base}/{m}/lora_train/adapter/ft_config.json") and (
                m in TRAIN_IF_MISSING or os.path.isfile(f"{base}/{m}/lora/test/predictions.jsonl")):
            return True
    return False

def bench_dirs(m):
    """Khôi phục thư mục mô hình từ Drive và bật đồng bộ ngược — chỉ gọi khi sắp ghi (train / đọc)."""
    local, remote = f"{BENCH_LOCAL}/{m}", f"{BENCH_DRIVE}/{m}"
    if m not in SYNC_BENCH:
        os.makedirs(f"{local}/logs", exist_ok=True)
        cr.restore(remote, local)
        SYNC_BENCH[m] = cr.Syncer(local, remote, SYNC_MINUTES * 60); SYNC_BENCH[m].start()
    return local

def percell_left(out, split, src):
    rows, _ = ob.eval_rows(ROOT, split, PAGES, src=src)
    done = {r["key"] for r in ob.read_jsonl(f"{out}/{split}/cells.jsonl") if not r.get("error")}
    return sum(f"{r['sid']}#{r['idx']}" not in done for r in rows)

PC_FRAC = None   # tỉ lệ VRAM cho đọc từng ô khi chạy cạnh lượt train (None = cả GPU)

def percell_infer(m, out, splits, src, adapter, context_mode=None, engine="hf"):
    """bench_worker (vLLM hoặc HF, một tiến trình) → gộp mảnh → cells.jsonl. Ô đã đọc (kể cả lượt cũ) được bỏ qua."""
    todo = [s for s in splits if percell_left(out, s, src)]
    if not todo:
        return True
    cmd = [sys.executable, "-m", "tools.kaggle.bench_worker", "infer", "--model", m, "--phase", "lora", "--adapter", adapter,
           "--out", out, "--shard", "0", "--nshard", "1", "--splits", ",".join(todo), "--eval-src", src,
           "--deadline", str(DEADLINE), "--engine", engine, "--merged-dir", f"/content/merged_pc/{m}"] + \
          (["--gpu-frac", f"{PC_FRAC:.3f}"] if PC_FRAC else []) + \
          (["--context", CONTEXT_FILE, "--context-mode", context_mode] if context_mode else [])
    with cr.stage(f"{m}/đọc từng ô {os.path.basename(out)} {todo}"):
        rc = cr.run_logged(cmd, f"{BENCH_LOCAL}/{m}/logs/infer_{os.path.basename(out)}.log", cwd=ROOT, tail=4)
    for s in todo:
        shards = sorted(glob.glob(f"{out}/{s}/shard*"))
        if shards:
            ob.merge_cells(shards, f"{out}/{s}")
    left = {s: percell_left(out, s, src) for s in todo}
    cr.log(f"  [{m}] rc={rc}, còn thiếu {left}")
    return rc == 0 and not any(left.values())

def percell_metrics(m, variant, out, split, src):
    """Hai dòng: không / có chặn vòng lặp (cùng cells.jsonl). Trang thiếu dự đoán tính là rỗng (không bỏ trang khó)."""
    _, ids = ob.eval_rows(ROOT, split, PAGES, src=src)
    meta = ob.page_meta(ROOT, split, src)
    res = []
    for lg, name in ((False, "predictions.jsonl"), (True, "predictions_lg.jsonl")):
        n = ob.write_predictions(f"{out}/{split}", PAGES, ids, meta, loop_guard=lg, name=name)
        preds = {r["sample_id"]: r["prediction"] for r in ob.read_jsonl(f"{out}/{split}/{name}")}
        preds.update({s: "" for s in ids if s not in preds})
        res.append({"model": m, "variant": variant + ("+chan_lap" if lg else ""), "split": split, "pages": f"{n}/{len(ids)}",
                    **ob.corpus_metrics(PAGES, preds)})
    return res

# ---- ảnh ô theo từng cách che gạch: xuất NỀN trên CPU ngay từ đầu phiên (GPU đang bận Gemma), các pha sau chỉ chờ
import threading
PC_STRIKE = {"cuoi": ("models/strike_seg_unet_r18.pt", False), "unet2": ("models/strike_seg_unet_r18_v2.pt", False),
             "grow": ("models/strike_seg_unet_r18.pt", True), "unet2_grow": ("models/strike_seg_unet_r18_v2.pt", True)}
EXPORT_DONE = {}   # (src, split) -> Event: lượt xuất nền của cặp này đã kết thúc (thành công hay lỗi)

def export_job(src, split, ckpt, grow):
    """U-Net bước 2b chạy trên CPU cho MỌI lượt xuất: không tranh VRAM với vLLM / train, và mọi cách che xuất trên cùng
    thiết bị. Xong mới ghi dấu .done, nên jsonl dở của phiên bị ngắt không bị dùng nhầm."""
    done = f"{ROOT}/data/{src}/{split}.done"
    if os.path.isfile(done):
        return True
    log = f"{LOGS}/export_{src}_{split}.log"
    cmd = [sys.executable, "-X", "utf8", "scripts/export_v8_final_inputs.py", "--splits", split, "--out", f"data/{src}",
           "--workers", "4", "--unet", ckpt] + (["--grow"] if grow else [])
    with open(log, "a", encoding="utf-8") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"})
    if rc == 0 and os.path.isfile(f"{ROOT}/data/{src}/{split}.jsonl"):
        open(done, "w").close()
        return True
    cr.log(f"xuất ảnh ô {src}/{split} lỗi (rc={rc}), xem {log}")
    return False

def prefetch_exports():
    order = [("cuoi", "dev")] + [(s, sp) for sp in ("dev", "train", "test") for s in PC_STRIKE
                                 if s != "cuoi" or sp == "train"]
    jobs = [(f"pc_{s}", sp, *PC_STRIKE[s]) for s, sp in order]
    for src, sp, *_ in jobs:
        EXPORT_DONE[(src, sp)] = threading.Event()
    def worker():
        for src, sp, ckpt, grow in jobs:
            try:
                export_job(src, sp, ckpt, grow)
            finally:
                EXPORT_DONE[(src, sp)].set()
    threading.Thread(target=worker, daemon=True).start()
    cr.log(f"xuất nền {len(jobs)} bộ ảnh ô trên CPU: {[f'{s}/{sp}' for s, sp, *_ in jobs]}")

def export_inputs(src, split, ckpt, grow):
    ev = EXPORT_DONE.get((src, split))
    if ev is not None and not ev.is_set():
        with cr.stage(f"chờ xuất nền {src}/{split}"):
            ev.wait()
    assert export_job(src, split, ckpt, grow), f"xuất ảnh ô {src}/{split} lỗi"

if PHASES["percell"]:
    prefetch_exports()
'''

CELL3 = r'''# 3. P1 — Gemma + phần mới trên dev (80 GB). Giai đoạn A: cách che gạch; giai đoạn B: bối cảnh đề trên cách che tốt nhất.
from google.colab import userdata
STRIKE = {"cuoi": ("--strike-mode", "erase"),                                          # cấu hình cuối (U-Net v1)
          "unet2": ("--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18_v2.pt"),
          "grow": ("--strike-mode", "erase", "--erase-grow"),
          "unet2_grow": ("--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18_v2.pt", "--erase-grow")}
GEMMA_SERVED = f"gemma-4-31b-it-{GEMMA_TAG}"
GEMMA_ARGS = ["--max-model-len", "16384", "--max-num-seqs", "48", "--max-num-batched-tokens", "32768",
              "--enable-chunked-prefill", "--mm-processor-kwargs", json.dumps({"max_soft_tokens": 1120}), "--quantization", "fp8"]

def gemma_up():
    """Gộp LoRA cấu hình cuối vào Gemma bf16 (tiến trình con, ~58 GB ổ đĩa) rồi bật vLLM fp8 như lượt cuối."""
    merged = f"/content/merged_gemma_{GEMMA_TAG}"
    if not os.path.isfile(f"{merged}/config.json"):
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        ad = f"/content/ft_lora/{GEMMA_TAG}/adapter"
        cr.copy_tree(f"{BASE}/ft_lora/{GEMMA_TAG}/adapter", ad)
        assert os.path.isfile(f"{ad}/adapter_config.json"), f"thiếu KLTN/ft_lora/{GEMMA_TAG}/adapter"
        code = ("import torch\nfrom transformers import AutoModelForImageTextToText, AutoProcessor\nfrom peft import PeftModel\n"
                f"b = AutoModelForImageTextToText.from_pretrained({GEMMA_BASE!r}, torch_dtype=torch.bfloat16, device_map='cuda')\n"
                f"m = PeftModel.from_pretrained(b, {ad!r}).merge_and_unload()\n"
                f"m.save_pretrained({merged!r}, safe_serialization=True, max_shard_size='5GB')\n"
                f"AutoProcessor.from_pretrained({GEMMA_BASE!r}).save_pretrained({merged!r})\n")
        with cr.stage("gộp LoRA Gemma"):
            assert cr.run_logged([sys.executable, "-c", code], f"{LOGS}/merge_gemma.log", tail=4) == 0, "gộp lỗi"
    os.environ.pop("VLLM_DISABLE_THINKING", None)
    if not vllm_alive():
        start_vllm(merged, GEMMA_SERVED, GEMMA_ARGS, "gemma")

def dev_variant(name, flags, context=None):
    out_rel = f"{RUN_REL}/gemma_dev/{name}"
    run_v8_retry(write_cfg(GEMMA_SERVED, f"gemma_{name}", context), "run1453", out_rel, flags, ("--ids", "dev_ids.txt"))
    return f"{ROOT}/{out_rel}"

if PHASES["gemma_dev"] and "gemma_choice" not in DEC:
    gemma_up()
    dirs = {name: dev_variant(name, flags) for name, flags in STRIKE.items()}
    cer = score(dirs, "dev", "gemma_dev_A")
    best = min(cer, key=cer.get)
    best = best if cer["cuoi"] - cer[best] >= DEV_MARGIN else "cuoi"
    cr.log(f"Giai đoạn A (dev): {cer} → chọn {best}")
    dirs_b = {best: dirs[best], **{f"{best}+ctx_{c}": dev_variant(f"{best}_ctx_{c}", STRIKE[best], c) for c in ("v2", "kyhieu")}}
    cer_b = score(dirs_b, "dev", "gemma_dev_B")
    best_b = min(cer_b, key=cer_b.get)
    best_b = best_b if cer_b[best] - cer_b[best_b] >= DEV_MARGIN else best
    ctx = best_b.split("+ctx_")[1] if "+ctx_" in best_b else None
    decide("gemma_dev_cer", {**cer, **cer_b})
    decide("gemma_choice", {"strike": best, "context": ctx, "changed": best != "cuoi" or ctx is not None})
    SYNC_RUN.sync_now()
print(json.dumps(DEC.get("gemma_choice"), ensure_ascii=False))
'''

CELL4 = r'''# 4. P2 — Gemma biến thể đã chọn trên 2.174 trang có nhãn (chỉ khi khác cấu hình cuối) + so với cấu hình cuối cũ
CH = DEC.get("gemma_choice") or {"strike": "cuoi", "context": None, "changed": False}
FULL_REL = f"{RUN_REL}/gemma_full"
if PHASES["gemma_full"] and CH["changed"] and not DEC.get("gemma_full_done"):
    gemma_up()
    cfg_rel = write_cfg(GEMMA_SERVED, "gemma_full", CH["context"])
    for ds in ("run1453", "baigiai"):
        run_v8_retry(cfg_rel, ds, f"{FULL_REL}/{ds}", STRIKE[CH["strike"]])
    merge_preds([f"{ROOT}/{FULL_REL}/{ds}" for ds in ("run1453", "baigiai")], f"{ROOT}/{FULL_REL}/report/merged")
    decide("gemma_full_cer", {sp: score({"cuoi_cu": gemma_ref_dir(), "moi": f"{ROOT}/{FULL_REL}/report/merged"}, sp,
                                        "gemma_full") for sp in ("test", "dev", "train")})
    decide("gemma_full_done", True)
    SYNC_RUN.sync_now()
if vllm_alive():
    stop_vllm()
shutil.rmtree(f"/content/merged_gemma_{GEMMA_TAG}", ignore_errors=True)     # trả ~58 GB ổ đĩa cho các pha sau
shutil.rmtree("/content/hf_cache/hub/models--google--gemma-4-31B-it", ignore_errors=True)
print(json.dumps(DEC.get("gemma_full_cer"), ensure_ascii=False))
'''

CELL5 = r'''# 6. Ảnh ô cho phần đọc từng ô theo từng cách che gạch (cùng 4 cách như Gemma), xuất bằng chính U-Net bước 2b của
#    pipeline (không cần lượt Gemma; đã xuất nền từ cell 2). "cuoi" dev/test = data/v8_final_inputs của bench cũ.
#    Ảnh lưu ở ổ của phiên (tất định): phiên sau thiếu thì xuất lại.
def pc_src(strike, split):
    """data/<src> chứa ảnh ô của `split` theo cách che `strike` (xuất nếu thiếu)."""
    if strike == "cuoi" and split in ("dev", "test"):
        return ob.EVAL_SRC
    export_inputs(f"pc_{strike}", split, *PC_STRIKE[strike])
    return f"pc_{strike}"

if PHASES["percell"] and "export_check" not in DEC:
    # U-Net chạy trực tiếp phải tái lập ảnh ô của cấu hình cuối: so số ô bị che từng trang dev với khung đã lưu
    export_inputs("pc_cuoi", "dev", *PC_STRIKE["cuoi"])
    a = {r["id"]: r.get("erased_cells", 0) for r in ob.read_jsonl(f"{ROOT}/data/pc_cuoi/dev.jsonl")}
    b = {r["id"]: r.get("erased_cells", 0) for r in ob.read_jsonl(f"{ROOT}/data/{ob.EVAL_SRC}/dev.jsonl")}
    same = sum(a.get(k) == v for k, v in b.items())
    decide("export_check", f"{same}/{len(b)} trang dev cùng số ô bị che với cấu hình cuối")
    if same < 0.95 * len(b):
        cr.log("CẢNH BÁO: U-Net chạy lại lệch khung đã lưu (> 5% trang) — so sánh cách che vẫn công bằng vì mọi biến thể "
               "mới đều xuất cùng cách, nhưng mốc 'cuoi' dev/test là ảnh cũ")
'''

CELL6 = r'''# 5. P4 — train LoRA cho mô hình còn thiếu adapter (mặc định LightOnOCR độ phân giải cao). Cùng cấu hình bench:
#    r16/α32 mọi lớp tuyến tính (cả phần nhìn), 2 epoch, lô hiệu dụng spec["train_bs"], giữ checkpoint loss dev tốt nhất;
#    học tiếp từ checkpoint trên Drive nếu phiên trước bị ngắt.
#    PARALLEL_TRAIN: train chạy NỀN; khi lượt train đã dò xong lô (VRAM ổn định), phần VRAM còn trống (trừ 8 GB dự phòng)
#    được giao cho P5 đọc các mô hình khác. Còn trống dưới 20% thì P5 chờ train xong rồi dùng cả GPU.
TRAIN_DONE, PARALLEL_OK = {}, False

def gpu_free_frac(train_log_text="", margin_gb=8):
    """Phần VRAM giao cho đọc từng ô = min(đang trống lúc đo, tổng − 1,15 × đỉnh VRAM lượt train đã dò trên các mẫu NẶNG
    NHẤT) − dự phòng. Chỉ đo nvidia-smi thì dễ thiếu: vài phút đầu train chưa gặp lô nặng, về sau train sẽ OOM."""
    used, total = map(int, subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                                    "--format=csv,noheader,nounits"], text=True).split(","))
    import re
    peaks = re.findall(r"lô \d+: VRAM đỉnh ([\d.]+) GB", train_log_text)
    reserve = max(used, 1.15 * float(peaks[-1]) * 1024 if peaks else used)
    return max(0.0, (total - reserve - margin_gb * 1024) / total)

def train_one(m):
    local = bench_dirs(m)
    cmd = [sys.executable, "-m", "tools.kaggle.bench_worker", "train", "--model", m, "--out", f"{local}/lora_train",
           "--epochs", str(EPOCHS), "--r", str(LORA_R), "--alpha", str(LORA_ALPHA), "--synth", "1", "--ext", "1",
           "--n-ext", "1000", "--deadline", str(DEADLINE)]
    rc = cr.run_logged(cmd, f"{local}/logs/train_a100.log", cwd=ROOT, tail=10)
    SYNC_BENCH[m].sync_now()
    cr.log(f"[{m}] train rc={rc}; adapter {'xong' if lora_ready(m) else 'chưa xong → chạy lại notebook để học tiếp'}")

need = [m for m in TRAIN_IF_MISSING if PHASES["train"] and not lora_ready(m) and time.time() < DEADLINE]
for m in need:
    bench_dirs(m)
    TRAIN_DONE[m] = threading.Event()

def train_all():
    for m in need:
        try:
            train_one(m)
        finally:
            TRAIN_DONE[m].set()

# song song chỉ khi train MỘT mô hình: mô hình train thứ hai sẽ dò lô trong lúc đọc từng ô đang giữ VRAM → dễ OOM
if len(need) == 1 and PARALLEL_TRAIN and PHASES["percell"]:
    logf = f"{BENCH_LOCAL}/{need[0]}/logs/train_a100.log"
    start = os.path.getsize(logf) if os.path.exists(logf) else 0
    threading.Thread(target=train_all, daemon=True).start()
    with cr.stage(f"chờ {need[0]} dò xong lô train"):
        for _ in range(180):      # tối đa 30 phút: nạp mô hình + dò lô trên các mẫu nặng nhất
            time.sleep(10)
            text = open(logf, encoding="utf-8", errors="replace").read()[start:] if os.path.exists(logf) else ""
            if "lô hiệu dụng" in text or TRAIN_DONE[need[0]].is_set():
                break
        time.sleep(180)           # vài bước train thật để VRAM của lượt train lên mức ổn định
    frac = gpu_free_frac(text)
    PARALLEL_OK = frac >= 0.2 and not TRAIN_DONE[need[0]].is_set()
    PC_FRAC = frac if PARALLEL_OK else None
    cr.log(f"VRAM còn trống cho đọc từng ô khi đang train: {frac:.0%} → {'song song' if PARALLEL_OK else 'chờ train xong'}")
elif need:
    with cr.stage("train (A100)"):
        train_all()
'''

CELL7 = r'''# 7. P5 — đọc từng ô với cùng các thử nghiệm như Gemma, chọn trên dev:
#    A: 4 cách che gạch (U-Net v1 / v2, có / không nới vùng che); B: bối cảnh đầy đủ / chỉ bảng ký hiệu trên cách che tốt
#    nhất. Biến thể chỉ được chọn khi hơn mốc ≥ DEV_MARGIN (so bản có chặn vòng lặp). Sau đó cấu hình cuối cũ và cấu hình
#    chọn được đọc cả train + dev + test. Mỗi lượt chấm 2 bản: không / có chặn vòng lặp.
#    Bảng ở đây (ob.corpus_metrics) để quyết định nhanh; số cho khóa luận chấm lại bằng scripts/report_ocr_bench.py.
import pandas as pd
PERCELL = DEC.get("percell", [])
CHOICE = DEC.get("percell_choice", {})
ENGINE = DEC.get("percell_engine", {})
done_keys = {(r["model"], r["variant"].replace("+chan_lap", ""), r["split"]) for r in PERCELL}

def pc_run(m, local, ad, strike, ctx, split, engine="hf"):
    """Đọc `split` theo (cách che, bối cảnh) → chấm → CER chuẩn hoá có chặn vòng lặp; None nếu chưa đọc xong.
    Lượt vLLM ghi ở <mô hình>/vllm/... và mang hậu tố @vllm, không trộn với lượt HF cũ."""
    global PERCELL
    if split == "train":
        ctx = None                     # 34 đề train không có bối cảnh → giống hệt không bối cảnh
    variant = f"{strike}+{ctx or 'none'}" + ("@vllm" if engine == "vllm" else "")
    base = f"{local}/vllm" if engine == "vllm" else local
    out = f"{base}/lora" if (strike, ctx) == ("cuoi", None) else f"{base}/pc_{strike}_{ctx or 'none'}"
    if (m, variant, split) not in done_keys:
        src = pc_src(strike, split)
        if not percell_infer(m, out, (split,), src, ad, ctx, engine):
            return None
        PERCELL += percell_metrics(m, variant, out, split, src)
        done_keys.add((m, variant, split))
        decide("percell", PERCELL)
    return next(r["cer_norm"] for r in PERCELL
                if r["model"] == m and r["variant"] == variant + "+chan_lap" and r["split"] == split)

def pick_engine(m, local, ad):
    """vLLM chỉ được dùng khi trên dev (cấu hình cuối) nó cho CER lệch HF không quá VLLM_TOL VÀ thật sự chạy bằng vLLM
    (bench_worker ghi engine.txt; vLLM lỗi thì tự quay về HF)."""
    if PERCELL_ENGINE != "auto":
        return PERCELL_ENGINE
    if m not in ENGINE:
        hf = pc_run(m, local, ad, "cuoi", None, "dev", "hf")
        vl = pc_run(m, local, ad, "cuoi", None, "dev", "vllm")
        if hf is None or vl is None:
            return "hf"
        mark = f"{local}/vllm/lora/dev/shard0/engine.txt"
        ran = open(mark).read().strip() if os.path.exists(mark) else "hf"
        ok = ran == "vllm" and abs(vl - hf) <= VLLM_TOL
        ENGINE[m] = {"engine": "vllm" if ok else "hf", "dev_hf": hf, "dev_vllm": vl, "vllm_ran": ran == "vllm"}
        decide("percell_engine", ENGINE)
        cr.log(f"[{m}] dev cấu hình cuối: HF {hf:.2f} / vLLM {vl:.2f} → đọc bằng {ENGINE[m]['engine']}")
    return ENGINE[m]["engine"]

def process(m):
    local = bench_dirs(m)
    ad = f"{local}/lora_train/adapter"
    if m not in CHOICE:
        eng = pick_engine(m, local, ad)
        cer = {s: pc_run(m, local, ad, s, None, "dev", eng) for s in PC_STRIKE}
        if None in cer.values():
            cr.log(f"[{m}] dev chưa đọc xong (hết giờ?) → chạy lại notebook"); return
        best = min(cer, key=cer.get)
        best = best if cer["cuoi"] - cer[best] >= DEV_MARGIN else "cuoi"
        cer_b = {c: pc_run(m, local, ad, best, c, "dev", eng) for c in ("full", "kyhieu")}
        if None in cer_b.values():
            cr.log(f"[{m}] dev chưa đọc xong (hết giờ?) → chạy lại notebook"); return
        ctx = min(cer_b, key=cer_b.get)
        ctx = ctx if cer[best] - cer_b[ctx] >= DEV_MARGIN else None
        CHOICE[m] = {"strike": best, "context": ctx, "engine": eng,
                     "dev": {**cer, **{f"{best}+{c}": v for c, v in cer_b.items()}}}
        decide("percell_choice", CHOICE)
        cr.log(f"[{m}] chọn trên dev: che {best}, bối cảnh {ctx or 'không'} ({eng})")
    ch = CHOICE[m]
    for strike, ctx in dict.fromkeys([("cuoi", None), (ch["strike"], ch["context"])]):
        for sp in ("dev", "test", "train"):
            if pc_run(m, local, ad, strike, ctx, sp, ch.get("engine", "hf")) is None:
                break
    SYNC_BENCH[m].sync_now()

if PHASES["percell"]:
    later = [m for m in PERCELL_MODELS if m in TRAIN_DONE]       # đang train ở P4: đọc sau khi train xong
    if TRAIN_DONE and not PARALLEL_OK:
        with cr.stage("chờ train xong (không đủ VRAM để đọc song song)"):
            for ev in TRAIN_DONE.values():
                ev.wait()
        PC_FRAC = None
    for m in PERCELL_MODELS:
        if m in later:
            continue
        if not lora_ready(m):
            cr.log(f"[{m}] chưa có adapter / nơi khác chưa đọc xong → bỏ qua (chạy lại notebook sau)")
            continue
        process(m)
    if later:
        with cr.stage(f"chờ train {later}"):
            for ev in TRAIN_DONE.values():
                ev.wait()
        PC_FRAC = None                                           # train xong: cả GPU cho đọc từng ô
        for m in later:
            if lora_ready(m):
                process(m)
            else:
                cr.log(f"[{m}] train chưa xong → chạy lại notebook để học tiếp")
display(pd.DataFrame(PERCELL))
'''

CELL9 = r'''# 9. P7 — bảng tổng hợp → Drive (KLTN/results_1026_v8/<RUN_ID>/report/tong_hop.{csv,txt})
if PHASES["report"]:
    rep = f"{RUN_LOCAL}/report"
    os.makedirs(rep, exist_ok=True)
    rows = [{"model": "gemma", "variant": k, "split": "dev", "cer_norm": v} for k, v in (DEC.get("gemma_dev_cer") or {}).items()]
    for sp, d in (DEC.get("gemma_full_cer") or {}).items():
        rows += [{"model": "gemma_full", "variant": k, "split": sp, "cer_norm": v} for k, v in d.items()]
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(DEC.get("percell", []))], ignore_index=True)
    df.to_csv(f"{rep}/tong_hop.csv", index=False)
    open(f"{rep}/tong_hop.txt", "w", encoding="utf-8").write(
        f"Tổng hợp {RUN_ID}\nGemma chọn: {json.dumps(DEC.get('gemma_choice'), ensure_ascii=False)}\n"
        f"Đọc từng ô chọn: {json.dumps(DEC.get('percell_choice'), ensure_ascii=False)}\n"
        f"Cách đọc (vLLM/HF, CER dev cấu hình cuối): {json.dumps(DEC.get('percell_engine'), ensure_ascii=False)}\n"
        f"Kiểm xuất ảnh ô: {DEC.get('export_check')}\n\n" + df.to_string(index=False))
    SYNC_RUN.sync_now()
    for s in SYNC_BENCH.values():
        s.sync_now()
    display(df)
'''


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> int:
    code = [CELL0, CELL1, CELL2, CELL3, CELL4, CELL6, CELL5, CELL7, CELL9]   # train bắt đầu trước khi chờ xuất ảnh ô
    for i, s in enumerate(code):
        compile(s, f"cell{i}", "exec")
    nb = {"cells": [cell(MD, "markdown")] + [cell(s) for s in code],
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm", "gpuType": "A100"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = Path(__file__).resolve().parents[2] / "notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
