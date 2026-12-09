"""Sinh notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb: Qwen3-VL-8B / OCRia-1 / LightOnOCR-3-1B (adapter LoRA của bench đọc từng ô)
SUY LUẬN qua đúng pipeline của Gemma ở cấu hình cuối (scripts/run_pipeline_v8.py --strike-mode erase, cùng config,
câu lệnh, U-Net, Bước 5) bằng server vLLM — không train gì thêm.

python -X utf8 tools/colab/make_pipeline_bench_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

MD = """# Pipeline của Gemma (cấu hình cuối) cho các mô hình OCR mã nguồn mở — chỉ suy luận

Mỗi mô hình dùng **adapter LoRA đã train ở bench đọc từng ô** (`KLTN/ocr_bench/kaggle_ocr_v1/<model>/lora_train/adapter`),
gộp vào trọng số bf16 rồi chạy trên vLLM, đi qua **đúng pipeline của Gemma ở cấu hình cuối** (lượt `v9_full_erase_20261119`):
cứu trang, kéo dài ô cuối, U-Net che chữ gạch, cùng config/câu lệnh `configs_1026/gemma-4-31b-it-v8.yaml`, Bước 4 tắt,
Bước 5 hậu xử lý. Chỉ khác mô hình đọc. Không train gì thêm. `ADAPTER = "base"` để chạy mô hình gốc thay vì bản LoRA.

**Chạy:** Runtime → Change runtime type → **A100 GPU** → Runtime → **Run all**. Bị ngắt: Run all lại, trang đã xong được bỏ qua.
Không chạy cùng lúc với notebook khác dùng chung GPU (Colab chỉ có một GPU).

**Kết quả trên Drive:** `KLTN/results_1026_v8/v12_<model>_<ADAPTER>_pipeline/{run1453,baigiai}/predictions.jsonl`
(+ `trace_v8.jsonl`, `errors.jsonl`, `stage_log.jsonl`), điểm ở `.../report/score_{test,dev}.txt` (so với Gemma cấu hình cuối
trên cùng trang). Trang không đọc được (đầu ra hỏng) nằm trong `errors.jsonl`; khi tổng hợp cho khóa luận tính là dự đoán rỗng.
"""

CELL0 = r'''# 0. Cấu hình · mount Drive · giải nén code + dữ liệu · kiểm tra file
MODELS_RUN = ["qwen3_vl_8b", "ocria_1"]   # thêm "lightonocr_3_1b" khi adapter LoRA của nó xong
ADAPTER = "lora"                          # "lora" = adapter bench đọc từng ô; "base" = mô hình gốc (zero-shot)
RUN_TAG = "kaggle_ocr_v1"                 # adapter ở KLTN/ocr_bench/<RUN_TAG>/<model>/lora_train/adapter
DATASETS = ["run1453", "baigiai"]         # 1453 + 721 trang có nhãn
EXTRA_FLAGS = ("--strike-mode", "erase")  # = cấu hình cuối của Gemma; cứu trang + kéo dài ô cuối bật mặc định
SMOKE_N = 3                               # số trang chạy thử mỗi bộ trước khi chạy hết
# Trang 2313×1816 ở độ phân giải gốc ≈ 4.100 token ảnh (Qwen/OCRia, 32 px/token) + tới 6 ô cắt + câu lệnh + 4.096 token ra
MAX_MODEL_LEN = {"qwen3_vl_8b": 24576, "ocria_1": 24576, "lightonocr_3_1b": 16384}
GPU_MEM_UTIL = 0.90
NUM_WORKERS = 32
SYNC_MINUTES = 5
KLTN_FOLDER_ID = ""                        # (tuỳ chọn) dán ID thư mục KLTN nếu dùng lối tắt Drive; để trống sẽ tự tìm trong My Drive
BASE_OVERRIDE = ""                        # không tự tìm được thư mục KLTN: dán đường dẫn
CODE_SOURCE = "drive"                     # "drive" = giải nén code/kltn_code.zip; "github" = git clone GITHUB_REPO
GITHUB_REPO = "https://github.com/Alyn121/HTR.git"
GITHUB_BRANCH = "main"

import os, sys, glob, json, time, shutil, subprocess
os.environ.update(HF_HOME="/content/hf_cache", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
                  VLLM_DISABLE_THINKING="1")   # OCRia (Qwen3.5) mặc định bật suy nghĩ → tắt như khi đọc từng ô
from google.colab import drive
drive.mount("/content/drive")

def find_base():
    if BASE_OVERRIDE:
        return BASE_OVERRIDE
    ok = lambda d: os.path.isfile(os.path.join(d, "code", "kltn_code.zip"))
    if KLTN_FOLDER_ID:
        sc = f"/content/drive/.shortcut-targets-by-id/{KLTN_FOLDER_ID}"
        for d in [sc] + glob.glob(f"{sc}/*"):
            if os.path.isdir(d) and ok(d):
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
    if not os.path.isfile(f"{ROOT}/models/strike_seg_unet_r18.pt") and os.path.isfile(f"{BASE}/code/kltn_code.zip"):
        subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_code.zip", "models/*", "-d", ROOT], check=True)
else:
    os.makedirs(ROOT, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_code.zip", "-d", ROOT], check=True)   # code luôn lấy bản mới
for z, probe in [("run1453.zip", "data/baigiai_2026_10_26_run1453/images/test"), ("ft_data.zip", "data/gt_v3/final"),
                 ("infer_extra.zip", "data/baigiai/labels/test")]:
    if os.path.exists(f"{BASE}/data/{z}") and not os.path.exists(f"{ROOT}/{probe}"):
        subprocess.run(["unzip", "-q", "-o", f"{BASE}/data/{z}", "-d", ROOT], check=True)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr

RUN_REL = {m: f"results_1026_v8/v12_{m}_{ADAPTER}_pipeline" for m in MODELS_RUN}
LOGS = f"{ROOT}/results_1026_v8/_pipeline_bench_logs"
cr.setup(LOGS)
need = ["scripts/run_pipeline_v8.py", "scripts/score_run1453.py", "src/v8_dl_suite.npz", "models/strike_seg_unet_r18.pt",
        "configs_1026/gemma-4-31b-it-v8.yaml", "tools/colab/ref/gemma_final_predictions.jsonl", "data/gt_v3/splits.json",
        "data/baigiai_2026_10_26_run1453/metadata.csv", "data/baigiai/metadata.csv"]
missing = [p for p in need if not os.path.exists(f"{ROOT}/{p}")]
if "VLLM_DISABLE_THINKING" not in open(f"{ROOT}/scripts/run_pipeline_1026.py", encoding="utf-8").read():
    missing.append("code/kltn_code.zip là bản cũ (chưa có VLLM_DISABLE_THINKING): đóng gói lại và tải lên Drive")
if missing:
    raise SystemExit("THIẾU FILE:\n  - " + "\n  - ".join(missing))
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                              text=True).strip()
name, mem, cap = [x.strip() for x in gpu.splitlines()[0].split(",")]
assert int(mem) > 39000 and float(cap) >= 8.0, f"Cần A100 (≥ 40 GB, bf16): đang có {name} {mem} MiB"
cr.log(f"===== PIPELINE GEMMA CHO {MODELS_RUN} ({ADAPTER}) | GPU {name} {mem} MiB | DRIVE {BASE}")
'''

CELL1 = r'''# 1. Cài thư viện (vLLM kèm transformers của nó; peft để gộp adapter) + tự kiểm U-Net (thiếu torchvision thì
#    pipeline âm thầm quay về luật → kết quả không còn là cấu hình cuối)
with cr.stage("install"):
    rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm", "peft", "python-dotenv", "pyyaml", "rich",
                        "rapidfuzz", "jiwer", "pandas", "pillow", "numpy", "matplotlib"], f"{LOGS}/install.log", tail=5)
    assert rc == 0, f"pip lỗi, xem {LOGS}/install.log"
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    cr.run_logged([sys.executable, "-c", "import vllm, transformers, peft, torchvision; print('vllm', vllm.__version__, "
                   "'| transformers', transformers.__version__, '| peft', peft.__version__, '| torchvision', torchvision.__version__)"],
                  f"{LOGS}/install.log", tail=1)
with cr.stage("selftest_unet"):
    rc = cr.run_logged([sys.executable, "-c", "from src.strike_seg import StrikeSeg; s = StrikeSeg.load(device='cpu'); "
                        "assert s is not None, 'không nạp được U-Net'; print('U-Net ok, ngưỡng', s.th, s.th_high)"],
                       f"{LOGS}/selftest.log", cwd=ROOT, tail=2)
    assert rc == 0, f"U-Net lỗi, xem {LOGS}/selftest.log"
'''

CELL2 = r'''# 2. Hàm: gộp adapter · bật/tắt vLLM · chạy pipeline một bộ · chấm điểm so với Gemma cấu hình cuối
import urllib.request, base64, yaml
from tools.colab import ocr_bench as ob

def prepare_weights(m):
    """lora: gộp adapter vào bf16 trong tiến trình con (trả GPU sạch) → thư mục cho vLLM. base: id HuggingFace."""
    spec = ob.MODELS[m]
    if ADAPTER == "base":
        return spec["id"]
    out = f"/content/merged_{m}"
    if os.path.isfile(f"{out}/config.json"):
        return out
    ad = f"/content/adapters/{m}"
    cr.copy_tree(f"{BASE}/ocr_bench/{RUN_TAG}/{m}/lora_train/adapter", ad)
    assert os.path.isfile(f"{ad}/adapter_config.json"), f"chưa có adapter: KLTN/ocr_bench/{RUN_TAG}/{m}/lora_train/adapter"
    code = f"from tools.colab import ocr_bench as ob; ob.merge_adapter(ob.MODELS[{m!r}], {ad!r}, {out!r})"
    with cr.stage(f"{m}/merge_adapter"):
        rc = cr.run_logged([sys.executable, "-c", code], f"{LOGS}/merge_{m}.log", cwd=ROOT, tail=6)
    assert rc == 0 and os.path.isfile(f"{out}/config.json"), f"gộp adapter lỗi, xem {LOGS}/merge_{m}.log"
    return out

def vllm_alive():
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=5)
        return True
    except Exception:
        return False

def stop_vllm():
    subprocess.run(["pkill", "-f", "vllm serve"], check=False)
    for _ in range(60):
        if not vllm_alive():
            break
        time.sleep(2)
    time.sleep(5)   # chờ GPU được trả

def start_vllm(m, path):
    stop_vllm()
    cmd = ["vllm", "serve", path, "--served-model-name", m, "--port", "8000", "--max-model-len", str(MAX_MODEL_LEN[m]),
           "--gpu-memory-utilization", str(GPU_MEM_UTIL), "--max-num-seqs", "32", "--enable-prefix-caching",
           "--limit-mm-per-prompt", json.dumps({"image": 7})] + (["--trust-remote-code"] if ob.MODELS[m].get("trust") else [])
    with cr.stage(f"{m}/vllm_start"):
        log = open(f"{LOGS}/vllm_{m}.log", "a")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        for _ in range(240):
            if vllm_alive():
                break
            if proc.poll() is not None:
                raise RuntimeError("vLLM thoát:\n" + "".join(open(f"{LOGS}/vllm_{m}.log").readlines()[-40:]))
            time.sleep(10)
        else:
            raise TimeoutError(f"vLLM chưa sẵn sàng sau 40 phút, xem {LOGS}/vllm_{m}.log")
        img = sorted(glob.glob(f"{ROOT}/data/baigiai_2026_10_26_run1453/images/test/*.png"))[0]
        body = {"model": m, "max_tokens": 64, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(img, "rb").read()).decode()}},
                    {"type": "text", "text": "Chép dòng chữ viết tay đầu tiên."}]}]}
        req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        ans = json.loads(urllib.request.urlopen(req, timeout=600).read())
        cr.log(f"[{m}] vLLM trả lời thử: {ans['choices'][0]['message']['content'][:120]!r}")

def write_config(m):
    """Đúng config của Gemma ở cấu hình cuối; chỉ đổi tên mô hình phục vụ."""
    cfg = yaml.safe_load(open(f"{ROOT}/configs_1026/gemma-4-31b-it-v8.yaml", encoding="utf-8"))
    cfg.update(model=m, max_concurrency=NUM_WORKERS, enable_pass2_reask=False, output=RUN_REL[m])
    rel = f"configs_1026/{m}-v8-pipeline-colab.yaml"
    yaml.safe_dump(cfg, open(f"{ROOT}/{rel}", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False, width=10**6)
    return rel

def run_v8(m, config_rel, ds, out_rel, extra=()):
    with cr.stage(f"{m}/pipeline {ds} -> {out_rel}"):
        rc = cr.run_logged([sys.executable, "-X", "utf8", "scripts/run_pipeline_v8.py", "--config", config_rel,
                            "--openai-base", "http://localhost:8000/v1", "--dataset", ds, "--out", out_rel,
                            "--workers", str(NUM_WORKERS), *EXTRA_FLAGS, *extra],
                           f"{LOGS}/run_{m}_{ds}{'_smoke' if extra else ''}.log", cwd=ROOT, tail=6)
    st = cr.status(f"{ROOT}/{out_rel}")
    cr.log(f"  [{m}/{ds}] {st['ok']} trang OK, {st['failed']} trang lỗi {st['errors'] or ''}")
    return rc, st

def score(m):
    rep = f"{ROOT}/{RUN_REL[m]}/report"
    os.makedirs(f"{rep}/merged", exist_ok=True)
    os.makedirs(f"{rep}/gemma", exist_ok=True)
    with open(f"{rep}/merged/predictions.jsonl", "w", encoding="utf-8") as f:
        for ds in DATASETS:
            p = f"{ROOT}/{RUN_REL[m]}/{ds}/predictions.jsonl"
            if os.path.exists(p):
                f.write(open(p, encoding="utf-8").read())
    shutil.copy2(f"{ROOT}/tools/colab/ref/gemma_final_predictions.jsonl", f"{rep}/gemma/predictions.jsonl")
    for split in ("test", "dev"):
        cr.run_logged([sys.executable, "-X", "utf8", "scripts/score_run1453.py", "--run", f"{m}={rep}/merged",
                       "--run", f"gemma_cuoi={rep}/gemma", "--gt", "data/gt_v3/final", "--split", split, "--common",
                       "--csv", f"{rep}/score_{split}.csv"], f"{rep}/score_{split}.txt", cwd=ROOT, tail=8)
'''

CELL3 = r'''# 3. Từng mô hình: gộp adapter → vLLM → chạy thử SMOKE_N trang/bộ → chạy hết → chấm → đồng bộ Drive
for m in MODELS_RUN:
    local, remote = f"{ROOT}/{RUN_REL[m]}", f"{BASE}/{RUN_REL[m]}"
    cr.restore(remote, local)
    path = prepare_weights(m)
    start_vllm(m, path)
    config_rel = write_config(m)
    syncer = cr.Syncer(local, remote, interval=SYNC_MINUTES * 60)
    syncer.start()
    try:
        for ds in DATASETS:   # mô hình nhỏ có thể làm hỏng định dạng vài trang; dừng chỉ khi KHÔNG trang nào chạy được
            _, st = run_v8(m, config_rel, ds, f"{RUN_REL[m]}/_smoke/{ds}", ("--limit", str(SMOKE_N), "--verbose-stages"))
            assert st["ok"] > 0, f"{m}/{ds}: không trang thử nào chạy được, xem {LOGS}/run_{m}_{ds}_smoke.log"
        for ds in DATASETS:
            for attempt in range(2):   # lượt 2 chỉ chạy lại các trang lỗi của lượt 1
                if run_v8(m, config_rel, ds, f"{RUN_REL[m]}/{ds}")[0] == 0:
                    break
        score(m)
    finally:
        syncer.stop()
        syncer.sync_now()
    stop_vllm()
    shutil.rmtree(f"/content/merged_{m}", ignore_errors=True)   # trả chỗ ổ đĩa cho mô hình sau
'''

CELL4 = r'''# 4. Tóm tắt: CER chuẩn hoá trên test/dev so với Gemma cấu hình cuối (cùng trang)
for m in MODELS_RUN:
    for split in ("test", "dev"):
        p = f"{ROOT}/{RUN_REL[m]}/report/score_{split}.txt"
        print(f"===== {m} · {split}\n" + (open(p, encoding="utf-8").read()[-2500:] if os.path.exists(p) else "(chưa có)"))
'''


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> int:
    nb = {"cells": [cell(MD, "markdown")] + [cell(s) for s in (CELL0, CELL1, CELL2, CELL3, CELL4)],
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 0}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")
    out = Path(__file__).resolve().parents[2] / "notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
