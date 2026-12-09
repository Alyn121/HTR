"""Sinh notebooks/06_post_defense/a100_vision_encoder_probe.ipynb: soi bộ mã hoá ảnh (vision encoder) của 4 mô hình trong khóa luận.

  P0 samples   chọn mẫu ô test (cố định, lưu samples.json): N_PROBE ô soi kỹ + N_EVAL ô quét ngân sách token
  P1..P4       mỗi mô hình (Gemma 4 31B, Qwen3-VL-8B, OCRia-1, LightOnOCR-3-1B), nạp MỘT lần rồi:
                 a) soi từng bước trên các ô N_PROBE, ở mọi ngân sách token: ảnh encoder thực sự nhận (giải chuẩn hoá
                    pixel_values), lưới mảnh/token, PCA đặc trưng sau lớp nhúng mảnh / giữa ViT / cuối ViT / đầu vào
                    LLM, thống kê từng lớp ViT, vector ảnh trong LLM qua các lớp, token từ vựng gần nhất (đầu vào LLM),
                    bản đồ chú ý chữ → ảnh khi sinh (nếu đổi được sang eager attention)
                 b) quét ngân sách token trên N_EVAL ô: CER chuẩn hoá, số token thật, thời gian/ô, VRAM đỉnh, CKA
                    (độ giống đặc trưng đầu vào LLM so với ngân sách lớn nhất)
  P5 report    biểu đồ so sánh 4 mô hình + report.html (mở trên Drive)

python -X utf8 tools/colab/make_encoder_probe_notebook.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

MD = """# Bộ mã hoá ảnh (vision encoder) của 4 mô hình: từng bước và chất lượng theo số token

| Pha | Việc | GPU | Ước tính (A100 80 GB / G4 96 GB) |
|---|---|---|---|
| P0 | Chọn mẫu ô test cố định: `N_PROBE` ô soi kỹ + `N_EVAL` ô quét ngân sách token (nửa có công thức, nửa chữ) | CPU | vài giây |
| P1 | **Gemma 4 31B** (ViT mảnh 16 px, gộp 3×3 → 48 px/token, ngân sách cố định `max_soft_tokens`) | ≥ 70 GB | ~1–1,5 giờ |
| P2 | **Qwen3-VL-8B** (ViT mảnh 16, gộp 2×2 → 32 px/token, độ phân giải động `max_pixels`, DeepStack) | 40/80 GB | ~20–30 phút |
| P3 | **OCRia-1 4B** (VLM chuyên OCR, độ phân giải động) | 40/80 GB | ~15–25 phút |
| P4 | **LightOnOCR-3-1B** (Pixtral mảnh 14, gộp 2×2 → 28 px/token, trần cạnh dài `longest_edge`) | 40/80 GB | ~10–15 phút |
| P5 | Biểu đồ so sánh + `report.html` | CPU | vài phút |

Mỗi mô hình, trên mỗi ô soi kỹ và mỗi mức ngân sách, notebook lưu **từng bước** (thư mục `probe/<mô hình>/<ô>/<mức>/`):

1. `01_model_view.png`: ảnh encoder **thực sự nhận** (giải chuẩn hoá `pixel_values`, đúng kích thước sau đổi cỡ) + lưới mảnh và lưới token.
2. `03..06_pca_*.png`: 3 thành phần chính (PCA → màu RGB) của đặc trưng sau lớp nhúng mảnh, giữa ViT, cuối ViT và **vector đưa vào mô hình ngôn ngữ**: vùng cùng màu = mô hình mã hoá giống nhau.
3. `07_stats.json`: thống kê từng lớp ViT (độ lớn, độ giống lớp trước, hạng hiệu dụng) và vector ảnh qua từng lớp LLM.
4. `08_nearest_vocab.csv`: token từ vựng gần nhất với vector ảnh ở đầu vào LLM.
5. `attn/`: (ô đầu tiên, ngân sách khóa luận) mỗi chữ mô hình viết ra → vùng ảnh nó chú ý (nếu đổi được sang eager attention).

Quét ngân sách (`sweep/<mô hình>/`): CER chuẩn hoá theo **số token thật đo được**, thời gian/ô, VRAM đỉnh, CKA. Mô hình đọc
**từng ô** với câu lệnh `CELL_PROMPT` (Gemma trong khóa luận đọc trang + ô), nên chỉ **so tương đối giữa các ngân sách
của cùng mô hình**; số tuyệt đối không thay số trong khóa luận.

**Chạy:** Runtime → Change runtime type → **A100 GPU** (80 GB, High-RAM) hoặc **G4** → Runtime → **Run all**.
Cần Colab Secret **HF_TOKEN** (Gemma phải xin quyền tải). GPU < 70 GB tự bỏ Gemma.

**Bị ngắt / hết phiên:** Run all lại. Kết quả ở Drive `KLTN/results_1026_v8/<RUN_ID>/` (đồng bộ mỗi `SYNC_MINUTES` phút);
mẫu, mức ngân sách và mô hình đã xong được bỏ qua. Đổi `RUN_ID` = chạy lại từ đầu.

**Tận dụng VRAM (A100 80 GB / G4 96 GB):** mỗi lúc chỉ một mô hình trên GPU (bf16, sdpa). Lô quét **tự tăng** tới khi
VRAM đỉnh đạt `VRAM_TARGET` (90%), tràn bộ nhớ thì giảm một nửa và không vượt cỡ đã tràn; mức ngân sách nhỏ hơn bắt
đầu từ lô lớn nhất đã chạy được. Phần CPU (mở ảnh, processor) của lô sau chạy song song với GPU của lô trước.

**Thư mục Drive:** `KLTN_FOLDER_ID` = ID thư mục KLTN (điền vào ô 0 hoặc Colab Secret `KLTN_FOLDER_ID`; để trống thì tự tìm thư mục KLTN trong My Drive). Code, dữ liệu, adapter đọc từ đó; kết quả ghi vào `KLTN/results_1026_v8/<RUN_ID>/`. Nếu tài khoản chạy Colab chưa thấy thư mục này, notebook tự tạo lối tắt trong My Drive (Colab hỏi cấp quyền một lần).

**Tự nạp lại khi phiên bị ngắt:** đầu phiên chép lại `KLTN/results_1026_v8/<RUN_ID>/` từ Drive. Ô soi đã có `07_stats.json`
được bỏ qua; quét ngân sách ghi từng lô vào `sweep/<mô hình>/k<mức>.jsonl` nên chạy tiếp từ đúng ô còn thiếu; mức và mô hình
đã xong ghi ở `decisions.json`. Ngoài đồng bộ định kỳ, kết quả được đẩy lên Drive ngay sau mỗi ô soi và mỗi mức ngân sách.
Trọng số mô hình tải lại từ Hugging Face ở phiên mới (Gemma 31B ~62 GB, vài phút).
"""

CELL0 = r'''# 0. Cấu hình · mount Drive · giải nén · kiểm tra GPU
RUN_ID = "enc_probe_v1"                    # đổi = chạy lại từ đầu; giữ nguyên = chạy tiếp
MODELS_RUN = ["gemma4_31b", "qwen3_vl_8b", "ocria_1", "lightonocr_3_1b"]
USE_ADAPTERS = True                        # True: trọng số đã LoRA của khóa luận (đúng hệ thống đã đánh giá); False: mô hình gốc
GEMMA_BASE, GEMMA_TAG = "google/gemma-4-31B-it", "r16a32_lr1e-4_e2_lang"   # adapter: KLTN/ft_lora/<tag>/adapter
BENCH_TAG = "kaggle_ocr_v1"                # adapter mô hình đọc từng ô: KLTN/ocr_bench/<tag>/<mô hình>/lora_train/adapter
# Mức ngân sách quét. Gemma: max_soft_tokens; Qwen3-VL / OCRia: trần token (→ max_pixels); LightOnOCR: trần cạnh dài (px).
KNOBS = {"gemma4_31b": [70, 140, 280, 560, 1120, 2240],
         "qwen3_vl_8b": [70, 140, 280, 560, 1120, 2240],
         "ocria_1": [70, 140, 280, 560, 1120, 2240],
         "lightonocr_3_1b": [770, 1078, 1540, 1960, 2352, 3080]}
THESIS_KNOB = {"gemma4_31b": 1120, "qwen3_vl_8b": 1120, "ocria_1": 1120, "lightonocr_3_1b": 2352}   # mức dùng trong khóa luận
N_PROBE, N_EVAL = 6, 96                    # số ô soi kỹ từng bước / số ô quét CER theo ngân sách
PROBE_IDS = ["lop04_bai02_0015:1", "lop22_bai01_0028:2"]   # ô ưu tiên soi (sid:vị trí câu); còn thiếu thì tự chọn
N_CKA = 24                                 # số ô (trong N_EVAL) đo CKA đặc trưng giữa các ngân sách
ATTN_PROBE = True                          # bản đồ chú ý chữ → ảnh khi sinh (cần đổi sang eager attention)
ATTN_MAX_NEW = 96                          # số token sinh tối đa khi lấy bản đồ chú ý
SAVE_FULL_FEATURES = False                 # True: lưu cả ma trận đặc trưng (npz fp16, vài chục MB/mẫu) để phân tích sau
MAX_NEW_TOKENS = 512
BUDGET_H = 23                              # dừng gọn trước khi phiên Colab hết
SYNC_MINUTES = 10
VRAM_TARGET = 0.90                         # lô quét tự tăng tới khi VRAM đỉnh ~90% (A100 80 GB / G4 96 GB)
KLTN_FOLDER_ID = ""   # ID thư mục KLTN trên Drive: đọc code/dữ liệu/adapter, ghi + nạp lại kết quả
BASE_OVERRIDE = ""                         # không tự tìm được thư mục KLTN: dán đường dẫn
SMOKE = False                              # True: chạy thử ~5–10 phút (LightOnOCR + Qwen3-VL, 1 ô, 2 mức, 8 ô quét) trước lượt đầy đủ
if SMOKE:
    RUN_ID += "_smoke"
    MODELS_RUN = ["lightonocr_3_1b", "qwen3_vl_8b"]
    KNOBS = {m: v[2:4] for m, v in KNOBS.items()}
    THESIS_KNOB = {m: v[-1] for m, v in KNOBS.items()}
    N_PROBE, N_EVAL, N_CKA, ATTN_MAX_NEW, MAX_NEW_TOKENS = 1, 8, 4, 16, 128

import os, sys, glob, json, time, shutil, subprocess, gc, math, random, traceback
DEADLINE = time.time() + BUDGET_H * 3600
os.environ.update(HF_HOME="/content/hf_cache", PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="60",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
from google.colab import drive
drive.mount("/content/drive")

def drive_id(path):
    """ID Drive của một thư mục đã mount (Colab có thuộc tính mở rộng user.drive.id); None nếu không đọc được."""
    try:
        return os.getxattr(path, "user.drive.id").decode()
    except Exception:
        return None

def find_base():
    """Thư mục KLTN có ID = KLTN_FOLDER_ID. Ưu tiên đường dẫn thật trong My Drive (qua lối tắt .shortcut-targets-by-id,
    Drive có lúc không hiện thư mục vừa tạo → bộ đồng bộ ghi trùng tên); không có thì dùng lối tắt; thư mục chưa có trong
    Drive của tài khoản đang chạy (vd của tài khoản khác, chia sẻ qua link) thì tự tạo lối tắt trong My Drive rồi mount lại."""
    if BASE_OVERRIDE:
        return BASE_OVERRIDE
    ok = lambda d: os.path.isfile(os.path.join(d, "code", "kltn_code.zip"))
    root, cands = "/content/drive/MyDrive", []
    for top, dirs, _ in os.walk(root):
        if top.count(os.sep) - root.count(os.sep) > 4:
            dirs[:] = []
        elif os.path.basename(top) == "KLTN" and ok(top):
            if KLTN_FOLDER_ID and drive_id(top) == KLTN_FOLDER_ID:
                return top                                     # đúng thư mục, đường dẫn thật
            cands.append(top)
    def via_shortcut():
        sc = f"/content/drive/.shortcut-targets-by-id/{KLTN_FOLDER_ID}"
        for d in [sc] + glob.glob(f"{sc}/*"):
            if os.path.isdir(d) and ok(d):
                return d
    if KLTN_FOLDER_ID:
        d = via_shortcut()
        if d:
            return d
        if cands and all(drive_id(c) is None for c in cands):  # không đọc được ID: giữ cách cũ (KLTN đầu tiên trong My Drive)
            print(f"[DRIVE] không xác minh được ID, dùng {cands[0]}"); return cands[0]
        print(f"[DRIVE] thư mục {KLTN_FOLDER_ID} chưa có trong Drive của tài khoản này → tạo lối tắt 'KLTN' trong My Drive")
        from google.colab import auth
        from googleapiclient.discovery import build
        auth.authenticate_user()
        build("drive", "v3").files().create(supportsAllDrives=True, fields="id", body={
            "name": "KLTN", "mimeType": "application/vnd.google-apps.shortcut",
            "shortcutDetails": {"targetId": KLTN_FOLDER_ID}}).execute()
        for attempt in range(2):
            for _ in range(30):
                d = via_shortcut()
                if d:
                    return d
                time.sleep(3)
            drive.flush_and_unmount(); drive.mount("/content/drive", force_remount=True)
        raise SystemExit(f"Đã tạo lối tắt nhưng Drive chưa hiện thư mục {KLTN_FOLDER_ID}; Runtime → Restart rồi Run all lại.")
    if cands:
        return cands[0]
    raise SystemExit("Không thấy thư mục KLTN có code/kltn_code.zip; điền BASE_OVERRIDE.")

BASE, ROOT = find_base(), "/content/KLTN"
os.makedirs(ROOT, exist_ok=True)
subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_code.zip", "-d", ROOT], check=True)   # code luôn lấy bản mới
for z, probe in [("ft_data_v8.zip", "data/v8_final_inputs/test.jsonl"), ("infer_extra.zip", "data/baigiai/labels/test"),
                 ("run1453.zip", "data/baigiai_2026_10_26_run1453/images/test")]:
    if not os.path.exists(f"{ROOT}/{probe}"):
        subprocess.run(["unzip", "-q", "-o", f"{BASE}/data/{z}", "-d", ROOT], check=True)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr

RUN_REL = f"results_1026_v8/{RUN_ID}"
RUN_LOCAL, RUN_DRIVE = f"{ROOT}/{RUN_REL}", f"{BASE}/{RUN_REL}"
LOGS = f"{RUN_LOCAL}/logs"
cr.restore(RUN_DRIVE, RUN_LOCAL)
cr.setup(LOGS)
DEC_PATH = f"{RUN_LOCAL}/decisions.json"          # phần đã xong (chạy lại thì đọc lại, không làm lại)
DEC = json.load(open(DEC_PATH)) if os.path.exists(DEC_PATH) else {}
def decide(key, value):
    DEC[key] = value
    json.dump(DEC, open(DEC_PATH, "w"), ensure_ascii=False, indent=1)
    cr.log(f"[GHI] {key} = {json.dumps(value, ensure_ascii=False)[:200]}")

need = ["tools/colab/ocr_bench.py", "scripts/score_run1453.py", "data/v8_final_inputs/test.jsonl", "data/gt_v3/final"]
missing = [p for p in need if not os.path.exists(f"{ROOT}/{p}")]
if missing:
    raise SystemExit("THIẾU:\n  - " + "\n  - ".join(missing))
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                              text=True).strip()
name, mem, cap = [x.strip() for x in gpu.splitlines()[0].split(",")]
assert int(mem) > 39000 and float(cap) >= 8.0, f"Cần A100/G4 (≥ 40 GB, bf16): đang có {name} {mem} MiB"
GPU_MIB = int(mem)
if GPU_MIB < 70000 and "gemma4_31b" in MODELS_RUN:
    cr.log("GPU < 70 GB: Gemma 4 31B bf16 (~62 GB) không vừa → bỏ Gemma")
    MODELS_RUN = [m for m in MODELS_RUN if m != "gemma4_31b"]
SYNC_RUN = cr.Syncer(RUN_LOCAL, RUN_DRIVE, SYNC_MINUTES * 60); SYNC_RUN.start()
cr.log(f"===== ENCODER PROBE {RUN_ID} | {name} {mem} MiB | mô hình {MODELS_RUN} | DRIVE {BASE} (id {drive_id(BASE)})")
'''

CELL1 = r'''# 1. Cài thư viện (transformers >= 5.13 cho Gemma 4 / LightOnOCR) + HF_TOKEN
with cr.stage("install"):
    rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.13", "peft", "accelerate",
                        "rapidfuzz", "jiwer", "pandas", "pillow", "numpy", "matplotlib", "pyyaml", "python-dotenv", "rich"],
                       f"{LOGS}/install.log", tail=5)
    assert rc == 0, f"pip lỗi, xem {LOGS}/install.log"
    cr.run_logged([sys.executable, "-c", "import transformers, peft, torch; print('transformers', transformers.__version__, "
                   "'| peft', peft.__version__, '| torch', torch.__version__)"], f"{LOGS}/install.log", tail=1)
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN") or ""
except Exception as exc:
    cr.log(f"[HF_TOKEN] không đọc được Colab Secret ({exc}); Gemma sẽ lỗi tải nếu chưa có quyền")
'''

CELL2 = r'''# 2. P0 — chọn mẫu ô test cố định (samples.json) + hàm dùng chung
import numpy as np, pandas as pd, torch, inspect, threading
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from rapidfuzz.distance import Levenshtein
from tools.colab import ocr_bench as ob
from scripts.score_run1453 import norm_key
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
VRAM_TOTAL = torch.cuda.get_device_properties(0).total_memory
BS_CARRY = {}                                          # lô lớn nhất đã chạy được của mỗi mô hình (mức sau bắt đầu từ đây)
decide("gpu", {"name": name, "mib": GPU_MIB, "vram_target": VRAM_TARGET})
PAGES = ob.load_pages(ROOT)
ERRS_PATH = f"{RUN_LOCAL}/errors.jsonl"

def err(where, exc):
    """Một bước hỏng: ghi lại rồi chạy tiếp (một hình lỗi không làm dừng cả lượt)."""
    rec = {"where": where, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:]}
    open(ERRS_PATH, "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")
    cr.log(f"[LỖI] {where}: {rec['error'][:200]}")

SAMPLES_PATH = f"{RUN_LOCAL}/samples.json"
if os.path.exists(SAMPLES_PATH):
    SAMPLES = json.load(open(SAMPLES_PATH, encoding="utf-8"))
else:
    rows, _ = ob.eval_rows(ROOT, "test", PAGES)
    cells = [r for r in rows if r["idx"] >= 0 and r["target"].strip() and r["target"].strip() != "[BLANK]"]
    for r in cells:
        r["key"] = f"{r['sid']}:{r['idx']}"
    by = {r["key"]: r for r in cells}
    probe = [by[k] for k in PROBE_IDS if k in by]
    math_c = sorted([r for r in cells if "$" in r["target"]], key=lambda r: -len(r["target"]))
    text_c = sorted([r for r in cells if "$" not in r["target"]], key=lambda r: -len(r["target"]))
    short_c = sorted(cells, key=lambda r: len(r["target"]))
    for pool in (math_c, text_c, math_c[len(math_c) // 3:], text_c[len(text_c) // 3:], short_c[len(short_c) // 4:]):
        for r in pool:
            if len(probe) >= N_PROBE:
                break
            if r["key"] not in {p["key"] for p in probe}:
                probe.append(r); break
    rng = random.Random(0)
    m_pool, t_pool = [r for r in cells if "$" in r["target"]], [r for r in cells if "$" not in r["target"]]
    ev = rng.sample(m_pool, min(len(m_pool), N_EVAL // 2)) + rng.sample(t_pool, min(len(t_pool), N_EVAL - N_EVAL // 2))
    ev.sort(key=lambda r: r["key"])
    SAMPLES = {"probe": [{k: r[k] for k in ("key", "sid", "idx", "image", "target")} for r in probe[:N_PROBE]],
               "eval": [{k: r[k] for k in ("key", "sid", "idx", "image", "target")} for r in ev]}
    os.makedirs(RUN_LOCAL, exist_ok=True)
    json.dump(SAMPLES, open(SAMPLES_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
cr.log(f"[P0] {len(SAMPLES['probe'])} ô soi kỹ: {[s['key'] for s in SAMPLES['probe']]} | {len(SAMPLES['eval'])} ô quét "
       f"({sum('$' in s['target'] for s in SAMPLES['eval'])} có công thức)")

# ---------------------------------------------------------------- mô hình
SPECS = {"gemma4_31b": {"id": GEMMA_BASE, "family": "gemma4", "batch": 16},
         "qwen3_vl_8b": {**ob.MODELS["qwen3_vl_8b"], "family": "dyn", "batch": 48},
         "ocria_1": {**ob.MODELS["ocria_1"], "family": "dyn", "batch": 48},
         "lightonocr_3_1b": {**ob.MODELS["lightonocr_3_1b"], "family": "pixtral", "batch": 64}}

def adapter_of(m):
    """Thư mục adapter cục bộ hoặc None."""
    if not USE_ADAPTERS:
        return None
    src = (f"{BASE}/ft_lora/{GEMMA_TAG}/adapter" if m == "gemma4_31b"
           else f"{BASE}/ocr_bench/{BENCH_TAG}/{m}/lora_train/adapter")
    if not os.path.isfile(f"{src}/adapter_config.json"):
        cr.log(f"[{m}] không thấy adapter ở {src} → dùng mô hình gốc"); return None
    dst = f"/content/adapters/{m}"
    cr.copy_tree(src, dst)
    return dst

def load_model(m):
    spec = dict(SPECS[m])
    ad = adapter_of(m)
    with cr.stage(f"nạp {m} ({'adapter' if ad else 'gốc'})"):
        model, proc = ob.load(spec, ad)
    if getattr(model.generation_config, "pad_token_id", None) is None:
        model.generation_config.pad_token_id = proc.tokenizer.pad_token_id
    return model, proc, spec, bool(ad)

def image_token_id(proc):
    v = getattr(proc, "image_token_id", None)
    if isinstance(v, int):
        return v
    tok = getattr(proc, "image_token", None)
    if tok:
        return proc.tokenizer.convert_tokens_to_ids(tok)
    raise RuntimeError("không tìm được id token ảnh của processor")

def set_knob(m, spec, proc, knob):
    """Đặt ngân sách token cho processor. Số token THẬT luôn đo lại từ input_ids (trục x của mọi biểu đồ)."""
    fam, ip = spec["family"], proc.image_processor
    if fam == "gemma4":
        for obj in (proc, ip):
            for k in ("max_soft_tokens", "image_seq_length"):
                if hasattr(obj, k):
                    setattr(obj, k, int(knob))
    elif fam == "dyn":   # Qwen2/3-VL kiểu: diện tích ảnh = số token × (patch × merge)²
        unit = int(getattr(ip, "patch_size", 16)) * int(getattr(ip, "merge_size", 2))
        px = int(knob) * unit * unit
        lo = min(px, 8 * unit * unit)
        for k, v in (("max_pixels", px), ("min_pixels", lo)):
            if hasattr(ip, k):
                setattr(ip, k, v)
        if isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
            ip.size = {**ip.size, "longest_edge": px, "shortest_edge": lo}
    elif fam == "pixtral":
        proc.image_processor = type(ip).from_pretrained(spec["id"], size={"longest_edge": int(knob)})
    return proc

def gen_kwargs(enc, fn):
    """Chỉ truyền các khoá mà hàm nhận (API khác nhau giữa các họ mô hình / phiên bản transformers)."""
    ps = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in ps.values()):
        return dict(enc)
    return {k: v for k, v in enc.items() if k in ps}

def to_dev(enc, model):
    return ob._to_device(enc, model)

def cell_cer(ref, hyp):
    r = norm_key(ref)
    return Levenshtein.distance(r, norm_key(hyp)), len(r)

def prompt_for(spec, adapted):
    if adapted or spec["family"] == "gemma4":
        return ob.CELL_PROMPT, None
    p = spec.get("zs_prompt")
    return (ob.CELL_PROMPT if p is None else p), spec.get("zs_system")

# ---------------------------------------------------------------- ảnh encoder thực sự nhận
def grid_of(n, aspect):
    """(hàng, cột) của n token/mảnh với tỉ lệ ảnh aspect = H/W (cặp ước gần đúng tỉ lệ nhất)."""
    best = None
    for a in range(1, n + 1):
        if n % a == 0:
            b = n // a
            d = abs(math.log((a / b) / max(aspect, 1e-6)))
            if best is None or d < best[0]:
                best = (d, a, b)
    return (best[1], best[2]) if best else (1, n)

def model_view(enc, proc, spec, img):
    """pixel_values → ảnh RGB đúng như encoder nhận (giải chuẩn hoá)."""
    ip = proc.image_processor
    mean = np.array(getattr(ip, "image_mean", None) or [0.5] * 3, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(getattr(ip, "image_std", None) or [0.5] * 3, dtype=np.float32).reshape(3, 1, 1)
    pv = enc["pixel_values"]
    pv = (pv[0] if isinstance(pv, (list, tuple)) else pv).float().cpu().numpy()
    if "image_grid_thw" in enc:                                    # Qwen: (t·h·w, C·tp·ps·ps) theo cửa sổ gộp m×m
        t, gh, gw = [int(x) for x in enc["image_grid_thw"][0]]
        ps, mg, tp = int(getattr(ip, "patch_size", 16)), int(getattr(ip, "merge_size", 2)), int(getattr(ip, "temporal_patch_size", 2))
        x = pv.reshape(-1, pv.shape[-1])[: t * gh * gw].reshape(t, gh // mg, gw // mg, mg, mg, 3, tp, ps, ps)
        arr = x.transpose(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(t * tp, 3, gh * ps, gw * ps)[0]
    else:
        if pv.ndim == 4:
            pv = pv[0]
        if pv.ndim == 3 and pv.shape[0] == 3:                       # (3, H, W)
            arr = pv
            if "image_sizes" in enc:
                h, w = [int(x) for x in enc["image_sizes"][0]]
                arr = arr[:, :h, :w]
        else:                                                      # (N, 3·ps·ps) mảnh phẳng
            flat = pv.reshape(-1, pv.shape[-1])
            ps = int(round(math.sqrt(flat.shape[1] / 3)))
            gh, gw = grid_of(flat.shape[0], img.height / img.width)
            arr = flat.reshape(gh, gw, 3, ps, ps).transpose(2, 0, 3, 1, 4).reshape(3, gh * ps, gw * ps)
    if arr.min() < -0.05:                                          # đã chuẩn hoá (mean/std) → trả về [0, 1]
        arr = arr * std + mean
    arr = np.clip(arr, 0, 1)
    return Image.fromarray((arr.transpose(1, 2, 0) * 255).astype(np.uint8))

def px_unit(spec, proc):
    """(px của một mảnh, px của một token) trên ảnh đã đổi cỡ."""
    if spec["family"] == "gemma4":
        return 16, 48
    ip = proc.image_processor
    ps = getattr(ip, "patch_size", 14)
    ps = int(ps.get("height", 14) if isinstance(ps, dict) else ps)
    mg = int(getattr(ip, "merge_size", 0) or getattr(proc, "spatial_merge_size", 0) or 2)
    return ps, ps * mg

def draw_grids(view, patch, token):
    im = view.convert("RGBA"); ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    for step, col, w in ((patch, (255, 140, 0, 60), 1), (token, (0, 120, 255, 150), 2)):
        for x in range(0, im.width + 1, step):
            d.line([(x, 0), (x, im.height)], fill=col, width=w)
        for y in range(0, im.height + 1, step):
            d.line([(0, y), (im.width, y)], fill=col, width=w)
    return Image.alpha_composite(im, ov).convert("RGB")

# ---------------------------------------------------------------- đặc trưng từng bước
def vision_layers(model):
    """(tên, ModuleList các lớp ViT): ModuleList dài nhất trong nhánh có 'vision'/'visual' trong tên."""
    best = None
    for name, mod in model.named_modules():
        low = name.lower()
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 4 and ("vision" in low or "visual" in low) \
                and "language" not in low and "text" not in low:
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    return best

def patch_embed_module(model, vt_name):
    root = vt_name.split(".layers")[0].split(".blocks")[0].rsplit(".", 1)[0] if vt_name else ""
    for name, mod in model.named_modules():
        low = name.lower()
        if name.startswith(root) and any(k in low for k in ("patch_embed", "patch_embedding", "patch_conv")) \
                and not any(True for _ in mod.children()) or (name.startswith(root) and low.endswith(("patch_embed", "patch_embedding", "patch_conv"))):
            return name, mod
    return None

def first(x):
    return x[0] if isinstance(x, (tuple, list)) else x

def pca_rgb(feat, grid, size):
    """PCA 3 thành phần → RGB trên lưới (hàng, cột), phóng lên `size`; vùng cùng màu = mã hoá giống nhau."""
    X = feat.float()
    X = X - X.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(X, q=3, center=False)
    P = (X @ V[:, :3]).cpu().numpy()
    lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    P = np.clip((P - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    gh, gw = grid
    return Image.fromarray((P[: gh * gw].reshape(gh, gw, 3) * 255).astype(np.uint8)).resize(size, Image.NEAREST)

def layer_stats(feat):
    X = feat.float()
    if X.shape[0] > 2048:
        X = X[torch.randperm(X.shape[0], device=X.device)[:2048]]
    n = X.norm(dim=-1)
    s = torch.linalg.svdvals(X - X.mean(0, keepdim=True))
    p = s / s.sum()
    return {"norm_mean": float(n.mean()), "norm_std": float(n.std()),
            "eff_rank": float(torch.exp(-(p * torch.log(p + 1e-12)).sum())), "dim": int(X.shape[1])}

def qwen_order(feat, grid_patch, mg):
    """Thứ tự mảnh Qwen (theo cửa sổ gộp m×m) → thứ tự hàng-cột của lưới mảnh."""
    gh, gw = grid_patch
    return feat.reshape(gh // mg, gw // mg, mg, mg, -1).permute(0, 2, 1, 3, 4).reshape(gh * gw, -1)

def nearest_vocab(model, proc, vecs, k=5, chunk=32768):
    """Token từ vựng có embedding gần nhất (cosine) với từng vector ảnh; duyệt bảng từ vựng theo khúc (Gemma 262k × 5376)."""
    E = model.get_input_embeddings().weight
    Q = torch.nn.functional.normalize(torch.stack([v.float() for _, v in vecs]), dim=-1)
    best_s = torch.full((len(vecs), k), -2.0, device=Q.device); best_i = torch.zeros((len(vecs), k), dtype=torch.long, device=Q.device)
    for a in range(0, E.shape[0], chunk):
        sim = Q @ torch.nn.functional.normalize(E[a:a + chunk].float(), dim=-1).T
        s, i = torch.topk(torch.cat([best_s, sim], 1), k)
        best_i = torch.gather(torch.cat([best_i, torch.arange(a, a + sim.shape[1], device=Q.device).expand(len(vecs), -1)], 1), 1, i)
        best_s = s
    return [{"token": t, **{f"top{j + 1}": f"{proc.tokenizer.decode([int(best_i[r, j])])!r} ({float(best_s[r, j]):.2f})" for j in range(k)}}
            for r, (t, _) in enumerate(vecs)]
'''

CELL3 = r'''# 3. Soi từng bước (probe) + quét ngân sách (sweep) cho MỘT mô hình
def probe_one(m, model, proc, spec, adapted, s, knob, out):
    """Một ô ở một mức ngân sách: ảnh encoder nhận, lưới, PCA từng tầng, thống kê lớp, đầu vào LLM."""
    os.makedirs(out, exist_ok=True)
    img = Image.open(f"{ROOT}/{s['image']}").convert("RGB")
    prompt, system = prompt_for(spec, adapted)
    enc = ob.prepare(proc, [f"{ROOT}/{s['image']}"], [prompt], system)
    ids = enc["input_ids"][0]
    tid = image_token_id(proc)
    n_img = int((ids == tid).sum())
    view = model_view(enc, proc, spec, img)
    patch, token = px_unit(spec, proc)
    img.save(f"{out}/00_input.png")
    view.save(f"{out}/01_model_view.png")
    draw_grids(view, patch, token).save(f"{out}/02_grids.png")
    meta = {"model": m, "knob": knob, "orig_size": list(img.size), "view_size": list(view.size), "patch_px": patch,
            "token_px": token, "n_image_tokens": n_img, "n_text_tokens": int(len(ids) - n_img),
            "token_grid": list(grid_of(n_img, view.height / view.width)), "scale": view.width / img.width}
    vl = vision_layers(model)
    caught, hooks = {}, []
    if vl:
        name, layers = vl
        meta["vit_layers"], meta["vit_module"] = len(layers), name
        for li, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(lambda mod, a, o, li=li: caught.__setitem__(f"L{li}", first(o).detach())))
        pe = patch_embed_module(model, name)
        if pe:
            meta["patch_embed_module"] = pe[0]
            hooks.append(pe[1].register_forward_hook(lambda mod, a, o: caught.__setitem__("patch", first(o).detach())))
    encd = to_dev(enc, model)
    try:
        with torch.inference_mode():
            outm = model(**gen_kwargs(encd, model.forward), output_hidden_states=True, return_dict=True)
    finally:
        for h in hooks:
            h.remove()
    hs = outm.hidden_states                     # LLM: hs[0] = đúng các vector đưa vào mô hình ngôn ngữ
    mask = (encd["input_ids"][0] == tid)
    llm_in, txt_in = hs[0][0][mask], hs[0][0][~mask]
    meta["llm_dim"] = int(llm_in.shape[-1])
    meta["llm_in_norm_image"] = float(llm_in.float().norm(dim=-1).mean())
    meta["llm_in_norm_text"] = float(txt_in.float().norm(dim=-1).mean())
    base = torch.nn.functional.normalize(llm_in.float(), dim=-1)
    step = max(1, len(hs) // 16)
    meta["llm_layers"] = [{"layer": i, "norm": float(h[0][mask].float().norm(dim=-1).mean()),
                           "cos_to_input": float((torch.nn.functional.normalize(h[0][mask].float(), dim=-1) * base).sum(-1).mean())}
                          for i, h in enumerate(hs) if i % step == 0 or i == len(hs) - 1]
    vit, prev = [], None
    for li in range(meta.get("vit_layers", 0)):
        f = caught.get(f"L{li}")
        if f is None:
            continue
        f2 = f.reshape(-1, f.shape[-1])
        st = layer_stats(f2)
        if prev is not None and prev.shape == f2.shape:
            st["cos_prev"] = float(torch.nn.functional.cosine_similarity(prev.float(), f2.float(), dim=-1).mean())
        st["layer"], st["n"] = li, int(f2.shape[0])
        vit.append(st); prev = f2
    meta["vit_stats"] = vit
    def save_pca(feat, fname, patch_level):
        try:
            n = feat.shape[0]
            g = grid_of(n, view.height / view.width)
            if spec["family"] == "dyn" and patch_level and "image_grid_thw" in enc:
                t, gh, gw = [int(x) for x in enc["image_grid_thw"][0]]
                if n == gh * gw:
                    feat, g = qwen_order(feat, (gh, gw), int(getattr(proc.image_processor, "merge_size", 2))), (gh, gw)
            pca_rgb(feat, g, view.size).save(f"{out}/{fname}")
            return list(g)
        except Exception as exc:
            err(f"{m}/{s['key']}/{knob}/{fname}", exc)
    if "patch" in caught:
        p = caught["patch"]
        p = p.flatten(2).transpose(1, 2)[0] if p.ndim == 4 else p.reshape(-1, p.shape[-1])
        meta["grid_patch_embed"] = save_pca(p, "03_pca_patch_embed.png", True)
    if vit:
        for li, fn in ((vit[len(vit) // 2]["layer"], "04_pca_vit_mid.png"), (vit[-1]["layer"], "05_pca_vit_last.png")):
            f = caught[f"L{li}"]
            meta[f"grid_{fn[:-4]}"] = save_pca(f.reshape(-1, f.shape[-1]), fn, True)
    meta["grid_llm_in"] = save_pca(llm_in, "06_pca_llm_input.png", False)
    try:
        idx = np.linspace(0, llm_in.shape[0] - 1, num=min(24, llm_in.shape[0])).astype(int)
        pd.DataFrame(nearest_vocab(model, proc, [(int(i), llm_in[i]) for i in idx])).to_csv(f"{out}/08_nearest_vocab.csv", index=False)
    except Exception as exc:
        err(f"{m}/{s['key']}/{knob}/nearest_vocab", exc)
    if SAVE_FULL_FEATURES:
        extra = {}
        if vit:
            f = caught[f"L{vit[-1]['layer']}"]
            extra["vit_last"] = f.reshape(-1, f.shape[-1]).float().cpu().numpy().astype(np.float16)
        np.savez_compressed(f"{out}/features.npz", llm_in=llm_in.float().cpu().numpy().astype(np.float16), **extra)
    json.dump(meta, open(f"{out}/07_stats.json", "w"), ensure_ascii=False, indent=1)
    del outm, hs, caught, encd
    torch.cuda.empty_cache()
    return meta

def attention_probe(m, model, proc, spec, adapted, s, out):
    """Sinh greedy, lấy chú ý của từng token vừa sinh tới các token ảnh (trung bình mọi đầu, 1/3 lớp cuối)."""
    os.makedirs(out, exist_ok=True)
    try:
        model.set_attn_implementation("eager")
    except Exception as exc:
        err(f"{m}/attn/set_eager", exc); return None
    try:
        prompt, system = prompt_for(spec, adapted)
        enc = to_dev(ob.prepare(proc, [f"{ROOT}/{s['image']}"], [prompt], system), model)
        tid = image_token_id(proc)
        img_pos = (enc["input_ids"][0] == tid).nonzero().flatten()
        view = Image.open(os.path.join(os.path.dirname(out), "01_model_view.png")).convert("RGB")
        g = grid_of(len(img_pos), view.height / view.width)
        with torch.inference_mode():
            o = model.generate(**gen_kwargs(enc, model.generate), max_new_tokens=ATTN_MAX_NEW, do_sample=False,
                               output_attentions=True, return_dict_in_generate=True)
        toks = o.sequences[0, enc["input_ids"].shape[1]:]
        maps, words = [], []
        for t, step in enumerate(o.attentions[1:]):          # bước 0 = prefill (bỏ)
            L = len(step)
            a = torch.stack([x[0, :, -1, :].float().mean(0) for x in step[L - max(1, L // 3):]]).mean(0)
            v = a[img_pos].cpu().numpy()
            maps.append(v / max(float(v.sum()), 1e-9))
            words.append(proc.tokenizer.decode([int(toks[t + 1])]) if t + 1 < len(toks) else "")
        del o; torch.cuda.empty_cache()
        if not maps:
            return None
        def heat(v, fname):
            hm = np.asarray(v[: g[0] * g[1]]).reshape(g); hm = hm / max(float(hm.max()), 1e-9)
            hi = Image.fromarray((hm * 255).astype(np.uint8)).resize(view.size, Image.BILINEAR)
            Image.composite(Image.new("RGB", view.size, (230, 30, 30)), view, hi.point(lambda x: int(x * 0.75))).save(f"{out}/{fname}")
        heat(np.mean(maps, 0), "attn_mean.png")
        for i, v in enumerate(maps[:64]):
            heat(v, f"attn_{i:03d}.png")
        json.dump({"words": words, "grid": list(g), "n_image_tokens": int(len(img_pos))},
                  open(f"{out}/attn.json", "w"), ensure_ascii=False, indent=1)
        return True
    except Exception as exc:
        err(f"{m}/attn", exc); return None
    finally:
        try:
            model.set_attn_implementation("sdpa")
        except Exception:
            pass
        torch.cuda.empty_cache()

def budgets_strip(s, knobs, base):
    """Cùng một vùng chữ (40% trái, 45% trên của ô) ở mọi mức ngân sách, phóng NEAREST để thấy độ mịn thật."""
    tiles = []
    for k in knobs:
        p = f"{base}/k{k}/02_grids.png"
        if not os.path.exists(p):
            continue
        im = Image.open(p); c = im.crop((0, 0, int(im.width * 0.4), int(im.height * 0.45)))
        c = c.resize((900, max(1, int(c.height * 900 / c.width))), Image.NEAREST)
        meta = json.load(open(f"{base}/k{k}/07_stats.json"))
        lab = Image.new("RGB", (900, 34), "white")
        ImageDraw.Draw(lab).text((6, 8), f"muc {k}: {meta['n_image_tokens']} token, anh {meta['view_size'][0]}x{meta['view_size'][1]} "
                                         f"(x{meta['scale']:.2f})", fill=(15, 37, 71))
        tiles += [lab, c]
    if tiles:
        out = Image.new("RGB", (900, sum(t.height for t in tiles)), "white"); y = 0
        for t in tiles:
            out.paste(t, (0, y)); y += t.height
        out.save(f"{base}/budgets_zoom.png")

def cka(X, Y):
    X = X.float() - X.float().mean(0, keepdim=True); Y = Y.float() - Y.float().mean(0, keepdim=True)
    K, L = X @ X.T, Y @ Y.T
    return float((K * L).sum() / (K.norm() * L.norm() + 1e-9))

def llm_input_grid(model, proc, path, prompt, system):
    """Vector ảnh ở đầu vào LLM, sắp thành lưới (D, hàng, cột) — để so giữa các ngân sách (CKA)."""
    enc = to_dev(ob.prepare(proc, [path], [prompt], system), model)
    tid = image_token_id(proc)
    with torch.inference_mode():
        h0 = model(**gen_kwargs(enc, model.forward), output_hidden_states=True, return_dict=True).hidden_states[0][0]
    f = h0[enc["input_ids"][0] == tid].float()
    im = Image.open(path)
    g = grid_of(f.shape[0], im.height / im.width)
    return f[: g[0] * g[1]].T.reshape(-1, g[0], g[1])

def sweep(m, model, proc, spec, adapted):
    """Mọi mức ngân sách trên N_EVAL ô: CER chuẩn hoá, số token thật, thời gian/ô, VRAM đỉnh; CKA trên N_CKA ô."""
    out = f"{RUN_LOCAL}/sweep/{m}"
    os.makedirs(out, exist_ok=True)
    prompt, system = prompt_for(spec, adapted)
    ev = SAMPLES["eval"]
    tgt = {s["key"]: s["target"] for s in ev}
    summ = DEC.get(f"sweep_{m}", {})
    tid = image_token_id(proc)
    ref_feats = {}
    for knob in sorted(KNOBS[m], reverse=True):              # mức lớn nhất trước: làm mốc CKA
        if time.time() > DEADLINE:
            cr.log("[HẾT GIỜ] dừng quét; chạy lại notebook để làm tiếp"); break
        set_knob(m, spec, proc, knob)
        key = str(knob)
        need_ref = not ref_feats
        if summ.get(key, {}).get("done") and not need_ref:
            continue
        pred_path = f"{out}/k{knob}.jsonl"
        done = {}
        if os.path.exists(pred_path):
            for l in open(pred_path, encoding="utf-8"):
                r = json.loads(l); done[r["key"]] = r
        todo = [s for s in ev if s["key"] not in done]
        # Lô tự co giãn để dùng gần hết VRAM: mức sau (ít token hơn) bắt đầu từ lô của mức trước rồi tăng tiếp;
        # tràn bộ nhớ → giảm một nửa và không tăng quá cỡ đã tràn trong mức này.
        bs, cap, peak_all = BS_CARRY.get(m, spec.get("batch", 16)), None, 0.0
        t0 = time.time(); n_new = 0
        prep = lambda b: (b, ob.prepare(proc, [f"{ROOT}/{s['image']}" for s in b], [prompt] * len(b), system))
        pool = ThreadPoolExecutor(2)
        submit = lambda start: pool.submit(prep, todo[start:start + bs])
        i = 0
        fut = submit(0) if todo else None
        while fut is not None:
            batch, enc = fut.result()                         # lô và dữ liệu đã chuẩn bị của CHÍNH lô đó
            torch.cuda.reset_peak_memory_stats()
            try:
                ntok = [int((enc["input_ids"][j] == tid).sum()) for j in range(len(batch))]
                texts = ob.generate(model, proc, enc, max_new_tokens=MAX_NEW_TOKENS)
            except torch.cuda.OutOfMemoryError:
                del enc; torch.cuda.empty_cache()
                if len(batch) == 1:
                    raise
                cap = len(batch) - 1; bs = max(1, len(batch) // 2)
                cr.log(f"[{m} mức {knob}] tràn VRAM ở lô {len(batch)} → lô {bs}")
                fut = submit(i); continue
            peak = torch.cuda.max_memory_allocated() / VRAM_TOTAL
            peak_all = max(peak_all, peak)
            i += len(batch)
            if peak < VRAM_TARGET and len(batch) == bs and (cap is None or bs < cap):
                bs = min(cap or 10**6, max(bs + 1, int(bs * min(1.6, VRAM_TARGET / max(peak, 1e-3)))))
            fut = submit(i) if i < len(todo) else None
            with open(pred_path, "a", encoding="utf-8") as f:
                for s, t, n in zip(batch, texts, ntok):
                    hyp = ob.collapse_loops(ob.clean(t))
                    e, L = cell_cer(s["target"], hyp)
                    f.write(json.dumps({"key": s["key"], "tokens": n, "pred": hyp, "raw": t, "e": e, "n": L}, ensure_ascii=False) + "\n")
            n_new += len(batch)
        pool.shutdown(wait=False)
        BS_CARRY[m] = bs
        dt = time.time() - t0
        recs = [json.loads(l) for l in open(pred_path, encoding="utf-8")]
        mth = [r for r in recs if "$" in tgt.get(r["key"], "")]
        txt = [r for r in recs if "$" not in tgt.get(r["key"], "")]
        agg = lambda rs: 100 * sum(r["e"] for r in rs) / max(1, sum(r["n"] for r in rs))
        row = {**summ.get(key, {}), "knob": knob, "tokens_mean": float(np.mean([r["tokens"] for r in recs])), "cer": agg(recs),
               "cer_math_cells": agg(mth), "cer_text_cells": agg(txt), "n": len(recs), "batch": bs}
        if n_new:
            row.update(sec_per_cell=dt / n_new, peak_gb=peak_all * VRAM_TOTAL / 2**30, vram_frac=peak_all)
        try:                                                 # CKA đầu vào LLM so với mức lớn nhất (gộp về lưới nhỏ hơn)
            vals = []
            for s in ev[:N_CKA]:
                f = llm_input_grid(model, proc, f"{ROOT}/{s['image']}", prompt, system)
                if s["key"] not in ref_feats:
                    ref_feats[s["key"]] = f.cpu(); continue
                r = ref_feats[s["key"]].to(f.device)
                gh, gw = min(f.shape[1], r.shape[1]), min(f.shape[2], r.shape[2])
                p2 = lambda x: torch.nn.functional.adaptive_avg_pool2d(x[None], (gh, gw))[0].reshape(x.shape[0], -1).T
                vals.append(cka(p2(f), p2(r)))
            row["cka_vs_max"] = float(np.mean(vals)) if vals else 1.0
        except Exception as exc:
            err(f"{m}/cka/{knob}", exc)
        summ[key] = {**row, "done": True}
        decide(f"sweep_{m}", summ)
        SYNC_RUN.sync_now()                                # mức xong → lên Drive ngay, không chờ 10 phút
        cr.log(f"[{m}] mức {knob}: {row['tokens_mean']:.0f} token/ô · CER {row['cer']:.2f}% · {row.get('sec_per_cell') or 0:.2f} s/ô · "
               f"VRAM đỉnh {row.get('peak_gb') or 0:.1f} GB · CKA {row.get('cka_vs_max', float('nan')):.3f}")
    if summ:
        pd.DataFrame(list(summ.values())).sort_values("tokens_mean").to_csv(f"{out}/summary.csv", index=False)
    SYNC_RUN.sync_now()
'''

CELL4 = r'''# 4. P1..P4 — từng mô hình: nạp một lần → soi từng bước → quét ngân sách → giải phóng VRAM
for m in MODELS_RUN:
    if DEC.get(f"done_{m}"):
        cr.log(f"[{m}] đã xong → bỏ qua"); continue
    if time.time() > DEADLINE:
        cr.log("[HẾT GIỜ] chạy lại notebook để làm tiếp"); break
    try:
        model, proc, spec, adapted = load_model(m)
    except Exception as exc:
        err(f"{m}/load", exc); continue
    vl = vision_layers(model)
    decide(f"info_{m}", {"id": spec["id"], "adapter": adapted, "family": spec["family"],
                         "vit": vl[0] if vl else "?", "n_vit_layers": len(vl[1]) if vl else 0})
    with cr.stage(f"{m}: soi từng bước"):
        for si, s in enumerate(SAMPLES["probe"]):
            base = f"{RUN_LOCAL}/probe/{m}/{s['key'].replace(':', '_c')}"
            for knob in KNOBS[m]:
                if os.path.exists(f"{base}/k{knob}/07_stats.json"):
                    continue
                try:
                    set_knob(m, spec, proc, knob)
                    meta = probe_one(m, model, proc, spec, adapted, s, knob, f"{base}/k{knob}")
                    cr.log(f"[{m}] {s['key']} mức {knob}: {meta['n_image_tokens']} token ảnh, ảnh {meta['view_size']}, "
                           f"lưới token {meta['token_grid']}, ViT {meta.get('vit_layers')} lớp, vector LLM {meta['llm_dim']} chiều")
                except Exception as exc:
                    err(f"{m}/{s['key']}/{knob}", exc)
            budgets_strip(s, KNOBS[m], base)
            SYNC_RUN.sync_now()                                # ô soi xong → lên Drive ngay
            tk = THESIS_KNOB[m]
            if ATTN_PROBE and si == 0 and os.path.exists(f"{base}/k{tk}/01_model_view.png") \
                    and not os.path.exists(f"{base}/k{tk}/attn/attn.json"):
                set_knob(m, spec, proc, tk)
                attention_probe(m, model, proc, spec, adapted, s, f"{base}/k{tk}/attn")
        SYNC_RUN.sync_now()
    with cr.stage(f"{m}: quét ngân sách token"):
        try:
            sweep(m, model, proc, spec, adapted)
            if all(DEC.get(f"sweep_{m}", {}).get(str(k), {}).get("done") for k in KNOBS[m]):
                decide(f"done_{m}", True)
        except Exception as exc:
            err(f"{m}/sweep", exc)
    del model, proc
    gc.collect(); torch.cuda.empty_cache()
    SYNC_RUN.sync_now()
'''

CELL5 = r'''# 5. P5 — biểu đồ so sánh + report.html (KLTN/results_1026_v8/<RUN_ID>/report/)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, html as _h
REP = f"{RUN_LOCAL}/report"; os.makedirs(REP, exist_ok=True)
NAMES = {"gemma4_31b": "Gemma 4 31B", "qwen3_vl_8b": "Qwen3-VL-8B", "ocria_1": "OCRia-1 4B", "lightonocr_3_1b": "LightOnOCR-3-1B"}
COL = {"gemma4_31b": "#1B4988", "qwen3_vl_8b": "#0E7C7B", "ocria_1": "#D97706", "lightonocr_3_1b": "#C84B31"}
rows = [{"model": m, **v} for m in NAMES for v in (DEC.get(f"sweep_{m}") or {}).values()]
df = pd.DataFrame(rows)
if len(df):
    df.to_csv(f"{REP}/sweep_all.csv", index=False)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for m, g in df.groupby("model"):
        g = g.sort_values("tokens_mean"); kw = dict(marker="o", color=COL.get(m), label=NAMES.get(m, m))
        ax[0, 0].plot(g.tokens_mean, g.cer, **kw)
        if "cka_vs_max" in g:
            ax[0, 1].plot(g.tokens_mean, g.cka_vs_max, **kw)
        if "sec_per_cell" in g:
            ax[1, 0].plot(g.tokens_mean, g.sec_per_cell, **kw)
        ax[1, 1].plot(g.tokens_mean, g.cer_math_cells, linestyle="--", **{**kw, "label": f"{NAMES.get(m, m)} · ô có công thức"})
        ax[1, 1].plot(g.tokens_mean, g.cer_text_cells, **{**kw, "label": f"{NAMES.get(m, m)} · ô chữ"})
        tk = g[g.knob == THESIS_KNOB.get(m)]
        if len(tk):
            ax[0, 0].scatter(tk.tokens_mean, tk.cer, s=180, facecolors="none", edgecolors=COL.get(m), linewidths=2)
    for a, t, y in ((ax[0, 0], "CER chuẩn hoá theo số token ảnh / ô (vòng tròn = mức khóa luận)", "CER (%)"),
                    (ax[0, 1], "CKA đầu vào LLM so với mức lớn nhất (1 = mã hoá giống hệt)", "CKA"),
                    (ax[1, 0], "Thời gian đọc / ô", "giây"), (ax[1, 1], "CER: ô có công thức (--) và ô chữ (—)", "CER (%)")):
        a.set_xscale("log"); a.set_title(t, fontsize=10); a.set_xlabel("số token ảnh / ô (đo thật)"); a.set_ylabel(y); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8); ax[1, 1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{REP}/quality_vs_tokens.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    s0 = SAMPLES["probe"][0]["key"].replace(":", "_c")
    for m in NAMES:
        p = f"{RUN_LOCAL}/probe/{m}/{s0}/k{THESIS_KNOB[m]}/07_stats.json"
        if not os.path.exists(p):
            continue
        st = json.load(open(p))
        v = st.get("vit_stats") or []
        if v:
            x = [i / max(1, len(v) - 1) for i in range(len(v))]
            ax[0].plot(x, [r["norm_mean"] for r in v], color=COL[m], label=NAMES[m])
            ax[1].plot(x, [r["eff_rank"] for r in v], color=COL[m], label=NAMES[m])
        ll = st.get("llm_layers") or []
        if ll:
            ax[2].plot([r["layer"] / max(1, ll[-1]["layer"]) for r in ll], [r["cos_to_input"] for r in ll], color=COL[m], label=NAMES[m])
    for a, t in zip(ax, ("Độ lớn vector qua các lớp ViT", "Hạng hiệu dụng qua các lớp ViT", "Vector ảnh trong LLM: độ giống đầu vào")):
        a.set_title(t, fontsize=10); a.set_xlabel("vị trí lớp (0 → cuối)"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{REP}/layers.png", dpi=130); plt.close(fig)
    cols = [c for c in ["model", "knob", "tokens_mean", "cer", "cer_math_cells", "cer_text_cells", "cka_vs_max", "sec_per_cell", "peak_gb"] if c in df]
    display(df.sort_values(["model", "tokens_mean"])[cols].round(3))

E = _h.escape
sec = []
for m in NAMES:
    info = DEC.get(f"info_{m}")
    if not info:
        continue
    sec.append(f"<h2>{NAMES[m]}</h2><p class=m>{E(info['id'])} · adapter: {'có' if info['adapter'] else 'không'} · "
               f"ViT: <code>{E(str(info['vit']))}</code>, {info['n_vit_layers']} lớp</p>")
    for s in SAMPLES["probe"]:
        key = s["key"].replace(":", "_c"); base = f"../probe/{m}/{key}"
        tk = THESIS_KNOB[m]; p = f"{RUN_LOCAL}/probe/{m}/{key}/k{tk}/07_stats.json"
        if not os.path.exists(p):
            continue
        st = json.load(open(p))
        figs = [("00_input.png", "1. Ảnh ô đưa vào"), ("02_grids.png", "2. Ảnh encoder nhận + lưới mảnh (cam) / token (xanh)"),
                ("03_pca_patch_embed.png", "3. Sau lớp nhúng mảnh (PCA)"), ("04_pca_vit_mid.png", "4. Giữa ViT (PCA)"),
                ("05_pca_vit_last.png", "5. Cuối ViT (PCA)"), ("06_pca_llm_input.png", "6. Vector đưa vào LLM (PCA)"),
                ("attn/attn_mean.png", "7. Chữ sinh ra chú ý vào đâu (trung bình)")]
        sec.append(f"<h3>{E(s['key'])} · mức {tk}</h3><p class=m>Ảnh gốc {st['orig_size']} → encoder nhận {st['view_size']} "
                   f"(×{st['scale']:.2f}) · mảnh {st['patch_px']} px · token {st['token_px']} px · <b>{st['n_image_tokens']} token ảnh</b> "
                   f"(lưới {st['token_grid'][0]}×{st['token_grid'][1]}) + {st['n_text_tokens']} token chữ · vector vào LLM {st['llm_dim']} chiều, "
                   f"độ lớn ảnh/chữ {st['llm_in_norm_image']:.1f}/{st['llm_in_norm_text']:.1f}</p><div class=g>"
                   + "".join(f"<figure><img src='{base}/k{tk}/{f}'><figcaption>{c}</figcaption></figure>"
                             for f, c in figs if os.path.exists(f"{RUN_LOCAL}/probe/{m}/{key}/k{tk}/{f}"))
                   + f"</div><p><img src='{base}/budgets_zoom.png' style='max-width:900px'><br><span class=m>Cùng vùng chữ ở mọi mức ngân sách</span></p>"
                   f"<p class=m><a href='{base}/k{tk}/08_nearest_vocab.csv'>token từ vựng gần nhất</a> · "
                   f"<a href='{base}/k{tk}/07_stats.json'>thống kê từng lớp</a></p>")
doc = ("<!doctype html><meta charset=utf-8><title>Encoder probe</title><style>body{font:14px system-ui;margin:20px;max-width:1500px}"
       ".g{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}figure{margin:0}img{max-width:100%;border:1px solid #ddd}"
       "figcaption,.m{color:#5A6B82;font-size:12px}h2{color:#0F2547;border-top:2px solid #0F2547;padding-top:8px}</style>"
       f"<h1>Bộ mã hoá ảnh: từng bước và chất lượng theo số token ({RUN_ID})</h1>"
       "<p><img src='quality_vs_tokens.png' style='max-width:1100px'></p><p><img src='layers.png' style='max-width:1300px'></p>"
       "<p class=m>Số liệu đầy đủ: sweep_all.csv · lỗi từng bước (nếu có): ../errors.jsonl</p>" + "".join(sec))
open(f"{REP}/report.html", "w", encoding="utf-8").write(doc)
SYNC_RUN.sync_now()
cr.log(f"[P5] xong → {RUN_DRIVE}/report/report.html")
'''


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> int:
    code = [CELL0, CELL1, CELL2, CELL3, CELL4, CELL5]
    for i, s in enumerate(code):
        compile(s, f"cell{i}", "exec")
    nb = {"cells": [cell(MD, "markdown")] + [cell(s) for s in code],
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm", "gpuType": "A100"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = Path(__file__).resolve().parents[2] / "notebooks/06_post_defense/a100_vision_encoder_probe.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    dist = Path(__file__).resolve().parents[2] / "dist" / "colab_drive"
    if dist.is_dir():
        shutil.copyfile(out, dist / out.name)
    print(f"→ {out}" + (f" (+ {dist / out.name})" if dist.is_dir() else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
