"""Sinh notebooks/06_post_defense/g4_dpo_unetv4_ablation_jev.ipynb: Notebook A100 80 GB / G4 96 GB hậu huấn luyện Gemma 4 31B siêu nhanh (~45–60 phút).

Kiến trúc 2 pha nối tiếp (thay thế GRPO online 18 tiếng bằng vLLM FP8 Rollout + Multimodal RPO/DPO-Positive):
  P1  prep_hard_math : lọc phân tầng theo đề từ tập train (ma trận, gạch xóa, độ khó SFT 2–65% + 18% chữ VN)
  P2a vllm_rollout   : bật vLLM FP8 (chiếm trọn 80/96 GB) sinh 8 bản/ô (~10 phút), chấm 4 verifiable rewards → dpo_pairs.jsonl
  P2b dpo_train      : tắt vLLM, nạp NF4 QLoRA (hoặc bf16) train RPO/DPO-Positive (no generate!) + lưu checkpoint mỗi 10 phút
  P3  eval_dev_test  : gộp adapter → bật vLLM FP8 chấm dev (~2 phút) & test (~6 phút, tách 2 đề nặng ma trận vs 8 đề thường)

python -X utf8 tools/colab/make_grpo_cdm_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

MD = """# G4 96 GB / A100 80 GB: **Master Pipeline KLTN (GRPO/DPO + U-Net v4 + Ablation v8 + Jev 2B)**

Toàn bộ thí nghiệm cốt lõi gom vào **1 notebook thống nhất**, tự động khai thác tối đa **G4 (96 GB Blackwell)** / **A100 (80 GB)**, lưu checkpoint & đồng bộ Drive mỗi **10 phút**, tự bỏ qua các pha đã xong khi chạy lại:

| Pha | Việc | GPU | Ước tính (G4 96 GB) |
|---|---|---|---|
| **P1** | Lọc phân tầng 1.800 ô khó từ `train` (ma trận, gạch xóa, độ khó SFT + 18% chữ VN) | CPU | ~1 phút *(0s nếu đã xong)* |
| **P2a** | **vLLM FP8** sinh 8 bản/ô → chấm 4 verifiable rewards → `dpo_pairs.jsonl` | vLLM FP8 | ~50 phút *(0s nếu đã xong)* |
| **P2b** | Tiền tính `ref_logp` + train **Multimodal RPO/DPO-Positive BF16** (`DPO_BS=4×2`, `logits_to_keep`) | PyTorch BF16 | ~2 giờ *(0s nếu đã xong)* |
| **P3** | Gộp 1 lượt `SFT+DPO` → bật **vLLM (dự phòng 3 tầng)** chấm `dev` & `test` | vLLM FP8/BF16 | **~15–20 phút** |
| **P4** | Train **song song 2 model U-Net v4** (`ConvNeXt-Tiny` + `ResNet34-ASPP` BF16 + EMA buffer sync + F1/AP) & Flip-TTA | PyTorch BF16 | **~8–12 phút** |
| **P5** | So sánh công bằng **DPO vs SFT** trên `v9-ctx` (`ctx_v2` + `--erase-grow`) & U-Net tốt nhất (`v4`/`v3`) | vLLM + U-Net | **~30–40 phút** |
| **P6** | AI Judge **MiniCPM-OCR Jev 2B** (`JEV_BS=8` + grad_ckpt + decoupled/split OOM-safe + Best-of-N Ensemble) | PyTorch BF16 | **~15–25 phút** |

**Chạy:** Colab Secret **HF_TOKEN** → Runtime → **G4 (96 GB)** (hoặc A100 80 GB) → **Run all**.
Toàn bộ kết quả & checkpoint đồng bộ mỗi 10 phút lên Drive (`KLTN/ft_grpo/<RUN_ID>/`, `KLTN/models/`, `KLTN/ft_lora/`).
"""

CELL0 = r'''# 0. Cấu hình · mount Drive · giải nén · kiểm tra GPU A100 80 GB / G4 96 GB & HF_TOKEN
RUN_ID = "a100_grpo_gemma31b_v1"
GEMMA_BASE = "google/gemma-4-31B-it"
GEMMA_SFT_TAG = "r16a32_lr1e-4_e2_lang"
SFT_DEV_BASELINE = 5.63
PHASES = {
    "prep_hard_math": True,
    "vllm_rollout": True,
    "dpo_train": True,
    "eval_dev_test": True,
    "unet_v4_train": True,
    "gemma_v3_ablation": True,
    "jev_judge_ensemble": True,
}
USE_4BIT_QLORA = None                      # None = tự động: BF16 trên G4 (>88 GB), NF4 QLoRA trên A100 80 GB
MAX_SOFT_TOKENS = 1120
NUM_ROLLOUTS = 8
DPO_EPOCHS = 2
DPO_BETA = 0.10
RPO_NLL_WEIGHT = 0.15
GRAD_ACCUM = 8
FORCE_TEST_EVAL = False
DEV_MARGIN = 0.15
MAX_HARD_TRAIN_CELLS = 1800
ANTI_FORGET_RATIO = 0.18
UNET4_EPOCHS = 14
UNET4_STEPS_G4 = 200                       # batch=24 -> 4.800 mẫu/epoch (~12p cho cả 2 kiến trúc trên G4)
JEV_MODEL_ID = "openbmb/MiniCPM-OCR-Jev"
MIN_ZS_AUROC = 0.88
ACCEPT_TH, FALLBACK_TH = 0.85, 0.45
BUDGET_H = 12
SYNC_MINUTES = 10
KLTN_FOLDER_ID = ""                        # để trống: tự tìm KLTN trong MyDrive/Shareddrives hoặc Colab Secret KLTN_FOLDER_ID
BASE_OVERRIDE = ""
CODE_SOURCE = "github"
GITHUB_REPO = "https://github.com/Alyn121/HTR.git"
GITHUB_BRANCH = "main"

import os, sys, glob, json, time, shutil, subprocess
DEADLINE = time.time() + BUDGET_H * 3600
os.environ.update(HF_HOME="/content/hf_cache", PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="30",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
from google.colab import drive, userdata
drive.mount("/content/drive")

try:
    hf_tok = (userdata.get("HF_TOKEN") or "").strip()
except Exception:
    hf_tok = ""
assert hf_tok, "Thiếu Colab Secret HF_TOKEN (vào biểu tượng chìa khoá bên trái -> thêm HF_TOKEN để tải Gemma 4 31B)"
os.environ["HF_TOKEN"] = hf_tok

def find_base():
    if BASE_OVERRIDE:
        return BASE_OVERRIDE
    ok = lambda d: os.path.isfile(os.path.join(d, "code", "kltn_code.zip")) or os.path.isdir(os.path.join(d, "data"))
    for root in ("/content/drive/MyDrive", "/content/drive/Shareddrives"):
        if not os.path.isdir(root):
            continue
        for top, dirs, _ in os.walk(root):
            if top.count(os.sep) - root.count(os.sep) > 4:
                dirs[:] = []
            elif os.path.basename(top) == "KLTN" and ok(top):
                return top
    fid = KLTN_FOLDER_ID
    if not fid:
        try:
            fid = (userdata.get("KLTN_FOLDER_ID") or "").strip()
        except Exception:
            fid = ""
    if fid:
        sc = f"/content/drive/.shortcut-targets-by-id/{fid}"
        for d in [sc] + glob.glob(f"{sc}/*"):
            if os.path.isdir(d) and ok(d):
                return d
    for sc in glob.glob("/content/drive/.shortcut-targets-by-id/*"):
        for d in [sc] + glob.glob(f"{sc}/*"):
            if os.path.basename(d) == "KLTN" and os.path.isdir(d) and ok(d):
                return d
    raise SystemExit("Không thấy thư mục KLTN trên Drive; hãy kiểm tra MyDrive hoặc đặt Colab Secret KLTN_FOLDER_ID.")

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
    subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_code.zip", "-d", ROOT], check=True)
if os.path.isfile(f"{BASE}/code/kltn_hotfix.zip"):
    subprocess.run(["unzip", "-q", "-o", f"{BASE}/code/kltn_hotfix.zip", "-d", ROOT], check=True)

for z, probe in [("run1453.zip", "data/baigiai_2026_10_26_run1453/images/test"),
                 ("ft_data_v8.zip", "data/v8_final_inputs/test.jsonl"),
                 ("ft_v8_cells.zip", "data/ft_v8/train.jsonl"),
                 ("infer_extra.zip", "data/baigiai/labels/test")]:
    zp = f"{BASE}/data/{z}"
    if os.path.isfile(zp) and not os.path.exists(f"{ROOT}/{probe}"):
        subprocess.run(["unzip", "-q", "-o", zp, "-d", ROOT], check=True)

if os.path.isfile(f"{BASE}/data/strike_seg_cells_portable.json") and not os.path.isfile(f"{ROOT}/data/strike_seg_cells_portable.json"):
    os.makedirs(f"{ROOT}/data", exist_ok=True)
    shutil.copyfile(f"{BASE}/data/strike_seg_cells_portable.json", f"{ROOT}/data/strike_seg_cells_portable.json")

sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr

if os.path.isdir(f"{BASE}/models"):
    cr.copy_tree(f"{BASE}/models", f"{ROOT}/models")

RUN_REL = f"ft_grpo/{RUN_ID}"
RUN_LOCAL, RUN_DRIVE = f"{ROOT}/{RUN_REL}", f"{BASE}/{RUN_REL}"
LOGS = f"{RUN_LOCAL}/logs"
cr.restore(RUN_DRIVE, RUN_LOCAL)
cr.setup(LOGS)
DEC_PATH = f"{RUN_LOCAL}/decisions.json"
DEC = json.load(open(DEC_PATH, encoding="utf-8")) if os.path.exists(DEC_PATH) else {}
def decide(k, v):
    DEC[k] = v
    json.dump(DEC, open(DEC_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cr.log(f"[DEC] {k} = {json.dumps(v, ensure_ascii=False)[:300]}")

gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                              text=True).strip()
name, mem, cap = [x.strip() for x in gpu.splitlines()[0].split(",")]
assert int(mem) > 70000 and float(cap) >= 8.0, f"Gemma 4 31B cần A100 80 GB hoặc G4 96 GB: đang có {name} {mem} MiB (cc={cap})"
ULTRA = int(mem) > 88000
IS_BLACKWELL = float(cap) >= 10.0
RESOLVED_4BIT = (not ULTRA) if USE_4BIT_QLORA is None else bool(USE_4BIT_QLORA)
EFF_BATCH = 8
VLLM_WORKERS = 32 if ULTRA else 24
DPO_BS = 4 if ULTRA else 2
DPO_GRAD_ACCUM = max(1, EFF_BATCH // DPO_BS)
UNET4_BS = 24 if ULTRA else 16
UNET4_STEPS = UNET4_STEPS_G4 if ULTRA else 300
JEV_EVAL_BS = 64 if ULTRA else 32
JEV_TRAIN_BS = 8 if ULTRA else 4
JEV_GRAD_ACCUM = max(1, 64 // JEV_TRAIN_BS)
if "SYNC_RUN" in globals() and hasattr(SYNC_RUN, "stop"):
    SYNC_RUN.stop()
SYNC_RUN = cr.Syncer(RUN_LOCAL, RUN_DRIVE, SYNC_MINUTES * 60); SYNC_RUN.start()
cr.log(f"===== MASTER G4/A100 {RUN_ID} | {name} {mem} MiB (cc={cap}, ULTRA={ULTRA}, 4BIT={RESOLVED_4BIT}, DPO_BS={DPO_BS}x{DPO_GRAD_ACCUM}, UNET4_BS={UNET4_BS}, JEV_BS={JEV_TRAIN_BS}/{JEV_EVAL_BS}) | DRIVE {BASE} =====")
'''

CELL1 = r'''# 1. Cài vLLM (nếu chưa có), bitsandbytes>=0.45.5, peft, transformers>=5.13, jiwer, rapidfuzz
with cr.stage("install"):
    import importlib
    import importlib.metadata as _md
    import re as _re

    def _ver_tuple(s: str) -> tuple[int, ...]:
        nums = [int(x) for x in _re.findall(r"\d+", (s or "").split("+", 1)[0])]
        return tuple(nums[:3]) if nums else (0,)

    def _needs_install(pkg: str, min_ver: tuple[int, ...] | None) -> bool:
        try:
            v = _md.version(pkg)
        except _md.PackageNotFoundError:
            return True
        return min_ver is not None and _ver_tuple(v) < min_ver

    specs = [
        ("vllm", None, "vllm"),
        ("transformers", (5, 13), "transformers>=5.13"),
        ("bitsandbytes", (0, 45, 5), "bitsandbytes>=0.45.5"),
        ("peft", None, "peft"),
        ("accelerate", None, "accelerate"),
        ("rapidfuzz", None, "rapidfuzz"),
        ("jiwer", None, "jiwer"),
        ("pyyaml", None, "pyyaml"),
        ("python-dotenv", None, "python-dotenv"),
        ("pandas", None, "pandas"),
        ("rich", None, "rich"),
        ("pillow", None, "pillow"),
        ("numpy", None, "numpy"),
        ("matplotlib", None, "matplotlib"),
        ("scipy", None, "scipy"),
    ]
    missing = [pip_s for pkg, min_v, pip_s in specs if _needs_install(pkg, min_v)]
    if missing:
        rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", *missing],
                           f"{LOGS}/install.log", tail=5)
        assert rc == 0, f"pip lỗi, xem {LOGS}/install.log"
        for mname in list(sys.modules):
            if mname == "transformers" or mname.startswith(("transformers.", "peft", "accelerate", "bitsandbytes")):
                sys.modules.pop(mname, None)
        importlib.invalidate_caches()
    try:
        import transformers as _tf_chk
        from transformers.models.gemma4.processing_gemma4 import Gemma4Processor  # noqa: F401
        cr.log(f"[DEPS-OK] transformers={_tf_chk.__version__} skipped_pip={not missing}")
    except ImportError as exc:
        raise RuntimeError(
            f"Kernel đang giữ cache transformers cũ sau khi nâng cấp ({exc}). "
            "Hãy bấm Thời gian chạy -> Khởi động lại phiên (Restart session) rồi Chạy tất cả (model đã gộp ở /tmp vẫn còn nguyên!)."
        ) from exc
    import torch as _t_chk
    _c = _t_chk.randn(16, 16, device="cuda") @ _t_chk.randn(16, 16, device="cuda")
    cr.log(f"[CUDA-OK] torch={_t_chk.__version__} cap={_t_chk.cuda.get_device_capability(0)} matmul_ok={bool(_c.isfinite().all())}")
    del _c; _t_chk.cuda.empty_cache()
'''

CELL2 = r'''# 2. P1 — Lọc phân tầng theo đề từ TRAIN (ma trận, gạch xóa, độ khó SFT Gemma 2–65% + 18% chữ VN chống quên, xếp curriculum)
from collections import defaultdict
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from scripts.evaluate_gt_v2 import evaluate_page
from scripts.score_run1453 import load_pages, load_predictions, norm_key
from tools.colab import ocr_bench as ob

HARD_TRAIN_JSONL = Path(f"{RUN_LOCAL}/hard_math_train.jsonl")


def _round_robin_by_exam(rows: list[dict], limit: int) -> list[dict]:
    if limit <= 0 or not rows:
        return []
    by_exam = defaultdict(list)
    for r in rows:
        exam_id = "_".join(r["sample_id"].split("_")[:2])
        by_exam[exam_id].append(r)
    for ex in by_exam:
        by_exam[ex].sort(key=lambda x: (-x.get("priority", 0), x["sample_id"], x["cell_idx"]))
    picked = []
    exams = sorted(by_exam)
    while len(picked) < limit and any(by_exam[ex] for ex in exams):
        for ex in exams:
            if by_exam[ex] and len(picked) < limit:
                picked.append(by_exam[ex].pop(0))
    return picked


if PHASES["prep_hard_math"] and not HARD_TRAIN_JSONL.exists():
    with cr.stage("prep_hard_math"):
        splits = json.loads(Path(f"{ROOT}/data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
        train_ids = set(splits["train"])
        pages = load_pages(Path(f"{ROOT}/data/gt_v3/final"), ids=train_ids)
        cell_root = Path(f"{ROOT}/data/ft_v8/work/blocks")

        sft_train_path = Path(f"{BASE}/results_1026_v8/a100_all_v1/gemma_full/report/merged/predictions.jsonl")
        sft_preds = {}
        if sft_train_path.is_file():
            sft_preds = load_predictions(sft_train_path)
            cr.log(f"[P1] Dùng SFT Gemma predictions lọc độ khó động: {sft_train_path}")

        bucket_a, bucket_b, bucket_c = [], [], []
        for sid in sorted(pages):
            page = pages[sid]
            sft_cell_cer = {}
            if sid in sft_preds:
                ev = evaluate_page(page, sft_preds[sid], sensitivity=False)
                for ec in ev["cells"]:
                    gt_r = norm_key(ec["reference"] or "")
                    pr_r = norm_key(ec["prediction"] if ec["kind"] == "matched" else "")
                    sft_cell_cer[int(ec["cell"])] = 0.0 if gt_r == pr_r else Levenshtein.distance(gt_r, pr_r) / max(1, len(gt_r))

            for ci, c in enumerate(page["cau"]):
                gt = (c.get("noi_dung") or "").strip()
                if not gt:
                    continue
                img_p = cell_root / sid / f"b{ci:02d}.png"
                if not img_p.exists():
                    continue
                has_matrix = "\\begin{" in gt
                has_strike = bool(c.get("gach_xoa"))
                has_math = ("$" in gt) or has_matrix
                cer_sft = sft_cell_cer.get(ci)
                learnable_sft = cer_sft is not None and (0.02 <= cer_sft <= 0.65)
                row = {
                    "sample_id": sid, "cell_idx": ci, "image_path": str(img_p),
                    "prompt": ob.CELL_PROMPT, "gt_text": gt,
                    "struck_texts": c.get("gach_xoa") or [],
                    "priority": int(has_matrix) * 4 + int(has_strike) * 3 + int(learnable_sft) * 3 + int(len(gt) >= 120),
                }
                if has_matrix or has_strike or learnable_sft or (has_math and len(gt) >= 120):
                    bucket_a.append(row)
                elif has_math:
                    bucket_b.append(row)
                elif len(gt) >= 15:
                    bucket_c.append(row)

        n_c = int(MAX_HARD_TRAIN_CELLS * ANTI_FORGET_RATIO)
        n_a = int(MAX_HARD_TRAIN_CELLS * 0.62)
        n_b = MAX_HARD_TRAIN_CELLS - n_a - n_c
        sel_a = _round_robin_by_exam(bucket_a, n_a)
        sel_b = _round_robin_by_exam(bucket_b, n_b)
        sel_c = _round_robin_by_exam(bucket_c, n_c)
        selected = sel_a + sel_b + sel_c
        if len(selected) < MAX_HARD_TRAIN_CELLS:
            used = {(r["sample_id"], r["cell_idx"]) for r in selected}
            extra = [r for r in (bucket_a + bucket_b + bucket_c) if (r["sample_id"], r["cell_idx"]) not in used]
            selected.extend(extra[:MAX_HARD_TRAIN_CELLS - len(selected)])
        selected.sort(key=lambda r: len(r["gt_text"]))

        HARD_TRAIN_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with HARD_TRAIN_JSONL.open("w", encoding="utf-8") as f:
            for r in selected:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        decide("prep_hard_math", {
            "count": len(selected), "bucket_a": len(sel_a), "bucket_b": len(sel_b), "bucket_c_vn": len(sel_c),
        })
        SYNC_RUN.sync_now()
print("P1 Hard train cells:", DEC.get("prep_hard_math"))
'''

CELL3 = r'''# 3. P2a — Bật vLLM FP8 sinh 8 bản/ô (~10 phút) & chấm 4 verifiable rewards -> dpo_pairs.jsonl
import base64
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.loop_guard import detect_and_collapse_loop
from src.metric_checks import equivalence_key_extended
from src.reask_crop_v8 import check_latex_syntax

SFT_ADAPTER_DIR = f"{BASE}/ft_lora/{GEMMA_SFT_TAG}/adapter"
MERGED_SFT_DIR = "/tmp/gemma_sft_merged"
ROLLOUT_JSONL = Path(f"{RUN_LOCAL}/vllm_rollouts.jsonl")
DPO_PAIRS_JSONL = Path(f"{RUN_LOCAL}/dpo_pairs.jsonl")


def score_candidate_reward(pred: str, gt: str, struck_texts: list[str]) -> float:
    rk1, pk1 = norm_key(gt), norm_key(pred)
    rk2, pk2 = equivalence_key_extended(gt), equivalence_key_extended(pred)
    sim1 = Levenshtein.normalized_similarity(rk1, pk1) if (rk1 or pk1) else 1.0
    sim2 = Levenshtein.normalized_similarity(rk2, pk2) if (rk2 or pk2) else 1.0
    len_pen = 1.0 - 0.30 * min(1.0, abs(len(pk1) - len(rk1)) / max(1, len(rk1)))
    r_content = 2.0 * (0.4 * sim1 + 0.6 * sim2) * len_pen

    r_mat = 0.0
    if "\\begin{" in gt:
        gt_rows, pr_rows = gt.count("\\\\"), pred.count("\\\\")
        gt_cols, pr_cols = gt.count("&"), pred.count("&")
        env_ok = pred.count("\\begin{") == pred.count("\\end{") and "\\begin{" in pred
        row_sc = 1.0 - min(1.0, abs(gt_rows - pr_rows) / max(1, gt_rows))
        col_sc = 1.0 - min(1.0, abs(gt_cols - pr_cols) / max(1, gt_cols))
        r_mat = 0.3 * (0.5 * row_sc + 0.5 * col_sc) if env_ok else -0.3

    b_ok, d_ok = check_latex_syntax(pred)
    had_loop, _, _ = detect_and_collapse_loop(pred)
    r_syn = -1.0 if had_loop else (-0.6 if not (b_ok and d_ok) else 0.1)

    r_strk = 0.0
    if struck_texts:
        leaked = sum(1 for s in struck_texts if s and "[không đọc được]" not in s and len(norm_key(s)) >= 4 and norm_key(s) in pk1)
        r_strk = 0.1 if leaked == 0 else -0.6 * min(2, leaked)
    return float(r_content + r_mat + r_syn + r_strk)


def merge_lora_subprocess(base_path: str, adapter_dir: str, out_dir: str) -> str:
    if os.path.isfile(f"{out_dir}/tokenizer_config.json") or os.path.isfile(f"{out_dir}/processor_config.json"):
        return out_dir
    if not os.path.isdir(adapter_dir):
        return base_path
    if shutil.disk_usage("/tmp").free < 80 * 1024**3 and os.path.isdir("/content/hf_cache/hub"):
        if os.path.isfile(f"{MERGED_SFT_DIR}/tokenizer_config.json") or os.path.isfile(f"{MERGED_SFT_DIR}/processor_config.json"):
            cr.log("[DISK] Dọn /content/hf_cache/hub để lấy chỗ ghi model đã gộp")
            shutil.rmtree("/content/hf_cache/hub", ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    code = (
        "import torch\nfrom transformers import AutoModelForImageTextToText, AutoProcessor\nfrom peft import PeftModel\n"
        f"b = AutoModelForImageTextToText.from_pretrained({base_path!r}, torch_dtype=torch.bfloat16, device_map='auto')\n"
        f"m = PeftModel.from_pretrained(b, {adapter_dir!r}).merge_and_unload()\n"
        f"m.save_pretrained({out_dir!r}, safe_serialization=True, max_shard_size='5GB')\n"
        f"AutoProcessor.from_pretrained({base_path!r}, trust_remote_code=True).save_pretrained({out_dir!r})\n"
    )
    with cr.stage(f"merge_lora -> {os.path.basename(out_dir)}"):
        rc = cr.run_logged([sys.executable, "-c", code], f"{LOGS}/merge_{os.path.basename(out_dir)}.log", tail=10)
        assert rc == 0, f"merge_lora lỗi, xem {LOGS}/merge_{os.path.basename(out_dir)}.log"
    return out_dir


def merge_dpo_single_pass(base_path: str, sft_adapter_dir: str, dpo_adapter_dir: str, out_dir: str, sft_merged_dir: str) -> str:
    if os.path.isfile(f"{out_dir}/tokenizer_config.json") or os.path.isfile(f"{out_dir}/processor_config.json"):
        return out_dir
    if os.path.isfile(f"{sft_merged_dir}/tokenizer_config.json") or os.path.isfile(f"{sft_merged_dir}/processor_config.json"):
        return merge_lora_subprocess(sft_merged_dir, dpo_adapter_dir, out_dir)
    if shutil.disk_usage("/tmp").free < 70 * 1024**3 and os.path.isdir("/content/hf_cache/hub"):
        cr.log("[DISK] Dọn /content/hf_cache/hub trước khi gộp 1 lượt SFT+DPO")
        shutil.rmtree("/content/hf_cache/hub", ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    sft_step = (
        f"if os.path.isdir({sft_adapter_dir!r}):\n"
        f"    b = PeftModel.from_pretrained(b, {sft_adapter_dir!r}).merge_and_unload()\n"
    )
    code = (
        "import os, torch\nfrom transformers import AutoModelForImageTextToText, AutoProcessor\nfrom peft import PeftModel\n"
        f"b = AutoModelForImageTextToText.from_pretrained({base_path!r}, torch_dtype=torch.bfloat16, device_map='auto')\n"
        + sft_step
        + f"m = PeftModel.from_pretrained(b, {dpo_adapter_dir!r}).merge_and_unload()\n"
        f"m.save_pretrained({out_dir!r}, safe_serialization=True, max_shard_size='5GB')\n"
        f"AutoProcessor.from_pretrained({base_path!r}, trust_remote_code=True).save_pretrained({out_dir!r})\n"
    )
    with cr.stage(f"merge_dpo_1pass -> {os.path.basename(out_dir)}"):
        rc = cr.run_logged([sys.executable, "-c", code], f"{LOGS}/merge_{os.path.basename(out_dir)}.log", tail=10)
        assert rc == 0, f"merge_dpo_single_pass lỗi, xem {LOGS}/merge_{os.path.basename(out_dir)}.log"
    return out_dir


def vllm_alive() -> bool:
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=3)
        return True
    except Exception:
        return False


def _free_gpu():
    import gc
    import torch
    for k in ("trainer", "model", "base_m", "opt", "sched", "trainable_params", "jev_model",
              "_save_dpo_ckpt", "_run_dpo_subchunk", "_prepare_chunk_cpu", "prep_cur", "next_fut"):
        globals().pop(k, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def stop_vllm():
    subprocess.run(["pkill", "-f", "vllm serve"], check=False)
    for _ in range(30):
        if not vllm_alive():
            break
        time.sleep(2)
    time.sleep(5)


def start_vllm(model_dir: str, served_name: str, tag: str, max_images: int = 1):
    _free_gpu()
    stop_vllm()
    free_mb = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    ).splitlines()[0].strip())
    cr.log(f"[VLLM-PRE] free_mb={free_mb} max_images={max_images}")
    assert free_mb > 60000, (
        f"GPU chỉ còn {free_mb} MiB trống (cần > 60.000 MiB cho vLLM). "
        "Hãy bấm Thời gian chạy -> Khởi động lại phiên (Restart session) rồi chạy lại (dữ liệu đã gộp ở /tmp vẫn còn)."
    )
    vllm_env = os.environ.copy()
    vllm_env.pop("VLLM_DISABLE_THINKING", None)
    vllm_env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    mm_kw = json.dumps({"max_soft_tokens": MAX_SOFT_TOKENS})
    lim_mm = json.dumps({"image": max_images})
    if max_images > 1:
        tiers = [
            ("fp8_fast", [
                "--gpu-memory-utilization", "0.86", "--enable-prefix-caching",
                "--limit-mm-per-prompt", lim_mm, "--max-model-len", "16384",
                "--max-num-seqs", "16", "--max-num-batched-tokens", "16384",
                "--enable-chunked-prefill", "--mm-processor-kwargs", mm_kw, "--quantization", "fp8",
            ]),
            ("fp8_eager", [
                "--gpu-memory-utilization", "0.84", "--enable-prefix-caching", "--enforce-eager",
                "--limit-mm-per-prompt", lim_mm, "--max-model-len", "16384",
                "--max-num-seqs", "8", "--max-num-batched-tokens", "16384",
                "--enable-chunked-prefill", "--mm-processor-kwargs", mm_kw, "--quantization", "fp8",
            ]),
            ("bf16_eager", [
                "--gpu-memory-utilization", "0.86", "--enable-prefix-caching", "--enforce-eager",
                "--dtype", "bfloat16", "--limit-mm-per-prompt", lim_mm, "--max-model-len", "12288",
                "--max-num-seqs", "8", "--max-num-batched-tokens", "12288",
                "--enable-chunked-prefill", "--mm-processor-kwargs", mm_kw,
            ]),
        ]
    else:
        tiers = [
            ("fp8_fast", [
                "--gpu-memory-utilization", "0.88", "--enable-prefix-caching",
                "--limit-mm-per-prompt", lim_mm, "--max-model-len", "8192",
                "--max-num-seqs", "32", "--max-num-batched-tokens", "16384",
                "--enable-chunked-prefill", "--mm-processor-kwargs", mm_kw, "--quantization", "fp8",
            ]),
            ("fp8_eager", [
                "--gpu-memory-utilization", "0.85", "--enable-prefix-caching", "--enforce-eager",
                "--limit-mm-per-prompt", lim_mm, "--max-model-len", "8192",
                "--max-num-seqs", "16", "--max-num-batched-tokens", "8192",
                "--enable-chunked-prefill", "--mm-processor-kwargs", mm_kw, "--quantization", "fp8",
            ]),
            ("bf16_eager", [
                "--gpu-memory-utilization", "0.88", "--enable-prefix-caching", "--enforce-eager",
                "--dtype", "bfloat16", "--limit-mm-per-prompt", lim_mm, "--max-model-len", "4096",
                "--max-num-seqs", "16", "--max-num-batched-tokens", "8192",
                "--enable-chunked-prefill", "--mm-processor-kwargs", mm_kw,
            ]),
        ]

    last_err = ""
    for tier_name, extra_args in tiers:
        cmd = ["vllm", "serve", model_dir, "--served-model-name", served_name, "--port", "8000", *extra_args]
        log_path = f"{LOGS}/vllm_{tag}_{tier_name}.log"
        cr.log(f"[VLLM-TRY] {tier_name}: {' '.join(extra_args)}")
        with cr.stage(f"vllm_start {served_name} [{tier_name}]"):
            with open(log_path, "w", encoding="utf-8") as log_f:
                proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=vllm_env)
            for _ in range(180):
                if vllm_alive():
                    cr.log(f"[VLLM-READY] {served_name} [{tier_name}]")
                    return
                if proc.poll() is not None:
                    lines = open(log_path, encoding="utf-8", errors="replace").readlines()
                    hits = [ln.rstrip() for ln in lines if any(k in ln for k in ("ERROR", "Traceback", "ValueError", "RuntimeError", "OutOfMemory", "AssertionError"))]
                    tail = [ln.rstrip() for ln in lines[-60:]]
                    last_err = f"[{tier_name}] lỗi:\n" + "\n".join(hits[-15:] + ["--- tail ---"] + tail[-30:])
                    cr.log(f"[VLLM-TIER-FAIL] {last_err}")
                    SYNC_RUN.sync_now()
                    break
                time.sleep(5)
            else:
                last_err = f"[{tier_name}] timeout 900s, xem {log_path}"
                cr.log(f"[VLLM-TIER-FAIL] {last_err}")
                SYNC_RUN.sync_now()
        stop_vllm()
    raise RuntimeError(f"vLLM thất bại ở cả 3 cấu hình:\n{last_err}")


def vllm_chat_request(served_name: str, img_path: str, prompt_text: str, n: int = 1,
                      temperature: float = 0.0, max_tokens: int = 1024) -> list[str]:
    b64 = base64.b64encode(open(img_path, "rb").read()).decode("ascii")
    body = {
        "model": served_name,
        "n": n,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt_text},
        ]}],
    }
    for attempt in range(3):
        req = urllib.request.Request(
            "http://localhost:8000/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
            return [ch["message"]["content"] or "" for ch in resp["choices"]]
        except urllib.error.HTTPError as e:
            if e.code == 400 and "chat_template_kwargs" in body:
                body.pop("chat_template_kwargs", None)
                continue
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return [""] * n


if PHASES["vllm_rollout"] and "vllm_rollout" not in DEC and time.time() < DEADLINE:
    with cr.stage("vllm_rollout"):
        raw_rows = [json.loads(ln) for ln in HARD_TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
        done = {}
        if ROLLOUT_JSONL.exists():
            for ln in ROLLOUT_JSONL.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    done[(r["sample_id"], int(r["cell_idx"]))] = r

        pending = [r for r in raw_rows if (r["sample_id"], int(r["cell_idx"])) not in done]
        if pending:
            sft_dir = merge_lora_subprocess(GEMMA_BASE, SFT_ADAPTER_DIR, MERGED_SFT_DIR)
            SERVED_SFT = f"gemma-4-31b-it-{GEMMA_SFT_TAG}"
            start_vllm(sft_dir, SERVED_SFT, "rollout")
            try:
                def _roll_one(row):
                    raws = vllm_chat_request(SERVED_SFT, row["image_path"], row["prompt"],
                                             n=NUM_ROLLOUTS, temperature=0.85, max_tokens=640)
                    cands = []
                    for txt in raws:
                        cleaned = ob.clean(txt)
                        sc = score_candidate_reward(cleaned, row["gt_text"], row["struck_texts"])
                        cands.append({"text": cleaned, "reward": round(sc, 4)})
                    return row, cands

                with ROLLOUT_JSONL.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=VLLM_WORKERS) as pool:
                    futs = {pool.submit(_roll_one, r): r for r in pending}
                    n_done = 0
                    n_fail = 0
                    for fut in as_completed(futs):
                        try:
                            row, cands = fut.result()
                        except Exception as exc:
                            n_fail += 1
                            r0 = futs[fut]
                            cr.log(f"[ROLLOUT-ERR] {r0['sample_id']}#{r0['cell_idx']}: {exc}")
                            continue
                        rec = {
                            "sample_id": row["sample_id"], "cell_idx": int(row["cell_idx"]),
                            "image_path": row["image_path"], "prompt": row["prompt"],
                            "gt_text": row["gt_text"], "struck_texts": row["struck_texts"],
                            "candidates": cands,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done[(rec["sample_id"], rec["cell_idx"])] = rec
                        n_done += 1
                        if n_done % 100 == 0:
                            f.flush()
                            cr.log(f"[ROLLOUT] {len(done)}/{len(raw_rows)} ô (fail={n_fail})")
                            SYNC_RUN.sync_now()
            finally:
                stop_vllm()

        pairs = []
        for rec in done.values():
            cands = rec.get("candidates") or []
            if not cands:
                continue
            cands_sorted = sorted(cands, key=lambda c: c["reward"])
            worst = cands_sorted[0]
            best = cands_sorted[-1]
            r_gt = score_candidate_reward(rec["gt_text"], rec["gt_text"], rec["struck_texts"])
            if r_gt - best["reward"] >= 0.15 and worst["text"] != rec["gt_text"]:
                chosen_txt, chosen_r = rec["gt_text"], r_gt
                rej_txt, rej_r = worst["text"], worst["reward"]
            else:
                chosen_txt, chosen_r = best["text"], best["reward"]
                rej_txt, rej_r = worst["text"], worst["reward"]
            if chosen_txt != rej_txt and (chosen_r - rej_r) >= 0.12:
                pairs.append({
                    "sample_id": rec["sample_id"], "cell_idx": rec["cell_idx"],
                    "image_path": rec["image_path"], "prompt": rec["prompt"],
                    "chosen": chosen_txt, "rejected": rej_txt,
                    "r_chosen": round(chosen_r, 4), "r_rejected": round(rej_r, 4),
                })
        pairs.sort(key=lambda x: len(x["chosen"]))
        with DPO_PAIRS_JSONL.open("w", encoding="utf-8") as f:
            for pr in pairs:
                f.write(json.dumps(pr, ensure_ascii=False) + "\n")
        decide("vllm_rollout", {"rollouts": len(done), "dpo_pairs": len(pairs)})
        SYNC_RUN.sync_now()
print("P2a vLLM Rollout:", DEC.get("vllm_rollout"))
'''

CELL4 = r'''# 4. P2b — Tiền tính ref_logp 1 lần + Train Multimodal RPO/DPO-Positive (BF16 trên G4 96 GB / NF4 trên A100 80 GB)
import gc
import math
import random
import threading
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

_PREP_LOCK = threading.Lock()

DPO_CKPT_DIR = Path(f"{RUN_LOCAL}/dpo_ckpt")
GRPO_OUT = Path(f"{RUN_LOCAL}/grpo_adapter")
GRPO_DRIVE_OUT = Path(f"{BASE}/ft_lora/{RUN_ID}_gemma4_31b")


def load_gemma_for_dpo():
    src_path = merge_lora_subprocess(GEMMA_BASE, SFT_ADAPTER_DIR, MERGED_SFT_DIR)
    proc = AutoProcessor.from_pretrained(src_path, trust_remote_code=True)
    if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
        proc.tokenizer.padding_side = "right"
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
    ip = getattr(proc, "image_processor", None)
    for obj in (proc, ip):
        for k in ("max_soft_tokens", "image_seq_length"):
            if obj is not None and hasattr(obj, k):
                setattr(obj, k, MAX_SOFT_TOKENS)
    used_4bit = False
    if RESOLVED_4BIT:
        try:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForImageTextToText.from_pretrained(
                src_path, quantization_config=bnb, attn_implementation="sdpa", device_map="auto"
            )
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            used_4bit = True
            return model, proc, used_4bit
        except RuntimeError as exc:
            cr.log(f"[BNB-FALLBACK] {exc} -> chuyển sang bf16 gốc")
            torch.cuda.empty_cache()

    model = AutoModelForImageTextToText.from_pretrained(
        src_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"
    )
    if src_path == GEMMA_BASE and os.path.isdir(SFT_ADAPTER_DIR):
        model = PeftModel.from_pretrained(model, SFT_ADAPTER_DIR).merge_and_unload()
    model.config.use_cache = False
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        model.enable_input_require_grads()
    except Exception:
        emb = model.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _m, _i, o: o.requires_grad_(True) if hasattr(o, "requires_grad_") else o)
    return model, proc, used_4bit


def _find_resp_ids(proc) -> list[int]:
    probe_msgs = [
        {"role": "user", "content": [{"type": "text", "text": "XQX"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "YQY"}]},
    ]
    try:
        probe = proc.apply_chat_template(probe_msgs, tokenize=False, enable_thinking=False)
    except TypeError:
        probe = proc.apply_chat_template(probe_msgs, tokenize=False)
    u, a = probe.index("XQX"), probe.index("YQY")
    mid = probe[u + 3:a]
    resp = mid[mid.rfind("<", 0, mid.rfind("model")):]
    return proc.tokenizer(resp, add_special_tokens=False)["input_ids"]


def _encode_batch_sides_cpu(proc, resp_ids: list[int], imgs: list[Image.Image], prompts: list[str],
                            answers: list[str]) -> tuple[dict, torch.Tensor]:
    full_txts = []
    for p_txt, a_txt in zip(prompts, answers):
        msgs = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p_txt}]},
            {"role": "assistant", "content": [{"type": "text", "text": a_txt}]},
        ]
        try:
            full_txts.append(proc.apply_chat_template(msgs, tokenize=False, enable_thinking=False))
        except TypeError:
            full_txts.append(proc.apply_chat_template(msgs, tokenize=False))
    enc = proc(text=full_txts, images=[[im] for im in imgs], padding=True, return_tensors="pt")
    labels = enc["input_ids"].clone()
    k = len(resp_ids)
    for row_i in range(labels.shape[0]):
        ids = enc["input_ids"][row_i].tolist()
        starts = [i for i in range(len(ids) - k + 1) if ids[i:i + k] == resp_ids]
        assert starts, "Không thấy dấu lượt model trong chuỗi DPO"
        labels[row_i, :starts[-1] + k] = -100
    labels[enc["attention_mask"] == 0] = -100
    return dict(enc), labels


def _to_device(enc_cpu: dict, lab_cpu: torch.Tensor, device) -> tuple[dict, torch.Tensor]:
    enc_dev = {kk: vv.to(device, non_blocking=True) if hasattr(vv, "to") else vv for kk, vv in enc_cpu.items()}
    return enc_dev, lab_cpu.to(device, non_blocking=True)


def _encode_batch_sides(proc, resp_ids: list[int], imgs: list[Image.Image], prompts: list[str],
                        answers: list[str], device) -> tuple[dict, torch.Tensor]:
    enc_cpu, lab_cpu = _encode_batch_sides_cpu(proc, resp_ids, imgs, prompts, answers)
    return _to_device(enc_cpu, lab_cpu, device)


def _seq_logp_batch(model, enc: dict, labels: torch.Tensor, use_keep: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    # Dùng logits_to_keep để chỉ chiếu lm_head (262k vocab) + softcapping từ vị trí token trả lời đầu tiên trở đi!
    seq_len = labels.shape[1]
    tgt = labels[:, 1:]
    mask = tgt != -100
    bsz = tgt.shape[0]
    dev_t = labels.device
    if not mask.any():
        z = torch.zeros(bsz, device=dev_t, dtype=torch.float32)
        return z, z
    first_pos = int(mask.any(dim=0).nonzero(as_tuple=False)[0].item())
    keep_n = seq_len - first_pos
    if use_keep and keep_n < seq_len:
        try:
            logits = model(**enc, logits_to_keep=keep_n, use_cache=False).logits
        except TypeError:
            logits = model(**enc, use_cache=False).logits
    else:
        logits = model(**enc, use_cache=False).logits
    if logits.shape[1] == seq_len:
        logits = logits[:, first_pos:-1, :]
    else:
        logits = logits[:, :-1, :]
    tgt_k = labels[:, first_pos + 1:]
    mask_k = tgt_k != -100
    sel_logits = logits[mask_k].float()
    sel_tgt = tgt_k[mask_k]
    tok_nll = F.cross_entropy(sel_logits, sel_tgt, reduction="none")
    tok_lp_full = torch.zeros_like(tgt_k, dtype=torch.float32)
    tok_lp_full[mask_k] = -tok_nll
    sum_lp = tok_lp_full.sum(dim=1)
    mean_nll = -(sum_lp / mask_k.sum(dim=1).clamp(min=1).float())
    return sum_lp, mean_nll


def _pair_key(r: dict) -> str:
    return f"{r['sample_id']}#{int(r['cell_idx'])}"


if PHASES["dpo_train"] and "dpo_train" not in DEC and DPO_PAIRS_JSONL.exists() and time.time() < DEADLINE:
    with cr.stage("dpo_train"):
        _free_gpu()
        pairs = [json.loads(ln) for ln in DPO_PAIRS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert pairs, "dpo_pairs.jsonl rỗng!"
        base_m, proc, active_4bit = load_gemma_for_dpo()
        resp_ids = _find_resp_ids(proc)
        dev = next(base_m.parameters()).device

        state_f = DPO_CKPT_DIR / "train_state.json"
        if state_f.exists() and (DPO_CKPT_DIR / "adapter").is_dir():
            st = json.loads(state_f.read_text(encoding="utf-8"))
            model = PeftModel.from_pretrained(base_m, str(DPO_CKPT_DIR / "adapter"), is_trainable=True)
            cr.log(f"[DPO-RESUME] Khôi phục epoch={st['epoch']} pair={st['step_in_epoch']}")
        else:
            st = {"epoch": 0, "step_in_epoch": 0, "global_step": 0}
            lang_targets = [
                n for n, _ in base_m.named_modules()
                if "vision" not in n.lower() and n.split(".")[-1] in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
            ]
            lora_cfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=lang_targets if lang_targets else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_m, lora_cfg)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        assert trainable_params, "Không có tham số LoRA nào được bật requires_grad!"
        if active_4bit:
            try:
                import bitsandbytes as bnb
                opt = bnb.optim.PagedAdamW8bit(trainable_params, lr=1e-5, weight_decay=0.01)
            except Exception:
                opt = torch.optim.AdamW(trainable_params, lr=1e-5, weight_decay=0.01)
        else:
            try:
                opt = torch.optim.AdamW(trainable_params, lr=1e-5, weight_decay=0.01, fused=True)
            except (TypeError, RuntimeError):
                opt = torch.optim.AdamW(trainable_params, lr=1e-5, weight_decay=0.01)

        total_opt_steps = max(1, DPO_EPOCHS * math.ceil(len(pairs) / EFF_BATCH))
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps)
        opt_p = DPO_CKPT_DIR / "opt_sched.pt"
        if state_f.exists() and opt_p.exists():
            try:
                os_d = torch.load(opt_p, map_location="cpu", weights_only=False)
                try:
                    sched.load_state_dict(os_d["sched"])
                    cr.log(f"[DPO-RESUME] Khôi phục scheduler (gstep={st.get('global_step', 0)})")
                except Exception as exc_s:
                    cr.log(f"[DPO-RESUME-WARN] Scheduler fallback ({exc_s}) -> step={st.get('global_step', 0)}")
                    for _ in range(int(st.get("global_step", 0))):
                        sched.step()
                try:
                    saved_opt = os_d.get("opt") or {}
                    saved_cls = os_d.get("opt_cls")
                    sample_st = next(iter((saved_opt.get("state") or {}).values()), {})
                    is_torch_adam = isinstance(opt, torch.optim.AdamW)
                    keys_match = (
                        (saved_cls is None or saved_cls == type(opt).__name__)
                        and (
                            ("exp_avg" in sample_st and "exp_avg_sq" in sample_st)
                            if is_torch_adam
                            else ("state1" in sample_st and "state2" in sample_st)
                        )
                    )
                    if keys_match:
                        opt.load_state_dict(saved_opt)
                        cr.log(f"[DPO-RESUME] Khôi phục optimizer state ({type(opt).__name__}) thành công")
                    else:
                        cr.log(
                            f"[DPO-RESUME-INFO] Bỏ qua optimizer state khác loại "
                            f"(saved={saved_cls or list(sample_st)[:3]} -> {type(opt).__name__}), giữ nguyên LoRA + scheduler"
                        )
                except Exception as exc_o:
                    cr.log(f"[DPO-RESUME-INFO] Đổi optimizer ({exc_o.__class__.__name__}) -> giữ nguyên LoRA + scheduler, reset momentum")
            except Exception as exc:
                cr.log(f"[DPO-RESUME-WARN] Không đọc được opt_sched.pt ({exc}) -> giữ LoRA & step LR={st.get('global_step', 0)}")
                for _ in range(int(st.get("global_step", 0))):
                    sched.step()

        # Tiền tính & cache ref_logp 1 lần duy nhất (disable_adapter) để không phải forward reference lặp lại ở cả 2 epoch!
        REF_LOGP_PATH = Path(f"{RUN_LOCAL}/dpo_ref_logps_{'nf4' if active_4bit else 'bf16'}.json")
        ref_cache = json.loads(REF_LOGP_PATH.read_text(encoding="utf-8")) if REF_LOGP_PATH.exists() else {}
        missing_ref = [r for r in pairs if _pair_key(r) not in ref_cache]
        if missing_ref:
            cr.log(f"[REF-CACHE] Tiền tính ref_logp cho {len(missing_ref)}/{len(pairs)} cặp (1 lần duy nhất)...")
            model.eval()
            ref_bs = 6 if ULTRA else 4
            r_idx = 0
            last_log_n = 0
            with torch.inference_mode(), model.disable_adapter():
                while r_idx < len(missing_ref):
                    if time.time() > DEADLINE:
                        REF_LOGP_PATH.write_text(json.dumps(ref_cache), encoding="utf-8")
                        break
                    r_chunk = missing_ref[r_idx:r_idx + ref_bs]
                    m_r = len(r_chunk)
                    imgs_r = [Image.open(r["image_path"]).convert("RGB") for r in r_chunk]
                    enc_r = lab_r = ref_all = None
                    try:
                        enc_r, lab_r = _encode_batch_sides(
                            proc, resp_ids, imgs_r + imgs_r,
                            [r["prompt"] for r in r_chunk] * 2,
                            [r["chosen"] for r in r_chunk] + [r["rejected"] for r in r_chunk],
                            dev,
                        )
                        ref_all, _ = _seq_logp_batch(model, enc_r, lab_r, use_keep=True)
                    except torch.cuda.OutOfMemoryError:
                        enc_r = lab_r = ref_all = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        if ref_bs > 1:
                            ref_bs = max(1, ref_bs // 2)
                            cr.log(f"[REF-OOM] Giảm ref_bs xuống {ref_bs}")
                            continue
                        raise
                    rc_v, rr_v = ref_all[:m_r].tolist(), ref_all[m_r:].tolist()
                    for i_r, r_row in enumerate(r_chunk):
                        ref_cache[_pair_key(r_row)] = [round(float(rc_v[i_r]), 6), round(float(rr_v[i_r]), 6)]
                    r_idx += m_r
                    if r_idx - last_log_n >= 200 or r_idx >= len(missing_ref):
                        REF_LOGP_PATH.write_text(json.dumps(ref_cache), encoding="utf-8")
                        cr.log(f"[REF-CACHE] {len(ref_cache)}/{len(pairs)} cặp")
                        last_log_n = r_idx
            torch.cuda.empty_cache()
            SYNC_RUN.sync_now()
        else:
            cr.log(f"[REF-CACHE] Đã có sẵn {len(ref_cache)}/{len(pairs)} cặp trong {REF_LOGP_PATH.name}")

        def _save_dpo_ckpt(ep: int, step_i: int, g_step: int):
            DPO_CKPT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(DPO_CKPT_DIR / "adapter"))
            torch.save({"opt_cls": type(opt).__name__, "opt": opt.state_dict(), "sched": sched.state_dict()}, DPO_CKPT_DIR / "opt_sched.pt")
            state_f.write_text(json.dumps({"epoch": ep, "step_in_epoch": step_i, "global_step": g_step}), encoding="utf-8")
            cr.log(f"[DPO-CKPT] ep={ep} pair={step_i}/{len(pairs)} gstep={g_step} -> sync Drive")
            SYNC_RUN.sync_now()

        # Preflight 3-in-1: kiểm tra logits_to_keep == full, ref_cache, và backward grad thật qua LoRA
        p0 = pairs[0]
        im0 = Image.open(p0["image_path"]).convert("RGB")
        e0, l0 = _encode_batch_sides(proc, resp_ids, [im0, im0], [p0["prompt"], p0["prompt"]], [p0["chosen"], p0["rejected"]], dev)
        model.eval()
        with torch.no_grad():
            s_fast, _ = _seq_logp_batch(model, e0, l0, use_keep=True)
            s_full, _ = _seq_logp_batch(model, e0, l0, use_keep=False)
        keep_diff = float((s_fast - s_full).abs().max().item())
        assert bool(s_fast.isfinite().all()) and keep_diff < 5e-2, f"logits_to_keep lệch full: diff={keep_diff}"
        model.train()
        opt.zero_grad(set_to_none=True)
        pi_0, nll_0 = _seq_logp_batch(model, e0, l0, use_keep=True)
        rc0, rr0 = ref_cache[_pair_key(p0)]
        margin_0 = DPO_BETA * ((pi_0[0] - rc0) - (pi_0[1] - rr0))
        loss_0 = -F.logsigmoid(margin_0) + RPO_NLL_WEIGHT * nll_0[0]
        loss_0.backward()
        grad_ok = any(p.grad is not None and bool(p.grad.isfinite().all()) for p in trainable_params)
        assert grad_ok, "Preflight backward không sinh gradient hợp lệ cho LoRA!"
        opt.zero_grad(set_to_none=True)
        vram_pf = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        cr.log(f"[DPO-PREFLIGHT] OK seq_len={e0['input_ids'].shape[1]} active_4bit={active_4bit} DPO_BS={DPO_BS}x{DPO_GRAD_ACCUM} keep_diff={keep_diff:.2e} grad_ok={grad_ok} vram={vram_pf:.1f}GB")
        del e0, l0, s_fast, s_full, pi_0, nll_0, loss_0
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        def _prepare_chunk_cpu(chunk_rows: list[dict]):
            imgs_c = [Image.open(r["image_path"]).convert("RGB") for r in chunk_rows]
            with _PREP_LOCK:
                enc_c, lab_c = _encode_batch_sides_cpu(
                    proc, resp_ids, imgs_c + imgs_c,
                    [r["prompt"] for r in chunk_rows] * 2,
                    [r["chosen"] for r in chunk_rows] + [r["rejected"] for r in chunk_rows],
                )
            refs_c = [ref_cache[_pair_key(r)][0] for r in chunk_rows]
            refs_r = [ref_cache[_pair_key(r)][1] for r in chunk_rows]
            return enc_c, lab_c, refs_c, refs_r

        bs = DPO_BS
        oom_state = {"count": 0}

        def _run_dpo_subchunk(sub_rows: list[dict], prepared=None) -> float:
            m_s = len(sub_rows)
            if prepared is None:
                enc_c, lab_c, rc_list, rr_list = _prepare_chunk_cpu(sub_rows)
            else:
                enc_c, lab_c, rc_list, rr_list = prepared
            enc_b = lab_b = pi_all = nll_all = raw_loss = None
            try:
                enc_b, lab_b = _to_device(enc_c, lab_c, dev)
                pi_all, nll_all = _seq_logp_batch(model, enc_b, lab_b, use_keep=True)
                pi_c, pi_r = pi_all[:m_s], pi_all[m_s:]
                ref_c = torch.tensor(rc_list, device=dev, dtype=torch.float32)
                ref_r = torch.tensor(rr_list, device=dev, dtype=torch.float32)
                margin = DPO_BETA * ((pi_c - ref_c) - (pi_r - ref_r))
                raw_loss = -F.logsigmoid(margin).mean() + RPO_NLL_WEIGHT * nll_all[:m_s].mean()
                (raw_loss * (m_s / EFF_BATCH)).backward()
                return float(raw_loss.item()) * m_s
            except torch.cuda.OutOfMemoryError:
                enc_b = lab_b = pi_all = nll_all = raw_loss = None
                gc.collect()
                torch.cuda.empty_cache()
                if m_s == bs:
                    oom_state["count"] += 1
                if m_s > 1:
                    mid = m_s // 2
                    cr.log(f"[DPO-OOM] Chia đôi batch ngoại lệ ({m_s} -> {mid}+{m_s - mid})")
                    return _run_dpo_subchunk(sub_rows[:mid]) + _run_dpo_subchunk(sub_rows[mid:])
                raise

        if len(ref_cache) < len(pairs):
            cr.log(f"[DPO-PAUSE] Hết BUDGET_H khi tính ref_cache ({len(ref_cache)}/{len(pairs)}) -> chạy lại để tiếp tục")
        else:
            last_ckpt_t = time.time()
            model.train()
            opt.zero_grad(set_to_none=True)
            seen_in_step = 0
            stopped_early = False
            for ep in range(st["epoch"], DPO_EPOCHS):
                ep_pairs = list(pairs)
                random.Random(42 + ep).shuffle(ep_pairs)
                idx = st["step_in_epoch"] if ep == st["epoch"] else 0
                tot_loss_w = 0.0
                seen_pairs_log = 0
                n_batches = 0
                t_log = time.time()
                with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                    next_fut = prefetch_pool.submit(_prepare_chunk_cpu, ep_pairs[idx:idx + bs]) if idx < len(ep_pairs) else None
                    while idx < len(ep_pairs):
                        if time.time() > DEADLINE:
                            _save_dpo_ckpt(ep, idx, st["global_step"])
                            stopped_early = True
                            break
                        chunk = ep_pairs[idx:idx + bs]
                        m = len(chunk)
                        prep_cur = next_fut.result() if next_fut is not None else _prepare_chunk_cpu(chunk)
                        if oom_state["count"] >= 3 and bs > 1:
                            bs = max(1, bs // 2)
                            oom_state["count"] = 0
                            cr.log(f"[DPO-OOM] OOM lặp lại -> hạ DPO_BS xuống {bs}")
                        nxt_idx = idx + m
                        next_fut = prefetch_pool.submit(_prepare_chunk_cpu, ep_pairs[nxt_idx:nxt_idx + bs]) if nxt_idx < len(ep_pairs) else None
                        loss_w = _run_dpo_subchunk(chunk, prep_cur)
                        tot_loss_w += loss_w
                        seen_pairs_log += m
                        n_batches += 1
                        idx += m
                        seen_in_step += m

                        if seen_in_step >= EFF_BATCH or idx >= len(ep_pairs):
                            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                            seen_in_step = 0
                            st["global_step"] += 1
                            if time.time() - last_ckpt_t >= SYNC_MINUTES * 60:
                                _save_dpo_ckpt(ep, idx, st["global_step"])
                                last_ckpt_t = time.time()
                        if n_batches % 20 == 0:
                            sec_per_pair = (time.time() - t_log) / max(1, seen_pairs_log)
                            vram_pk = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                            cr.log(
                                f"[DPO] ep {ep + 1}/{DPO_EPOCHS} pair {idx}/{len(ep_pairs)} "
                                f"avg_loss={tot_loss_w / max(1, seen_pairs_log):.4f} speed={sec_per_pair:.2f}s/pair vram_peak={vram_pk:.1f}GB"
                            )
                if stopped_early:
                    break
                _save_dpo_ckpt(ep + 1, 0, st["global_step"])
                last_ckpt_t = time.time()

            if not stopped_early:
                GRPO_OUT.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(GRPO_OUT))
                cr.copy_tree(GRPO_OUT, GRPO_DRIVE_OUT)
                decide("dpo_train", {"pairs": len(pairs), "epochs": DPO_EPOCHS, "drive_adapter": str(GRPO_DRIVE_OUT)})
            else:
                cr.log("[DPO-PAUSE] Hết BUDGET_H -> đã lưu checkpoint đầy đủ để phiên sau chạy nối tiếp")
        for _k in ("model", "base_m", "opt", "sched", "trainable_params",
                   "_save_dpo_ckpt", "_run_dpo_subchunk", "_prepare_chunk_cpu", "prep_cur", "next_fut"):
            globals().pop(_k, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        SYNC_RUN.sync_now()
print("P2b DPO Train:", DEC.get("dpo_train"))
'''

CELL5 = r'''# 5. P3 — Gộp adapter -> bật vLLM FP8 chấm dev (~2 phút) & test (~6 phút, tách 2 đề nặng ma trận vs 8 đề thường)
from src.metric_checks import equivalence_key_extended
from scripts.revise_baigiai_gt import render

MERGED_DPO_DIR = "/tmp/gemma_dpo_merged"
DPO_ADAPTER_SRC = GRPO_OUT if (GRPO_OUT / "adapter_model.safetensors").is_file() else GRPO_DRIVE_OUT
if PHASES["eval_dev_test"] and (DPO_ADAPTER_SRC / "adapter_model.safetensors").is_file() and "grpo_eval" not in DEC and time.time() < DEADLINE:
    with cr.stage("eval_dev_test"):
        dpo_dir = merge_dpo_single_pass(GEMMA_BASE, SFT_ADAPTER_DIR, str(DPO_ADAPTER_SRC), MERGED_DPO_DIR, MERGED_SFT_DIR)
        SERVED_DPO = f"gemma-4-31b-it-{RUN_ID}"
        start_vllm(dpo_dir, SERVED_DPO, "eval_dpo")
        pages = ob.load_pages(ROOT)
        try:
            def run_split_vllm(sname: str) -> dict:
                rows, _ = ob.eval_rows(ROOT, sname, pages)
                cells_f = Path(f"{RUN_LOCAL}/{sname}_cells.jsonl")
                done = {}
                if cells_f.exists():
                    for ln in cells_f.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            r = json.loads(ln)
                            done[(r["sid"], int(r["idx"]))] = r
                pending = [r for r in rows if (r["sid"], int(r["idx"])) not in done]

                def _eval_one(r):
                    raw = vllm_chat_request(SERVED_DPO, os.path.join(ROOT, r["image"]), r["prompt"],
                                            n=1, temperature=0.0, max_tokens=1024)[0]
                    _, cleaned, _ = detect_and_collapse_loop(ob.clean(raw))
                    return {"sid": r["sid"], "idx": int(r["idx"]), "text": cleaned}

                if pending:
                    n_done = 0
                    n_fail = 0
                    with cells_f.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=VLLM_WORKERS) as pool:
                        futs = {pool.submit(_eval_one, r): r for r in pending}
                        for fut in as_completed(futs):
                            try:
                                rec = fut.result()
                            except Exception as exc:
                                n_fail += 1
                                r0 = futs[fut]
                                cr.log(f"[EVAL-ERR] {r0['sid']}#{r0['idx']}: {exc}")
                                continue
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            done[(rec["sid"], rec["idx"])] = rec
                            n_done += 1
                            if n_done % 100 == 0:
                                cf.flush()
                                cr.log(f"[EVAL {sname}] {len(done)}/{len(rows)} ô (fail={n_fail})")
                            if n_done % 300 == 0:
                                SYNC_RUN.sync_now()
                        cf.flush()

                by_sid = {}
                for rec in done.values():
                    by_sid.setdefault(rec["sid"], {})[rec["idx"]] = rec["text"]
                pred_f = Path(f"{RUN_LOCAL}/{sname}_predictions.jsonl")
                page_txts = {}
                with pred_f.open("w", encoding="utf-8") as f:
                    for sid in sorted(by_sid):
                        cmap = by_sid[sid]
                        txt = cmap[-1] if -1 in cmap else ob.assemble(pages[sid], cmap)
                        page_txts[sid] = txt
                        f.write(json.dumps({"sample_id": sid, "model_name": "gemma_4_31b_dpo", "prediction": txt}, ensure_ascii=False) + "\n")

                def _cer(sub_ids, ext=False):
                    ed = rf = 0
                    for sid in sub_ids:
                        if sid not in page_txts or sid not in pages:
                            continue
                        fn = equivalence_key_extended if ext else norm_key
                        rk, pk = fn(render(pages[sid])), fn(page_txts[sid])
                        ed += Levenshtein.distance(rk, pk); rf += len(rk)
                    return round(100 * ed / rf, 2) if rf else None

                sids = sorted(by_sid)
                heavy = [s for s in sids if s.startswith(("lop04_bai02", "lop05_bai02"))]
                light = [s for s in sids if not s.startswith(("lop04_bai02", "lop05_bai02"))]
                return {
                    "cer_norm": _cer(sids, False), "cer_ext": _cer(sids, True),
                    "heavy_2_exams": _cer(heavy, False), "light_8_exams": _cer(light, False), "pages": len(by_sid),
                }

            dev_res = run_split_vllm("dev")
            SYNC_RUN.sync_now()
            passed_gate = (dev_res["cer_norm"] is not None) and (dev_res["cer_norm"] <= SFT_DEV_BASELINE - DEV_MARGIN)
            test_res = run_split_vllm("test") if (FORCE_TEST_EVAL or passed_gate) and time.time() < DEADLINE else None
            decide("grpo_eval", {"dev": dev_res, "passed_gate": passed_gate, "sft_dev_baseline": SFT_DEV_BASELINE, "test": test_res})
        finally:
            stop_vllm()
            SYNC_RUN.sync_now()

SYNC_RUN.sync_now()
print(json.dumps(DEC.get("grpo_eval", {}), ensure_ascii=False, indent=2))
'''

CELL6 = r'''# 6. P4 — Train U-Net v4 (ConvNeXt-Tiny + ResNet34-ASPP BF16 + EMA buffer sync + Flip-TTA)
UNET4_DIR = Path(f"{RUN_LOCAL}/unet_v4_v2")
PSEUDO4_DIR = Path("/tmp/strike_v4_pseudo")

if PHASES["unet_v4_train"] and "unet_v4_v2" not in DEC and time.time() < DEADLINE:
    req_names = (
        "strike_seg_unet_v4_convnext.pt", "strike_seg_unet_v4_convnext.json",
        "strike_seg_unet_v4_r34.pt", "strike_seg_unet_v4_r34.json", "strike_seg_unet_v4_ens.json",
    )
    can_reuse = False
    if all(os.path.isfile(f"{BASE}/models/{fn}") for fn in req_names):
        try:
            _ens_d = json.loads(Path(f"{BASE}/models/strike_seg_unet_v4_ens.json").read_text(encoding="utf-8"))
            _r34_d = json.loads(Path(f"{BASE}/models/strike_seg_unet_v4_r34.json").read_text(encoding="utf-8"))
            _ens_f1 = float((_ens_d.get("dev_metrics") or {}).get("co_vung", {}).get("F1") or 0.0)
            _r34_f1 = float((_r34_d.get("dev_metrics") or {}).get("co_vung", {}).get("F1") or 0.0)
            can_reuse = (_ens_f1 >= 0.72 and _r34_f1 >= 0.60)
        except Exception:
            can_reuse = False
    if can_reuse:
        os.makedirs(f"{ROOT}/models", exist_ok=True)
        for fn in req_names:
            shutil.copyfile(f"{BASE}/models/{fn}", f"{ROOT}/models/{fn}")
        ens_meta = json.loads(Path(f"{ROOT}/models/strike_seg_unet_v4_ens.json").read_text(encoding="utf-8"))
        decide("unet_v4_v2", {"reused_from_drive": True, "ensemble": ens_meta.get("dev_metrics")})
    else:
        _free_gpu()
        cells_json = Path(f"{ROOT}/data/strike_seg_cells_portable.json")
        if not cells_json.is_file():
            cells_json = Path(f"{ROOT}/results_v8_trace/strike_seg/cells.json")
        if not cells_json.is_file():
            cr.log("[P4-SKIP] Thiếu strike_seg_cells_portable.json trên Drive/local -> bỏ qua U-Net v4")
            decide("unet_v4_v2", {"skipped": "missing_cells_json"})
        else:
            with cr.stage("unet_v4_train"):
                teachers = [p for p in ("models/strike_seg_unet_r18_v2.pt", "models/strike_seg_unet_r18_v3.pt") if os.path.isfile(f"{ROOT}/{p}")]
                assert teachers, "Thiếu teacher checkpoint (v2/v3) trong models/"
                if not PSEUDO4_DIR.is_dir() or not any(PSEUDO4_DIR.glob("*.png")):
                    cmd_p = [sys.executable, "-X", "utf8", "scripts/strike_seg_v4_train.py", "pseudo",
                             "--cells", str(cells_json), "--pseudo-dir", str(PSEUDO4_DIR)]
                    for tp in teachers:
                        cmd_p.extend(["--teacher", tp])
                    rc = cr.run_logged(cmd_p, f"{LOGS}/unet4_pseudo.log", cwd=ROOT, tail=15)
                    assert rc == 0, f"pseudo v4 lỗi, xem {LOGS}/unet4_pseudo.log"

                jobs4 = [
                    ("convnext_tiny", "2e-4" if ULTRA else "1.5e-4", UNET4_DIR / "strike_seg_unet_v4_convnext.pt"),
                    ("resnet34_aspp", "1.5e-4" if ULTRA else "1.2e-4", UNET4_DIR / "strike_seg_unet_v4_r34.pt"),
                ]
                pending_jobs = []
                for arch, lr_v, out_pt in jobs4:
                    wdir = UNET4_DIR / arch
                    last_pt = wdir / "ckpt_last.pt"
                    already_done = False
                    if out_pt.is_file() and last_pt.is_file():
                        import torch as _t_u4
                        _st_u4 = _t_u4.load(last_pt, map_location="cpu", weights_only=False)
                        already_done = int(_st_u4.get("epoch", -1)) >= UNET4_EPOCHS - 1
                        del _st_u4
                    if already_done:
                        cr.log(f"[P4] {arch} đã xong đủ {UNET4_EPOCHS} epoch -> bỏ qua")
                    else:
                        pending_jobs.append((arch, lr_v, wdir, out_pt))

                def _u4_cmd(arch: str, lr_v: str, wdir: Path, out_pt: Path, workers_n: int) -> list[str]:
                    return [
                        sys.executable, "-X", "utf8", "scripts/strike_seg_v4_train.py", "train",
                        "--arch", arch, "--cells", str(cells_json), "--pseudo-dir", str(PSEUDO4_DIR),
                        "--epochs", str(UNET4_EPOCHS), "--steps", str(UNET4_STEPS),
                        "--batch", str(UNET4_BS), "--grad-accum", "1", "--lr", lr_v, "--workers", str(workers_n),
                        "--work-dir", str(wdir), "--out-ckpt", str(out_pt), "--deadline", str(int(DEADLINE)),
                    ]

                if ULTRA and len(pending_jobs) == 2 and time.time() < DEADLINE:
                    cr.log("[P4-G4] Chạy song song ConvNeXt-Tiny + ResNet34-ASPP trên 1 GPU G4 (96 GB)")
                    procs4 = []
                    env4 = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
                    for arch, lr_v, wdir, out_pt in pending_jobs:
                        log_f = open(f"{LOGS}/unet4_{arch}.log", "w", encoding="utf-8")
                        p = subprocess.Popen(_u4_cmd(arch, lr_v, wdir, out_pt, 6), stdout=log_f, stderr=subprocess.STDOUT, cwd=ROOT, env=env4)
                        procs4.append((arch, out_pt, log_f, p))
                    for arch, out_pt, log_f, p in procs4:
                        rc = p.wait()
                        log_f.close()
                        tail_txt = open(f"{LOGS}/unet4_{arch}.log", encoding="utf-8", errors="replace").read()[-1500:]
                        print(f"=== P4 {arch} (rc={rc}) ===\n{tail_txt}\n")
                        assert rc == 0 and out_pt.is_file(), f"train v4 {arch} lỗi rc={rc}, xem {LOGS}/unet4_{arch}.log"
                    SYNC_RUN.sync_now()
                else:
                    for arch, lr_v, wdir, out_pt in pending_jobs:
                        if time.time() >= DEADLINE:
                            break
                        rc = cr.run_logged(_u4_cmd(arch, lr_v, wdir, out_pt, 4), f"{LOGS}/unet4_{arch}.log", cwd=ROOT, tail=20)
                        assert rc == 0 and out_pt.is_file(), f"train v4 {arch} lỗi, xem {LOGS}/unet4_{arch}.log"
                        SYNC_RUN.sync_now()

                ckpt_cnx = UNET4_DIR / "strike_seg_unet_v4_convnext.pt"
                ckpt_r34 = UNET4_DIR / "strike_seg_unet_v4_r34.pt"
                if ckpt_cnx.is_file() and ckpt_r34.is_file() and time.time() < DEADLINE:
                    cal_jobs = [
                        (["convnext_tiny=" + str(ckpt_cnx)], UNET4_DIR / "strike_seg_unet_v4_convnext.json"),
                        (["resnet34_aspp=" + str(ckpt_r34)], UNET4_DIR / "strike_seg_unet_v4_r34.json"),
                        (["convnext_tiny=" + str(ckpt_cnx), "resnet34_aspp=" + str(ckpt_r34)], UNET4_DIR / "strike_seg_unet_v4_ens.json"),
                    ]
                    cal_res = {}
                    for specs_c, out_j in cal_jobs:
                        cmd_c = [sys.executable, "-X", "utf8", "scripts/strike_seg_v4_train.py", "calibrate",
                                 "--cells", str(cells_json), "--split", "dev", "--out-json", str(out_j)]
                        for sc_a in specs_c:
                            cmd_c.extend(["--ckpt", sc_a])
                        rc = cr.run_logged(cmd_c, f"{LOGS}/unet4_calibrate.log", cwd=ROOT, tail=20)
                        assert rc == 0 and out_j.is_file(), f"calibrate v4 lỗi: {out_j.name}"
                        cal_res[out_j.stem] = json.loads(out_j.read_text(encoding="utf-8")).get("dev_metrics")

                    os.makedirs(f"{ROOT}/models", exist_ok=True)
                    os.makedirs(f"{BASE}/models", exist_ok=True)
                    for fn in ("strike_seg_unet_v4_convnext.pt", "strike_seg_unet_v4_convnext.json",
                               "strike_seg_unet_v4_r34.pt", "strike_seg_unet_v4_r34.json", "strike_seg_unet_v4_ens.json"):
                        src_p = UNET4_DIR / fn
                        if src_p.is_file():
                            shutil.copyfile(src_p, f"{ROOT}/models/{fn}")
                            shutil.copyfile(src_p, f"{BASE}/models/{fn}")
                    decide("unet_v4_v2", cal_res)
                else:
                    cr.log("[P4-PAUSE] Hết BUDGET_H -> đã lưu ckpt_last.pt để chạy nối tiếp")
                SYNC_RUN.sync_now()
print("P4 U-Net v4:", DEC.get("unet_v4_v2") or DEC.get("unet_v4"))
'''

CELL7 = r'''# 7. P5 — Gemma 4 31B Ablation (U-Net tốt nhất v4/v3 + che mềm + Zoom Tiling + length hints + chống lặp)
def eval_split_heavy(preds_path: str, split: str) -> dict:
    from scripts.revise_baigiai_gt import render
    from src.metric_checks import equivalence_key_extended
    ids = sorted(json.loads(Path(f"{ROOT}/data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"][split])
    pages = load_pages(Path(f"{ROOT}/data/gt_v3/final"), ids=set(ids))
    preds = load_predictions(Path(preds_path))
    heavy = [s for s in ids if s.startswith(("lop04_bai02", "lop05_bai02"))]
    light = [s for s in ids if not s.startswith(("lop04_bai02", "lop05_bai02"))]

    def _cer(sub, ext=False):
        ed = rf = 0
        fn = equivalence_key_extended if ext else norm_key
        for s in sub:
            if s not in preds or s not in pages:
                continue
            r, p = fn(render(pages[s])), fn(preds[s])
            ed += Levenshtein.distance(r, p); rf += len(r)
        return round(100 * ed / rf, 2) if rf else None

    return {
        "all": _cer(ids, False), "cer_ext": _cer(ids, True),
        "heavy_2_exams": _cer(heavy, False), "light_8_exams": _cer(light, False), "pages": len(preds),
    }


def _pick_best_unet() -> str:
    cands = []
    for rel in (
        "models/strike_seg_unet_v4_ens.json",
        "models/strike_seg_unet_v4_convnext.pt",
        "models/strike_seg_unet_v4_r34.pt",
        "models/strike_seg_unet_r18_v3.pt",
        "models/strike_seg_unet_r18_v2.pt",
    ):
        pt_p = Path(f"{ROOT}/{rel}")
        if not pt_p.is_file():
            continue
        meta_p = pt_p if pt_p.suffix == ".json" else pt_p.with_suffix(".json")
        f1, ap_o = 0.0, 0.0
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if pt_p.suffix == ".json":
                specs = meta.get("ensemble_ckpts") or []
                if not specs or not all((pt_p.parent / s["ckpt"]).is_file() for s in specs):
                    continue
            dm = meta.get("dev_metrics") or {}
            f1 = float((dm.get("co_vung") or {}).get("F1") or 0.0)
            ap_o = float(dm.get("AP_o") or 0.0)
        cands.append((f1, ap_o, rel))
    assert cands, "Không tìm thấy U-Net checkpoint nào trong models/"
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    cr.log("[P5-UNET] Ứng viên: " + ", ".join(f"{r}(F1={f:.3f},AP={a:.3f})" for f, a, r in cands))
    return cands[0][2]


if PHASES["gemma_v3_ablation"] and "gemma_v3_ctx_test" not in DEC and time.time() < DEADLINE:
    with cr.stage("gemma_v3_ablation"):
        best_unet = _pick_best_unet()
        splits_p5 = json.loads(Path(f"{ROOT}/data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
        Path(f"{ROOT}/dev_ids.txt").write_text("\n".join(splits_p5["dev"]), encoding="utf-8")
        Path(f"{ROOT}/test_ids.txt").write_text("\n".join(splits_p5["test"]), encoding="utf-8")

        base_variants = {
            "ctx_grow": ["--strike-mode", "erase", "--strike-ckpt", best_unet, "--erase-grow"],
            "ctx_soft_zoom_len": [
                "--strike-mode", "erase", "--strike-ckpt", best_unet,
                "--erase-soft", "--zoom-long-cells", "--length-hints", "--loop-fallback-temp", "0.25",
            ],
        }
        model_plan = []
        if (DPO_ADAPTER_SRC / "adapter_model.safetensors").is_file():
            model_plan.append("dpo")
        model_plan.append("sft")
        cr.log(f"[P5] Kế hoạch so sánh công bằng v9-ctx: models={model_plan} | U-Net={best_unet}")

        def _ensure_model_dir(mtag: str) -> str:
            if mtag == "dpo":
                if not os.path.isfile(f"{MERGED_DPO_DIR}/processor_config.json") and shutil.disk_usage("/tmp").free < 75 * 1024**3:
                    if os.path.isdir(MERGED_SFT_DIR):
                        cr.log("[P5-DISK] Dọn /tmp/gemma_sft_merged trước khi gộp DPO")
                        shutil.rmtree(MERGED_SFT_DIR, ignore_errors=True)
                return merge_dpo_single_pass(GEMMA_BASE, SFT_ADAPTER_DIR, str(DPO_ADAPTER_SRC), MERGED_DPO_DIR, MERGED_SFT_DIR)
            if not os.path.isfile(f"{MERGED_SFT_DIR}/processor_config.json") and shutil.disk_usage("/tmp").free < 75 * 1024**3:
                if os.path.isdir(MERGED_DPO_DIR):
                    cr.log("[P5-DISK] Dọn /tmp/gemma_dpo_merged trước khi gộp SFT")
                    shutil.rmtree(MERGED_DPO_DIR, ignore_errors=True)
            return merge_lora_subprocess(GEMMA_BASE, SFT_ADAPTER_DIR, MERGED_SFT_DIR)

        dev_scores = DEC.get("gemma_v3_ctx_dev") or {}
        abl_dir = Path(f"{RUN_LOCAL}/ablation_v3_ctx")
        active_vllm_tag = None
        try:
            for mtag in model_plan:
                pending_vs = [vn for vn in base_variants if f"{mtag}_{vn}" not in dev_scores]
                if not pending_vs or time.time() >= DEADLINE:
                    continue
                if active_vllm_tag != mtag:
                    stop_vllm()
                    mdir = _ensure_model_dir(mtag)
                    start_vllm(mdir, "gemma-4-31b-it", f"ablation_{mtag}", max_images=16)
                    active_vllm_tag = mtag
                for vname in pending_vs:
                    if time.time() >= DEADLINE:
                        break
                    k_full = f"{mtag}_{vname}"
                    vout = abl_dir / f"gemma_{k_full}_dev"
                    rc = cr.run_logged([
                        sys.executable, "-X", "utf8", "scripts/run_pipeline_v8.py",
                        "--config", "configs_1026/gemma-4-31b-it-v9-ctx.yaml",
                        "--openai-base", "http://localhost:8000/v1",
                        "--dataset", "run1453", "--ids", "dev_ids.txt",
                        "--workers", str(VLLM_WORKERS), "--out", str(vout), *base_variants[vname],
                    ], f"{LOGS}/p5_ctx_{k_full}_dev.log", cwd=ROOT, tail=20)
                    if rc == 0 and (vout / "predictions.jsonl").is_file():
                        dev_scores[k_full] = {
                            "unet": best_unet, "model": mtag, "variant_base": vname,
                            **eval_split_heavy(str(vout / "predictions.jsonl"), "dev"),
                        }
                        decide("gemma_v3_ctx_dev", dev_scores)
                        SYNC_RUN.sync_now()

            best_k = min(dev_scores, key=lambda k: dev_scores[k].get("all") or 999.0) if dev_scores else None
            best_cer = (dev_scores[best_k].get("all") or 999.0) if best_k else 999.0
            if best_k:
                cmp_str = ", ".join(f"{k}={dev_scores[k].get('all')}%" for k in sorted(dev_scores))
                cr.log(f"[P5-COMPARE] {cmp_str} | best={best_k} ({best_cer}%) vs baseline={SFT_DEV_BASELINE}%")

            if best_k and (FORCE_TEST_EVAL or best_cer <= SFT_DEV_BASELINE) and time.time() < DEADLINE:
                best_mtag = dev_scores[best_k].get("model") or "sft"
                best_vbase = dev_scores[best_k].get("variant_base") or "ctx_grow"
                if active_vllm_tag != best_mtag:
                    stop_vllm()
                    mdir = _ensure_model_dir(best_mtag)
                    start_vllm(mdir, "gemma-4-31b-it", f"ablation_{best_mtag}_test", max_images=16)
                    active_vllm_tag = best_mtag
                tout = abl_dir / f"gemma_{best_k}_test"
                rc = cr.run_logged([
                    sys.executable, "-X", "utf8", "scripts/run_pipeline_v8.py",
                    "--config", "configs_1026/gemma-4-31b-it-v9-ctx.yaml",
                    "--openai-base", "http://localhost:8000/v1",
                    "--dataset", "run1453", "--ids", "test_ids.txt",
                    "--workers", str(VLLM_WORKERS), "--out", str(tout), *base_variants[best_vbase],
                ], f"{LOGS}/p5_ctx_{best_k}_test.log", cwd=ROOT, tail=20)
                if rc == 0 and (tout / "predictions.jsonl").is_file():
                    decide("gemma_v3_ctx_test", {
                        "variant": best_k, "model": best_mtag, "unet": best_unet,
                        "dev_best": dev_scores[best_k], **eval_split_heavy(str(tout / "predictions.jsonl"), "test"),
                    })
            elif best_k and time.time() < DEADLINE:
                decide("gemma_v3_ctx_test", {"skipped_gate": True, "best_dev_variant": best_k, "dev": dev_scores[best_k]})
        finally:
            stop_vllm()
            SYNC_RUN.sync_now()
print("P5 Gemma v3 Dev:", DEC.get("gemma_v3_ctx_dev"), "| Test:", DEC.get("gemma_v3_ctx_test"))
'''

CELL8 = r'''# 8. P6 — MiniCPM-OCR Jev (2B) AI Judge + Best-of-N Ensemble & Review Queue (tối ưu tối đa G4 96 GB / 177 GB RAM)
import gc as _gc_j
import io as _io_j
import math as _math_j
import random as _rnd_j
import threading as _th_j
from collections import defaultdict as _dd_j
from concurrent.futures import ThreadPoolExecutor as _TPE_j
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import torch
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModel, AutoModelForSequenceClassification, AutoProcessor, get_cosine_schedule_with_warmup
from src.jev_judge import compute_binary_auroc, render_candidate_image
from scripts.ensemble_jev import build_jev_training_pairs

JEV_DIR = Path(f"{RUN_LOCAL}/jev")
JEV_CKPT_DIR = JEV_DIR / "jev_ckpt_v2"
JEV_BEST_DIR = JEV_DIR / "jev_vi_htr_lora_best_v2"
JEV_ADAPTER_DRIVE = Path(f"{BASE}/ft_lora/jev_vi_htr_v2")
JEV_CELL_ROOT = Path(f"{ROOT}/data/ft_v8/work/blocks")
_JEV_RENDER_LOCK = _th_j.Lock()
_CROP_IMG_CACHE: dict[str, Image.Image] = {}
_CAND_IMG_CACHE: dict[tuple[str, str], Image.Image] = {}


def _collect_jev_runs() -> dict[str, str]:
    cands = {
        "gemma_e24": f"{ROOT}/results_1026_v8/a100_all_v1/gemma_full/report/merged/predictions.jsonl",
        "gemma_u1":  f"{ROOT}/results_1026_v8/v9_full_erase_20261119/report/merged/predictions.jsonl",
        "gemini31":  f"{ROOT}/results_1026_v8/v11_gemini-3.1-flash-lite_final/run1453/predictions.jsonl",
    }
    for k, p in list(cands.items()):
        dp = p.replace(ROOT, BASE)
        if not os.path.isfile(p) and os.path.isfile(dp):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copyfile(dp, p)
    for m_b in ("qwen3_vl_8b", "ocria_1"):
        parts = [f"{BASE}/ocr_bench/kaggle_ocr_v1/{m_b}/lora/{sp}/predictions.jsonl" for sp in ("dev", "test")]
        avail = [sp for sp in parts if os.path.isfile(sp)]
        if avail:
            mp = JEV_DIR / "bench_preds" / f"{m_b}_predictions.jsonl"
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text("\n".join(Path(sp).read_text(encoding="utf-8").strip() for sp in avail) + "\n", encoding="utf-8")
            cands[m_b] = str(mp)
    dpo_parts = [f"{RUN_LOCAL}/{sp}_predictions.jsonl" for sp in ("dev", "test") if os.path.isfile(f"{RUN_LOCAL}/{sp}_predictions.jsonl")]
    if dpo_parts:
        mp = JEV_DIR / "bench_preds" / "gemma_dpo_predictions.jsonl"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text("\n".join(Path(sp).read_text(encoding="utf-8").strip() for sp in dpo_parts) + "\n", encoding="utf-8")
        cands["gemma_dpo"] = str(mp)
    ctx_dec = DEC.get("gemma_v3_ctx_test") or {}
    old_dec = DEC.get("gemma_v3_test") or {}
    best_v = ctx_dec.get("variant") or ctx_dec.get("best_dev_variant") or old_dec.get("variant") or old_dec.get("best_dev_variant")
    abl_base = f"{RUN_LOCAL}/ablation_v3_ctx" if ctx_dec else f"{RUN_LOCAL}/ablation_v3"
    if best_v:
        abl_parts = [p for p in (f"{abl_base}/gemma_{best_v}_dev/predictions.jsonl",
                                 f"{abl_base}/gemma_{best_v}_test/predictions.jsonl") if os.path.isfile(p)]
        if abl_parts:
            mp = JEV_DIR / "bench_preds" / "gemma_ablation_predictions.jsonl"
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text("\n".join(Path(sp).read_text(encoding="utf-8").strip() for sp in abl_parts) + "\n", encoding="utf-8")
            cands["gemma_ablation"] = str(mp)
    dpo_ctx_p = f"{RUN_LOCAL}/ablation_v3_ctx/gemma_dpo_ctx_grow_dev/predictions.jsonl"
    if os.path.isfile(dpo_ctx_p) and best_v != "dpo_ctx_grow":
        cands["gemma_dpo_ctx"] = dpo_ctx_p
    return {k: p for k, p in cands.items() if os.path.isfile(p)}


def _load_base_jev_model():
    last_exc = None
    for cls in (AutoModelForSequenceClassification, AutoModel):
        for dt_kw in ({"dtype": torch.bfloat16}, {"torch_dtype": torch.bfloat16}):
            for extra in ({"attn_implementation": "sdpa"}, {}):
                try:
                    return cls.from_pretrained(JEV_MODEL_ID, trust_remote_code=True, device_map="auto", **dt_kw, **extra)
                except (TypeError, ValueError, RuntimeError) as exc:
                    last_exc = exc
    raise RuntimeError(f"Không nạp được {JEV_MODEL_ID}: {last_exc}")


def _load_jev(adapter_dir=None):
    proc = AutoProcessor.from_pretrained(JEV_MODEL_ID, trust_remote_code=True)
    if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
        proc.tokenizer.padding_side = "left"
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
    m = _load_base_jev_model()
    if adapter_dir and os.path.isdir(adapter_dir):
        m = PeftModel.from_pretrained(m, adapter_dir)
    m.eval()
    return m, proc


def _cap_edge_j(im: Image.Image, max_edge: int = 1024) -> Image.Image:
    w, h = im.size
    mx = max(w, h)
    return im if mx <= max_edge else im.resize((max(1, round(w * max_edge / mx)), max(1, round(h * max_edge / mx))), Image.BILINEAR)


def _render_cand_j(text: str, category: str) -> Image.Image:
    txt = (text or "").strip()
    if category == "formula" and ("$" in txt or "\\" in txt):
        try:
            expr = txt if "$" in txt else f"${txt}$"
            fig = Figure(figsize=(8.0, 2.2), dpi=140)
            FigureCanvasAgg(fig)
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.text(0.03, 0.5, expr, fontsize=14, va="center", ha="left", color="black")
            buf = _io_j.BytesIO()
            fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", pad_inches=0.12)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        except Exception:
            pass
    return render_candidate_image(txt)


def _get_crop_cached(path: str) -> Image.Image:
    with _JEV_RENDER_LOCK:
        im = _CROP_IMG_CACHE.get(path)
    if im is not None:
        return im
    loaded = _cap_edge_j(Image.open(path).convert("RGB"))
    with _JEV_RENDER_LOCK:
        if len(_CROP_IMG_CACHE) < 8000:
            _CROP_IMG_CACHE[path] = loaded
    return loaded


def _get_cand_cached(text: str, category: str) -> Image.Image:
    key = (text, category)
    with _JEV_RENDER_LOCK:
        im = _CAND_IMG_CACHE.get(key)
    if im is not None:
        return im
    with _JEV_RENDER_LOCK:
        rendered = _cap_edge_j(_render_cand_j(text, category))
        if len(_CAND_IMG_CACHE) < 25000:
            _CAND_IMG_CACHE[key] = rendered
    return rendered


def _format_jev_prompt(proc, cand_text: str, category: str) -> str:
    txt = (cand_text or "")[:1400]
    inst = (f"Category: {category}\nCompare the handwritten document region (Image 1) with the rendered OCR candidate (Image 2) "
            f"and candidate transcription:\n{txt}\nJudge whether the OCR transcription accurately matches Image 1.")
    if hasattr(proc, "apply_chat_template") and getattr(proc, "chat_template", None):
        try:
            return proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": inst}]}],
                                            tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return inst


def _build_jev_batch_cpu(proc, items: list[dict]) -> dict:
    texts = [_format_jev_prompt(proc, it["cand_text"], it["category"]) for it in items]
    imgs = [[it["crop_img"], it["cand_img"]] for it in items]
    with _JEV_RENDER_LOCK:
        try:
            return dict(proc(text=texts, images=imgs, padding=True, return_tensors="pt"))
        except Exception:
            return dict(proc(text=texts, images=[im for pr in imgs for im in pr], padding=True, return_tensors="pt"))


def _jev_to_dev(enc_cpu: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v for k, v in enc_cpu.items()}


def _jev_logits(out) -> torch.Tensor:
    lg = out.logits if hasattr(out, "logits") else out[0]
    return lg[:, -1, :] if lg.ndim == 3 else lg


def _score_split_jev(m, proc, runs_map: dict[str, str], split_name: str, out_jsonl: Path) -> dict:
    splits = json.loads(Path(f"{ROOT}/data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    ids = sorted(splits[split_name])
    pages = load_pages(Path(f"{ROOT}/data/gt_v3/final"), ids=set(ids))
    preds = {k: load_predictions(Path(p)) for k, p in runs_map.items()}
    done = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done.add((r["sample_id"], int(r["cell_idx"]), r["model_name"]))
    pending = []
    for sid in ids:
        page = pages.get(sid)
        if not page:
            continue
        for mn, pmap in preds.items():
            if sid not in pmap:
                continue
            for c in evaluate_page(page, pmap[sid], sensitivity=False)["cells"]:
                ci = int(c["cell"])
                img_p = JEV_CELL_ROOT / sid / f"b{ci:02d}.png"
                if not img_p.exists() or (sid, ci, mn) in done:
                    continue
                gt_txt = (c["reference"] or "").strip()
                cand_txt = (c["prediction"] if c["kind"] == "matched" else "").strip()
                rk, pk = norm_key(gt_txt), norm_key(cand_txt)
                cer = 0.0 if rk == pk else Levenshtein.distance(rk, pk) / max(1, len(rk))
                is_math = ("$" in gt_txt) or ("\\begin{" in gt_txt)
                pending.append({
                    "sample_id": sid, "cell_idx": ci, "model_name": mn,
                    "img_path": str(img_p), "cand_text": cand_txt,
                    "label": 1 if cer <= 0.05 else 0, "is_math": is_math, "category": "formula" if is_math else "text",
                })
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    bs, idx, bno = JEV_EVAL_BS, 0, 0
    dev_m = next(m.parameters()).device
    t_eval = time.time()

    def _prep_eval_chunk(chunk_rows):
        items = [{**t, "crop_img": _get_crop_cached(t["img_path"]),
                  "cand_img": _get_cand_cached(t["cand_text"], t["category"])} for t in chunk_rows]
        if hasattr(m, "predict_score"):
            return items, None
        return items, _build_jev_batch_cpu(proc, items)

    with _TPE_j(max_workers=1) as pf_pool, out_jsonl.open("a", encoding="utf-8") as f:
        nxt_fut = pf_pool.submit(_prep_eval_chunk, pending[idx:idx + bs]) if idx < len(pending) else None
        while idx < len(pending) and time.time() < DEADLINE:
            chunk = pending[idx:idx + bs]
            items, enc_cpu = nxt_fut.result() if nxt_fut is not None else _prep_eval_chunk(chunk)
            nxt_idx = idx + len(chunk)
            nxt_fut = pf_pool.submit(_prep_eval_chunk, pending[nxt_idx:nxt_idx + bs]) if nxt_idx < len(pending) else None
            inp = out = lg = None
            try:
                if enc_cpu is None:
                    scores = [float(m.predict_score(it["crop_img"], it["cand_text"], it["cand_img"])) for it in items]
                else:
                    inp = _jev_to_dev(enc_cpu, dev_m)
                    with torch.inference_mode():
                        out = m(**inp)
                        lg = _jev_logits(out)
                        probs = torch.sigmoid(lg.squeeze(-1).float()) if lg.shape[-1] == 1 else torch.softmax(lg.float(), dim=-1)[:, 1]
                        scores = [float(x) for x in probs.detach().cpu().tolist()]
            except torch.cuda.OutOfMemoryError:
                inp = out = lg = None; _gc_j.collect(); torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    cr.log(f"[JEV-EVAL] CUDA OOM -> hạ JEV_EVAL_BS={bs}")
                    nxt_fut = pf_pool.submit(_prep_eval_chunk, pending[idx:idx + bs])
                    continue
                raise
            for item, sc in zip(chunk, scores):
                f.write(json.dumps({"sample_id": item["sample_id"], "cell_idx": item["cell_idx"],
                                    "model_name": item["model_name"], "score": round(float(sc), 6),
                                    "label": item["label"], "is_math": item["is_math"]}, ensure_ascii=False) + "\n")
            f.flush(); idx += len(chunk); bno += 1
            if bno % 20 == 0:
                sp_100 = (time.time() - t_eval) / max(1, idx) * 100.0
                cr.log(f"[JEV-EVAL {split_name}] {idx}/{len(pending)} ô ({sp_100:.1f}s/100 ô)")
                SYNC_RUN.sync_now()
    ay, as_, my, ms, ty, ts = [], [], [], [], [], []
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                ay.append(r["label"]); as_.append(r["score"])
                (my if r["is_math"] else ty).append(r["label"])
                (ms if r["is_math"] else ts).append(r["score"])
    return {"n": len(ay), "auroc_all": compute_binary_auroc(ay, as_),
            "auroc_math": compute_binary_auroc(my, ms), "auroc_vn_text": compute_binary_auroc(ty, ts)}


if PHASES["jev_judge_ensemble"] and "jev_test_ensemble_v2" not in DEC and time.time() < DEADLINE:
    _free_gpu()
    if not JEV_BEST_DIR.is_dir() and JEV_ADAPTER_DRIVE.is_dir():
        cr.copy_tree(JEV_ADAPTER_DRIVE, JEV_BEST_DIR)
    JEV_ACTIVE_RUNS = _collect_jev_runs()
    cr.log(f"[P6] Các run đối chiếu Jev: {list(JEV_ACTIVE_RUNS.keys())}")
    if len(JEV_ACTIVE_RUNS) < 2:
        cr.log("[P6-SKIP] Cần >= 2 run đối chiếu để chạy Jev ensemble")
        decide("jev_test_ensemble_v2", {"skipped": "lt_2_runs", "runs": list(JEV_ACTIVE_RUNS.keys())})
    else:
        if "jev_zeroshot_dev" not in DEC:
            with cr.stage("jev_zeroshot_dev"):
                jev_model, jev_proc = _load_jev()
                res_zs = _score_split_jev(jev_model, jev_proc, JEV_ACTIVE_RUNS, "dev", JEV_DIR / "jev_dev_zeroshot.jsonl")
                decide("jev_zeroshot_dev", res_zs)
                _free_gpu(); SYNC_RUN.sync_now()

        vn_auroc = float((DEC.get("jev_zeroshot_dev") or {}).get("auroc_vn_text") or 0.0)
        if vn_auroc < MIN_ZS_AUROC and "jev_lora_v2_dev" not in DEC and time.time() < DEADLINE:
            with cr.stage("jev_lora_ft"):
                pairs_f = JEV_DIR / "jev_train_pairs_v2.jsonl"
                if not pairs_f.exists():
                    build_jev_training_pairs(Path(f"{ROOT}/data/gt_v3/final"), Path(f"{ROOT}/data/gt_v3/splits.json"),
                                             "train", {k: Path(v) for k, v in JEV_ACTIVE_RUNS.items()}, JEV_CELL_ROOT, pairs_f)
                rows_j = [json.loads(ln) for ln in pairs_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
                n_pos = sum(1 for r in rows_j if int(r["label"]) == 1)
                pos_w = max(0.25, min(4.0, max(1, len(rows_j) - n_pos) / max(1, n_pos)))
                by_cell = _dd_j(lambda: {"pos": [], "neg": []})
                for r in rows_j:
                    r["category"] = "formula" if ("$" in (r.get("gt_text") or "") or "\\begin{" in (r.get("gt_text") or "")) else "text"
                    by_cell[(r["sample_id"], int(r["cell_idx"]))]["pos" if int(r["label"]) == 1 else "neg"].append(r)
                rank_pairs = [(pr, nr) for g in by_cell.values() if g["pos"] and g["neg"] for pr in g["pos"] for nr in g["neg"]]

                proc_j = AutoProcessor.from_pretrained(JEV_MODEL_ID, trust_remote_code=True)
                if hasattr(proc_j, "tokenizer") and proc_j.tokenizer is not None:
                    proc_j.tokenizer.padding_side = "left"
                    if proc_j.tokenizer.pad_token is None:
                        proc_j.tokenizer.pad_token = proc_j.tokenizer.eos_token
                base_j = _load_base_jev_model()
                if hasattr(base_j, "config"):
                    base_j.config.use_cache = False
                if hasattr(base_j, "gradient_checkpointing_enable"):
                    try:
                        base_j.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    except TypeError:
                        base_j.gradient_checkpointing_enable()
                if hasattr(base_j, "enable_input_require_grads"):
                    base_j.enable_input_require_grads()
                state_f = JEV_CKPT_DIR / "train_state.json"
                if state_f.exists() and (JEV_CKPT_DIR / "adapter").is_dir():
                    st_j = json.loads(state_f.read_text(encoding="utf-8"))
                    jev_model = PeftModel.from_pretrained(base_j, str(JEV_CKPT_DIR / "adapter"), is_trainable=True)
                else:
                    st_j = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_dev_auroc": -1.0}
                    keep_m = ("score", "classifier", "cls_head", "head", "resampler", "merger", "mm_projector", "vpm_proj")
                    m_save = sorted({n.split(".")[-1] for n, _ in base_j.named_modules() if n.split(".")[-1] in keep_m})
                    jev_model = get_peft_model(base_j, LoraConfig(
                        r=16, lora_alpha=32, lora_dropout=0.05,
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                        modules_to_save=m_save or None, task_type="SEQ_CLS",
                    ))
                J_EPOCHS = 3
                steps_ep = max(1, _math_j.ceil(len(rows_j) / JEV_TRAIN_BS))
                tot_opt_j = J_EPOCHS * max(1, _math_j.ceil(steps_ep / JEV_GRAD_ACCUM))
                j_params = [p for p in jev_model.parameters() if p.requires_grad]
                try:
                    opt_j = torch.optim.AdamW(j_params, lr=1.2e-4, weight_decay=0.01, fused=True)
                except (TypeError, RuntimeError):
                    opt_j = torch.optim.AdamW(j_params, lr=1.2e-4, weight_decay=0.01)
                sched_j = get_cosine_schedule_with_warmup(opt_j, max(1, int(0.05 * tot_opt_j)), tot_opt_j)
                opt_jp = JEV_CKPT_DIR / "opt_sched.pt"
                if state_f.exists() and opt_jp.exists():
                    try:
                        os_j = torch.load(opt_jp, map_location="cpu", weights_only=False)
                        sched_j.load_state_dict(os_j["sched"])
                        so_j = os_j.get("opt") or {}
                        sst_j = next(iter((so_j.get("state") or {}).values()), {})
                        if "exp_avg" in sst_j and "exp_avg_sq" in sst_j:
                            opt_j.load_state_dict(so_j)
                    except Exception as exc:
                        cr.log(f"[JEV-RESUME-WARN] {exc}")

                def _save_j(ep, step_ep, gs, best_a):
                    JEV_CKPT_DIR.mkdir(parents=True, exist_ok=True)
                    jev_model.save_pretrained(str(JEV_CKPT_DIR / "adapter"))
                    torch.save({"opt_cls": type(opt_j).__name__, "opt": opt_j.state_dict(), "sched": sched_j.state_dict()}, opt_jp)
                    state_f.write_text(json.dumps({"epoch": ep, "step_in_epoch": step_ep, "global_step": gs, "best_dev_auroc": best_a}), encoding="utf-8")
                    SYNC_RUN.sync_now()

                rng_j, dev_ft_res, last_jt, stopped_j = _rnd_j.Random(42), None, time.time(), False
                dev_j = next(jev_model.parameters()).device
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                def _prep_train_step_cpu(chunk_rows):
                    items = [{"crop_img": _get_crop_cached(r["image_path"]),
                              "cand_img": _get_cand_cached(r["candidate_text"], r["category"]),
                              "cand_text": r["candidate_text"], "category": r["category"], "label": int(r["label"])} for r in chunk_rows]
                    enc_bce = _build_jev_batch_cpu(proc_j, items)
                    tg_list = [it["label"] for it in items]
                    ps_pairs, enc_pair = [], None
                    if rank_pairs:
                        ps_pairs = rng_j.sample(rank_pairs, k=min(len(rank_pairs), max(1, len(chunk_rows) // 2)))
                        pi = [{"crop_img": _get_crop_cached(pr["image_path"]), "cand_img": _get_cand_cached(pr["candidate_text"], pr["category"]),
                               "cand_text": pr["candidate_text"], "category": pr["category"]} for pr, _ in ps_pairs]
                        ni = [{"crop_img": _get_crop_cached(nr["image_path"]), "cand_img": _get_cand_cached(nr["candidate_text"], nr["category"]),
                               "cand_text": nr["candidate_text"], "category": nr["category"]} for _, nr in ps_pairs]
                        enc_pair = _build_jev_batch_cpu(proc_j, pi + ni)
                    return chunk_rows, ps_pairs, enc_bce, tg_list, enc_pair

                def _step_bce_with_split(sub_rows, pre_enc, pre_tg, scale_w: float) -> float:
                    if pre_enc is None:
                        items = [{"crop_img": _get_crop_cached(r["image_path"]),
                                  "cand_img": _get_cand_cached(r["candidate_text"], r["category"]),
                                  "cand_text": r["candidate_text"], "category": r["category"], "label": int(r["label"])} for r in sub_rows]
                        pre_enc = _build_jev_batch_cpu(proc_j, items)
                        pre_tg = [it["label"] for it in items]
                    enc_b = lg = tg = l_bce = None
                    try:
                        enc_b = _jev_to_dev(pre_enc, dev_j)
                        lg = _jev_logits(jev_model(**enc_b))
                        tg = torch.tensor(pre_tg, device=dev_j)
                        if lg.shape[-1] == 1:
                            l_bce = F.binary_cross_entropy_with_logits(lg.squeeze(-1).float(), tg.float(), pos_weight=torch.tensor([pos_w], device=dev_j))
                        else:
                            l_bce = F.cross_entropy(lg.float(), tg.long(), weight=torch.tensor([1.0, pos_w], device=dev_j))
                        val = float(l_bce.detach().item())
                        (l_bce * scale_w).backward()
                        return val
                    except torch.cuda.OutOfMemoryError:
                        enc_b = lg = tg = l_bce = None
                        _gc_j.collect(); torch.cuda.empty_cache()
                        if len(sub_rows) <= 1:
                            raise
                        mid = len(sub_rows) // 2
                        cr.log(f"[JEV-OOM-SPLIT] bce {len(sub_rows)} -> {mid}+{len(sub_rows) - mid}")
                        v1 = _step_bce_with_split(sub_rows[:mid], None, None, scale_w * mid / len(sub_rows))
                        v2 = _step_bce_with_split(sub_rows[mid:], None, None, scale_w * (len(sub_rows) - mid) / len(sub_rows))
                        return (v1 * mid + v2 * (len(sub_rows) - mid)) / len(sub_rows)
                    finally:
                        enc_b = lg = tg = l_bce = None

                def _step_rank_with_split(sub_pairs, pre_enc, scale_w: float) -> float:
                    if not sub_pairs:
                        return 0.0
                    k_sub = len(sub_pairs)
                    if pre_enc is None:
                        pi = [{"crop_img": _get_crop_cached(pr["image_path"]), "cand_img": _get_cand_cached(pr["candidate_text"], pr["category"]),
                               "cand_text": pr["candidate_text"], "category": pr["category"]} for pr, _ in sub_pairs]
                        ni = [{"crop_img": _get_crop_cached(nr["image_path"]), "cand_img": _get_cand_cached(nr["candidate_text"], nr["category"]),
                               "cand_text": nr["candidate_text"], "category": nr["category"]} for _, nr in sub_pairs]
                        pre_enc = _build_jev_batch_cpu(proc_j, pi + ni)
                    enc_p = lp_all = lp = ln = sp = sn = l_rk = None
                    try:
                        enc_p = _jev_to_dev(pre_enc, dev_j)
                        lp_all = _jev_logits(jev_model(**enc_p))
                        lp, ln = lp_all[:k_sub], lp_all[k_sub:]
                        sp = lp.squeeze(-1).float() if lp.shape[-1] == 1 else (lp[:, 1] - lp[:, 0]).float()
                        sn = ln.squeeze(-1).float() if ln.shape[-1] == 1 else (ln[:, 1] - ln[:, 0]).float()
                        l_rk = F.softplus(-(sp - sn)).mean()
                        val = float(l_rk.detach().item())
                        (0.3 * l_rk * scale_w).backward()
                        return val
                    except torch.cuda.OutOfMemoryError:
                        enc_p = lp_all = lp = ln = sp = sn = l_rk = None
                        _gc_j.collect(); torch.cuda.empty_cache()
                        if k_sub <= 1:
                            raise
                        mid = k_sub // 2
                        cr.log(f"[JEV-OOM-SPLIT] rank {k_sub} -> {mid}+{k_sub - mid}")
                        v1 = _step_rank_with_split(sub_pairs[:mid], None, scale_w * mid / k_sub)
                        v2 = _step_rank_with_split(sub_pairs[mid:], None, scale_w * (k_sub - mid) / k_sub)
                        return (v1 * mid + v2 * (k_sub - mid)) / k_sub
                    finally:
                        enc_p = lp_all = lp = ln = sp = sn = l_rk = None

                for ep in range(st_j["epoch"], J_EPOCHS):
                    ep_rows = list(rows_j); _rnd_j.Random(42 + ep).shuffle(ep_rows)
                    start_b = st_j["step_in_epoch"] if ep == st_j["epoch"] else 0
                    ep_dev_f = JEV_DIR / f"jev_dev_v2_ep{ep + 1}.jsonl"
                    if start_b == 0 and ep_dev_f.exists():
                        ep_dev_f.unlink()
                    jev_model.train(); opt_j.zero_grad(set_to_none=True)
                    tot_l_ep, n_b_ep, accum_micro, t_ep = 0.0, 0, 0, time.time()
                    with _TPE_j(max_workers=1) as pf_pool:
                        nxt_fut = pf_pool.submit(_prep_train_step_cpu, ep_rows[start_b * JEV_TRAIN_BS:(start_b + 1) * JEV_TRAIN_BS]) if start_b < steps_ep else None
                        for b_i in range(start_b, steps_ep):
                            if time.time() > DEADLINE:
                                _save_j(ep, b_i, st_j["global_step"], st_j["best_dev_auroc"]); stopped_j = True; break
                            c_rows, ps_pairs, enc_bce_cpu, tg_list, enc_pair_cpu = nxt_fut.result() if nxt_fut is not None else _prep_train_step_cpu(ep_rows[b_i * JEV_TRAIN_BS:(b_i + 1) * JEV_TRAIN_BS])
                            if b_i + 1 < steps_ep:
                                nxt_fut = pf_pool.submit(_prep_train_step_cpu, ep_rows[(b_i + 1) * JEV_TRAIN_BS:(b_i + 2) * JEV_TRAIN_BS])
                            else:
                                nxt_fut = None
                            loss_bce_v = _step_bce_with_split(c_rows, enc_bce_cpu, tg_list, 1.0 / JEV_GRAD_ACCUM)
                            loss_rk_v = _step_rank_with_split(ps_pairs, enc_pair_cpu, 1.0 / JEV_GRAD_ACCUM) if ps_pairs else 0.0
                            tot_l_ep += loss_bce_v + 0.3 * loss_rk_v
                            n_b_ep += 1
                            accum_micro += 1
                            if accum_micro > 0 and ((b_i + 1) % JEV_GRAD_ACCUM == 0 or (b_i + 1) == steps_ep):
                                torch.nn.utils.clip_grad_norm_(j_params, 1.0)
                                opt_j.step(); sched_j.step(); opt_j.zero_grad(set_to_none=True)
                                st_j["global_step"] += 1
                                accum_micro = 0
                                if time.time() - last_jt >= SYNC_MINUTES * 60:
                                    _save_j(ep, b_i + 1, st_j["global_step"], st_j["best_dev_auroc"]); last_jt = time.time()
                            if n_b_ep > 0 and n_b_ep % 20 == 0:
                                sp_b = (time.time() - t_ep) / n_b_ep
                                vpk = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                                cr.log(f"[JEV-LORA] ep {ep + 1}/{J_EPOCHS} batch {b_i + 1}/{steps_ep} avg_loss={tot_l_ep / n_b_ep:.4f} speed={sp_b:.2f}s/batch vram_peak={vpk:.1f}GB")
                    if stopped_j:
                        break
                    assert n_b_ep > 0 and st_j["global_step"] > 0, f"Jev epoch {ep + 1} có 0 cập nhật trọng số!"
                    jev_model.eval()
                    ep_dev = _score_split_jev(jev_model, proc_j, JEV_ACTIVE_RUNS, "dev", ep_dev_f)
                    cur_auc = float(ep_dev.get("auroc_all") or 0.0)
                    cr.log(f"[JEV-DEV ep{ep + 1}] {json.dumps(ep_dev, ensure_ascii=False)}")
                    if cur_auc > st_j["best_dev_auroc"]:
                        st_j["best_dev_auroc"] = cur_auc
                        dev_ft_res = {"best_epoch": ep + 1, **ep_dev}
                        JEV_BEST_DIR.mkdir(parents=True, exist_ok=True)
                        jev_model.save_pretrained(str(JEV_BEST_DIR))
                        cr.copy_tree(JEV_BEST_DIR, JEV_ADAPTER_DRIVE)
                    _save_j(ep + 1, 0, st_j["global_step"], st_j["best_dev_auroc"]); last_jt = time.time()
                if not stopped_j and dev_ft_res is not None:
                    decide("jev_lora_v2_dev", dev_ft_res)
                _free_gpu(); SYNC_RUN.sync_now()

        if time.time() < DEADLINE and (vn_auroc >= MIN_ZS_AUROC or "jev_lora_v2_dev" in DEC):
            with cr.stage("jev_test_ensemble"):
                use_adp = str(JEV_BEST_DIR) if JEV_BEST_DIR.is_dir() else (str(JEV_ADAPTER_DRIVE) if JEV_ADAPTER_DRIVE.is_dir() else None)
                jev_model, jev_proc = _load_jev(use_adp)
                test_scores_f = JEV_DIR / "jev_test_scores_v2.jsonl"
                auc_test = _score_split_jev(jev_model, jev_proc, JEV_ACTIVE_RUNS, "test", test_scores_f)
                _free_gpu()
                ens_dir = JEV_DIR / "ensemble_test_v2"
                cmd_e = [sys.executable, "-X", "utf8", "scripts/ensemble_jev.py", "--scores", str(test_scores_f),
                         "--split", "test", "--accept-th", str(ACCEPT_TH), "--fallback-th", str(FALLBACK_TH), "--out-dir", str(ens_dir)]
                for k, p in JEV_ACTIVE_RUNS.items():
                    cmd_e.extend(["--run", f"{k}={p}"])
                rc = cr.run_logged(cmd_e, f"{LOGS}/ensemble_jev.log", cwd=ROOT, tail=25)
                assert rc == 0, f"ensemble_jev lỗi, xem {LOGS}/ensemble_jev.log"
                ens_sum = json.loads((ens_dir / "summary.json").read_text(encoding="utf-8"))
                decide("jev_test_ensemble_v2", {"adapter": use_adp or "zeroshot", "auroc_test": auc_test, "ensemble": ens_sum})
                _CROP_IMG_CACHE.clear(); _CAND_IMG_CACHE.clear()
                SYNC_RUN.sync_now()
print("P6 Jev Ensemble:", DEC.get("jev_test_ensemble_v2") or DEC.get("jev_test_ensemble"))
SYNC_RUN.sync_now()
print("===== TỔNG KẾT TOÀN BỘ THÍ NGHIỆM (P1 -> P6) =====")
print(json.dumps(DEC, ensure_ascii=False, indent=2))
'''


def make_nb() -> dict:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in MD.splitlines()]},
    ]
    for src in (CELL0, CELL1, CELL2, CELL3, CELL4, CELL5, CELL6, CELL7, CELL8):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in src.splitlines()],
        })
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "cells": cells,
    }


def main() -> int:
    out = Path(__file__).resolve().parents[2] / "notebooks/06_post_defense/g4_dpo_unetv4_ablation_jev.ipynb"
    out.write_text(json.dumps(make_nb(), ensure_ascii=False, indent=1), encoding="utf-8")
    print("Generated", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
