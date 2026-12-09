"""Sinh notebooks/06_post_defense/a100_jev_judge_ensemble.ipynb: Notebook A100 thử nghiệm MiniCPM-OCR Jev (AI Judge 2B) + Best-of-N.

  P1 jev_zeroshot_dev  : chấm 591 ô dev trên Gemma E24 / OCRia-1 / Qwen3-VL / Gemini 3.1, đo AUROC (tổng, toán, chữ VN)
  P2 jev_lora_ft       : nếu AUROC chữ VN < MIN_ZS_AUROC, tạo cặp từ train (gt_v3) và fine-tune LoRA cho Jev 2B
  P3 jev_test_ensemble : chấm 518 trang test, chạy scripts/ensemble_jev.py chọn Best-of-N + xuất review_queue.json

python -X utf8 tools/colab/make_jev_a100_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

MD = """# A100: AI Judge `MiniCPM-OCR Jev` (2B) & Best-of-N Ensemble

| Pha | Việc | GPU | Ước tính (A100 40/80 GB) |
|---|---|---|---|
| P1 | Chấm zero-shot `openbmb/MiniCPM-OCR-Jev` trên 132 trang `dev` (tách AUROC tổng / toán / chữ VN) | 40/80 GB | ~5–10 phút |
| P2 | Nếu AUROC chữ VN < `MIN_ZS_AUROC` (0,88): tạo cặp từ tập `train` và fine-tune LoRA cho Jev 2B (Pairwise + Weighted BCE, checkpoint mỗi 100 bước) | 40/80 GB | ~15–25 phút |
| P3 | Chấm 518 trang `test`, chạy `scripts/ensemble_jev.py` chọn Best-of-N + xuất `review_queue.json` | 40/80 GB | ~15–25 phút |

**Chạy:** Runtime → Change runtime type → **A100 GPU** → Runtime → **Run all**.
Toàn bộ kết quả và checkpoint đồng bộ tự động mỗi 10 phút lên Drive (`KLTN/results_1026_v8/<RUN_ID>/` và `KLTN/ft_lora/jev_vi_htr_v1/`).
"""

CELL0 = r'''# 0. Cấu hình · mount Drive · giải nén · kiểm tra GPU
RUN_ID = "a100_jev_v1"
PHASES = {"jev_zeroshot_dev": True, "jev_lora_ft": True, "jev_test_ensemble": True}
JEV_MODEL_ID = "openbmb/MiniCPM-OCR-Jev"
MIN_ZS_AUROC = 0.88                        # dưới ngưỡng này trên chữ VN dev thì kích hoạt LoRA trên tập train
ACCEPT_TH, FALLBACK_TH = 0.85, 0.45
BUDGET_H = 12
SYNC_MINUTES = 10
KLTN_FOLDER_ID = ""                        # để trống: tự tìm KLTN trong MyDrive/Shareddrives hoặc Colab Secret KLTN_FOLDER_ID
BASE_OVERRIDE = ""
CODE_SOURCE = "github"                     # "drive" = giải nén code/kltn_code.zip; "github" = git clone GITHUB_REPO
GITHUB_REPO = "https://github.com/Alyn121/HTR.git"
GITHUB_BRANCH = "main"

import os, sys, glob, json, time, shutil, subprocess
DEADLINE = time.time() + BUDGET_H * 3600
os.environ.update(HF_HOME="/content/hf_cache", PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="30",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
from google.colab import drive
drive.mount("/content/drive")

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
            from google.colab import userdata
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

for z, probe in [("run1453.zip", "data/baigiai_2026_10_26_run1453/images/test"),
                 ("ft_data_v8.zip", "data/v8_final_inputs/test.jsonl"),
                 ("ft_v8_cells.zip", "data/ft_v8/train.jsonl"),
                 ("infer_extra.zip", "data/baigiai/labels/test")]:
    zp = f"{BASE}/data/{z}"
    if os.path.isfile(zp) and not os.path.exists(f"{ROOT}/{probe}"):
        subprocess.run(["unzip", "-q", "-o", zp, "-d", ROOT], check=True)

sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr

RUN_REL = f"results_1026_v8/{RUN_ID}"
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
assert int(mem) > 22000 and float(cap) >= 8.0, f"Cần GPU >= 24 GB (bf16: L4/A100/G4): đang có {name} {mem} MiB (cc={cap})"
ULTRA = int(mem) > 88000
IS_BLACKWELL = float(cap) >= 10.0
BIG = int(mem) > 70000
EVAL_BS = 48 if ULTRA else (32 if BIG else 16)
TRAIN_BS = 16 if (ULTRA or BIG) else 8
GRAD_ACCUM = max(1, 32 // TRAIN_BS)
SYNC_RUN = cr.Syncer(RUN_LOCAL, RUN_DRIVE, SYNC_MINUTES * 60); SYNC_RUN.start()
cr.log(f"===== JEV & ENSEMBLE {RUN_ID} | {name} {mem} MiB (cc={cap}, ULTRA={ULTRA}, BIG={BIG}, EVAL_BS={EVAL_BS}, TRAIN_BS={TRAIN_BS}) | DRIVE {BASE} =====")
'''

CELL1 = r'''# 1. Cài thư viện cho MiniCPM-OCR Jev & tự động gom danh sách file dự đoán trên Drive
with cr.stage("install"):
    rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U",
                        "transformers>=5.13", "peft", "accelerate", "rapidfuzz", "jiwer", "pyyaml",
                        "python-dotenv", "pandas", "rich", "pillow", "numpy", "matplotlib"],
                       f"{LOGS}/install.log", tail=5)
    assert rc == 0, f"pip lỗi, xem {LOGS}/install.log"

CANDIDATE_RUNS = {
    "gemma_e24": f"{ROOT}/results_1026_v8/a100_all_v1/gemma_full/report/merged/predictions.jsonl",
    "gemma_u1":  f"{ROOT}/results_1026_v8/v9_full_erase_20261119/report/merged/predictions.jsonl",
    "gemini31":  f"{ROOT}/results_1026_v8/v11_gemini-3.1-flash-lite_final/run1453/predictions.jsonl",
}
for k, p in list(CANDIDATE_RUNS.items()):
    dp = p.replace(ROOT, BASE)
    if not os.path.isfile(p) and os.path.isfile(dp):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        shutil.copyfile(dp, p)

for m_bench in ("qwen3_vl_8b", "ocria_1"):
    merged_p = f"{RUN_LOCAL}/bench_preds/{m_bench}_predictions.jsonl"
    parts = [f"{BASE}/ocr_bench/kaggle_ocr_v1/{m_bench}/lora/{sp}/predictions.jsonl" for sp in ("dev", "test")]
    avail = [sp for sp in parts if os.path.isfile(sp)]
    if avail:
        os.makedirs(os.path.dirname(merged_p), exist_ok=True)
        with open(merged_p, "w", encoding="utf-8") as out_f:
            for sp in avail:
                out_f.write(open(sp, encoding="utf-8").read().rstrip() + "\n")
        CANDIDATE_RUNS[m_bench] = merged_p

ACTIVE_RUNS = {k: p for k, p in CANDIDATE_RUNS.items() if os.path.isfile(p)}
cr.log(f"Các run đối chiếu tìm thấy: {list(ACTIVE_RUNS.keys())}")

JEV_BEST_LOCAL = f"{RUN_LOCAL}/jev_vi_htr_lora_best"
JEV_ADAPTER_DRIVE = f"{BASE}/ft_lora/jev_vi_htr_v1"
if not os.path.isdir(JEV_BEST_LOCAL) and os.path.isdir(JEV_ADAPTER_DRIVE):
    cr.copy_tree(JEV_ADAPTER_DRIVE, JEV_BEST_LOCAL)
    cr.log(f"Đã khôi phục Jev LoRA adapter từ Drive: {JEV_ADAPTER_DRIVE}")
'''

CELL2 = r'''# 2. Helper nạp & chấm MiniCPM-OCR Jev (AutoModelForSequenceClassification + render công thức + batch A100)
import io
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from rapidfuzz.distance import Levenshtein
from transformers import AutoModel, AutoModelForSequenceClassification, AutoProcessor

from scripts.evaluate_gt_v2 import evaluate_page
from scripts.score_run1453 import load_pages, load_predictions, norm_key
from src.jev_judge import compute_binary_auroc, render_candidate_image

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

CELL_IMG_ROOT = Path(f"{ROOT}/data/ft_v8/work/blocks")


def _load_base_jev_model():
    last_exc = None
    for cls in (AutoModelForSequenceClassification, AutoModel):
        for dt_kw in ({"dtype": torch.bfloat16}, {"torch_dtype": torch.bfloat16}):
            for extra in ({"attn_implementation": "sdpa"}, {}):
                try:
                    return cls.from_pretrained(
                        JEV_MODEL_ID,
                        trust_remote_code=True,
                        device_map="auto",
                        **dt_kw,
                        **extra,
                    )
                except (TypeError, ValueError, RuntimeError) as exc:
                    last_exc = exc
                    continue
    raise RuntimeError(f"Không nạp được {JEV_MODEL_ID}: {last_exc}")


def load_jev(adapter_dir=None):
    import transformers
    cr.log(f"[JEV-ENV] torch={torch.__version__} transformers={transformers.__version__}")
    proc = AutoProcessor.from_pretrained(JEV_MODEL_ID, trust_remote_code=True)
    if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
        proc.tokenizer.padding_side = "left"
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = _load_base_jev_model()
    if adapter_dir and os.path.isdir(adapter_dir):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, proc


def _cap_edge(im: Image.Image, max_edge: int = 1024) -> Image.Image:
    w, h = im.size
    m = max(w, h)
    if m <= max_edge:
        return im
    s = max_edge / m
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)


def render_candidate_visual(text: str, category: str) -> Image.Image:
    """Render ảnh ứng viên: nếu là công thức thì ưu tiên vẽ mathtext 2D, lỗi cú pháp rơi về Pillow."""
    txt = (text or "").strip()
    if category == "formula" and ("$" in txt or "\\" in txt):
        try:
            expr = txt
            if "$" not in expr:
                expr = f"${expr}$"
            fig = plt.figure(figsize=(8.0, 2.2), dpi=140)
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.text(0.03, 0.5, expr, fontsize=14, va="center", ha="left", color="black")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", pad_inches=0.12)
            plt.close(fig)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        except Exception:
            plt.close("all")
    return render_candidate_image(txt)


def _format_jev_prompt(proc, cand_text: str, category: str) -> str:
    txt = (cand_text or "")[:1400]
    instruction = (
        f"Category: {category}\n"
        "Compare the handwritten document region (Image 1) with the rendered OCR candidate (Image 2) "
        f"and candidate transcription:\n{txt}\n"
        "Judge whether the OCR transcription accurately matches Image 1."
    )
    if hasattr(proc, "apply_chat_template") and getattr(proc, "chat_template", None):
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": instruction},
            ],
        }]
        try:
            return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return instruction


def build_jev_batch_inputs(proc, items: list[dict], device) -> dict:
    texts = [_format_jev_prompt(proc, it["cand_text"], it["category"]) for it in items]
    imgs = [[_cap_edge(it["crop_img"]), _cap_edge(it["cand_img"])] for it in items]
    try:
        inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt")
    except Exception:
        flat_imgs = [im for pair in imgs for im in pair]
        inp = proc(text=texts, images=flat_imgs, padding=True, return_tensors="pt")
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}


def extract_jev_logits(out) -> torch.Tensor:
    logits = out.logits if hasattr(out, "logits") else out[0]
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    return logits


def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[-1] == 1:
        return torch.sigmoid(logits.squeeze(-1).float())
    return torch.softmax(logits.float(), dim=-1)[:, 1]


@torch.inference_mode()
def score_batch_jev(model, proc, items: list[dict]) -> list[float]:
    if not items:
        return []
    if hasattr(model, "predict_score"):
        return [float(model.predict_score(it["crop_img"], it["cand_text"], it["cand_img"])) for it in items]
    dev = next(model.parameters()).device
    inp = build_jev_batch_inputs(proc, items, dev)
    out = model(**inp)
    probs = logits_to_probs(extract_jev_logits(out))
    return [float(x) for x in probs.detach().cpu().tolist()]


def _prepare_eval_item(task: dict) -> dict:
    crop_im = Image.open(task["img_path"]).convert("RGB")
    cand_im = render_candidate_visual(task["cand_txt"], task["category"])
    return {**task, "crop_img": crop_im, "cand_img": cand_im}


def score_split_to_jsonl(model, proc, split_name: str, out_jsonl: Path) -> dict:
    splits = json.loads(Path(f"{ROOT}/data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    ids = sorted(splits[split_name])
    pages = load_pages(Path(f"{ROOT}/data/gt_v3/final"), ids=set(ids))
    preds = {k: load_predictions(Path(p)) for k, p in ACTIVE_RUNS.items()}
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
        for m, pmap in preds.items():
            if sid not in pmap:
                continue
            ev = evaluate_page(page, pmap[sid], sensitivity=False)
            for c in ev["cells"]:
                ci = int(c["cell"])
                img_p = CELL_IMG_ROOT / sid / f"b{ci:02d}.png"
                if not img_p.exists():
                    continue
                key = (sid, ci, m)
                if key in done:
                    continue
                gt_txt = (c["reference"] or "").strip()
                cand_txt = (c["prediction"] if c["kind"] == "matched" else "").strip()
                rk, pk = norm_key(gt_txt), norm_key(cand_txt)
                cer = 0.0 if rk == pk else Levenshtein.distance(rk, pk) / max(1, len(rk))
                is_math = ("$" in gt_txt) or ("\\begin{" in gt_txt)
                pending.append({
                    "sample_id": sid, "cell_idx": ci, "model_name": m,
                    "img_path": str(img_p), "cand_txt": cand_txt,
                    "label": 1 if cer <= 0.05 else 0,
                    "is_math": is_math, "category": "formula" if is_math else "text",
                })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    bs = EVAL_BS
    idx = 0
    batch_no = 0
    with ThreadPoolExecutor(max_workers=8) as pool, out_jsonl.open("a", encoding="utf-8") as f:
        while idx < len(pending) and time.time() < DEADLINE:
            chunk = pending[idx:idx + bs]
            prepped = list(pool.map(_prepare_eval_item, chunk))
            try:
                scores = score_batch_jev(model, proc, prepped)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    cr.log(f"[JEV-EVAL] CUDA OOM -> giảm EVAL_BS xuống {bs}")
                    continue
                raise
            for item, sc in zip(chunk, scores):
                f.write(json.dumps({
                    "sample_id": item["sample_id"], "cell_idx": item["cell_idx"],
                    "model_name": item["model_name"], "score": round(float(sc), 6),
                    "label": item["label"], "is_math": item["is_math"],
                }, ensure_ascii=False) + "\n")
            f.flush()
            idx += len(chunk)
            batch_no += 1
            if batch_no % 20 == 0:
                SYNC_RUN.sync_now()

    all_y, all_s, math_y, math_s, text_y, text_s = [], [], [], [], [], []
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            all_y.append(r["label"]); all_s.append(r["score"])
            (math_y if r["is_math"] else text_y).append(r["label"])
            (math_s if r["is_math"] else text_s).append(r["score"])
    return {
        "n": len(all_y),
        "auroc_all": compute_binary_auroc(all_y, all_s),
        "auroc_math": compute_binary_auroc(math_y, math_s),
        "auroc_vn_text": compute_binary_auroc(text_y, text_s),
    }
'''

CELL3 = r'''# 3. P1 — Chấm zero-shot MiniCPM-OCR Jev trên tập dev
DEV_ZS_JSONL = Path(f"{RUN_LOCAL}/jev_dev_zeroshot.jsonl")
if PHASES["jev_zeroshot_dev"] and "jev_zeroshot_dev" not in DEC:
    with cr.stage("jev_zeroshot_dev"):
        jev_model, jev_proc = load_jev()
        smoke_im = Image.new("RGB", (256, 96), (255, 255, 255))
        smoke_sc = score_batch_jev(jev_model, jev_proc, [{"crop_img": smoke_im, "cand_img": smoke_im, "cand_text": "x = 1", "category": "text"}])
        assert len(smoke_sc) == 1 and 0.0 <= smoke_sc[0] <= 1.0, f"Jev smoke check bất thường: {smoke_sc}"
        cr.log(f"[JEV-SMOKE] OK score={smoke_sc[0]:.4f}")
        res = score_split_to_jsonl(jev_model, jev_proc, "dev", DEV_ZS_JSONL)
        decide("jev_zeroshot_dev", res)
        del jev_model; torch.cuda.empty_cache()
        SYNC_RUN.sync_now()
print("P1 Zero-shot Dev AUROC:", DEC.get("jev_zeroshot_dev"))
'''

CELL4 = r'''# 4. P2 — Fine-tune LoRA tối ưu cho Jev 2B (modules_to_save + Weighted BCE + Pairwise Bradley-Terry + Checkpoint/Resume)
from collections import defaultdict
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import get_cosine_schedule_with_warmup
from scripts.ensemble_jev import build_jev_training_pairs

JEV_CKPT_DIR = Path(f"{RUN_LOCAL}/jev_ckpt")
JEV_BEST_DIR = Path(f"{RUN_LOCAL}/jev_vi_htr_lora_best")
JEV_ADAPTER_DRIVE = Path(f"{BASE}/ft_lora/jev_vi_htr_v1")
vn_auroc = (DEC.get("jev_zeroshot_dev") or {}).get("auroc_vn_text") or 0.0


def _collect_modules_to_save(base_model) -> list[str]:
    keep = ("score", "classifier", "cls_head", "head", "resampler", "merger", "mm_projector", "vpm_proj")
    found = set()
    for mod_name, _ in base_model.named_modules():
        leaf = mod_name.split(".")[-1]
        if leaf in keep:
            found.add(leaf)
    return sorted(found)


if PHASES["jev_lora_ft"] and vn_auroc < MIN_ZS_AUROC and "jev_lora_dev" not in DEC and time.time() < DEADLINE:
    with cr.stage("jev_lora_ft"):
        pairs_jsonl = Path(f"{RUN_LOCAL}/jev_train_pairs.jsonl")
        if not pairs_jsonl.exists():
            stat = build_jev_training_pairs(
                Path(f"{ROOT}/data/gt_v3/final"),
                Path(f"{ROOT}/data/gt_v3/splits.json"),
                "train",
                {k: Path(v) for k, v in ACTIVE_RUNS.items()},
                CELL_IMG_ROOT,
                pairs_jsonl,
            )
            cr.log(f"Built Jev train pairs: {stat}")

        rows = [json.loads(ln) for ln in pairs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_pos = sum(1 for r in rows if int(r["label"]) == 1)
        n_neg = max(1, len(rows) - n_pos)
        pos_weight_val = max(0.25, min(4.0, n_neg / max(1, n_pos)))

        by_cell = defaultdict(lambda: {"pos": [], "neg": []})
        for r in rows:
            cat = "formula" if ("$" in (r.get("gt_text") or "") or "\\begin{" in (r.get("gt_text") or "")) else "text"
            r["category"] = cat
            ckey = (r["sample_id"], int(r["cell_idx"]))
            by_cell[ckey]["pos" if int(r["label"]) == 1 else "neg"].append(r)
        rank_pairs = []
        for grp in by_cell.values():
            if grp["pos"] and grp["neg"]:
                for p_row in grp["pos"]:
                    for n_row in grp["neg"]:
                        rank_pairs.append((p_row, n_row))

        proc = AutoProcessor.from_pretrained(JEV_MODEL_ID, trust_remote_code=True)
        if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
            proc.tokenizer.padding_side = "left"
            if proc.tokenizer.pad_token is None:
                proc.tokenizer.pad_token = proc.tokenizer.eos_token

        base_m = _load_base_jev_model()
        if not BIG:
            try:
                base_m.gradient_checkpointing_enable()
            except Exception:
                pass

        state_file = JEV_CKPT_DIR / "train_state.json"
        if state_file.exists() and (JEV_CKPT_DIR / "adapter").is_dir():
            st = json.loads(state_file.read_text(encoding="utf-8"))
            model = PeftModel.from_pretrained(base_m, str(JEV_CKPT_DIR / "adapter"), is_trainable=True)
            cr.log(f"[JEV-RESUME] Khôi phục checkpoint epoch={st['epoch']} step={st['step_in_epoch']} best_auroc={st['best_dev_auroc']:.4f}")
        else:
            st = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_dev_auroc": -1.0}
            modules_to_save = _collect_modules_to_save(base_m)
            lora_cfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                modules_to_save=modules_to_save or None,
                task_type="SEQ_CLS",
            )
            model = get_peft_model(base_m, lora_cfg)
            cr.log(f"[JEV-LORA] modules_to_save={modules_to_save} | pos_weight={pos_weight_val:.2f} | rank_pairs={len(rank_pairs)}")

        EPOCHS = 3
        steps_per_ep = max(1, math.ceil(len(rows) / TRAIN_BS))
        opt_steps_per_ep = max(1, math.ceil(steps_per_ep / GRAD_ACCUM))
        total_opt_steps = EPOCHS * opt_steps_per_ep
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps)

        opt_ckpt = JEV_CKPT_DIR / "opt_sched.pt"
        if state_file.exists() and opt_ckpt.exists():
            saved_os = torch.load(opt_ckpt, map_location="cpu")
            opt.load_state_dict(saved_os["opt"])
            sched.load_state_dict(saved_os["sched"])

        def _save_ckpt(ep: int, step_in_ep: int, g_step: int, best_auc: float):
            JEV_CKPT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(JEV_CKPT_DIR / "adapter"))
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, JEV_CKPT_DIR / "opt_sched.pt")
            state_file.write_text(json.dumps({
                "epoch": ep, "step_in_epoch": step_in_ep, "global_step": g_step, "best_dev_auroc": best_auc,
            }), encoding="utf-8")
            SYNC_RUN.sync_now()

        rng = random.Random(42)
        dev_ft_res = None
        for ep in range(st["epoch"], EPOCHS):
            if time.time() > DEADLINE:
                break
            ep_rows = list(rows)
            random.Random(42 + ep).shuffle(ep_rows)
            start_batch = st["step_in_epoch"] if ep == st["epoch"] else 0
            model.train()
            tot_loss = 0.0
            n_batches = 0
            opt.zero_grad(set_to_none=True)

            for b_idx in range(start_batch, steps_per_ep):
                if time.time() > DEADLINE:
                    _save_ckpt(ep, b_idx, st["global_step"], st["best_dev_auroc"])
                    break
                chunk = ep_rows[b_idx * TRAIN_BS:(b_idx + 1) * TRAIN_BS]
                items = [{
                    "crop_img": Image.open(r["image_path"]).convert("RGB"),
                    "cand_img": render_candidate_visual(r["candidate_text"], r["category"]),
                    "cand_text": r["candidate_text"],
                    "category": r["category"],
                    "label": int(r["label"]),
                } for r in chunk]
                dev = next(model.parameters()).device
                inp = build_jev_batch_inputs(proc, items, dev)
                logits = extract_jev_logits(model(**inp))
                targets = torch.tensor([it["label"] for it in items], device=dev)

                if logits.shape[-1] == 1:
                    pw = torch.tensor([pos_weight_val], device=dev, dtype=torch.float32)
                    loss_bce = F.binary_cross_entropy_with_logits(logits.squeeze(-1).float(), targets.float(), pos_weight=pw)
                else:
                    cw = torch.tensor([1.0, pos_weight_val], device=dev, dtype=torch.float32)
                    loss_bce = F.cross_entropy(logits.float(), targets.long(), weight=cw)

                loss_rank = logits.sum() * 0.0
                if rank_pairs:
                    pair_sample = rng.sample(rank_pairs, k=min(len(rank_pairs), max(1, TRAIN_BS // 2)))
                    p_items, n_items = [], []
                    for pr, nr in pair_sample:
                        p_items.append({
                            "crop_img": Image.open(pr["image_path"]).convert("RGB"),
                            "cand_img": render_candidate_visual(pr["candidate_text"], pr["category"]),
                            "cand_text": pr["candidate_text"], "category": pr["category"],
                        })
                        n_items.append({
                            "crop_img": Image.open(nr["image_path"]).convert("RGB"),
                            "cand_img": render_candidate_visual(nr["candidate_text"], nr["category"]),
                            "cand_text": nr["candidate_text"], "category": nr["category"],
                        })
                    lp = extract_jev_logits(model(**build_jev_batch_inputs(proc, p_items, dev)))
                    ln = extract_jev_logits(model(**build_jev_batch_inputs(proc, n_items, dev)))
                    sp = lp.squeeze(-1).float() if lp.shape[-1] == 1 else (lp[:, 1] - lp[:, 0]).float()
                    sn = ln.squeeze(-1).float() if ln.shape[-1] == 1 else (ln[:, 1] - ln[:, 0]).float()
                    loss_rank = F.softplus(-(sp - sn)).mean()

                loss = (loss_bce + 0.3 * loss_rank) / GRAD_ACCUM
                loss.backward()
                tot_loss += float((loss_bce + 0.3 * loss_rank).item())
                n_batches += 1

                if (b_idx + 1) % GRAD_ACCUM == 0 or (b_idx + 1) == steps_per_ep:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                    st["global_step"] += 1
                    if st["global_step"] % 100 == 0:
                        _save_ckpt(ep, b_idx + 1, st["global_step"], st["best_dev_auroc"])

            cr.log(f"Jev LoRA epoch {ep + 1}/{EPOCHS} avg_loss={tot_loss / max(1, n_batches):.4f}")
            model.eval()
            ep_dev = score_split_to_jsonl(model, proc, "dev", Path(f"{RUN_LOCAL}/jev_dev_lora_ep{ep + 1}.jsonl"))
            cur_auc = float(ep_dev.get("auroc_all") or 0.0)
            if cur_auc > st["best_dev_auroc"]:
                st["best_dev_auroc"] = cur_auc
                dev_ft_res = {"best_epoch": ep + 1, **ep_dev}
                JEV_BEST_DIR.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(JEV_BEST_DIR))
                cr.copy_tree(JEV_BEST_DIR, JEV_ADAPTER_DRIVE)
                cr.log(f"[JEV-BEST] epoch={ep + 1} dev_auroc={cur_auc:.4f} -> synced to {JEV_ADAPTER_DRIVE}")
            _save_ckpt(ep + 1, 0, st["global_step"], st["best_dev_auroc"])

        if dev_ft_res is not None:
            decide("jev_lora_dev", dev_ft_res)
        del model, base_m; torch.cuda.empty_cache()
        SYNC_RUN.sync_now()
print("P2 LoRA Dev AUROC:", DEC.get("jev_lora_dev"))
'''

CELL5 = r'''# 5. P3 — Chấm 518 trang test & chạy Best-of-N Ensemble + xuất Review Queue
TEST_JEV_JSONL = Path(f"{RUN_LOCAL}/jev_test_scores.jsonl")
ENSEMBLE_DIR = Path(f"{RUN_LOCAL}/ensemble_test")
if PHASES["jev_test_ensemble"] and "jev_test_ensemble" not in DEC and time.time() < DEADLINE:
    with cr.stage("jev_test_ensemble"):
        use_adapter = None
        if Path(f"{RUN_LOCAL}/jev_vi_htr_lora_best").is_dir():
            use_adapter = f"{RUN_LOCAL}/jev_vi_htr_lora_best"
        elif Path(f"{BASE}/ft_lora/jev_vi_htr_v1").is_dir():
            use_adapter = f"{BASE}/ft_lora/jev_vi_htr_v1"
        jev_model, jev_proc = load_jev(use_adapter)
        auroc_test = score_split_to_jsonl(jev_model, jev_proc, "test", TEST_JEV_JSONL)
        del jev_model; torch.cuda.empty_cache()

        cmd = [sys.executable, "-X", "utf8", "scripts/ensemble_jev.py",
               "--scores", str(TEST_JEV_JSONL),
               "--split", "test",
               "--accept-th", str(ACCEPT_TH),
               "--fallback-th", str(FALLBACK_TH),
               "--out-dir", str(ENSEMBLE_DIR)]
        for k, p in ACTIVE_RUNS.items():
            cmd.extend(["--run", f"{k}={p}"])
        rc = cr.run_logged(cmd, f"{LOGS}/ensemble_jev.log", tail=30)
        assert rc == 0, f"ensemble_jev lỗi, xem {LOGS}/ensemble_jev.log"
        ens_summary = json.loads((ENSEMBLE_DIR / "summary.json").read_text(encoding="utf-8"))
        decide("jev_test_ensemble", {"adapter": use_adapter or "zeroshot", "auroc_test": auroc_test, "ensemble": ens_summary})

SYNC_RUN.sync_now()
print(json.dumps(DEC.get("jev_test_ensemble", {}), ensure_ascii=False, indent=2))
'''


def make_nb() -> dict:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in MD.splitlines()]},
    ]
    for src in (CELL0, CELL1, CELL2, CELL3, CELL4, CELL5):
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
    out = Path(__file__).resolve().parents[2] / "notebooks/06_post_defense/a100_jev_judge_ensemble.ipynb"
    out.write_text(json.dumps(make_nb(), ensure_ascii=False, indent=1), encoding="utf-8")
    print("Generated", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
