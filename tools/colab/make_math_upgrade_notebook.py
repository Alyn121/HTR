"""Sinh notebooks/05_strike_segmentation/a100_unet_v3_math_upgrade.ipynb: Notebook A100 cho U-Net v3 gạch khối + che mềm + Zoom Tiling + benchmark 2026.

  P1 unet_v3_block     : huấn luyện U-Net v3 (--v3-block) nhận diện nét gạch khối đa dòng + mẫu âm gạch chân
  P2 gemma_v3_ablation : thử trên 132 trang dev (U-Net v3 + che mềm; + zoom ô dài + gợi ý độ dài + chống lặp), nếu hơn
                         >= DEV_MARGIN thì chạy 518 trang test (tách riêng 2 đề nặng ma trận vs 8 đề thường)
  P3 bench_2026_models : benchmark Chandra 2 OCR, PaddleOCR-VL và MiniCPM-OCR 1.0 trên cùng tập ô dev/test

python -X utf8 tools/colab/make_math_upgrade_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

MD = """# A100: Nâng cấp Công thức/Ma trận dài (U-Net v3 + Che mềm + Zoom Tiling) & Benchmark 2026

| Pha | Việc | GPU | Ước tính (A100) |
|---|---|---|---|
| P1 | Huấn luyện `U-Net v3` (`--v3-block` gạch khối đa dòng; tự dùng lại nếu Drive đã có `models/strike_seg_unet_r18_v3.pt`) | 40/80 GB | ~10–15 phút |
| P2 | Gemma 4 31B trên `dev` (132 trang): so `E24` với `U-Net v3 + --erase-soft` và `+ --zoom-long-cells --length-hints`; tốt hơn ≥ `DEV_MARGIN` thì chạy 518 trang `test` | chỉ 80 GB | ~1,5–3 giờ |
| P3 | Benchmark 3 mô hình mở mới nhất 2026 (`Chandra 2`, `PaddleOCR-VL`, `MiniCPM-OCR 1.0`) kèm batched inference + resume theo từng ô + chặn vòng lặp trên `dev` + `test` | 40/80 GB | ~1–2 giờ |

**Chạy:** Runtime → Change runtime type → **A100 GPU** → Runtime → **Run all**.
Toàn bộ kết quả và checkpoint đồng bộ tự động mỗi 10 phút lên Drive (`KLTN/results_1026_v8/<RUN_ID>/`).
"""

CELL0 = r'''# 0. Cấu hình · mount Drive · giải nén · kiểm tra GPU
RUN_ID = "a100_math_v3_1"
PHASES = {"unet_v3_block": True, "gemma_v3_ablation": True, "bench_2026_models": True}
FORCE_RETRAIN_UNET3 = False
DEV_MARGIN = 0.15
GEMMA_BASE, GEMMA_TAG = "google/gemma-4-31B-it", "r16a32_lr1e-4_e2_lang"
CONTEXT_FILE = "data/task_context_v1.yaml"
BUDGET_H = 18
SYNC_MINUTES = 10
KLTN_FOLDER_ID = ""                        # để trống: tự tìm KLTN trong MyDrive/Shareddrives hoặc Colab Secret KLTN_FOLDER_ID
BASE_OVERRIDE = ""
CODE_SOURCE = "github"
GITHUB_REPO = "https://github.com/Alyn121/HTR.git"
GITHUB_BRANCH = "main"

import os, sys, glob, json, time, shutil, subprocess
DEADLINE = time.time() + BUDGET_H * 3600
os.environ.update(HF_HOME="/content/hf_cache", PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="60",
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
assert int(mem) > 39000 and float(cap) >= 8.0, f"Cần A100 (>= 40 GB) hoặc G4 (96 GB): đang có {name} {mem} MiB (cc={cap})"
ULTRA = int(mem) > 88000
IS_BLACKWELL = float(cap) >= 10.0
BIG = int(mem) > 70000
UNET_BATCH = "32" if BIG else "16"
EVAL_BS = 24 if ULTRA else (16 if BIG else 8)
VLLM_WORKERS = "32" if ULTRA else "24"
VLLM_MEM_UTIL = "0.92" if ULTRA else "0.90"
if not BIG and PHASES["gemma_v3_ablation"]:
    cr.log("GPU 40 GB: bỏ qua P2 Gemma 31B (cần >= 80 GB), tiếp tục P1 & P3")
    PHASES["gemma_v3_ablation"] = False
SYNC_RUN = cr.Syncer(RUN_LOCAL, RUN_DRIVE, SYNC_MINUTES * 60); SYNC_RUN.start()
cr.log(f"===== MATH UPGRADE V3 {RUN_ID} | {name} {mem} MiB (cc={cap}, ULTRA={ULTRA}, BIG={BIG}, EVAL_BS={EVAL_BS}) | DRIVE {BASE} =====")
'''

CELL1 = r'''# 1. Cài đặt thư viện (không ghi đè torch/torchvision gốc của Colab để giữ hỗ trợ Blackwell G4)
with cr.stage("install"):
    pkgs = ["peft", "accelerate", "transformers>=5.13", "python-dotenv", "pyyaml",
            "rapidfuzz", "jiwer", "pandas", "rich", "pillow", "numpy"]
    if PHASES["gemma_v3_ablation"]:
        try:
            import vllm  # noqa: F401
        except ImportError:
            pkgs.insert(0, "vllm")
    rc = cr.run_logged([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs],
                       f"{LOGS}/install.log", tail=5)
    assert rc == 0, f"pip lỗi, xem {LOGS}/install.log"
'''

CELL2 = r'''# 2. P1 — Huấn luyện U-Net v3 (gạch khối đa dòng --v3-block) hoặc nạp lại từ Drive
UNET3_CKPT = f"{ROOT}/models/strike_seg_unet_r18_v3.pt"
UNET3_JSON = f"{ROOT}/models/strike_seg_unet_r18_v3.json"
DRIVE_UNET3_CKPT = f"{BASE}/models/strike_seg_unet_r18_v3.pt"
DRIVE_UNET3_JSON = f"{BASE}/models/strike_seg_unet_r18_v3.json"

if PHASES["unet_v3_block"] and "unet_v3" not in DEC and time.time() < DEADLINE:
    with cr.stage("unet_v3_block"):
        if not FORCE_RETRAIN_UNET3 and os.path.isfile(DRIVE_UNET3_CKPT):
            os.makedirs(f"{ROOT}/models", exist_ok=True)
            shutil.copyfile(DRIVE_UNET3_CKPT, UNET3_CKPT)
            if os.path.isfile(DRIVE_UNET3_JSON):
                shutil.copyfile(DRIVE_UNET3_JSON, UNET3_JSON)
            decide("unet_v3", {"ckpt": "models/strike_seg_unet_r18_v3.pt", "reused_from_drive": True})
        else:
            if not os.path.isfile(f"{ROOT}/results_v8_trace/strike_seg/cells.json"):
                rc = cr.run_logged([sys.executable, "-X", "utf8", "scripts/strike_seg_prep.py"], f"{LOGS}/strike_prep.log", tail=20)
                assert rc == 0, f"strike_seg_prep lỗi, xem {LOGS}/strike_prep.log"
            init_arg = ["--init", "models/strike_seg_unet_r18_v2.pt"] if os.path.isfile(f"{ROOT}/models/strike_seg_unet_r18_v2.pt") else []
            rc = cr.run_logged([sys.executable, "-X", "utf8", "scripts/strike_seg_train.py", "train",
                                "--v3-block", "--block-prob", "0.25", "--epochs", "12", "--batch", UNET_BATCH,
                                "--out-ckpt", UNET3_CKPT, *init_arg],
                               f"{LOGS}/unet_v3_train.log", tail=30)
            assert rc == 0, f"strike_seg_train lỗi, xem {LOGS}/unet_v3_train.log"
            if os.path.isfile(f"{ROOT}/models/strike_seg_unet_r18_v2.json") and not os.path.isfile(UNET3_JSON):
                shutil.copyfile(f"{ROOT}/models/strike_seg_unet_r18_v2.json", UNET3_JSON)
            os.makedirs(f"{BASE}/models", exist_ok=True)
            shutil.copyfile(UNET3_CKPT, DRIVE_UNET3_CKPT)
            if os.path.isfile(UNET3_JSON):
                shutil.copyfile(UNET3_JSON, DRIVE_UNET3_JSON)
            decide("unet_v3", {"ckpt": "models/strike_seg_unet_r18_v3.pt", "batch": UNET_BATCH, "done": True})
        SYNC_RUN.sync_now()
print("P1 U-Net v3:", DEC.get("unet_v3"))
'''

CELL3 = r'''# 3. P2 — Gemma 4 31B trên dev & test (U-Net v3 + che mềm + Zoom Tiling + length hints + chống lặp)
import urllib.request
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from scripts.score_run1453 import load_pages, load_predictions, norm_key
from scripts.revise_baigiai_gt import render

def eval_split_heavy(preds_path: str, split: str) -> dict:
    ids = sorted(json.loads(open(f"{ROOT}/data/gt_v3/splits.json", encoding="utf-8").read())["ids"][split])
    pages = load_pages(Path(f"{ROOT}/data/gt_v3/final"), ids=set(ids))
    preds = load_predictions(Path(preds_path))
    heavy = [s for s in ids if s.startswith(("lop04_bai02", "lop05_bai02"))]
    light = [s for s in ids if not s.startswith(("lop04_bai02", "lop05_bai02"))]
    def _cer(sub):
        ed = rf = 0
        for s in sub:
            if s not in preds or s not in pages:
                continue
            r, p = norm_key(render(pages[s])), norm_key(preds[s])
            ed += Levenshtein.distance(r, p); rf += len(r)
        return round(100 * ed / rf, 2) if rf else None
    return {"all": _cer(ids), "heavy_2_exams": _cer(heavy), "light_8_exams": _cer(light)}

if PHASES["gemma_v3_ablation"] and "gemma_v3_test" not in DEC and time.time() < DEADLINE:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    with cr.stage("gemma_v3_ablation"):
        adapter_dir = f"{BASE}/ft_lora/{GEMMA_TAG}/adapter"
        srv = subprocess.Popen([
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", GEMMA_BASE, "--served-model-name", GEMMA_BASE,
            "--enable-lora", "--lora-modules", f"gemma_v8={adapter_dir}",
            "--quantization", "fp8", "--max-model-len", "16384", "--gpu-memory-utilization", VLLM_MEM_UTIL,
            "--limit-mm-per-prompt", '{"image": 16}', "--port", "8000"
        ], stdout=open(f"{LOGS}/vllm_gemma.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(120):
            try:
                urllib.request.urlopen("http://localhost:8000/health", timeout=3); break
            except Exception:
                time.sleep(5)

        try:
            splits = json.loads(open(f"{ROOT}/data/gt_v3/splits.json", encoding="utf-8").read())["ids"]
            open(f"{ROOT}/dev_ids.txt", "w").write("\n".join(splits["dev"]))
            open(f"{ROOT}/test_ids.txt", "w").write("\n".join(splits["test"]))

            variants = {
                "unet3_soft": ["--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18_v3.pt", "--erase-soft"],
                "unet3_soft_zoom_len": [
                    "--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18_v3.pt",
                    "--erase-soft", "--zoom-long-cells", "--length-hints", "--loop-fallback-temp", "0.25",
                ],
            }
            dev_scores = DEC.get("gemma_v3_dev") or {}
            for vname, vflags in variants.items():
                if vname in dev_scores:
                    continue
                vout = f"{RUN_LOCAL}/gemma_{vname}_dev"
                rc = cr.run_logged([
                    sys.executable, "-X", "utf8", "scripts/run_pipeline_v8.py",
                    "--config", "configs_1026/gemma-4-31b-it-v8.yaml",
                    "--openai-base", "http://localhost:8000/v1",
                    "--dataset", "run1453", "--ids-file", "dev_ids.txt",
                    "--task-context", CONTEXT_FILE, "--workers", VLLM_WORKERS,
                    "--out", vout, *vflags,
                ], f"{LOGS}/gemma_{vname}_dev.log", tail=20)
                if rc == 0 and os.path.isfile(f"{vout}/predictions.jsonl"):
                    dev_scores[vname] = eval_split_heavy(f"{vout}/predictions.jsonl", "dev")
                    decide("gemma_v3_dev", dev_scores)
                    SYNC_RUN.sync_now()

            best_v = min(dev_scores, key=lambda k: dev_scores[k]["all"] or 999.0) if dev_scores else None
            if best_v and (dev_scores[best_v]["all"] or 999.0) <= 5.63 - DEV_MARGIN:
                tout = f"{RUN_LOCAL}/gemma_{best_v}_test"
                rc = cr.run_logged([
                    sys.executable, "-X", "utf8", "scripts/run_pipeline_v8.py",
                    "--config", "configs_1026/gemma-4-31b-it-v8.yaml",
                    "--openai-base", "http://localhost:8000/v1",
                    "--dataset", "run1453", "--ids-file", "test_ids.txt",
                    "--task-context", CONTEXT_FILE, "--workers", VLLM_WORKERS,
                    "--out", tout, *variants[best_v],
                ], f"{LOGS}/gemma_{best_v}_test.log", tail=20)
                if rc == 0 and os.path.isfile(f"{tout}/predictions.jsonl"):
                    decide("gemma_v3_test", {"variant": best_v, **eval_split_heavy(f"{tout}/predictions.jsonl", "test")})
                    SYNC_RUN.sync_now()
        finally:
            srv.terminate()
print("P2 Gemma v3 Dev:", DEC.get("gemma_v3_dev"), "| Test:", DEC.get("gemma_v3_test"))
'''

CELL4 = r'''# 4. P3 — Benchmark 3 mô hình mở 2026: Chandra 2 OCR, PaddleOCR-VL, MiniCPM-OCR 1.0 (batched + resume theo ô + chặn vòng lặp)
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from src.loop_guard import detect_and_collapse_loop
from tools.colab import ocr_bench as ob

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

BENCH_2026 = {
    "chandra_2_ocr": "datalab-to/chandra-ocr-2",
    "paddleocr_vl":  "PaddlePaddle/PaddleOCR-VL",
    "minicpm_ocr_1": "openbmb/MiniCPM-OCR-1.0",
}


def _bench_prompt(proc, prompt_txt: str) -> str:
    try:
        return ob.chat(proc, prompt_txt)
    except Exception:
        if hasattr(proc, "apply_chat_template") and getattr(proc, "chat_template", None):
            try:
                return proc.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_txt}]}],
                    tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                pass
        return prompt_txt


def _run_bench_split_batched(model, proc, mkey: str, sname: str, rows: list[dict], out_dir: str, pages: dict) -> dict:
    cells_f = Path(out_dir) / f"{sname}_cells.jsonl"
    done = {}
    if cells_f.exists():
        for ln in cells_f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[(r["sid"], int(r["idx"]))] = r

    pending = [r for r in rows if (r["sid"], int(r["idx"])) not in done]
    bs = EVAL_BS
    i = 0
    with cells_f.open("a", encoding="utf-8") as cf:
        while i < len(pending) and time.time() < DEADLINE:
            chunk = pending[i:i + bs]
            imgs = [Image.open(os.path.join(ROOT, r["image"])).convert("RGB") for r in chunk]
            texts = [_bench_prompt(proc, r["prompt"]) for r in chunk]
            try:
                inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    gen = model.generate(**inp, max_new_tokens=1024, do_sample=False)
                prompt_len = inp["input_ids"].shape[1]
                decoded = proc.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    cr.log(f"[{mkey}:{sname}] CUDA OOM -> giảm EVAL_BS xuống {bs}")
                    continue
                raise
            for r, raw in zip(chunk, decoded):
                _, cleaned, _ = detect_and_collapse_loop(ob.clean(raw))
                rec = {"sid": r["sid"], "idx": int(r["idx"]), "text": cleaned}
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[(rec["sid"], rec["idx"])] = rec
            cf.flush()
            i += len(chunk)

    cell_preds = {}
    for rec in done.values():
        cell_preds.setdefault(rec["sid"], {})[rec["idx"]] = rec["text"]
    pred_f = f"{out_dir}/{sname}_predictions.jsonl"
    with open(pred_f, "w", encoding="utf-8") as f:
        for sid in sorted(cell_preds):
            cell_map = cell_preds[sid]
            txt = cell_map[-1] if -1 in cell_map else ob.assemble(pages[sid], cell_map)
            f.write(json.dumps({"sample_id": sid, "model_name": mkey, "prediction": txt}, ensure_ascii=False) + "\n")
    return eval_split_heavy(pred_f, sname)


if PHASES["bench_2026_models"] and "bench_2026" not in DEC and time.time() < DEADLINE:
    with cr.stage("bench_2026_models"):
        pages = ob.load_pages(ROOT)
        dev_rows, _ = ob.eval_rows(ROOT, "dev", pages)
        test_rows, _ = ob.eval_rows(ROOT, "test", pages)
        results = DEC.get("bench_2026_partial") or {}
        for mkey, mid in BENCH_2026.items():
            if time.time() > DEADLINE:
                break
            if isinstance(results.get(mkey), dict) and "dev" in results[mkey] and "test" in results[mkey]:
                continue
            try:
                proc = AutoProcessor.from_pretrained(mid, trust_remote_code=True)
                if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
                    proc.tokenizer.padding_side = "left"
                    if proc.tokenizer.pad_token is None:
                        proc.tokenizer.pad_token = proc.tokenizer.eos_token
                model = AutoModelForImageTextToText.from_pretrained(
                    mid, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
                )
                model.eval()
            except Exception as exc:
                results[mkey] = {"status": f"load_fail: {exc}"}
                cr.log(f"[{mkey}] load_fail: {exc}")
                decide("bench_2026_partial", results)
                continue

            out_dir = f"{RUN_LOCAL}/bench_{mkey}"
            os.makedirs(out_dir, exist_ok=True)
            for sname, rows in [("dev", dev_rows), ("test", test_rows)]:
                if time.time() > DEADLINE:
                    break
                results.setdefault(mkey, {})[sname] = _run_bench_split_batched(model, proc, mkey, sname, rows, out_dir, pages)
                decide("bench_2026_partial", results)
                SYNC_RUN.sync_now()
            del model; torch.cuda.empty_cache()
        decide("bench_2026", results)

SYNC_RUN.sync_now()
print(json.dumps(DEC.get("bench_2026", {}), ensure_ascii=False, indent=2))
'''


def make_nb() -> dict:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in MD.splitlines()]},
    ]
    for src in (CELL0, CELL1, CELL2, CELL3, CELL4):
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
    out = Path(__file__).resolve().parents[2] / "notebooks/05_strike_segmentation/a100_unet_v3_math_upgrade.ipynb"
    out.write_text(json.dumps(make_nb(), ensure_ascii=False, indent=1), encoding="utf-8")
    print("Generated", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
