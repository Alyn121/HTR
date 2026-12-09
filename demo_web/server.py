"""Web demo khóa luận: tải ảnh phiếu A/B (hoặc chọn ảnh mẫu) → pipeline v8 (Gemma 4 31B + LoRA của khóa luận qua vLLM)
và 3 mô hình đọc từng ô (LoRA của khóa luận) → xem từng bước xử lý và so kết quả, có tô lệch nếu ảnh có nhãn.

Chạy trên máy GPU bằng demo_web/start_vast.sh (bật vLLM Gemma rồi web). Chạy tay (cwd = gốc repo):
    python -m uvicorn demo_web.server:app --host 127.0.0.1 --port 7860
Biến môi trường: DEMO_JOBS, DEMO_VLLM, DEMO_SERVED, DEMO_BENCH (thư mục adapter đọc từng ô), DEMO_CELL_MODELS ("" = tắt).
"""
from __future__ import annotations

import copy
import csv
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from pathlib import Path

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    sys.path.insert(0, str(p))
from demo_web import form_kind  # noqa: E402
from demo_web.judge import Judge  # noqa: E402
from src.jev_judge import route_by_jev_score, select_best_of_n  # noqa: E402
from demo_web.render import cer, plain, rich_pair  # noqa: E402
from scripts.run_pipeline_v5 import make_prompt  # noqa: E402
from scripts.revise_baigiai_gt import render as label_text  # noqa: E402
from tools.colab import ocr_bench as ob  # noqa: E402

JOBS = Path(os.environ.get("DEMO_JOBS", "/content/demo_jobs"))
VLLM = os.environ.get("DEMO_VLLM", "http://localhost:8000/v1")
SERVED = os.environ.get("DEMO_SERVED", "gemma-4-31b-it-r16a32_lr1e-4_e2_lang")
BENCH = Path(os.environ.get("DEMO_BENCH", "/content/drive/MyDrive/KLTN/ocr_bench/kaggle_ocr_v1"))
CELL_MODELS = [m for m in os.environ.get("DEMO_CELL_MODELS", "qwen3_vl_8b,ocria_1,lightonocr_3_1b_hr").split(",") if m]
DATASETS = [ROOT / "data/baigiai_2026_10_26_run1453", ROOT / "data/baigiai"]
NAMES = {"gemma": "Gemma 4 31B + LoRA · pipeline đề xuất", "qwen3_vl_8b": "Qwen3-VL-8B + LoRA",
         "ocria_1": "OCRia-1 + LoRA", "lightonocr_3_1b": "LightOnOCR-3-1B + LoRA",
         "lightonocr_3_1b_hr": "LightOnOCR-3-1B HR + LoRA", "jev": "AI Judge JEV 2B (chấm tin cậy + Best-of-N)",
         "jev_best": "Best-of-N · JEV chọn"}
JEV_ADAPTER = Path(os.environ.get("DEMO_JEV", "/content/drive/MyDrive/KLTN/ft_lora/jev_vi_htr_v2"))
# Bản đã gộp sẵn LoRA trên Hugging Face (mỗi mô hình một thư mục con). "" = chỉ dùng adapter trên Drive như cũ.
HF_REPO = os.environ.get("DEMO_HF_REPO", "unclelake/HTR")
HF_SLUG = {"qwen3_vl_8b": "qwen3-vl-8b", "ocria_1": "ocria-1", "lightonocr_3_1b_hr": "lightonocr-3-1b-hr"}


def hf_merged(sub: str) -> Path | None:
    """Tải thư mục con `sub` của HF_REPO; trả đường dẫn nếu có config.json, không thì None (quay về adapter)."""
    if not HF_REPO:
        return None
    try:
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(HF_REPO, allow_patterns=[f"{sub}/*"])) / sub
        return p if (p / "config.json").is_file() else None
    except Exception:
        return None
SID_OK = re.compile(r"^lop\d+_bai\d+_\d+$")
JOBS.mkdir(parents=True, exist_ok=True)
_ctx = ROOT / "data/task_context_v1.yaml"     # đề của 13 bài dev/test: chỉ để hiển thị, cấu hình cuối không đưa vào prompt
TASK_CTX = yaml.safe_load(_ctx.read_text(encoding="utf-8")) if _ctx.exists() else {}
# Dòng log --verbose-stages của pipeline → thông báo "xong bước" ở góc trái màn hình
STAGE_MSG = {"stage1_layout": "Bước 1 · tách ô theo đường kẻ", "stage2_dl": "Bước 2 · đặc trưng ô + mô hình DL",
             "stage2b_strike_margin": "Bước 2b · U-Net tìm và che nét gạch", "stage3_vlm_pass1": "Bước 3 · Gemma đọc",
             "stage4": "Bước 4 · kiểm tra kết quả"}
STAGE_RE = re.compile(r"^\s*(\S+) \[(\w+)\] (.*)$")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()] if path.exists() else []


# Cấu hình tốt nhất sau phản biện (ft_grpo/a100_grpo_gemma31b_v1, "sft_ctx_grow"): LoRA SFT + bối cảnh đề v2 + U-Net v4
# ensemble + nới vùng che → dev 5,45% (cấu hình cuối khóa luận 5,63%). Chỉ đổi tên mô hình đang phục vụ.
CFG = yaml.safe_load((ROOT / "configs_1026/gemma-4-31b-it-v9-ctx.yaml").read_text(encoding="utf-8"))
CFG.update(model=SERVED, enable_pass2_reask=False)
UNET = "models/strike_seg_unet_v4_ens.json"
STRIKE_FLAGS = ["--strike-mode", "erase", "--strike-ckpt", UNET, "--erase-grow"]


def demo_config() -> Path:
    out = JOBS / "demo_config.yaml"
    out.write_text(yaml.safe_dump(CFG, allow_unicode=True, sort_keys=False, width=10**6), encoding="utf-8")
    return out


def event(j: dict, msg: str):
    """Thông báo góc màn hình + thanh tiến trình (số mốc đã qua / số mốc dự kiến của lượt)."""
    j["events"].append({"t": time.strftime("%H:%M:%S"), "msg": msg})
    done = msg.startswith(("✓ Hoàn tất", "✗"))
    j["progress"] = 1.0 if done else min(0.99, len(j["events"]) / j["n_expected"])
    if done:
        j["elapsed_s"] = round(time.time() - j["t0"], 1)


def sample_index() -> dict[str, tuple[Path, str]]:
    """Ảnh có sẵn trong bộ dữ liệu: sid → (ảnh, loại phiếu A/B)."""
    out = {}
    for ds in DATASETS:
        meta = ds / "metadata.csv"
        if meta.exists():
            for r in csv.DictReader(meta.open(encoding="utf-8-sig")):
                img = ds / "images/test" / f"{r['sample_id']}.png"
                if img.exists():
                    out[r["sample_id"]] = (img, r["content_type"].removeprefix("phieu_"))
    return out


# ---------------------------------------------------------------- mô hình đọc từng ô (HF, cùng GPU với vLLM)
class CellModels:
    def __init__(self):
        self.models, self.status = {}, {m: "chờ nạp" for m in CELL_MODELS}
        self.lock = threading.Lock()

    def load_all(self):
        for m in CELL_MODELS:
            ad = BENCH / m / "lora_train/adapter"
            try:
                self.status[m] = "đang nạp"
                spec, adapter = dict(ob.MODELS[m]), str(ad)
                merged = hf_merged(f"{HF_SLUG[m]}-lora-merged") if m in HF_SLUG else None
                if merged:   # bản đã gộp sẵn trên HF: không cần adapter; khoá đã theo tên mới nên bỏ key_mapping
                    spec.update(id=str(merged), key_mapping=None)
                    adapter, ad = None, merged
                elif not (ad / "adapter_config.json").is_file():
                    self.status[m] = f"thiếu adapter ({ad})"
                    continue
                cfg = ad / "ft_config.json"
                max_px = json.loads(cfg.read_text(encoding="utf-8")).get("max_pixels") if cfg.is_file() else None
                # ponytail: giữ trên RAM, lên GPU từng mô hình khi đọc: Gemma (KV bf16 như khóa luận) cần ~72% VRAM,
                # 22 GB còn lại không giữ nổi cả 3 (~29 GB). GPU lớn hơn thì để device="cuda" cho khỏi chép qua lại.
                model, proc = ob.load(spec, adapter, device="cpu")
                self.models[m] = (model, proc, max_px)
                self.status[m] = "sẵn sàng"
            except Exception as e:  # một mô hình lỗi không chặn các mô hình khác
                self.status[m] = f"lỗi: {e}"[:300]

    def read(self, m: str, images: list[str]) -> list[tuple[str, int, int]]:
        """(văn bản, token vào, token ra) mỗi ảnh ô. Cùng câu lệnh, trần độ phân giải, tham số sinh (= ob.generate) và bước
        làm sạch như lúc chấm trong khóa luận (có chặn vòng lặp). Token vào = token thật của câu lệnh + ảnh (bỏ đệm trái)."""
        import torch
        model, proc, max_px = self.models[m]
        pad = proc.tokenizer.pad_token_id
        out = []
        with self.lock:
            model.to("cuda")
            try:
                i, bs = 0, 8
                while i < len(images):
                    chunk = images[i:i + bs]
                    try:
                        enc = ob._to_device(ob.prepare(proc, chunk, [ob.CELL_PROMPT] * len(chunk), None, max_px), model)
                        with torch.inference_mode():
                            gen = model.generate(**enc, max_new_tokens=768, do_sample=False, repetition_penalty=1.05)
                    except torch.OutOfMemoryError:   # ô lớn + Gemma giữ ~58 GB: giảm lô, đọc lại cùng tham số sinh
                        enc = gen = None
                        torch.cuda.empty_cache()
                        if bs == 1:
                            raise
                        bs //= 2
                        continue
                    gen = gen[:, enc["input_ids"].shape[1]:]
                    n_in = enc["attention_mask"].sum(1).tolist()
                    n_out = (gen != pad).sum(1).tolist() if pad is not None else [gen.shape[1]] * len(chunk)
                    texts = proc.batch_decode(gen, skip_special_tokens=True)
                    out += [(ob.collapse_loops(ob.clean(t)), int(a), int(b)) for t, a, b in zip(texts, n_in, n_out)]
                    i += len(chunk)
            finally:
                model.to("cpu")
                torch.cuda.empty_cache()
        return out


CM = CellModels()
JUDGE = Judge(JEV_ADAPTER, lambda: hf_merged("jev-2b-lora-merged"))
SEG = None   # U-Net che nét gạch (cùng checkpoint pipeline dùng), nạp lúc khởi động


def gemma_alive() -> bool:
    try:
        urllib.request.urlopen(VLLM.removesuffix("/v1") + "/health", timeout=3)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- một lượt chạy
JOB: dict[str, dict] = {}
Q: "queue.Queue[str]" = queue.Queue()


def worker():
    while True:
        jid = Q.get()
        try:
            run_job(jid)
            JOB[jid]["state"] = "xong"
            event(JOB[jid], "✓ Hoàn tất")
        except Exception:
            JOB[jid].update(state="lỗi", error=traceback.format_exc()[-3000:])
            event(JOB[jid], "✗ Lỗi, xem khung xử lý")
        (JOBS / jid / "job.json").write_text(json.dumps(JOB[jid], ensure_ascii=False), encoding="utf-8")   # xem lại sau khi web khởi động lại


def run_job(jid: str):
    j, jd = JOB[jid], JOBS / jid
    out = jd / "out"
    j["state"] = "Gemma: bước 1–5 của pipeline"
    if not gemma_alive():
        raise RuntimeError(f"vLLM Gemma chưa chạy ở {VLLM}: chạy demo_web/start_vast.sh")
    cmd = [sys.executable, "-X", "utf8", "scripts/run_pipeline_v8.py", "--config", str(demo_config()),
           "--openai-base", VLLM, "--data-root", str(jd / "data"), "--out", str(out), "--workers", "8",
           *STRIKE_FLAGS, "--verbose-stages"]
    with (jd / "pipeline.log").open("w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            lf.write(line)
            lf.flush()
            j["log"] = (j["log"] + [line.rstrip()])[-8:]
            m = STAGE_RE.match(line)
            if m and m.group(2) in STAGE_MSG:
                event(j, f"✓ {STAGE_MSG[m.group(2)]} · {m.group(1)}")
            elif re.match(r"^\[\d+/\d+\] (\S+): OK", line):
                event(j, f"✓ Bước 5 · hậu xử lý xong · {line.split()[1].rstrip(':')}")
        p.wait()
    traces = {r["sample_id"]: r for r in read_jsonl(out / "trace_v8.jsonl")}
    preds = {}
    for r in read_jsonl(out / "predictions.jsonl"):   # bản OK cuối cùng của mỗi trang thắng
        if not r.get("error") or r["sample_id"] not in preds:
            preds[r["sample_id"]] = r
    j["state"] = "Dựng ảnh từng bước + U-Net"
    pages = {sid: build_page(jd, sid, j["kinds"][sid], traces.get(sid), preds.get(sid, {})) for sid in j["pages"]}

    def publish():   # hiện kết quả dần: Gemma trước, mỗi mô hình đọc từng ô xong thì thêm cột (bản sao: web đọc song song)
        for pg in pages.values():
            finish_page(pg)
        j["results"] = copy.deepcopy(pages)
        j["stamp"] += 1

    publish()
    event(j, "✓ Kết quả pipeline đề xuất (Gemma) đã hiện")
    for m in [m for m in CELL_MODELS if m in j["models"] and m in CM.models]:
        j["state"] = f"Gemma xong · đang đọc từng ô: {NAMES.get(m, m)}"
        todo = [(pg, c) for pg in pages.values() for c in pg["cells"] if c.get("gemma_in")]
        t = time.time()
        try:
            res = CM.read(m, [str(jd / c["gemma_in"]) for _, c in todo]) if todo else []
        except Exception as e:   # một mô hình so sánh lỗi không làm mất kết quả Gemma / mô hình khác
            event(j, f"✗ {NAMES.get(m, m)} lỗi, bỏ qua: {str(e)[:120]}")
            continue
        for pg in pages.values():
            pg["tokens"][m] = [0, 0]
        for (pg, c), (txt, n_in, n_out) in zip(todo, res):
            c["texts"][m], c["tok"][m] = txt, [n_in, n_out]
            pg["tokens"][m][0] += n_in
            pg["tokens"][m][1] += n_out
        for pg in pages.values():
            pg["timing_s"][m] = round((time.time() - t) / max(1, len(pages)), 1)
        publish()
        event(j, f"✓ {NAMES.get(m, m)} đọc xong ({time.time() - t:.0f} s)")
    if "jev" in j["models"] and JUDGE.status == "sẵn sàng":
        j["state"] = "Đang chấm tin cậy bằng JEV"
        t = time.time()
        jev_pages(jd, pages)
        publish()
        event(j, f"✓ JEV chấm xong, Best-of-N đã chọn ({time.time() - t:.0f} s)")


def jev_pages(jd: Path, pages: dict):
    """JEV chấm mọi (ô, mô hình) có ảnh ô gốc → điểm + định tuyến (chấp nhận / xem lại / loại, ngưỡng 0,85 / 0,45 như
    src.jev_judge) → Best-of-N mỗi ô (select_best_of_n: điểm JEV, trừ điểm LaTeX hỏng / lặp). Ô không chấm được giữ Gemma."""
    todo = [(c, m) for pg in pages.values() for c in pg["cells"] if c.get("img_orig") for m in list(c["texts"])
            if m != "jev_best"]
    crops = {}
    items = []
    for c, m in todo:
        if c["img_orig"] not in crops:
            crops[c["img_orig"]] = Image.open(jd / c["img_orig"]).convert("RGB")
        items.append((crops[c["img_orig"]], c["texts"][m]))
    scores = JUDGE.score(items, CM.lock) if items else []
    for (c, m), s in zip(todo, scores):
        c.setdefault("jev", {})[m] = [round(s, 3), route_by_jev_score(s)]
    for pg in pages.values():
        for c in pg["cells"]:
            if c.get("jev"):
                best = select_best_of_n([{"model": m, "text": c["texts"][m], "jev_score": v[0]} for m, v in c["jev"].items()])
                c["texts"]["jev_best"], c["jev_pick"] = best["text"], best["model"]
            elif not c["margin"]:
                c["texts"]["jev_best"] = c["texts"]["gemma"]


def build_page(jd: Path, sid: str, kind: str, tr: dict | None, pr: dict) -> dict:
    """Ảnh từng bước của một trang: gốc → khung ô → (mỗi ô) ảnh cắt, xác suất nét gạch của U-Net, ảnh gửi Gemma."""
    import numpy as np
    view, out = jd / "view" / sid, jd / "out"
    view.mkdir(parents=True, exist_ok=True)
    page = Image.open(jd / "data/images/test" / f"{sid}.png").convert("RGB")
    sc = min(1.0, 1400 / page.width)
    small = lambda im: im.resize((int(im.width * sc), int(im.height * sc)))
    small(page).save(view / "page.jpg", quality=88)
    ov, cells, j_in = page.copy(), [], 0
    d = ImageDraw.Draw(ov)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
    except OSError:
        font = ImageFont.load_default(size=44)
    for k, c in enumerate((tr or {}).get("cells", [])):
        s1, s2, s3, s5 = (c.get(s) or {} for s in ("stage1", "stage2", "stage3", "stage5"))
        cell = {"k": k, "so_cau": c.get("so_cau_final") or str(k + 1), "margin": bool(s1.get("is_margin_overflow")),
                "crossout_prob": s2.get("crossout_prob"), "blank": s2.get("blank_candidate"),
                "gemma_raw": s3.get("raw_body", ""), "texts": {"gemma": s5.get("after_canon", s3.get("clean_body", ""))},
                "tok": {},
                "rules": s5.get("applied_rules") or []}
        bb = s1.get("bbox")
        if bb:
            x0, y0, x1, y1 = bb
            col = (217, 119, 6) if cell["margin"] else (27, 73, 136)
            d.rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], outline=col, width=10)
            d.rectangle([x0 + 10, y0 + 10, x0 + 130, y0 + 72], fill=col)
            d.text((x0 + 22, y0 + 14), f"#{k + 1}", fill="white", font=font)
            crop = page.crop((x0, y0, x1, y1))
            crop.save(view / f"c{k}_in.jpg", quality=88)
            crop.save(view / f"c{k}_orig.png")          # ô gốc không nén cho JEV (như lúc đánh giá: ảnh ô chưa che)
            cell["img_in"], cell["img_orig"] = f"view/{sid}/c{k}_in.jpg", f"view/{sid}/c{k}_orig.png"
            if SEG is not None:
                score, pm, s = SEG.predict(crop)
                _, boxes = SEG.cell(crop)
                h, w = round(crop.height * s), round(crop.width * s)
                prob = Image.fromarray((np.clip(pm[:h, :w], 0, 1) * 255).astype(np.uint8)).resize(crop.size)
                red = Image.new("RGB", crop.size, (220, 30, 30))
                Image.composite(red, crop, prob.point(lambda v: int(v * 0.85))).save(view / f"c{k}_prob.jpg", quality=85)
                cell.update(img_prob=f"view/{sid}/c{k}_prob.jpg", unet_score=round(float(score), 3),
                            th_high=SEG.th_high, n_strikes=len(boxes) if score >= SEG.th_high else 0)
            if not cell["margin"]:     # ảnh thật sự gửi Gemma (đã che gạch / kéo dài ô cuối), pipeline lưu theo thứ tự ô
                g = out / "inputs" / sid / f"c{j_in}.jpg"
                if g.exists():
                    cell["gemma_in"] = f"out/inputs/{sid}/c{j_in}.jpg"
                j_in += 1
        cells.append(cell)
    small(ov).save(view / "boxes.jpg", quality=88)
    # đúng chuỗi pipeline gửi Gemma: make_prompt (số ô cắt được + bối cảnh đề v2 nếu trang thuộc 13 đề có trong
    # task_context_v1.yaml; ảnh tự tải lên thì không có) + lời nhắc động của trang; system_instruction gửi riêng
    n_crops = sum(1 for c in cells if c.get("img_in") and not c["margin"]) or None
    ctx = TASK_CTX.get("/".join(sid.split("_")[:2]))
    prompt = {"system": CFG["system_instruction"],
              "user": make_prompt(kind, n_crops, CFG, ctx) + ((tr or {}).get("dynamic_hint_injected") or "")}
    return {"sid": sid, "kind": kind, "page": f"view/{sid}/page.jpg", "boxes": f"view/{sid}/boxes.jpg",
            "prompt": prompt, "de": TASK_CTX.get("/".join(sid.split("_")[:2])),
            "error": pr.get("error"), "failed_stage": pr.get("failed_stage"), "cells": cells,
            "n_boxes": (tr or {}).get("num_boxes_detected"), "hint": (tr or {}).get("dynamic_hint_injected", ""),
            "timing_s": {"gemma": round(sum(((tr or {}).get("timing_ms") or {}).values()) / 1000, 1)},
            "stage_ms": (tr or {}).get("timing_ms") or {},
            # Gemma đọc cả trang trong một lượt gọi (ảnh trang + các ô): token theo trang, lấy từ usage của vLLM
            "tokens": {"gemma": [int(pr.get("prompt_tokens") or 0), int(pr.get("output_tokens") or 0)]},
            "page_text": {"gemma": pr.get("prediction", "")}}


def finish_page(pg: dict):
    """Văn bản cả trang của từng mô hình đọc từng ô (cùng bước hậu xử lý 5 như khóa luận) + so với nhãn nếu có."""
    models = ["gemma"] + [m for m in CELL_MODELS + ["jev_best"] if any(m in c["texts"] for c in pg["cells"])]
    for m in models[1:]:
        raw = "\n".join(f"Câu {c['so_cau']}: {c['texts'].get(m, '')}".rstrip() for c in pg["cells"] if not c["margin"])
        pg["page_text"][m] = ob.stage5_page(raw, pg["kind"], None)
    pg["models"] = [{"key": m, "name": NAMES.get(m, m)} for m in models]
    lp = ROOT / "data/gt_v3/final" / f"{pg['sid']}.json"
    label = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else None
    pg["has_label"] = label is not None
    ref = label_text(label) if label else ""
    pg["page_html"], pg["cer"] = {}, {}
    for m in models:
        hyp = pg["page_text"].get(m, "")
        if label:
            lab, pg["page_html"][m] = rich_pair(ref, hyp)
            if m == "gemma":            # cột Nhãn tô đỏ theo pipeline đề xuất, không theo mô hình xét cuối cùng
                pg["label_html"] = lab
            pg["cer"][m] = round(cer(ref, hyp), 2)
        else:
            pg["page_html"][m] = plain(hyp)
    lab_cells = label["cau"] if label else []
    same = len(lab_cells) == len(pg["cells"])
    for k, c in enumerate(pg["cells"]):
        lref = (lab_cells[k].get("noi_dung") or "") if same else None
        c["label_html"] = plain(lref) if lref is not None else None
        c["html"] = {m: (rich_pair(lref, t)[1] if lref is not None else plain(t)) for m, t in c["texts"].items()}
        c["cer"] = {m: round(cer(lref, t), 1) for m, t in c["texts"].items()} if lref else {}
        c["gemma_raw_html"] = plain(c.get("gemma_raw", ""))


# ---------------------------------------------------------------- HTTP
app = FastAPI(title="Demo khóa luận: nhận dạng chữ viết tay phiếu bài giải")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.on_event("startup")
def startup():
    global SEG
    from src.strike_seg import StrikeSeg
    SEG = StrikeSeg.load(ROOT / UNET)       # cùng U-Net v4 ensemble pipeline dùng → ảnh bước 2b khớp ảnh gửi Gemma
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=lambda: (CM.load_all(), JUDGE.load()), daemon=True).start()


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static/index.html")


@app.get("/api/status")
def status():
    return {"gemma": "sẵn sàng" if gemma_alive() else "chưa chạy", "cell_models": {NAMES.get(m, m): s for m, s in CM.status.items()},
            "models": [{"key": m, "name": NAMES.get(m, m), "status": s} for m, s in CM.status.items()]
                      + [{"key": "jev", "name": NAMES["jev"], "status": JUDGE.status}], "queue": Q.qsize()}


@app.get("/api/samples")
def samples():
    """Ảnh mẫu có nhãn để demo nhanh (ưu tiên tập test)."""
    idx = sample_index()
    pick = [s for s in idx if (ROOT / "data/gt_v3/final" / f"{s}.json").exists()]
    sp = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    split = {s: k for k, ids in sp.items() for s in ids}   # phiếu B chỉ có trong train: CER "trong mẫu", lạc quan
    return [{"sid": s, "kind": idx[s][1], "split": split.get(s, "?")} for s in sorted(pick)[:: max(1, len(pick) // 60)][:60]]


@app.get("/api/sample_img/{sid}")
def sample_img(sid: str):
    """Ảnh thu nhỏ cho thư viện mẫu (ảnh gốc ~1,5 MB × 40 làm trang tải chậm và đứt đường hầm SSH)."""
    idx = sample_index()
    if sid not in idx:
        raise HTTPException(404)
    thumb = JOBS / "thumbs" / f"{sid}.jpg"
    if not thumb.exists():
        thumb.parent.mkdir(exist_ok=True)
        im = Image.open(idx[sid][0]).convert("RGB")
        im.thumbnail((320, 460))
        im.save(thumb, quality=80)
    return FileResponse(thumb)


@app.post("/api/jobs")
async def create_job(files: list[UploadFile] = File(default=[]), samples: str = Form(""),
                     models: str = Form("")):   # mô hình đọc từng ô được chọn; trống = chỉ pipeline đề xuất (nhanh nhất)
    jid = time.strftime("%m%d_%H%M%S_") + uuid.uuid4().hex[:4]
    jd = JOBS / jid
    (jd / "data/images/test").mkdir(parents=True)
    ims, idx = [], None              # (sid, ảnh, tên gốc)
    for i, f in enumerate(files):
        stem = Path(f.filename or "").stem
        sid = stem if SID_OK.match(stem) and stem not in [s for s, _, _ in ims] else f"tai_len_{i + 1:02d}"
        try:
            ims.append((sid, Image.open(f.file).convert("RGB"), f.filename))
        except Exception:
            raise HTTPException(400, f"{f.filename}: không đọc được ảnh")
    for sid in [s for s in samples.split(",") if s]:
        idx = idx or sample_index()
        if sid in idx and sid not in [s for s, _, _ in ims]:
            ims.append((sid, Image.open(idx[sid][0]).convert("RGB"), f"{sid} (ảnh mẫu)"))
    if not ims:
        raise HTTPException(400, "chưa chọn ảnh nào")
    rows, notes = [], []
    for sid, im, name in ims:        # loại phiếu tự nhận từ ảnh (form_kind), không hỏi người dùng
        im.save(jd / "data/images/test" / f"{sid}.png")
        kind, p_b = form_kind.predict(im)
        rows.append((sid, kind))
        notes.append(f"{name} → phiếu {kind} ({max(p_b, 1 - p_b):.0%})")
    with (jd / "data/metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "content_type"])
        w.writerows([(s, f"phieu_{k}") for s, k in rows])
    JOB[jid] = {"state": "đang chờ", "pages": [s for s, _ in rows], "kinds": dict(rows), "log": [], "results": {},
                "error": None, "stamp": 0, "events": [],
                "models": [m for m in models.split(",") if m in CELL_MODELS or m == "jev"],
                "t0": time.time(), "progress": 0.0}
    # mốc: tải lên + nhận phiếu/trang + 6 bước/trang + Gemma hiện + mỗi mô hình so sánh + hoàn tất
    n_mod = len([m for m in JOB[jid]["models"] if m in CM.models or (m == "jev" and JUDGE.status == "sẵn sàng")])
    JOB[jid]["n_expected"] = 1 + 7 * len(rows) + 1 + n_mod + 1
    event(JOB[jid], f"✓ Đã tải lên {len(rows)} ảnh")
    for n in notes:
        event(JOB[jid], f"✓ Nhận dạng loại phiếu: {n}")
    Q.put(jid)
    return {"job": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    saved = JOBS / jid / "job.json"
    if jid not in JOB and re.fullmatch(r"[\w]+", jid) and saved.exists():
        JOB[jid] = json.loads(saved.read_text(encoding="utf-8"))
    if jid not in JOB:
        raise HTTPException(404)
    j = JOB[jid]
    return {**j, "elapsed_s": j.get("elapsed_s") or round(time.time() - j.get("t0", time.time()), 1)}


@app.post("/api/jev_score")
def jev_score(job_id: str = Form(...), sid: str = Form(...), k: int = Form(...), text: str = Form("")):
    """Thử JEV: chấm một văn bản tùy ý (người dùng sửa) với ảnh gốc của một ô trong lượt đã chạy."""
    if JUDGE.status != "sẵn sàng":
        raise HTTPException(503, f"JEV {JUDGE.status}")
    try:
        c = job(job_id)["results"][sid]["cells"][k]
    except (KeyError, IndexError):
        raise HTTPException(404, "không thấy ô")
    if not c.get("img_orig"):
        raise HTTPException(400, "ô này không có ảnh cắt riêng")
    s = JUDGE.score([(Image.open(JOBS / job_id / c["img_orig"]).convert("RGB"), text)], CM.lock)[0]
    return {"score": round(s, 3), "route": route_by_jev_score(s)}


@app.get("/files/{jid}/{path:path}")
def files(jid: str, path: str):
    f = (JOBS / jid / path).resolve()
    if not f.is_relative_to((JOBS / jid).resolve()) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)
