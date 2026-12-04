"""Chạy một cấu hình OCR trên tập dev cố định để so sánh công bằng (cùng ảnh, cùng thước đo).

Chế độ đưa ảnh (--mode):
  tiling : ảnh toàn trang + 2 nửa phóng to — y hệt pipeline gốc (prompt tiling của --prompt-config)
  crops  : ảnh toàn trang + TỪNG ô/khối đã cắt sẵn (src/blocks.py) trong MỘT request, báo trước số ô.
           Ảnh không cắt được (≈3%) tự quay về tiling.
--thinking : high | low | budget:24576 ...   (gemma không nhận tham số này → bỏ qua)
--fewshot  : thêm 1 phiếu mẫu CÙNG loại (ảnh + bản chép đúng) làm lượt hội thoại trước (config_exp.yaml)

  python scripts/experiment.py --make-dev 30 30
  python scripts/experiment.py --name 35_tiling_high --model gemini-3.5-flash-lite --mode tiling --thinking high
  python scripts/eval_preds.py a=results_exp/35_tiling_high/predictions.jsonl ... --ids data/baigiai/dev_ids.txt

Kết quả: results_exp/<name>/predictions.jsonl (cùng định dạng raw của pipeline; chạy lại là chạy tiếp).
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.api_router import APIKeyRouter  # noqa: E402
from src.blocks import crop_blocks  # noqa: E402
from src.cellocr import CellOCR, Store  # noqa: E402
from src.tiling import generate_multiscale_tiles  # noqa: E402

IMG = ROOT / "data/baigiai/images/test"
LBL = ROOT / "data/baigiai/labels/test"
DEV = ROOT / "data/baigiai/dev_ids.txt"
OUT = ROOT / "results_exp"


def load_ctype() -> dict[str, str]:
    with open(ROOT / "data/baigiai/metadata.csv", encoding="utf-8") as f:
        return {r["sample_id"]: r["content_type"] for r in csv.DictReader(f)}


def make_dev(n_a: int, n_b: int, exclude: set[str]) -> None:
    ct = load_ctype()
    rng = random.Random(42)
    ids = []
    for kind, n in (("phieu_A", n_a), ("phieu_B", n_b)):
        pool = sorted(s for s, c in ct.items() if c == kind and s not in exclude)
        ids += rng.sample(pool, n)
    DEV.write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
    print(f"đã ghi {DEV} ({n_a} phiếu A + {n_b} phiếu B)")


def page_images(sid: str, mode: str) -> tuple[list[tuple[bytes, str]], int]:
    """→ ([(bytes, mime)], số ô đã cắt; 0 = dùng tiling)."""
    p = IMG / f"{sid}.png"
    full = (p.read_bytes(), "image/png")
    if mode == "crops":
        crops = crop_blocks(p, OUT / "_blocks")
        if crops:
            return [full] + [(c.read_bytes(), "image/png") for c in crops], len(crops)
    tiles = generate_multiscale_tiles(sid, p, OUT / "_tiles", 2, 0.15)
    return [full] + [(Path(t).read_bytes(), "image/jpeg") for t in tiles], 0


def prompt_for(ctype: str, n_crops: int, pcfg: dict, exp: dict) -> str:
    if n_crops:
        unit = "ô" if ctype == "phieu_A" else "khối"
        return exp["crops_prompt"].format(last=n_crops + 1, n=n_crops, unit=unit, unit_cap=unit.capitalize(),
                                          so_cau_rule=exp["so_cau_rule"][ctype])
    tk = pcfg.get("tiling", {})
    per = tk.get("prompts") or {}
    return per.get(ctype) or per.get("default") or tk["prompt"]


def build_payload(turns: list[tuple[str, list[tuple[bytes, str]], str]], system: str | None,
                  thinking: str | None) -> bytes:
    contents = []
    for role, imgs, text in turns:
        parts = [{"inline_data": {"mime_type": m, "data": base64.b64encode(b).decode()}} for b, m in imgs]
        if text:
            parts.append({"text": text})
        contents.append({"role": role, "parts": parts})
    payload: dict = {"contents": contents}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if thinking:
        tc = ({"thinkingBudget": int(thinking.split(":", 1)[1])} if thinking.startswith("budget:")
              else {"thinkingLevel": thinking})
        payload["generationConfig"] = {"thinkingConfig": tc}
    return json.dumps(payload).encode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-dev", nargs=2, type=int, metavar=("N_A", "N_B"))
    ap.add_argument("--name")
    ap.add_argument("--model")
    ap.add_argument("--mode", choices=["tiling", "crops"], default="tiling")
    ap.add_argument("--thinking", default="high")
    ap.add_argument("--fewshot", action="store_true")
    ap.add_argument("--prompt-config", default="config_baigiai_v1.yaml",
                    help="lấy system_instruction + prompt tiling (dự phòng) từ file này")
    ap.add_argument("--ids", default=str(DEV))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=None)
    a = ap.parse_args()

    exp = yaml.safe_load((ROOT / "config_exp.yaml").read_text(encoding="utf-8"))
    if a.make_dev:
        make_dev(*a.make_dev, exclude=set(exp["fewshot"].values()))
        return 0
    pcfg = yaml.safe_load((ROOT / a.prompt_config).read_text(encoding="utf-8"))
    ctype = load_ctype()
    ids = [x.strip() for x in Path(a.ids).read_text(encoding="utf-8").split() if x.strip()]
    gemma = a.model.startswith("gemma")
    thinking = None if gemma else a.thinking
    timeout = a.timeout or (300 if gemma else 180)

    out_dir = OUT / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "predictions.jsonl"
    done = set()
    if out.exists():
        for s in out.read_text(encoding="utf-8").splitlines():
            if s.strip() and not json.loads(s).get("error"):
                done.add(json.loads(s)["sample_id"])
    todo = [s for s in ids if s not in done]
    (out_dir / "run_args.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.name}: {len(todo)} ảnh cần chạy ({len(done)} đã xong)", flush=True)

    load_dotenv(ROOT / ".env")
    router = APIKeyRouter(rpm_limit=5, cooldown_seconds=65)
    ocr = CellOCR(router, a.model, Store(out_dir / "_unused.jsonl"), {}, timeout=timeout)
    lock = threading.Lock()
    system = pcfg.get("system_instruction")
    shots = {}
    if a.fewshot:
        for ct_, sid in exp["fewshot"].items():
            imgs, n = page_images(sid, a.mode)
            shots[ct_] = (imgs, prompt_for(ct_, n, pcfg, exp), (LBL / f"{sid}.txt").read_text(encoding="utf-8"))
    count = [0]

    def one(sid: str):
        ct = ctype[sid]
        imgs, n = page_images(sid, a.mode)
        turns = []
        if ct in shots:
            s_imgs, s_prompt, s_label = shots[ct]
            turns += [("user", s_imgs, s_prompt), ("model", [], s_label)]
        turns.append(("user", imgs, prompt_for(ct, n, pcfg, exp)))
        t0 = time.time()
        text, meta = ocr._send(build_payload(turns, system, thinking))
        rec = {"run_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "sample_id": sid, "model_name": a.model,
               "variant": a.name, "prediction": text,
               "ground_truth": (LBL / f"{sid}.txt").read_text(encoding="utf-8"),
               "latency_ms": meta.get("latency_ms", round((time.time() - t0) * 1000)),
               "prompt_tokens": meta.get("prompt_tokens", 0), "output_tokens": meta.get("output_tokens", 0),
               "thought_tokens": meta.get("thought_tokens", 0), "finish_reason": meta.get("finish", ""),
               "mode_used": "crops" if n else "tiling", "error": meta.get("error")}
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count[0] += 1
            if count[0] % 10 == 0:
                print(f"  {count[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    recs = [json.loads(s) for s in out.read_text(encoding="utf-8").splitlines() if s.strip()]
    print(f"xong: {len(recs)} bản ghi, lỗi {sum(bool(r.get('error')) for r in recs)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
