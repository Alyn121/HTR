"""Chạy NỀN trong Terminal của phiên Colab a100_all đang chạy (không ngắt notebook): khi P4 đang train LightOnOCR, dùng
phần VRAM lượt train không cần để đọc trước các lượt đọc từng ô (P5) của mô hình đã có adapter, bằng HF như notebook.
Ghi đúng thư mục mà ô P5 dùng (<bench>/<mô hình>/lora | pc_<che>_<bối cảnh>), gộp mảnh → cells.jsonl, nên P5 thấy đã
đọc xong và bỏ qua. Không đủ VRAM / train đã xong → không làm gì, notebook chạy như cũ.

python3 -m tools.colab.pc_parallel_watch            # trong /content/KLTN, chạy nền bằng nohup
python3 -m tools.colab.pc_parallel_watch --dry-run  # chỉ in danh sách việc
"""
from __future__ import annotations

import argparse
import glob
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.colab import ocr_bench as ob  # noqa: E402

STRIKES = ("cuoi", "unet2", "grow", "unet2_grow")
MIN_GB = {"qwen3_vl_8b": 30, "ocria_1": 20, "lightonocr_3_1b": 10}   # VRAM tối thiểu để đáng chạy cạnh lượt train


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def src_of(strike, split):   # như pc_src của notebook
    return ob.EVAL_SRC if strike == "cuoi" and split in ("dev", "test") else f"pc_{strike}"


def jobs(models):
    """Việc P5 không phụ thuộc lựa chọn trên dev: dev 4 cách che × (không / đầy đủ / ký hiệu) + train cấu hình cuối."""
    out = []
    for m in models:
        for ctx in (None, "full", "kyhieu"):
            for s in STRIKES:
                out.append((m, s, ctx, "dev"))
        out.append((m, "cuoi", None, "train"))
    return out


def out_dir(bench, m, strike, ctx):
    return f"{bench}/{m}/lora" if (strike, ctx) == ("cuoi", None) else f"{bench}/{m}/pc_{strike}_{ctx or 'none'}"


def left(out, split, src, pages):
    rows, _ = ob.eval_rows(ROOT, split, pages, src=src)
    done = {r["key"] for r in ob.read_jsonl(f"{out}/{split}/cells.jsonl") if not r.get("error")}
    return sum(f"{r['sid']}#{r['idx']}" not in done for r in rows)


def gpu():
    used, total = map(int, subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                                    "--format=csv,noheader,nounits"], text=True).split(","))
    return used, total


def vllm_up():
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:8000/health", timeout=3)
        return True
    except Exception:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="/content/ocr_bench/kaggle_ocr_v1")
    ap.add_argument("--drive-bench", default=None, help="KLTN/ocr_bench/kaggle_ocr_v1 trên Drive (tự tìm)")
    ap.add_argument("--train-model", default="lightonocr_3_1b_hr")
    ap.add_argument("--models", default="qwen3_vl_8b,ocria_1")
    ap.add_argument("--margin-gb", type=float, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    todo = jobs(a.models.split(","))
    if a.dry_run:
        for j in todo:
            print(j, out_dir(a.bench, j[0], j[1], j[2]), src_of(j[1], j[3]))
        return 0
    drive = a.drive_bench or next(iter(glob.glob("/content/drive/.shortcut-targets-by-id/*/ocr_bench/kaggle_ocr_v1")
                                       + glob.glob("/content/drive/MyDrive/*/KLTN/ocr_bench/kaggle_ocr_v1")), None)
    tlog = Path(a.bench, a.train_model, "logs/train_a100.log")
    done_flag = Path(a.bench, a.train_model, "lora_train/adapter/ft_config.json")
    log(f"chờ: Gemma tắt (vLLM) và {a.train_model} dò xong lô train ({tlog}); Drive: {drive}")
    while True:   # P1/P2 dùng hết GPU; P4 bắt đầu sau khi vLLM tắt
        text = tlog.read_text(encoding="utf-8", errors="replace") if tlog.exists() else ""
        if done_flag.exists():
            log("train đã xong trước khi kịp chạy song song → thôi")
            return 0
        if not vllm_up() and "lô hiệu dụng" in text:
            break
        time.sleep(60)
    time.sleep(180)                                # vài bước train thật
    text = tlog.read_text(encoding="utf-8", errors="replace")
    peaks = re.findall(r"lô \d+: VRAM đỉnh ([\d.]+) GB", text)
    used, total = gpu()
    reserve = max(used, 1.15 * float(peaks[-1]) * 1024 if peaks else used)
    free_gb = (total - reserve - a.margin_gb * 1024) / 1024
    frac = max(0.0, free_gb * 1024 / total)
    log(f"VRAM: dùng {used / 1024:.1f} GB, đỉnh train {peaks[-1] if peaks else '?'} GB → còn cho đọc {free_gb:.1f} GB "
        f"({frac:.0%})")
    pages = ob.load_pages(ROOT)
    for m, s, ctx, sp in todo:
        if done_flag.exists():
            log("train xong → dừng nhận việc, P5 của notebook làm tiếp")
            return 0
        if free_gb < MIN_GB.get(m, 30):
            log(f"[{m}] cần ≥ {MIN_GB.get(m, 30)} GB, chỉ còn {free_gb:.1f} GB → bỏ qua")
            continue
        ad = Path(a.bench, m, "lora_train/adapter")
        if not (ad / "ft_config.json").exists():
            if not drive or not Path(drive, m, "lora_train/adapter/ft_config.json").exists():
                log(f"[{m}] chưa có adapter → bỏ qua")
                continue
            shutil.copytree(Path(drive, m, "lora_train/adapter"), ad, dirs_exist_ok=True)
        src, out = src_of(s, sp), out_dir(a.bench, m, s, ctx)
        if not Path(ROOT, "data", src, f"{sp}.jsonl").exists():
            log(f"[{m}] chưa có ảnh ô data/{src}/{sp} (đang xuất nền) → bỏ qua")
            continue
        rel = Path(out).relative_to(a.bench)   # kết quả bench cũ trên Drive (vd lora/dev): lấy về, không đọc lại
        if drive and not Path(out, sp, "cells.jsonl").exists() and Path(drive, rel, sp, "cells.jsonl").exists():
            Path(out, sp).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(drive, rel, sp, "cells.jsonl"), Path(out, sp, "cells.jsonl"))
        if not left(out, sp, src, pages):
            continue
        Path(a.bench, m, "logs").mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "tools.kaggle.bench_worker", "infer", "--model", m, "--phase", "lora",
               "--adapter", str(ad), "--out", out, "--shard", "0", "--nshard", "1", "--splits", sp, "--eval-src", src,
               "--gpu-frac", f"{frac:.3f}"] + (["--context", "data/task_context_v1.yaml", "--context-mode", ctx] if ctx else [])
        log(f"[{m}] {s}+{ctx or 'none'} {sp} → {out}")
        with open(Path(a.bench, m, "logs", f"watch_{Path(out).name}_{sp}.log"), "a") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        shards = sorted(glob.glob(f"{out}/{sp}/shard*"))
        if shards:
            ob.merge_cells(shards, f"{out}/{sp}")
        log(f"[{m}] rc={rc}, còn {left(out, sp, src, pages)} ô")
    log("hết việc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
