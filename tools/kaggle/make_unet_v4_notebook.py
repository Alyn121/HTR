"""Sinh notebook Kaggle GPU T4 x2 huấn luyện U-Net v4 song song trên cả 2 GPU và tự đồng bộ lên Google Drive.

python -X utf8 tools/kaggle/make_unet_v4_notebook.py
  → notebooks/05_strike_segmentation/kaggle_unet_v4_2xt4.ipynb        (bản sạch cho git, DRIVE_ROOT_ID = "")
  → dist/kaggle_upload/kaggle_unet_v4_2xt4.ipynb  (bản có sẵn DRIVE_ROOT_ID để đẩy thẳng lên Kaggle)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

MD = """# Kaggle 2×T4: Huấn luyện U-Net v4 (`ConvNeXt-Tiny` + `ResNet34-ASPP` RGB) & Tự đẩy lên Drive

| Pha | Việc | GPU | Ước tính |
|---|---|---|---|
| P0 | Nạp `rclone` từ Kaggle Secret `RCLONE_CONF`, tải `kltn_code.zip`, `ft_v8_cells.zip`, `strike_seg_cells_portable.json`, khôi phục checkpoint nếu có | CPU | ~2 phút |
| P1 | Sinh **pseudo-mask 3 mức** (`0 / 255 / 128=ignore`) trên ảnh thật `train` từ ensemble `v2 + v3` | T4 #0 | ~20 giây |
| P2 | **Chạy song song thật trên cả 2 GPU T4** (không dùng NCCL): `GPU 0` train `ConvNeXt-Tiny + StripPooling`, `GPU 1` train `ResNet34-ASPP + StripPooling` (FP16 AMP + Focal-Tversky + EMA + Flip-TTA) | T4 #0 & T4 #1 | ~1,5–2,5 giờ |
| P3 | Hiệu chuẩn ngưỡng trên `dev` cho từng mô hình & **Ensemble 2 mô hình**, tự đẩy thẳng lên `KLTN/models/` trên Drive | T4 #0 | ~2 phút |

**Thiết lập 1 lần trên Kaggle:** `Settings → Accelerator: GPU T4 x2`, `Internet: On`, bật Secret `RCLONE_CONF` rồi bấm **Save & Run All**.
"""

CELL0 = r'''# 0. Cấu hình · rclone (Drive) · tải code + dữ liệu · khôi phục checkpoint · đồng bộ mỗi 10 phút
DRIVE_ROOT_ID = ""   # để trống trên git; bản Kaggle tự điền ID thư mục KLTN
EPOCHS = 14
STEPS = 700
BATCH = 6
GRAD_ACCUM = 2
BUDGET_H = 11
SYNC_MINUTES = 10

import os, re, shutil, subprocess, sys, threading, time
DEADLINE = time.time() + BUDGET_H * 3600
ROOT, LOCAL = "/tmp/KLTN", "/kaggle/working/strike_seg_v4"
PREFIX = "" if DRIVE_ROOT_ID else "KLTN/"
REMOTE = f"gdrive:{PREFIX}results_v8_trace/strike_seg_v4"
os.makedirs(f"{LOCAL}/logs", exist_ok=True)
os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", TQDM_MININTERVAL="60", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

from kaggle_secrets import UserSecretsClient
try:
    secret = UserSecretsClient().get_secret("RCLONE_CONF")
except Exception as exc:
    raise SystemExit(f"Thiếu secret RCLONE_CONF ({type(exc).__name__}): Add-ons → Secrets → bật RCLONE_CONF cho notebook")

tok = re.search(r"\{.*\}", secret, re.S)
assert tok and "refresh_token" in tok.group(0), "Secret RCLONE_CONF thiếu refresh_token"
RCLONE_CONF = "/root/.config/rclone/rclone.conf"
os.makedirs(os.path.dirname(RCLONE_CONF), exist_ok=True)
with open(RCLONE_CONF, "w") as f:
    f.write(f"[gdrive]\ntype = drive\nscope = drive\ntoken = {tok.group(0).strip()}\n")
if not shutil.which("rclone"):
    subprocess.run("curl -fsSL https://rclone.org/install.sh | bash > /tmp/rclone_install.log 2>&1", shell=True, check=True)
RC = ["rclone", "--config", RCLONE_CONF] + ([f"--drive-root-folder-id={DRIVE_ROOT_ID}"] if DRIVE_ROOT_ID else [])

def rclone(*args):
    r = subprocess.run(RC + list(args), capture_output=True, text=True)
    if r.returncode:
        print(f"rclone {args[0]} lỗi {r.returncode}: {r.stderr[-400:]}")
    return r.returncode

assert rclone("lsf", f"gdrive:{PREFIX}code") == 0, "rclone không vào được Drive (kiểm tra RCLONE_CONF và DRIVE_ROOT_ID)"
os.makedirs(ROOT, exist_ok=True)
for rel, probe in [("code/kltn_code.zip", "scripts/strike_seg_v4_train.py"),
                   ("data/ft_v8_cells.zip", "data/ft_v8/work/blocks")]:
    if not os.path.exists(f"{ROOT}/{probe}"):
        assert rclone("copy", f"gdrive:{PREFIX}{rel}", "/tmp/in", "--transfers", "4") == 0, f"không tải được {rel}"
        subprocess.run(["unzip", "-q", "-o", f"/tmp/in/{os.path.basename(rel)}", "-d", ROOT], check=True)
        os.remove(f"/tmp/in/{os.path.basename(rel)}")

assert rclone("copy", f"gdrive:{PREFIX}data/strike_seg_cells_portable.json", f"{ROOT}/data") == 0, "thiếu strike_seg_cells_portable.json trên Drive"
if rclone("copy", f"gdrive:{PREFIX}models", f"{ROOT}/models", "--transfers", "4") == 0:
    print("Đã kéo sẵn models/ từ Drive")

sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.colab import colab_runner as cr
cr.setup(f"{LOCAL}/logs")
if subprocess.run(RC + ["lsf", REMOTE], capture_output=True).returncode == 0:
    rclone("copy", REMOTE, LOCAL, "--transfers", "8")
cr.log(f"===== KAGGLE U-NET V4 2xT4 | Hạn {time.strftime('%H:%M', time.localtime(DEADLINE))} =====")

def sync(note=""):
    rc = rclone("copy", LOCAL, REMOTE, "--transfers", "8")
    cr.log(f"[SYNC{note}] → {REMOTE} rc={rc}")

class DriveSync(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
    def run(self):
        while not self.stop.wait(SYNC_MINUTES * 60):
            sync()

SYNCER = DriveSync(); SYNCER.start()
gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True).splitlines()
cr.log(f"GPUs ({len(gpus)}): {gpus}")
assert len(gpus) >= 2 and int(gpus[0].split(",")[1]) > 14000, "Cần Settings → Accelerator → GPU T4 x2"
'''

CELL1 = r'''# 1. P1 — Sinh pseudo-masks 3 mức (0 / 255 / 128=ignore) cho các ô thật có gạch của tập train
PSEUDO_DIR = "/tmp/strike_v4_pseudo"
with cr.stage("pseudo_masks"):
    cmd = [
        sys.executable, "-X", "utf8", "scripts/strike_seg_v4_train.py", "pseudo",
        "--cells", f"{ROOT}/data/strike_seg_cells_portable.json",
        "--pseudo-dir", PSEUDO_DIR,
        "--teacher", "models/strike_seg_unet_r18_v2.pt",
        "--teacher", "models/strike_seg_unet_r18_v3.pt",
    ]
    rc = cr.run_logged(cmd, f"{LOCAL}/logs/pseudo.log", cwd=ROOT, tail=15)
    assert rc == 0, f"pseudo lỗi, xem {LOCAL}/logs/pseudo.log"
'''

CELL2 = r'''# 2. P2 — Train song song trên cả 2 GPU T4 (GPU 0: ConvNeXt-Tiny, GPU 1: ResNet34-ASPP)
CKPT_CNX = f"{LOCAL}/strike_seg_unet_v4_convnext.pt"
CKPT_R34 = f"{LOCAL}/strike_seg_unet_v4_r34.pt"

with cr.stage("train_2xt4_parallel"):
    jobs = [
        ("0", "convnext_tiny", "2e-4", CKPT_CNX),
        ("1", "resnet34_aspp", "2.5e-4", CKPT_R34),
    ]
    procs = []
    for gpu_id, arch, lr, out_p in jobs:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        cmd = [
            sys.executable, "-X", "utf8", "scripts/strike_seg_v4_train.py", "train",
            "--arch", arch, "--cells", f"{ROOT}/data/strike_seg_cells_portable.json",
            "--pseudo-dir", PSEUDO_DIR, "--epochs", str(EPOCHS), "--steps", str(STEPS),
            "--batch", str(BATCH), "--grad-accum", str(GRAD_ACCUM), "--lr", lr, "--workers", "2",
            "--work-dir", f"{LOCAL}/{arch}", "--out-ckpt", out_p, "--deadline", str(int(DEADLINE)),
        ]
        log_f = open(f"{LOCAL}/logs/train_{arch}.log", "w", encoding="utf-8")
        procs.append((arch, out_p, log_f, subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)))
        cr.log(f"[SPAWN] GPU {gpu_id} → {arch}")

    for arch, out_p, log_f, p in procs:
        rc = p.wait()
        log_f.close()
        tail = open(f"{LOCAL}/logs/train_{arch}.log", encoding="utf-8", errors="replace").read()[-1800:]
        print(f"=== {arch} (rc={rc}) ===\n{tail}\n")
        assert rc == 0 and os.path.isfile(out_p), f"{arch} lỗi rc={rc}"
    sync(" sau P2")
'''

CELL3 = r'''# 3. P3 — Hiệu chuẩn Flip-TTA trên dev cho từng mô hình & Ensemble 2 mô hình + đẩy thẳng lên Drive KLTN/models/
with cr.stage("calibrate_and_push"):
    jobs = [
        (["convnext_tiny=" + CKPT_CNX], f"{LOCAL}/strike_seg_unet_v4_convnext.json"),
        (["resnet34_aspp=" + CKPT_R34], f"{LOCAL}/strike_seg_unet_v4_r34.json"),
        (["convnext_tiny=" + CKPT_CNX, "resnet34_aspp=" + CKPT_R34], f"{LOCAL}/strike_seg_unet_v4_ens.json"),
    ]
    for ckpt_args, out_json in jobs:
        cmd = [sys.executable, "-X", "utf8", "scripts/strike_seg_v4_train.py", "calibrate",
               "--cells", f"{ROOT}/data/strike_seg_cells_portable.json", "--split", "dev", "--out-json", out_json]
        for ca in ckpt_args:
            cmd.extend(["--ckpt", ca])
        rc = cr.run_logged(cmd, f"{LOCAL}/logs/calibrate.log", cwd=ROOT, tail=25)
        assert rc == 0, "calibrate lỗi"

    for fname in ("strike_seg_unet_v4_convnext.pt", "strike_seg_unet_v4_convnext.json",
                  "strike_seg_unet_v4_r34.pt", "strike_seg_unet_v4_r34.json", "strike_seg_unet_v4_ens.json"):
        fp = f"{LOCAL}/{fname}"
        if os.path.isfile(fp):
            assert rclone("copy", fp, f"gdrive:{PREFIX}models") == 0, f"không đẩy được {fname} lên Drive"
    sync(" cuoi")
print("HOÀN TẤT! Các file v4 đã nằm sẵn trong KLTN/models/ trên Google Drive.")
'''


def build_nb(drive_id: str) -> dict:
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in MD.splitlines()]}]
    for i, src in enumerate((CELL0, CELL1, CELL2, CELL3)):
        if i == 0 and drive_id:
            src = src.replace('DRIVE_ROOT_ID = ""', f'DRIVE_ROOT_ID = "{drive_id}"', 1)
        ast.parse(src)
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
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-id", default=os.environ.get("KLTN_DRIVE_ID", ""))
    args = ap.parse_args()

    repo_out = Path(__file__).resolve().parents[2] / "notebooks/05_strike_segmentation/kaggle_unet_v4_2xt4.ipynb"
    repo_out.write_text(json.dumps(build_nb(""), ensure_ascii=False, indent=1), encoding="utf-8")

    up_dir = Path(__file__).resolve().parents[2] / "dist/kaggle_upload"
    up_dir.mkdir(parents=True, exist_ok=True)
    up_out = up_dir / "kaggle_unet_v4_2xt4.ipynb"
    up_out.write_text(json.dumps(build_nb(args.drive_id), ensure_ascii=False, indent=1), encoding="utf-8")
    print("Generated", repo_out, "and", up_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
