"""Sinh notebook Colab gộp sẵn LoRA các mô hình khóa luận rồi đẩy lên Hugging Face (tools/hf_release.py).

python -X utf8 tools/colab/make_push_hf_notebook.py   →  notebooks/00_release/push_merged_to_hf.ipynb
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "notebooks/00_release/push_merged_to_hf.ipynb"

INTRO = """# Gộp sẵn LoRA và đẩy lên Hugging Face (`unclelake/HTR`)

Đọc adapter LoRA thẳng từ thư mục **KLTN trên Drive**, gộp vào mô hình gốc, **kiểm tra** rồi đẩy lên **một repo HF công khai**,
mỗi mô hình một thư mục con. Web demo trên vast.ai (`demo_web/start_vast.sh`) sau đó tải thẳng các bản này, bỏ qua bước gộp.

| Mô hình | Kiểm tra trước khi đẩy | Runtime cần |
|---|---|---|
| `gemma` (Gemma 4 31B, ~62 GB) | — | **A100 80 GB / G4** (gộp trên GPU) hoặc High-RAM ≥ 80 GB; ổ ≥ 140 GB |
| `qwen3_vl_8b`, `ocria_1`, `lightonocr_3_1b_hr` | nạp lại bản gộp, không thiếu trọng số | bất kỳ (gộp trên CPU, High-RAM) |
| `jev` (AI Judge 2B) | điểm bản gộp khớp bản adapter (lệch < 0,02), không thì đẩy adapter | bất kỳ |

**Trước khi chạy:** thêm Colab Secret (biểu tượng 🔑 bên trái) **`HF_TOKEN_WRITE`** = token Hugging Face có quyền *Write*.
Có thể chạy làm hai lượt: 4 mô hình nhỏ trên runtime rẻ, rồi riêng `gemma` trên A100.

**Chạy lại an toàn:** ô 1 tự xem trên HF đã có gì và chỉ làm phần còn thiếu (`MODELS = "auto"`); mô hình đẩy dở
(vd Gemma) chỉ đẩy nốt các file chưa có. Chỉ cần A100 khi Gemma còn thiếu."""

SETUP = '''# 0. Cấu hình · mount Drive · lấy code từ GitHub · cài thư viện · token
MODELS = "auto"   # "auto" = chỉ các mô hình CHƯA có trên HF; hoặc liệt kê, vd ["lightonocr_3_1b_hr", "gemma"]
HF_REPO = "unclelake/HTR"
KLTN_FOLDER_ID = ""        # (tuỳ chọn) ID thư mục KLTN nếu dùng lối tắt Drive; để trống: tự tìm trong My Drive
BASE_OVERRIDE = ""         # không tự tìm được thư mục KLTN: dán đường dẫn, vd "/content/drive/MyDrive/KLTN"
GITHUB_REPO, GITHUB_BRANCH = "https://github.com/Alyn121/HTR.git", "main"

import glob, os, shutil, subprocess, sys
from google.colab import drive, userdata
drive.mount("/content/drive")

def find_base():
    if BASE_OVERRIDE:
        return BASE_OVERRIDE
    ok = lambda d: os.path.isdir(os.path.join(d, "ft_lora")) and os.path.isdir(os.path.join(d, "ocr_bench"))
    fid = KLTN_FOLDER_ID
    if not fid:
        try:
            fid = (userdata.get("KLTN_FOLDER_ID") or "").strip()
        except Exception:
            fid = ""
    if fid:
        for d in [f"/content/drive/.shortcut-targets-by-id/{fid}"] + glob.glob(f"/content/drive/.shortcut-targets-by-id/{fid}/*"):
            if ok(d):
                return d
    for root in ("/content/drive/MyDrive", "/content/drive/Shareddrives"):
        for top, dirs, _ in os.walk(root):
            if top.count(os.sep) - root.count(os.sep) > 4:
                dirs[:] = []
            elif os.path.basename(top) == "KLTN" and ok(top):
                return top
    raise SystemExit("Không thấy thư mục KLTN có ft_lora/ và ocr_bench/; điền BASE_OVERRIDE hoặc KLTN_FOLDER_ID.")

BASE, ROOT = find_base(), "/content/KLTN"
print("KLTN trên Drive:", BASE)
if os.path.isdir(f"{ROOT}/.git"):
    subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=True)
else:
    shutil.rmtree(ROOT, ignore_errors=True)
    subprocess.run(["git", "clone", "--depth", "1", "-b", GITHUB_BRANCH, GITHUB_REPO, ROOT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "transformers>=5.13", "huggingface_hub>=1.0",
                "accelerate", "rapidfuzz", "jiwer", "pyyaml", "python-dotenv"], check=True)
os.environ["HF_TOKEN_WRITE"] = userdata.get("HF_TOKEN_WRITE")
os.environ.setdefault("HF_TOKEN", os.environ["HF_TOKEN_WRITE"])   # tải mô hình gốc
os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", HF_XET_HIGH_PERFORMANCE="1")'''

CHECK = '''# 1. Trên HF đã có gì → còn phải làm gì; kiểm tra máy (Gemma cần GPU >= 70 GB hoặc RAM >= 80 GB, ổ >= 140 GB)
sys.path.insert(0, ROOT)
from huggingface_hub import HfApi
from tools.hf_release import SUB
files = {s.rfilename: s.size or 0 for s in HfApi(token=os.environ["HF_TOKEN_WRITE"]).model_info(HF_REPO, files_metadata=True).siblings}
order = ["qwen3_vl_8b", "ocria_1", "lightonocr_3_1b_hr", "jev", "gemma"]
done = {m for m in order if f"{SUB[m]}/README.md" in files} | ({"jev"} if f"{SUB['jev_adapter']}/README.md" in files else set())
for m in order:
    part = [k for k in files if k.startswith(SUB[m] + "/")]
    print(f"  {m:20} {'ĐÃ XONG' if m in done else ('dở dang' if part else 'chưa có'):9} {len(part):3} file "
          f"{sum(files[k] for k in part) / 1e9:6.2f} GB")
if MODELS == "auto":
    MODELS = [m for m in order if m not in done]
print("Sẽ làm:", MODELS or "không còn gì, repo đã đủ")
import torch
vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
disk = shutil.disk_usage("/content").free / 1e9
print(f"GPU {torch.cuda.get_device_name(0) if vram else 'không có'} {vram:.0f} GB · RAM {ram:.0f} GB · ổ trống {disk:.0f} GB")
if "gemma" in MODELS:
    assert (vram >= 70 or ram >= 80) and disk >= 140, (
        "Gemma 4 31B cần A100 80 GB / G4 (hoặc High-RAM >= 80 GB) và ổ >= 140 GB: đổi runtime, "
        "hoặc bỏ 'gemma' khỏi MODELS để chạy trước 4 mô hình nhỏ")'''

RUN = '''# 2. Gộp → kiểm tra → đẩy lên HF (in tiến độ từng bước; chạy lại ô 1 rồi ô này nếu bị ngắt)
assert MODELS, "repo đã đủ, không cần chạy"
cmd = [sys.executable, "-X", "utf8", "-m", "tools.hf_release", "--kltn", BASE, "--repo", HF_REPO,
       "--models", ",".join(MODELS), "--work", "/content/hf_release"]
p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    if "it/s]" not in line and "s/it]" not in line:   # bỏ thanh tiến độ tải để log gọn
        print(line, end="")
print("mã thoát", p.wait())'''

SUMMARY = '''# 3. Nội dung repo trên HF
from collections import defaultdict
from huggingface_hub import HfApi
info = HfApi(token=os.environ["HF_TOKEN_WRITE"]).model_info(HF_REPO, files_metadata=True)
size = defaultdict(float)
for s in info.siblings:
    size[s.rfilename.split("/")[0] if "/" in s.rfilename else "(gốc)"] += (s.size or 0) / 1e9
print(f"https://huggingface.co/{HF_REPO}  ·  công khai: {not info.private}")
for k, v in sorted(size.items()):
    print(f"  {k:36} {v:7.2f} GB")'''


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


if __name__ == "__main__":
    code = [SETUP, CHECK, RUN, SUMMARY]
    for src in code:
        ast.parse(src)   # notebook sinh ra phải là Python hợp lệ
    nb = {"cells": [cell("markdown", INTRO)] + [cell("code", c) for c in code],
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(OUT.relative_to(HERE.parents[1]))
