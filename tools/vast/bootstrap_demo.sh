#!/usr/bin/env bash
# Dựng web demo trên máy vast.ai TRỐNG bằng một lệnh (cwd = gốc repo, thường /content/KLTN):
#     bash tools/vast/bootstrap_demo.sh            log: /content/bootstrap.log (chạy nền: setsid nohup bash ... &)
# Cần ~/.secrets/HF_TOKEN (đọc) và ~/.secrets/KLTN_FOLDER_ID (thư mục KLTN công khai trên Drive, chỉ để lấy dữ liệu demo).
# Có thêm ~/.secrets/HF_TOKEN_WRITE thì mô hình nào CHƯA có trên HF sẽ được gộp + đẩy lên sau khi demo đã chạy.
#
#  1. thư viện (vllm, peft, fastapi, gdown)       3. dữ liệu demo từ Drive (run1453 / ft_data / infer_extra.zip)
#  2. mô hình phụ (U-Net, phân loại phiếu) từ HF  4. adapter từ Drive CHỈ cho mô hình chưa có bản gộp trên HF
#  5. demo_web/start_vast.sh (Gemma gộp sẵn từ HF hoặc tự gộp, vLLM, web)   6. đẩy phần còn thiếu lên HF (nếu có token ghi)
# Chạy lại an toàn: bước nào đã xong thì bỏ qua.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/venv/main/bin/python
export HF_HOME=/content/hf_cache HF_XET_HIGH_PERFORMANCE=1 PYTHONUTF8=1
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.secrets/HF_TOKEN 2>/dev/null || true)}
export DEMO_HF_REPO=${DEMO_HF_REPO-unclelake/HTR}
FID=${KLTN_FOLDER_ID:-$(cat ~/.secrets/KLTN_FOLDER_ID 2>/dev/null || true)}
D=/content/drive/MyDrive/KLTN          # chỗ demo_web/server.py tìm adapter (DEMO_BENCH, DEMO_JEV) như lúc dùng Drive
TAG=r16a32_lr1e-4_e2_lang
log() { echo "$(date '+%F %T') $*"; }
mkdir -p "$D/data" /content

log "1. thư viện"
$PY -c "import vllm, peft, fastapi, uvicorn, multipart, gdown" 2>/dev/null \
  || /venv/main/bin/pip install -q -r requirements.txt vllm peft fastapi uvicorn python-multipart gdown

log "2. mô hình phụ từ HF ($DEMO_HF_REPO/aux-models)"
if [ -n "$DEMO_HF_REPO" ] && /venv/main/bin/hf download "$DEMO_HF_REPO" --include "aux-models/*" --local-dir /content/htr_hf --quiet; then
  cp -n /content/htr_hf/aux-models/*.pt /content/htr_hf/aux-models/*.npz models/ 2>/dev/null || true
  cp /content/htr_hf/aux-models/strike_seg_unet_v4_*.json models/
fi
ls models/strike_seg_unet_v4_ens.json models/strike_seg_unet_r18.pt >/dev/null || log "CẢNH BÁO: thiếu U-Net trong models/"

log "3. dữ liệu demo từ Drive"
[ -n "$FID" ] || { log "thiếu KLTN_FOLDER_ID: echo <id> > ~/.secrets/KLTN_FOLDER_ID"; exit 1; }
for z in run1453 ft_data infer_extra; do
  $PY tools/vast/drive_public.py file "$FID" "data/$z.zip" "$D/data/$z.zip"
  unzip -q -n "$D/data/$z.zip" -d .
done

log "4. adapter từ Drive cho mô hình chưa có bản gộp trên HF"
MISSING=$($PY - <<'EOF'
import os
from huggingface_hub import HfApi
repo = os.environ.get("DEMO_HF_REPO", "")
sub = {"gemma": "gemma-4-31b-it-lora-merged", "qwen3_vl_8b": "qwen3-vl-8b-lora-merged", "ocria_1": "ocria-1-lora-merged",
       "lightonocr_3_1b_hr": "lightonocr-3-1b-hr-lora-merged", "jev": "jev-2b-lora-merged"}
files = set(HfApi().list_repo_files(repo)) if repo else set()
print(" ".join(m for m, s in sub.items() if f"{s}/README.md" not in files
               and not (m == "jev" and "jev-2b-lora-adapter/README.md" in files)))
EOF
)
log "   chưa có trên HF: ${MISSING:-không}"
for m in $MISSING; do
  case $m in
    gemma) src=ft_lora/$TAG/adapter ;;
    jev)   src=ft_lora/jev_vi_htr_v2 ;;
    *)     src=ocr_bench/kaggle_ocr_v1/$m/lora_train/adapter ;;
  esac
  $PY tools/vast/drive_public.py get "$FID" "$src" "$D/$src"
done

log "5. bật demo"
bash demo_web/start_vast.sh

if [ -n "$MISSING" ] && [ -s ~/.secrets/HF_TOKEN_WRITE ]; then
  log "6. gộp + đẩy lên HF phần còn thiếu (nền, log /content/hf_release.log)"
  HF_TOKEN_WRITE=$(cat ~/.secrets/HF_TOKEN_WRITE) setsid nohup $PY -X utf8 -m tools.hf_release --kltn "$D" \
    --repo "$DEMO_HF_REPO" --models "$(echo $MISSING | tr ' ' ',')" --gemma-merged "/content/merged_gemma_$TAG" \
    > /content/hf_release.log 2>&1 < /dev/null &
fi
log "XONG: web http://localhost:7860 (qua đường hầm SSH), log web /content/demo_web.log"
