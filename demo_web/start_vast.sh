#!/usr/bin/env bash
# Bật web demo trên máy GPU (vast): vLLM Gemma 4 31B + LoRA cấu hình cuối (gộp sẵn, fp8, 60% VRAM) rồi web ở cổng 7860.
# 0,5 không đủ: trọng số fp8 31,5 GB + chạy thử lô 32k token ăn hết, KV cache âm (lượt 09/12).
# Phần VRAM còn lại cho 3 mô hình đọc từng ô (web tự nạp, gộp LoRA). Xem trên máy bạn:
#   ssh -p <cổng> -i ~/.ssh/<khóa_vast> root@<ip> -L 7860:localhost:7860   rồi mở http://localhost:7860
# Chạy lại an toàn: bước nào đã xong (đã gộp, vLLM đang chạy) thì bỏ qua.  Dừng: pkill -f "vllm serve"; pkill -f demo_web
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/venv/main/bin/python
TAG=${TAG:-r16a32_lr1e-4_e2_lang}
MERGED=/content/merged_gemma_$TAG               # cùng chỗ notebook a100_all gộp, có rồi thì dùng lại
ADAPTER=/content/drive/MyDrive/KLTN/ft_lora/$TAG/adapter
export HF_HOME=/content/hf_cache PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.secrets/HF_TOKEN 2>/dev/null || true)}
# Bản đã gộp sẵn trên Hugging Face (repo công khai, mỗi mô hình một thư mục): tải ~62 GB thay vì tải gốc + gộp. "" = tắt.
export DEMO_HF_REPO=${DEMO_HF_REPO-unclelake/HTR}
HF_SUB=gemma-4-31b-it-lora-merged

if [ ! -f "$MERGED/config.json" ] && [ -n "$DEMO_HF_REPO" ]; then
  echo "[demo] tải Gemma đã gộp sẵn từ $DEMO_HF_REPO/$HF_SUB"
  if HF_XET_HIGH_PERFORMANCE=1 /venv/main/bin/hf download "$DEMO_HF_REPO" --include "$HF_SUB/*" --local-dir /content/htr_hf --quiet \
      && [ -f "/content/htr_hf/$HF_SUB/config.json" ]; then
    ln -sfn "/content/htr_hf/$HF_SUB" "$MERGED"
  else
    echo "[demo] chưa tải được từ HF → gộp từ adapter như cũ"
  fi
fi

if [ ! -f "$MERGED/config.json" ]; then
  [ -f "$ADAPTER/adapter_config.json" ] || { echo "thiếu adapter $ADAPTER"; exit 1; }
  [ -n "$HF_TOKEN" ] || { echo "thiếu HF_TOKEN: echo hf_xxx > ~/.secrets/HF_TOKEN"; exit 1; }
  echo "[demo] gộp LoRA vào Gemma 4 31B (tải ~62 GB lần đầu, ~15-30 phút)"
  $PY - <<EOF
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
b = AutoModelForImageTextToText.from_pretrained("google/gemma-4-31B-it", torch_dtype=torch.bfloat16, device_map="cuda")
m = PeftModel.from_pretrained(b, "$ADAPTER").merge_and_unload()
m.save_pretrained("$MERGED", safe_serialization=True, max_shard_size="5GB")
AutoProcessor.from_pretrained("google/gemma-4-31B-it").save_pretrained("$MERGED")
EOF
  # bản gốc bf16 không cần nữa, trả ~62 GB: xóa qua huggingface_hub (rm thư mục models--* bỏ sót hub/blobs dùng chung)
  $PY -c "from huggingface_hub import scan_cache_dir as s; c = s(); c.delete_revisions(*[r.commit_hash for p in c.repos if p.repo_id == 'google/gemma-4-31B-it' for r in p.revisions]).execute()"
fi

if ! curl -sf localhost:8000/health >/dev/null; then
  echo "[demo] bật vLLM Gemma (log /content/vllm_demo.log)"
  nohup /venv/main/bin/vllm serve "$MERGED" --served-model-name "gemma-4-31b-it-$TAG" --port 8000 \
    --gpu-memory-utilization "${GEMMA_UTIL:-0.72}" --enable-prefix-caching --limit-mm-per-prompt '{"image": 7}' \
    --max-model-len 16384 --max-num-seqs 8 --max-num-batched-tokens 16384 --enable-chunked-prefill \
    --mm-processor-kwargs '{"max_soft_tokens": 1120}' --quantization fp8 > /content/vllm_demo.log 2>&1 < /dev/null &
  for i in $(seq 120); do curl -sf localhost:8000/health >/dev/null && break; sleep 10; done
  curl -sf localhost:8000/health >/dev/null || { echo "vLLM chưa lên, xem /content/vllm_demo.log"; tail -20 /content/vllm_demo.log; exit 1; }
fi

pkill -f "uvicorn demo_web.server" || true
echo "[demo] bật web (log /content/demo_web.log): http://localhost:7860 qua đường hầm SSH"
nohup $PY -m uvicorn demo_web.server:app --host 127.0.0.1 --port 7860 > /content/demo_web.log 2>&1 < /dev/null &
