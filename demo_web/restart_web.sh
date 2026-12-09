#!/usr/bin/env bash
# Chỉ bật lại web (vLLM Gemma giữ nguyên) — dùng sau khi sửa demo_web/*.py. Log: /content/demo_web.log
cd "$(dirname "$0")/.."
export HF_HOME=/content/hf_cache PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=${HF_TOKEN:-$(cat ~/.secrets/HF_TOKEN 2>/dev/null || true)}
pkill -f "uvicorn demo_web.server" || true; sleep 2
setsid nohup /venv/main/bin/python -m uvicorn demo_web.server:app --host 127.0.0.1 --port 7860 > /content/demo_web.log 2>&1 < /dev/null &
echo "[demo] web đang nạp lại (3 mô hình đọc từng ô + JEV mất ~3-4 phút): http://localhost:7860"
