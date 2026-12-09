#!/usr/bin/env bash
# Dừng web + vLLM rồi bật lại toàn bộ demo qua start_vast.sh (chạy nền). Log: /content/start_demo.log
cd "$(dirname "$0")/.."
pkill -f "^bash demo_web/start_vast.sh" || true
pkill -f "vllm serve /content/merged" || true
pkill -f "uvicorn demo_web.server" || true
sleep 5
setsid nohup bash demo_web/start_vast.sh > /content/start_demo.log 2>&1 < /dev/null &
echo "[demo] đang khởi động lại, theo dõi: tail -f /content/start_demo.log"
