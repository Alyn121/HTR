#!/usr/bin/env python
"""
Liệt kê model khả dụng với API key trong .env + kiểm tra key có gọi được không.

    python check_models.py            # liệt kê model hỗ trợ generateContent
    python check_models.py --all-keys # kiểm tra từng key trong .env

Chạy cái này TRƯỚC khi sửa `models:` trong config.yaml — tên model không tồn tại sẽ
trả 404 NOT_FOUND cho từng ảnh, rất tốn thời gian mới phát hiện.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def get_keys() -> list[tuple[str, str]]:
    load_dotenv(Path(__file__).parent / ".env")
    keys = [
        (k, v.strip()) for k, v in os.environ.items()
        if k.startswith("GEMINI_API_KEY") and v.strip() and v.strip() != "your_key_here"
    ]
    return sorted(keys, key=lambda kv: (len(kv[0]), kv[0]))


def list_models(api_key: str) -> list[dict]:
    url = f"{API_BASE}/models?key={api_key}&pageSize=200"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read()).get("models", [])


def probe_generate(api_key: str, model: str = "gemini-3.5-flash-lite") -> Optional[str]:
    """
    Gửi 1 request sinh nội dung cực nhỏ (prompt 2 từ) để kiểm tra key có thực sự
    gọi được API hay không. Trả None nếu OK, ngược lại trả mô tả lỗi ngắn.
    """
    body = json.dumps(
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    ).encode()
    req = urllib.request.Request(
        f"{API_BASE}/models/{model}:generateContent?key={api_key}",
        data=body, headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
        return None
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read()).get("error", {})
            return f"{e.code} {err.get('status')} — {err.get('message', '')[:70]}"
        except Exception:
            return f"HTTP {e.code}"
    except OSError as e:
        return f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-keys", action="store_true", help="Kiểm tra từng key trong .env")
    args = ap.parse_args()

    keys = get_keys()
    if not keys:
        print("✗ Không tìm thấy GEMINI_API_KEY_* nào trong .env")
        return 1
    print(f"Tìm thấy {len(keys)} key trong .env\n")

    if args.all_keys:
        # Phải probe generateContent, KHÔNG chỉ models.list: project bị từ chối vẫn đọc
        # được metadata (200 OK) nhưng trả 403 PERMISSION_DENIED khi sinh nội dung.
        # Đã gặp thật: 2/12 key list model bình thường nhưng bị chặn ở CẢ 4 model.
        bad = 0
        for name, key in keys:
            try:
                n = len(list_models(key))
            except urllib.error.HTTPError as e:
                print(f"  ✗ {name:20s} models.list -> HTTP {e.code}")
                bad += 1
                continue

            err = probe_generate(key)
            if err is None:
                print(f"  ✓ {name:20s} {n} model · generateContent OK")
            else:
                bad += 1
                print(f"  ✗ {name:20s} {n} model · generateContent {err}")

        print(f"\n{len(keys) - bad}/{len(keys)} key dùng được.")
        if bad:
            print("Key ✗ thường là project bị từ chối truy cập — kiểm tra project đó "
                  "trong Google AI Studio / Cloud Console.")
        return 0

    models = list_models(keys[0][1])
    usable = [
        m for m in models
        if "generateContent" in m.get("supportedGenerationMethods", [])
        and "gemini" in m["name"]
        and not any(x in m["name"] for x in ("-tts", "-image", "robotics", "computer-use"))
    ]
    print(f"{len(usable)} model hỗ trợ generateContent (đã bỏ tts/image/robotics):\n")
    for m in usable:
        print(f"  {m['name'].split('/')[-1]:38s} in={m.get('inputTokenLimit')} "
              f"out={m.get('outputTokenLimit')}")
    print("\nCopy tên vào `models:` trong config.yaml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
