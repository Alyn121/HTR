"""Baseline đúng nghĩa cho khóa luận: gọi thẳng mô hình gốc, KHÔNG qua bước xử lý nào.

Mỗi trang: một ảnh nguyên trang + một câu lệnh ngắn → lấy nguyên văn bản trả về làm dự đoán.
Không tách ô, không ảnh phóng to, không mô hình phụ, không gợi ý, không gọi lại, không hậu xử lý.

    python -X utf8 scripts/run_baseline_raw.py --openai-base http://localhost:8000/v1 --model gemma-4-31b-it \
        --splits test,dev --out results_baseline_raw/gemma-4-31b-it --workers 32

Ghi <out>/predictions.jsonl (1 dòng/trang, cùng định dạng scripts/score_run1453.py đọc). Chạy lại = chạy tiếp:
trang đã OK được bỏ qua, trang lỗi được thử lại.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIRS = [ROOT / "data/baigiai_2026_10_26_run1453/images/test", ROOT / "data/baigiai/images/test"]
PROMPT = ("Chép lại toàn bộ phần viết tay trên phiếu bài làm trong ảnh. "
          "Mỗi câu bắt đầu bằng \"Câu <số>: \". Công thức toán viết bằng LaTeX đặt trong $...$. "
          "Chỉ xuất nội dung đã chép, không giải thích.")


def find_image(sid: str) -> Path | None:
    for d in IMAGE_DIRS:
        p = d / f"{sid}.png"
        if p.exists():
            return p
    return None


def call(base: str, model: str, image: Path, max_tokens: int, timeout: int) -> dict:
    b64 = base64.b64encode(image.read_bytes()).decode()
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": PROMPT}]}]}
    req = urllib.request.Request(f"{base.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    ch, usage = out["choices"][0], out.get("usage") or {}
    return {"text": ch["message"]["content"] or "", "finish_reason": ch.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
            "latency_ms": round((time.time() - t) * 1000, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--openai-base", required=True)
    ap.add_argument("--model", required=True, help="tên model mà vLLM phục vụ (--served-model-name)")
    ap.add_argument("--splits", default="test,dev", help="tập trong data/gt_v3/splits.json, hoặc 'all'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N trang đầu (chạy thử)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--image-dir", help="đọc ảnh <sample_id>.png từ thư mục này (vd data/case_suite/<tình huống>/images/test)")
    ap.add_argument("--ids", help="file danh sách sample_id (thay cho --splits)")
    a = ap.parse_args(argv)
    if a.image_dir:
        IMAGE_DIRS[:] = [ROOT / a.image_dir]

    ids = json.loads((ROOT / "data/gt_v3/splits.json").read_text(encoding="utf-8"))["ids"]
    names = list(ids) if a.splits == "all" else a.splits.split(",")
    sids = (sorted(set((ROOT / a.ids).read_text(encoding="utf-8").split())) if a.ids
            else sorted({s for n in names for s in ids[n]}))
    if a.limit:
        sids = sids[:a.limit]
    out = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    done = set()
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add(r["sample_id"])
    todo = [s for s in sids if s not in done]
    (out / "run_config.json").write_text(json.dumps({"model": a.model, "prompt": PROMPT, "splits": names,
                                                     "pages": len(sids), "max_tokens": a.max_tokens,
                                                     "temperature": 0}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(f"{len(sids)} trang ({','.join(names)}), đã xong {len(done)}, còn {len(todo)}", flush=True)

    lock = threading.Lock()
    stats = {"ok": 0, "err": 0}

    def one(sid: str) -> None:
        img = find_image(sid)
        rec = {"sample_id": sid, "model_name": a.model, "variant": "baseline-raw", "mode_used": "full_page"}
        if img is None:
            rec.update(error="không tìm thấy ảnh")
        else:
            for attempt in range(a.retries + 1):
                try:
                    r = call(a.openai_base, a.model, img, a.max_tokens, a.timeout)
                    rec.update(prediction=r["text"], raw_prediction=r["text"], error=None,
                               finish_reason=r["finish_reason"], prompt_tokens=r["prompt_tokens"],
                               output_tokens=r["output_tokens"], latency_ms=r["latency_ms"], attempts=attempt + 1)
                    break
                except Exception as e:  # lỗi mạng/máy chủ: thử lại, hết lượt thì ghi lỗi để lần sau chạy tiếp
                    rec.update(error=f"{type(e).__name__}: {e}", attempts=attempt + 1)
                    time.sleep(5)
        with lock:
            with pred_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["err" if rec.get("error") else "ok"] += 1
            n = stats["ok"] + stats["err"]
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} · OK {stats['ok']} · lỗi {stats['err']}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print(f"Xong: OK {stats['ok']}, lỗi {stats['err']} → {pred_path}", flush=True)
    return 1 if stats["err"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
