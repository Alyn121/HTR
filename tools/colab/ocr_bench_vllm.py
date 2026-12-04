"""Suy luận một split bằng vLLM (offline, continuous batching) cho tools/colab/ocr_bench.py — chạy trong tiến trình con
để GPU được trả sạch sau mỗi lượt. Đầu vào/ra cùng định dạng run_split: rows.jsonl {sid, idx, image, prompt} →
<out>/cells.jsonl {key, sid, idx, raw, text, error}; chạy tiếp từ chỗ dở.

python -m tools.colab.ocr_bench_vllm --model <hf id | thư mục đã gộp adapter> --rows rows.jsonl --out <dir> --root <ROOT>
    [--system "..."] [--trust] [--gpu-util 0.92]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.colab.ocr_bench import cap_pixels, chat, clean, read_jsonl

CHUNK = 256    # = max_num_seqs mặc định của vLLM: vẫn đầy lô, mà ghi đĩa + báo tiến độ dày hơn (mất ít khi bị ngắt)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--system", default=None)
    ap.add_argument("--trust", action="store_true")
    ap.add_argument("--gpu-util", type=float, default=0.92)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--max-px", type=int, default=None, help="trần diện tích ảnh lúc train (ft_config.json): ảnh lớn hơn "
                                                             "được thu nhỏ như run_split (HF)")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(out / "cells.jsonl") if not r.get("error")}
    todo = [r for r in read_jsonl(a.rows) if f"{r['sid']}#{r['idx']}" not in done]
    print(f"{out}: {len(done)} xong, còn {len(todo)}", flush=True)
    print(f"PROGRESS 0 {len(todo)}", flush=True)
    if not todo:
        return 0
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=a.trust)
    llm = LLM(model=a.model, trust_remote_code=a.trust, dtype="bfloat16", gpu_memory_utilization=a.gpu_util,
              max_model_len=16384, limit_mm_per_prompt={"image": 1}, enable_prefix_caching=True)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, repetition_penalty=1.05)
    with (out / "cells.jsonl").open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), CHUNK):
            chunk = todo[i:i + CHUNK]
            reqs = [{"prompt": chat(proc, r["prompt"], a.system),
                     "multi_modal_data": {"image": cap_pixels(Image.open(f"{a.root}/{r['image']}").convert("RGB"),
                                                              a.max_px)}} for r in chunk]
            try:
                outs = [o.outputs[0].text for o in llm.generate(reqs, sp, use_tqdm=False)]
                errs = [None] * len(chunk)
            except Exception as exc:     # một chunk lỗi: ghi lỗi, các chunk sau vẫn chạy
                outs, errs = [""] * len(chunk), [f"{type(exc).__name__}: {exc}"[:300]] * len(chunk)
            for r, raw, err in zip(chunk, outs, errs):
                f.write(json.dumps({"key": f"{r['sid']}#{r['idx']}", "sid": r["sid"], "idx": r["idx"], "raw": raw,
                                    "text": clean(raw), "error": err}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"PROGRESS {i + len(chunk)} {len(todo)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
