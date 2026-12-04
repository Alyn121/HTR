"""Tiến trình con của notebook Kaggle (tools/kaggle/ocr_bench_<model>.ipynb). Notebook không chạm CUDA, để dùng được
mọi GPU: suy luận = mỗi GPU một tiến trình đọc một mảnh mẫu; train = torchrun (DDP, mỗi GPU một bản mô hình).

python -m tools.kaggle.bench_worker infer --model M --phase zeroshot|lora [--adapter A] --out OUT --shard K --nshard N
python -m torch.distributed.run --nproc_per_node 2 -m tools.kaggle.bench_worker train --model M --out FT_DIR
Cả hai nhận --deadline (time.time()): quá hạn thì dừng gọn, phần còn lại chạy tiếp ở phiên sau.
Mã thoát: 0 = xong hoặc dừng vì hết giờ (notebook tự kiểm tra cái gì còn thiếu); 3 = nạp mô hình lỗi;
5 = logits NaN/inf (tràn số fp16); khác = lỗi khác.
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Bộ nhớ GPU bị phân mảnh trên T4 (lượt OOM 28/11: 2,85 GB giữ mà không dùng được) → cho allocator mở rộng đoạn.
# Phải đặt trước khi torch khởi tạo CUDA (ocr_bench chỉ import torch bên trong hàm).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from tools.colab import ocr_bench as ob  # noqa: E402


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def infer(a) -> int:
    spec = dict(ob.MODELS[a.model])
    zs = a.phase == "zeroshot"
    prompt_of = (lambda r: spec["zs_prompt"] if spec.get("zs_prompt") is not None else r["prompt"]) if zs else (lambda r: r["prompt"])
    if a.context:   # bối cảnh đề đặt trước câu nhắc của từng ô: full = câu nhắc v2 của pipeline; kyhieu = chỉ bảng ký hiệu
        import yaml
        from scripts.run_pipeline_v5 import context_block_kyhieu, context_block_v2
        block = context_block_kyhieu if a.context_mode == "kyhieu" else context_block_v2
        ctx = yaml.safe_load((ROOT / a.context).read_text(encoding="utf-8")) or {}
        base_of = prompt_of
        prompt_of = lambda r: block(ctx.get("/".join(r["sid"].split("_")[:2]))) + base_of(r)
    pages = ob.load_pages(ROOT)
    eval_rows = lambda split: ob.eval_rows(ROOT, split, pages, src=a.eval_src)
    # trần diện tích ảnh lúc train (ft_config.json của adapter): suy luận sau LoRA đọc ảnh ở cùng độ phân giải
    cfg = Path(a.adapter or "", "ft_config.json")
    max_px = json.loads(cfg.read_text(encoding="utf-8")).get("max_pixels") if a.adapter and cfg.is_file() else None
    if max_px:
        log(f"ảnh > {max_px / 1e6:.1f} MP được thu nhỏ như lúc train")
    system = spec.get("zs_system") if zs else None
    if a.engine == "vllm":   # nhanh hơn nhiều (xếp lô liên tục); lỗi / chưa xong thì HF đọc tiếp phần còn lại
        model_path = ob.merge_adapter(spec, a.adapter, a.merged_dir) if a.adapter else spec["id"]
        ok = True
        for split in a.splits.split(","):
            rows = eval_rows(split)[0][a.shard::a.nshard]
            shard_dir = f"{a.out}/{split}/shard{a.shard}"
            ok = ob.run_split_vllm(model_path, spec, rows, shard_dir, str(ROOT), prompt_of,
                                   system, log=log, max_px=max_px, gpu_util=a.gpu_frac or 0.9)
            if not ok:
                break
            Path(shard_dir, "engine.txt").write_text("vllm", encoding="utf-8")   # notebook kiểm vLLM chạy thật
        if ok:
            return 0
        log("vLLM chưa đọc xong → HF đọc phần còn lại")
    if a.gpu_frac:   # chạy cạnh lượt train trên cùng GPU: OOM ở tiến trình này (tự chia đôi lô) thay vì làm hỏng lượt train
        import torch
        torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
    try:
        model, proc = ob.load(spec, a.adapter)
    except Exception:
        log(f"NẠP LỖI\n{traceback.format_exc()}")
        return 3
    first = eval_rows(a.splits.split(",")[0])[0][a.shard]
    if not ob.logits_finite(model, proc, str(ROOT / first["image"]), prompt_of(first), system):
        log(f"logits NaN/inf ở mẫu {first['sid']}#{first['idx']} ({next(model.parameters()).dtype}): tràn số → "
            "đổi t4_dtype sang float32 trong ocr_bench.MODELS hoặc dùng GPU có bf16")
        return 5
    log(f"kiểm tra số học: logits hữu hạn ({next(model.parameters()).dtype})")
    batch = spec["batch"]
    import torch
    if ob.native_bf16() and torch.cuda.get_device_properties(0).total_memory * (a.gpu_frac or 1) > 70 * 2**30:
        batch *= 2   # A100/H100 80 GB: lô sinh khởi đầu gấp đôi (OOM thì run_split tự chia đôi)
    for split in a.splits.split(","):
        rows = eval_rows(split)[0][a.shard::a.nshard]
        batch = ob.run_split(model, proc, rows, f"{a.out}/{split}/shard{a.shard}", str(ROOT), prompt_of,
                             spec.get("zs_system") if zs else None, batch=batch, log=log, deadline=a.deadline,
                             max_px=max_px)
        Path(f"{a.out}/{split}/shard{a.shard}", "engine.txt").write_text("hf", encoding="utf-8")
        if a.deadline and time.time() > a.deadline:
            break
    return 0


def train(a) -> int:
    spec = dict(ob.MODELS[a.model])
    # DDP qua NCCL hỏng trên 2 T4 của Kaggle (torch 2.11/CUDA 13: "ncclUnhandledCudaError" ngay lần all_reduce đầu)
    # → train 1 GPU. Notebook cũ vẫn gọi torchrun 2 tiến trình: tiến trình phụ thoát, tiến trình chính bỏ biến DDP.
    # Phải làm trước khi torch khởi tạo CUDA (ocr_bench chỉ import torch bên trong hàm).
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        if int(os.environ.get("LOCAL_RANK", 0)) != 0:
            return 0
        for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE",
                  "GROUP_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID"):
            os.environ.pop(k, None)
    if not spec.get("t4_multi_gpu"):   # 1 GPU: Trainer thấy 2 GPU sẽ tự bật DataParallel
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    rows = ob.train_rows(ROOT, a.synth, a.ext, a.n_ext)
    dev = [r for r in ob.eval_rows(ROOT, "dev", ob.load_pages(ROOT), src="ft_v8")[0] if r["idx"] >= 0]
    dev_loss = random.Random(0).sample(dev, 300)   # loss dev để chọn checkpoint (cùng bản notebook Colab)
    log(f"train: {len(rows)} mẫu, dev loss: {len(dev_loss)} mẫu")
    ob.train_lora(spec, rows, dev_loss, a.out, str(ROOT), epochs=a.epochs, r=a.r, alpha=a.alpha, log=log,
                  deadline=a.deadline)
    return 0   # hết giờ: chưa có adapter/ft_config.json, notebook nhận ra và để phiên sau học tiếp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--phase", required=True, choices=["zeroshot", "lora"])
    p.add_argument("--adapter", default=None)
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--context", default=None, help="file bối cảnh đề (vd data/task_context_v1.yaml) → câu nhắc v2")
    p.add_argument("--context-mode", choices=["full", "kyhieu"], default="full",
                   help="full = câu nhắc bối cảnh v2 đầy đủ; kyhieu = chỉ bảng ký hiệu của đề")
    p.add_argument("--eval-src", default=ob.EVAL_SRC, help="thư mục data/<src> chứa ảnh ô đánh giá (export_v8_final_inputs)")
    p.add_argument("--engine", choices=["hf", "vllm"], default="hf",
                   help="vllm: gộp adapter rồi đọc bằng vLLM (lỗi thì tự quay về HF cho phần còn lại)")
    p.add_argument("--merged-dir", default="/content/merged_pc/model", help="nơi lưu trọng số đã gộp adapter cho vLLM")
    p.add_argument("--gpu-frac", type=float, default=None,
                   help="tỉ lệ VRAM được dùng (chạy cạnh lượt train): vLLM gpu_memory_utilization / giới hạn bộ nhớ HF")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--r", type=int, default=16)
    t.add_argument("--alpha", type=int, default=32)
    t.add_argument("--synth", type=int, default=1)
    t.add_argument("--ext", type=int, default=1)
    t.add_argument("--n-ext", type=int, default=1000)
    for q in (p, t):
        q.add_argument("--model", required=True, choices=sorted(ob.MODELS))
        q.add_argument("--out", required=True)
        q.add_argument("--deadline", type=float, default=None)
    a = ap.parse_args(argv)
    return infer(a) if a.cmd == "infer" else train(a)


if __name__ == "__main__":
    sys.exit(main())
