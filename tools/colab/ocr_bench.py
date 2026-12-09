"""So sánh các mô hình OCR được gợi ý trên r/LocalLLaMA ("Recommended models for OCR?") với bài toán phiếu bài giải:
zero-shot rồi LoRA trên cùng dữ liệu train v8, chấm trên dev/test như Gemma 4 (tools/colab/ocr_models_bench.ipynb (còn trong lịch sử git)).

Giao thức (giống nhau cho mọi mô hình, để so công bằng giữa các mô hình nhỏ):
- Đơn vị đọc = MỘT ô cắt (data/ft_v8/work/blocks, cùng bộ cắt của phương pháp đề xuất) → mô hình chỉ chép nội dung ô.
  Mô hình 1–5B không đọc tốt nhiều ảnh trong một lượt như Gemma 31B, nên không dùng cách "trang + mọi ô" của v8.
- Trang được ghép lại thành "Câu <số>: <nội dung>" theo SỐ CÂU CỦA NHÃN → không chấm việc đọc số câu (Gemma phải tự đọc:
  lợi thế nhỏ cho các mô hình ở đây, ghi rõ khi báo cáo). Trang không ghép được ô với nhãn (tiles, lệch số ô) → đọc nguyên trang.
- Zero-shot dùng câu lệnh GỐC của từng mô hình (mô hình OCR chuyên dụng được huấn luyện với câu lệnh cố định), rồi làm
  sạch đầu ra về quy ước nhãn (clean). Sau LoRA mọi mô hình dùng chung CELL_PROMPT.
- Đầu ra: <out>/<model>/<phase>/<split>/{cells.jsonl, predictions.jsonl}; predictions.jsonl chấm bằng
  scripts/score_run1453.py --run <tên>=<thư mục> như các lượt Gemma.

Phần không cần GPU (tách ô, làm sạch, ghép trang) kiểm thử ở tests/test_ocr_bench.py.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

CELL_PROMPT = ("Ảnh là MỘT ô bài làm viết tay của học sinh (tiếng Việt, có thể có công thức toán). Chép NGUYÊN VĂN phần "
               "viết tay, giữ xuống dòng; không sửa lỗi, không giải bài, không chép nhãn in sẵn \"Câu ...\". Công thức "
               "đặt trong $...$ (LaTeX). Chữ bị gạch xóa bọc trong <del>...</del>. Ô không có chữ viết tay: [BLANK].")
PAGE_PROMPT = ("Ảnh là một trang phiếu bài làm viết tay (tiếng Việt, có công thức). Chép NGUYÊN VĂN phần viết tay theo "
               "từng câu, mỗi câu bắt đầu bằng \"Câu <số>: \"; không sửa lỗi, không giải bài. Công thức đặt trong $...$. "
               "Chữ bị gạch xóa bọc trong <del>...</del>. Câu bỏ trống: [BLANK].")
# Rút gọn câu lệnh hệ thống gốc của OCRia-1 (model card): giữ các quy ước liên quan tới chép tay, công thức, gạch xoá.
OCRIA_SYSTEM = ("Transcribe this Page in markdown, be as accurate as possible in your transcription, do not "
                "describe/summarize.\n- Use ~~ text ~~ for strikethrough text. Only use this for text that is visually "
                "stricken through.\n- Use $...$ for inline equations and $$...$$ for display equations.\n"
                "- If the page contains handwriting or cursive text, rely solely on the screenshot to transcribe that "
                "content.\nOutput result between ```markdown and ```")

# Mô hình trong thread. Bỏ: factusight-9B (chỉ GGUF, chuyên hoá đơn), "3.6 MoE / 3.8 dense" (OP không nêu tên cụ thể),
# PaddleOCR-VL-1.6 và Chandra OCR 2 (theo yêu cầu; PaddleOCR-VL cũng yếu với chữ viết tay ở arXiv 2608.18586, 2611.29874).
# zs_prompt/zs_system: câu lệnh gốc cho zero-shot (None → CELL_PROMPT). note: điều chưa kiểm chứng được trên model card.
# GPU không có bf16 (Kaggle T4 16 GB): t4_dtype (mặc định float32; float16 cho mô hình >= 4B để vừa bộ nhớ, rủi ro tràn số),
# t4_multi_gpu = chia mô hình lên mọi GPU (T4 x2) vì trọng số fp16 đã ~16 GB.
MODELS = {
    "qwen35_0.8b": {"id": "Qwen/Qwen3.5-0.8B", "lr": 2e-4, "batch": 96, "train_bs": 32},
    "minicpm_ocr_1.0": {"id": "openbmb/MiniCPM-OCR-1.0", "zs_prompt": "Text Recognition:", "trust": True,
                        "lr": 2e-4, "batch": 96, "train_bs": 32,
                        "note": "model card không có mã transformers; thử AutoModel + trust_remote_code"},
    "oxr_1.0": {"id": "SoMarkAI/OXR-1.0", "trust": True, "lr": 1e-4, "batch": 48, "train_bs": 16, "ckpt": True,
                "note": "tác giả chỉ hướng dẫn chạy bằng plugin vLLM riêng (vllm 0.25.1, transformers 5.13.1); "
                        "nạp bằng transformers có thể lỗi → ghi lỗi và bỏ qua"},
    "ocria_1": {"id": "llamaindex/OCRia-1", "zs_prompt": "", "zs_system": OCRIA_SYSTEM, "lr": 1e-4, "batch": 48, "train_bs": 16, "ckpt": True,
                "t4_dtype": "float16"},
    # Ngoài thread, thêm theo tài liệu: Qwen3-VL-8B đứng đầu OmniHandwritingOCR (arXiv 2608.18586); LightOnOCR-3-1B là
    # nền của Escriba-OCR (arXiv 2611.29874, 2,06% CER chữ viết tay sau tinh chỉnh). Token 32 px / 28 px so với 48 px của Gemma 4.
    "qwen3_vl_8b": {"id": "Qwen/Qwen3-VL-8B-Instruct", "lr": 1e-4, "batch": 48, "train_bs": 16, "ckpt": True,
                    "t4_dtype": "float16", "t4_multi_gpu": True},
    # config.json ghi model_type mistral3 → lớp Auto chọn Mistral3 (chờ vision_tower.*) nên bỏ sót 222 trọng số phần nhìn
    # (checkpoint lưu vision_encoder.* / vision_projection.*). Model card: nạp bằng lớp LightOnOcr; phần ngôn ngữ lưu
    # language_model.model.* → đổi tên sang model.language_model.* (load() vẫn kiểm không thiếu trọng số nào).
    "lightonocr_3_1b": {"id": "lightonai/LightOnOCR-3-1B", "zs_prompt": "", "lr": 2e-4, "batch": 96, "train_bs": 32,
                        "cls": "LightOnOcrForConditionalGeneration", "proc_cls": "LightOnOcrProcessor",
                        "key_mapping": {r"^language_model\.model\.": "model.language_model.",
                                        r"^language_model\.lm_head\.": "lm_head."},
                        "note": "câu lệnh rỗng = chế độ chép chữ của model card; processor thu cạnh dài về ~1540 px"},
}
# Ô cắt v8 rộng ~2310 px (100% ô > 1540) → bản gốc thu mọi ô về 0,67, mất nét dấu (1 token ~42 px ảnh gốc, ~385 token/ô).
# Bản _hr giữ nguyên cỡ ô (cạnh dài <= 2352 = 84 × 28): ~820 token/ô, cột vị trí tới ~165 (gốc train <= 110; RoPE 2D của
# Pixtral tính trực tiếp từ vị trí nên không lỗi, LoRA phần nhìn học bù phần ngoại suy). Không cắt đôi ô: hỏng thứ tự dòng.
MODELS["lightonocr_3_1b_hr"] = {**MODELS["lightonocr_3_1b"], "max_edge": 2352, "batch": 48,
                                "note": "độ phân giải gốc của ô (cạnh dài <= 2352 thay vì 1540)"}

_HEADER = re.compile(r"^Câu (\S+?): ?", re.M)


def split_target(target: str) -> list[str]:
    """Nhãn trang "Câu 11: ...\\nCâu 12: ..." → nội dung từng câu (giữ xuống dòng bên trong câu)."""
    heads = list(_HEADER.finditer(target))
    return [target[a.end():(b.start() if b else len(target))].rstrip("\n") for a, b in zip(heads, heads[1:] + [None])]


def cell_rows(row: dict, page: dict | None = None) -> list[dict]:
    """Bản ghi ft_v8 (một trang) → mẫu từng ô {sid, idx, image, target, prompt}; [] nếu không ghép được ô với câu.

    idx = vị trí câu trong page["cau"] (hoặc trong nhãn khi không có page). Ghép được khi số ô = số câu, hoặc
    (có page) số ô = số câu trong khung — câu ngoài khung không có ô riêng thì để trống."""
    if row.get("mode") != "crops":
        return []
    crops, bodies = row["images"][1:], split_target(row["target"])
    if page is None:
        idxs = list(range(len(bodies)))
    else:
        cau = page["cau"]
        idxs = list(range(len(cau)))
        if len(crops) != len(cau):
            idxs = [i for i, c in enumerate(cau) if c.get("vung") != "ngoai_khung"]
    if len(crops) != len(idxs) or (page is None and len(crops) != len(bodies)):
        return []
    return [{"sid": row["id"], "idx": i, "image": img, "target": bodies[i] if i < len(bodies) else "",
             "prompt": CELL_PROMPT} for i, img in zip(idxs, crops)]


_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_TAG = re.compile(r"</?(?!del>)[a-zA-Z_][^>]*>")


def clean(text: str) -> str:
    """Đầu ra thô → quy ước nhãn: bỏ khối suy nghĩ, rào markdown, nhãn "Câu N:" in sẵn, thẻ HTML (trừ <del>);
    ~~x~~ → <del>x</del>; \\( \\) \\[ \\] $$ → $; [BLANK] → rỗng. Bỏ định dạng Markdown mà nhãn không bao giờ dùng
    (0 ô nhãn có ` ** # đầu dòng ![…]): tiêu đề `# **Câu 13**`, chỗ giữ ảnh `![signature]`, in đậm, code inline."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = _FENCE.sub("", t).strip()
    t = re.sub(r"~~\s*(.+?)\s*~~", r"<del>\1</del>", t, flags=re.S)
    t = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$\$", "$", t)
    t = _TAG.sub("", t)
    t = re.sub(r"!\[[^\]]*\](\([^)]*\))?", "", t)                       # chỗ giữ ảnh markdown
    t = re.sub(r"\.{5,}", "", t)   # đường chấm in sẵn trên phiếu (OCRia chép lại); nhãn dài nhất 4 dấu chấm liền
    t = re.sub(r"^[ \t]*#{1,6}[ \t]*", "", t, flags=re.M).replace("**", "").replace("`", "")
    t = re.sub(r"^\s*Câu\s*\d+\s*[:.]?\s*", "", t)
    t = t.replace("[BLANK]", "")
    return "\n".join(line.rstrip() for line in t.splitlines()).strip()


# Chặn vòng lặp (không nhìn nhãn): một đoạn >= 8 ký tự lặp liền >= 4 lần (cách nhau bởi khoảng trắng/dấu phẩy) → giữ một
# bản. Chọn trên dev: 0 ô nhãn dev/test tự khớp mẫu này; không mô hình nào kém đi (Qwen LoRA dev 12,87 → 8,69 CER ô).
_LOOP = re.compile(r"(.{8,}?)(?:[\s,;]*\1){3,}", re.S)


def collapse_loops(text: str) -> str:
    return _LOOP.sub(lambda m: m.group(1), text or "")


def assemble(page: dict, cell_text: dict[int, str]) -> str:
    """Ghép trang theo số câu của nhãn; câu không có ô đọc được → rỗng."""
    return "\n".join(f"Câu {c.get('so_cau') or '?'}: {cell_text.get(i, '')}".rstrip() for i, c in enumerate(page["cau"]))


def load_pages(root) -> dict:
    """Nhãn trang data/gt_v3/final/<id>.json → {id: trang}."""
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in Path(root, "data/gt_v3/final").glob("*.json")}


def load_split(root, name, src="ft_v8") -> list[dict]:
    rows = read_jsonl(Path(root, f"data/{src}/{name}.jsonl"))
    assert rows, f"không có data/{src}/{name}.jsonl"
    missing = [p for r in rows for p in r["images"] if not Path(root, p).exists()]
    assert not missing, f"{name}: thiếu {len(missing)} ảnh, vd {missing[:2]}"
    return rows


# Đầu vào khi CHẤM: ảnh ô đúng như cấu hình cuối của khóa luận (cứu trang, kéo dài ô cuối, che gạch U-Net —
# scripts/export_v8_final_inputs.py). Train vẫn dùng data/ft_v8 (ô Pass 1), cùng dữ liệu LoRA của Gemma.
EVAL_SRC = "v8_final_inputs"


def eval_rows(root, split, pages, src=EVAL_SRC) -> tuple[list[dict], list[str]]:
    """Mẫu từng ô của một split + mẫu đọc nguyên trang (idx -1) cho trang không ghép được ô; kèm danh sách id trang."""
    out, ids = [], []
    for r in load_split(root, split, src):
        ids.append(r["id"])
        out += cell_rows(r, pages[r["id"]]) or [
            {"sid": r["id"], "idx": -1, "image": r["images"][0], "target": r["target"], "prompt": PAGE_PROMPT}]
    return out, ids


def train_rows(root, use_synth=True, use_ext=True, n_ext=1000, seed=3407) -> list[dict]:
    """Ô của trang train (+ trang gạch tổng hợp) + n_ext công thức ngoài, xáo trộn tất định (cùng bản notebook Colab)."""
    import random
    rows = [c for s in ("train",) + (("synth",) if use_synth else ()) for r in load_split(root, s) for c in cell_rows(r)]
    if use_ext and Path(root, "data/ft_v8/ext.jsonl").is_file():
        ext = random.Random(seed).sample(load_split(root, "ext"), n_ext)
        rows += [{"sid": r["id"], "idx": 0, "image": r["images"][0], "target": r["target"], "prompt": r["prompt"]} for r in ext]
    random.Random(seed).shuffle(rows)
    return rows


def merge_cells(shard_dirs, out_dir) -> int:
    """Gộp cells.jsonl của các mảnh (mỗi GPU một mảnh) → <out_dir>/cells.jsonl: mỗi key một dòng, bản không lỗi
    cuối cùng thắng (mảnh có thể đã thử lại mẫu lỗi). Trả số key. `text` được tính lại từ `raw` bằng clean() hiện tại,
    để quy tắc làm sạch áp như nhau cho mọi lượt (kể cả lượt đã chạy trước khi clean() được mở rộng)."""
    best: dict[str, dict] = {}
    for d in shard_dirs:
        for r in read_jsonl(Path(d, "cells.jsonl")):
            if "raw" in r:
                r["text"] = clean(r["raw"])
            if not r.get("error") or r["key"] not in best or best[r["key"]].get("error"):
                best[r["key"]] = r
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with Path(out_dir, "cells.jsonl").open("w", encoding="utf-8") as f:
        for r in best.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(best)


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:      # dòng ghi dở khi runtime bị ngắt
            pass
    return out


# ---------------------------------------------------------------------------------------------- phần cần GPU (Colab)

def native_bf16() -> bool:
    """GPU Ampere trở lên (A100, L4...) có bf16/TF32 thật; T4/P100 thì không (torch vẫn báo bf16 'hỗ trợ' do giả lập)."""
    import torch
    return torch.cuda.get_device_capability()[0] >= 8


def load(spec: dict, adapter: str | None = None, device: str | None = None):
    """(model, processor) trên GPU: bf16 nếu GPU hỗ trợ thật; không thì spec["t4_dtype"] (mặc định fp32: fp16 thuần dễ
    tràn số với Qwen, mô hình ~1–2B fp32 vẫn vừa 16 GB), chia lên mọi GPU nếu t4_multi_gpu. Adapter LoRA được gộp vào."""
    import torch
    import transformers
    from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    bf16 = native_bf16()
    rank = os.environ.get("LOCAL_RANK")   # chạy dưới torchrun (DDP): mỗi tiến trình một bản trên GPU của nó
    kw = {"dtype": torch.bfloat16 if bf16 else getattr(torch, spec.get("t4_dtype", "float32")),
          "device_map": device or ({"": int(rank)} if rank is not None
                                   else "auto" if not bf16 and spec.get("t4_multi_gpu") else "cuda"),
          "trust_remote_code": spec.get("trust", False),
          "attn_implementation": "sdpa", **({"key_mapping": spec["key_mapping"]} if spec.get("key_mapping") else {})}
    if spec.get("cls"):   # lớp chỉ định trong model card (Auto chọn sai lớp theo config.json)
        model, info = getattr(transformers, spec["cls"]).from_pretrained(spec["id"], output_loading_info=True, **kw)
    else:
        try:
            model, info = AutoModelForImageTextToText.from_pretrained(spec["id"], output_loading_info=True, **kw)
        except (ValueError, KeyError):
            model, info = AutoModel.from_pretrained(spec["id"], output_loading_info=True, **kw)
    # transformers 5.22 nạp LightOnOCR với decoder ngẫu nhiên mà không báo lỗi (lệch tiền tố khoá, Escriba-OCR §6).
    # lm_head chỉ được thiếu khi dùng chung trọng số với embedding (LightOnOCR); Qwen3-VL có lm_head riêng.
    cfg = model.config
    tied = getattr(cfg, "tie_word_embeddings", False) or getattr(cfg.get_text_config(), "tie_word_embeddings", False)
    missing = [k for k in info.get("missing_keys", []) if not (tied and "lm_head" in k)]
    if missing:
        raise RuntimeError(f"{spec['id']}: {len(missing)} trọng số không nạp được (vd {missing[:3]}) → đổi bản transformers")
    proc = (getattr(transformers, spec["proc_cls"]).from_pretrained(spec["id"]) if spec.get("proc_cls")
            else AutoProcessor.from_pretrained(spec["id"], trust_remote_code=spec.get("trust", False)))
    if spec.get("max_edge"):   # nâng trần cạnh dài của processor (Pixtral chỉ thu nhỏ, không phóng to)
        proc.image_processor = type(proc.image_processor).from_pretrained(spec["id"], size={"longest_edge": spec["max_edge"]})
        assert proc.image_processor.size.longest_edge == spec["max_edge"], proc.image_processor.size
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), proc


def logits_finite(model, proc, image: str, prompt: str, system: str | None = None) -> bool:
    """Một lượt forward trên một mẫu: logits có NaN/inf không (fp16 trên T4 có thể tràn số → đầu ra rác cả lượt)."""
    import torch
    enc = _to_device(prepare(proc, [image], [prompt], system), model)
    with torch.inference_mode():
        return bool(torch.isfinite(model(**enc).logits[:, -1]).all())


def chat(proc, prompt: str, system: str | None = None) -> str:
    """Chuỗi đầu vào (đã kèm lượt trả lời mở) cho một ảnh + câu lệnh, theo chat template của chính mô hình."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
    content = [{"type": "image"}] + ([{"type": "text", "text": prompt}] if prompt else [])
    msgs.append({"role": "user", "content": content})
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def end_marker(proc) -> str:
    """Chuỗi template đặt sau câu trả lời (vd "<|im_end|>\\n") — để chuỗi train = chuỗi suy luận + đích + dấu kết thúc."""
    msgs = [{"role": "user", "content": [{"type": "text", "text": "X"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "QZQ"}]}]
    full = proc.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    tail = full[full.rindex("QZQ") + 3:]
    eos = getattr(proc.tokenizer, "eos_token", None) or ""
    return tail if tail.strip() else eos


def _to_device(enc, model):
    import torch
    return {k: (v.to(model.device, model.dtype) if torch.is_floating_point(v) else v.to(model.device))
            for k, v in enc.items() if hasattr(v, "to")}


def cap_pixels(im, max_px: int | None):
    """Thu nhỏ (giữ tỉ lệ) ảnh có diện tích > max_px; ảnh nhỏ hơn giữ nguyên. None = không giới hạn."""
    from PIL import Image
    w, h = im.size
    if not max_px or w * h <= max_px:
        return im
    s = math.sqrt(max_px / (w * h))
    return im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)


def prepare(proc, images, prompts, system=None, max_px=None):
    """Phần CPU của một lô (mở ảnh, chat template, processor) — chạy song song với GPU ở run_split.
    max_px: trần diện tích ảnh (ft_config.json của adapter) để suy luận sau LoRA khớp độ phân giải lúc train."""
    from PIL import Image
    proc.tokenizer.padding_side = "left"
    imgs = [cap_pixels(Image.open(p).convert("RGB"), max_px) for p in images]
    return proc(text=[chat(proc, p, system) for p in prompts], images=imgs, return_tensors="pt", padding=True)


def generate(model, proc, enc, max_new_tokens=768) -> list[str]:
    import torch
    enc = _to_device(enc, model)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05)
    return proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def run_split(model, proc, rows, out_dir, root, prompt_of, system=None, batch=8, log=print, deadline=None,
              max_px=None) -> int:
    """Đọc mọi mẫu (ô hoặc trang) → cells.jsonl, chạy tiếp từ chỗ dở. Trả lô dùng được (để split sau khỏi dò lại).
    deadline (time.time()): quá hạn thì dừng sau lô hiện tại — phần còn lại chạy tiếp ở phiên sau (Kaggle 12 giờ).

    Nhanh: mẫu xếp theo kích thước ảnh (lô ít đệm), lô kế được chuẩn bị trên CPU trong lúc GPU sinh lô hiện tại,
    lô bắt đầu lớn (spec["batch"]) và chỉ chia đôi khi hết bộ nhớ; lô 1 vẫn lỗi → ghi lỗi."""
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from PIL import Image
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(out / "cells.jsonl") if not r.get("error")}

    def size(r):
        with Image.open(f"{root}/{r['image']}") as im:
            return im.size[1], im.size[0]
    todo = sorted((r for r in rows if f"{r['sid']}#{r['idx']}" not in done), key=size)
    log(f"{out}: {len(done)} xong, còn {len(todo)}, lô {batch}")
    i, b, last = 0, batch, 0
    pool = ThreadPoolExecutor(1)
    submit = lambda j, k: pool.submit(prepare, proc, [f"{root}/{r['image']}" for r in todo[j:j + k]],
                                      [prompt_of(r) for r in todo[j:j + k]], system, max_px)
    nxt = submit(0, b) if todo else None
    from tqdm.auto import tqdm
    bar = tqdm(total=len(todo), desc=f"HF {out.parent.parent.name}/{out.parent.name}/{out.name}", unit="mẫu")
    with (out / "cells.jsonl").open("a", encoding="utf-8") as f:
        while i < len(todo):
            if deadline and time.time() > deadline:
                log(f"  hết giờ: dừng ở {i}/{len(todo)}, chạy lại để làm tiếp")
                break
            chunk, fut = todo[i:i + b], nxt
            nxt = submit(i + b, b) if i + b < len(todo) else None
            try:
                raws, err = generate(model, proc, fut.result()), None
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if b > 1:
                    b //= 2
                    log(f"  hết bộ nhớ → lô {b}")
                    nxt = submit(i, b)
                    continue
                raws, err = [""], "oom"
            except Exception as exc:  # mẫu hỏng không được làm dừng cả lượt
                raws, err = [""] * len(chunk), f"{type(exc).__name__}: {exc}"[:300]
            for r, raw in zip(chunk, raws):
                f.write(json.dumps({"key": f"{r['sid']}#{r['idx']}", "sid": r["sid"], "idx": r["idx"], "raw": raw,
                                    "text": clean(raw), "error": err}, ensure_ascii=False) + "\n")
            f.flush()
            i += len(chunk)
            bar.update(len(chunk))
            bar.set_postfix(lô=b, vram=f"{torch.cuda.max_memory_allocated() / 2**30:.0f}G")
            if i - last >= 500:
                log(f"  {i}/{len(todo)}, VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.0f} GB")
                last = i
    pool.shutdown(cancel_futures=True)
    bar.close()
    return b


def merge_adapter(spec: dict, adapter: str, out: str) -> str:
    """Gộp LoRA vào trọng số bf16 và lưu (kèm processor, đã nâng trần cạnh của bản _hr) để vLLM nạp: LoRA phủ cả phần
    nhìn, vLLM không gắn được adapter như vậy lúc chạy. Gộp trên CPU để không lấy VRAM của lượt train chạy song song.
    Đã có thì dùng lại."""
    if not Path(out, "config.json").exists():
        model, proc = load(spec, adapter, device="cpu")
        model.save_pretrained(out, safe_serialization=True)
        proc.save_pretrained(out)
        del model
    return out


def run_split_vllm(model_path, spec, rows, out_dir, root, prompt_of, system=None, log=print, max_px=None,
                   gpu_util=0.9) -> bool:
    """Suy luận một split bằng vLLM trong tiến trình con (tools/colab/ocr_bench_vllm.py). True = xong không lỗi;
    False = vLLM không chạy được (chưa cài, không hỗ trợ kiến trúc...) → người gọi quay về run_split (HF)."""
    import subprocess
    import sys
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    with rows_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"sid": r["sid"], "idx": r["idx"], "image": r["image"], "prompt": prompt_of(r)},
                               ensure_ascii=False) + "\n")
    cmd = [sys.executable, "-m", "tools.colab.ocr_bench_vllm", "--model", str(model_path), "--rows", str(rows_path),
           "--out", str(out), "--root", str(root), "--gpu-util", f"{gpu_util:.3f}"] + \
          (["--system", system] if system else []) + (["--trust"] if spec.get("trust") else []) + \
          (["--max-px", str(max_px)] if max_px else [])
    from tqdm.auto import tqdm
    bar = tqdm(desc=f"vLLM {out.parent.parent.name}/{out.parent.name}/{out.name}", unit="mẫu")
    # đọc log tiến trình con theo dòng: ghi ra vllm.log, dòng "PROGRESS <xong> <tổng>" đẩy thanh tiến trình (có ETA)
    with (out / "vllm.log").open("a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if line.startswith("PROGRESS "):
                done_n, total = map(int, line.split()[1:3])
                bar.total = total
                bar.n = done_n
                bar.refresh()
        rc = p.wait()
    bar.close()
    tail = (out / "vllm.log").read_text(encoding="utf-8", errors="replace")[-1500:]
    if rc != 0:
        log(f"  vLLM lỗi (rc={rc}) → dùng HF. Cuối log:\n{tail}")
        return False
    left = len(rows) - sum(1 for r in read_jsonl(out / "cells.jsonl") if not r.get("error"))
    log(f"  vLLM xong, còn {left} mẫu lỗi")
    return left == 0


def stage5_page(text: str, kind: str, count: int | None) -> str:
    """Bước 5 của scripts/run_pipeline_v8.py (hậu xử lý tất định, cùng chuỗi hàm): pre_fix → postprocess → post_fix →
    tách ô → v3_canon từng ô → validate_structure. Phát lại trên raw_prediction của lượt cuối khớp 2.584/2.584 trang."""
    import sys
    scripts = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import run_pipeline_1026 as rp1026
    import run_pipeline_v5 as rp5
    from src.postprocess_v8 import v3_canon_cell_with_trace
    from src.structure import split_answers, validate_structure
    ct = f"phieu_{kind}"
    cells, _ = split_answers(rp1026.post_fix(rp5.postprocess(rp1026.pre_fix(text), ct), text, ct))
    lines = [f"Câu {h}: {v3_canon_cell_with_trace(b, enable_wrap_math=True)[0]}".rstrip() for h, b in cells]
    return validate_structure("\n".join(lines), count).text


def page_edits(page: dict, prediction: str) -> dict:
    """Số lỗi + độ dài nhãn của một trang cho các độ đo khóa luận (cộng dồn rồi chia = mức kho):
    cer_norm (score_run1453.norm_edits), WER chuẩn hoá (thesis_final_numbers.words: cùng chuẩn hoá, tách theo từ),
    CER bỏ dấu (src.metrics.strip_diacritics trên chuỗi cer_norm) → DES = (cer − cer_nd) / cer = phần lỗi do dấu."""
    import sys
    from rapidfuzz.distance import Levenshtein
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.revise_baigiai_gt import render
    from scripts.score_run1453 import norm_key, text_math_edits
    from scripts.thesis_final_numbers import words
    from src.metrics import strip_diacritics
    ref = render(page)
    r, p = norm_key(ref), norm_key(prediction)
    rw = words(ref)
    te, tn, me, mn = text_math_edits(page, prediction)   # CER phần chữ / phần công thức ($...$) như khóa luận
    return {"c_e": Levenshtein.distance(r, p), "c_n": len(r),
            "nd_e": Levenshtein.distance(strip_diacritics(r), strip_diacritics(p)), "nd_n": len(strip_diacritics(r)),
            "w_e": Levenshtein.distance(rw, words(prediction)), "w_n": len(rw),
            "t_e": te, "t_n": tn, "m_e": me, "m_n": mn}


def corpus_metrics(pages: dict, preds: dict) -> dict:
    """{cer_norm, cer_norm_nd, des, wer_norm, cer_text, cer_math} (%) mức kho trên các trang có dự đoán.
    cer_math tách theo dấu $: đặt $ lệch nhãn bị tính lỗi nặng (có thể > 100%), nên đọc kèm cer_norm."""
    t = {k: 0 for k in ("c_e", "c_n", "nd_e", "nd_n", "w_e", "w_n", "t_e", "t_n", "m_e", "m_n")}
    for sid, pred in preds.items():
        for k, v in page_edits(pages[sid], pred).items():
            t[k] += v
    pct = lambda e, n: round(100 * t[e] / max(t[n], 1), 2)
    cer, nd = 100 * t["c_e"] / max(t["c_n"], 1), 100 * t["nd_e"] / max(t["nd_n"], 1)
    return {"cer_norm": round(cer, 2), "cer_norm_nd": round(nd, 2),
            "des": round(100 * max(0.0, cer - nd) / cer, 1) if cer else 0.0, "wer_norm": pct("w_e", "w_n"),
            "cer_text": pct("t_e", "t_n"), "cer_math": pct("m_e", "m_n")}


def page_meta(root, split, src=EVAL_SRC) -> dict:
    """{id: (loại phiếu, số ô runner chờ)} cho Bước 5: số ô = số ô cắt khi tách ô tin cậy (như runner), không thì None."""
    return {r["id"]: (r["kind"], r["n_crops"] if r["mode"] == "crops" else None)
            for r in read_jsonl(Path(root, f"data/{src}/{split}.jsonl"))}


def write_predictions(out_dir, pages: dict, page_ids, meta: dict | None = None, loop_guard: bool = False,
                      name: str = "predictions.jsonl") -> int:
    """cells.jsonl → predictions.jsonl theo trang (định dạng runner: sample_id, prediction). Trả số trang có dự đoán.
    meta (page_meta): áp Bước 5 như pipeline → prediction = sau Bước 5, prediction_raw = bản ghép thô (để so ablation).
    loop_guard: cắt vòng lặp từng ô (collapse_loops) trước khi ghép; mặc định tắt để số cũ của khóa luận tái lập được."""
    out = Path(out_dir)
    cells: dict[str, dict[int, str]] = {}
    for r in read_jsonl(out / "cells.jsonl"):
        if not r.get("error"):
            cells.setdefault(r["sid"], {})[r["idx"]] = collapse_loops(r["text"]) if loop_guard else r["text"]
    n = 0
    with (out / name).open("w", encoding="utf-8") as f:
        for sid in page_ids:
            got = cells.get(sid)
            if got is None:            # trang chưa đọc xong / lỗi: bỏ, không tính như dự đoán rỗng
                continue
            pred = got[-1] if -1 in got else assemble(pages[sid], got)   # idx -1 = đọc nguyên trang
            rec = {"sample_id": sid, "prediction": pred}
            if meta is not None:
                rec = {"sample_id": sid, "prediction": stage5_page(pred, *meta[sid]), "prediction_raw": pred}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def train_lora(spec, rows, dev_rows, out_dir, root, epochs=2, r=16, alpha=32, eval_steps=100, log=print, deadline=None):
    """LoRA (mọi lớp tuyến tính, cả phần nhìn) trên các mẫu ô; giữ checkpoint loss dev thấp nhất → <out_dir>/adapter.
    deadline (time.time()): quá hạn thì lưu checkpoint, dừng và trả None (chưa có adapter) — gọi lại là học tiếp."""
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import Trainer, TrainerCallback, TrainingArguments
    world = int(os.environ.get("WORLD_SIZE", 1))   # > 1: chạy dưới torchrun, mỗi GPU một bản (DDP)
    if world > 1 and not dist.is_initialized():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")

    def agree(x: int, op) -> int:   # mọi tiến trình phải cùng lô / cùng lúc dừng, không thì DDP treo
        if world == 1:
            return x
        t = torch.tensor([x], device="cuda")
        dist.all_reduce(t, op=op)
        return int(t.item())
    model, proc = load(spec)
    model.train()
    end = end_marker(proc)
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    # Checkpointing (tính lại activation thay vì lưu: cùng kết quả, chậm ~30%):
    # - GPU không có bf16 (T4 15 GB): luôn bật — bản 1B fp32 không bật thì OOM ngay cả với lô 1 khi gặp ô ảnh lớn.
    # - GPU bf16 (A100 40/80 GB): bắt đầu TẮT để nhanh; chỉ bật khi lô dò được < 4 (xem vòng dò lô bên dưới).
    ckpt = [False]

    def enable_ckpt(m):
        if not ckpt[0]:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.enable_input_require_grads()
            ckpt[0] = True
    if not native_bf16():
        enable_ckpt(model)
    log(f"tham số train: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M; kết thúc lượt={end!r}")

    max_px = None   # trần diện tích ảnh; dò ở dưới khi lô 1 vẫn OOM (đọc lúc gọi nên đổi giá trị là collate thấy ngay)

    def collate(batch):
        imgs = [cap_pixels(Image.open(f"{root}/{x['image']}").convert("RGB"), max_px) for x in batch]
        prompts = [chat(proc, x["prompt"]) for x in batch]
        proc.tokenizer.padding_side = "right"
        enc = proc(text=[p + (x["target"] or "[BLANK]") + end for p, x in zip(prompts, batch)], images=imgs,
                   return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        # che câu lệnh + ảnh: chỉ tính loss trên câu trả lời. Độ dài phần câu lệnh đo bằng MỘT lượt processor cho cả lô
        # (trước: một lượt/mẫu → CPU nghẽn).
        plen = proc(text=prompts, images=imgs, return_tensors="pt", padding=True)["attention_mask"].sum(1)
        for k, n in enumerate(plen.tolist()):
            labels[k, :n] = -100
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc

    probe = collate(rows[:2])
    n_lab = int((probe["labels"] != -100).sum())
    assert 0 < n_lab < probe["input_ids"].numel(), "che nhãn sai: kiểm tra chat template / end_marker"
    # Cả lô trong MỘT lượt forward (không cộng dồn gradient): GPU 80 GB đủ chỗ, ít lượt hơn = nhanh hơn.
    # Nạp dữ liệu 8 tiến trình, giữ sống giữa các epoch, pin memory → GPU không chờ CPU.
    bs = spec["train_bs"]
    bf16 = native_bf16()   # T4: trọng số fp32 (load) + autocast fp16 có GradScaler, không TF32

    def cost(x):   # độ nặng một mẫu ≈ token ảnh (theo diện tích, chỉ đọc header ảnh) + token đích
        with Image.open(f"{root}/{x['image']}") as im:
            return im.size[0] * im.size[1] / 1024 + 4 * len(x["target"] or "")
    heaviest = sorted(rows, key=cost, reverse=True)
    # amp: autocast fp16 (T4) / bf16. Lượt 28/11: LightOnOCR fp32 + autocast fp16 cho loss NaN → tự chuyển train fp32
    # thuần nếu trọng số đang fp32 (chậm hơn, không tràn số); trọng số fp16 thì không có đường lui → dừng.
    amp = True
    caps = [2_000_000, 1_500_000, 1_200_000, 1_000_000, 800_000]   # trần diện tích ảnh thử lần lượt khi lô 1 vẫn OOM
    while True:   # dò lô lớn nhất vừa VRAM trên các mẫu NẶNG NHẤT (ảnh lớn + đích dài), thử cả lô 1, trước khi train thật
        try:
            b = {k: v.to(model.device) for k, v in collate(heaviest[:bs]).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16, enabled=amp):
                loss = model(**b).loss
            if not torch.isfinite(loss):
                model.zero_grad(set_to_none=True)
                if amp and not bf16 and next(model.parameters()).dtype == torch.float32:
                    amp = False
                    log("loss NaN/inf với autocast fp16 → train fp32 thuần (không autocast)")
                    b = loss = None
                    torch.cuda.empty_cache()
                    continue
                raise AssertionError(f"loss = {loss.item()}: tràn số → đổi t4_dtype sang float32 hoặc dùng GPU có bf16")
            loss.backward()
            model.zero_grad(set_to_none=True)
            log(f"lô {bs}: VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.1f} GB (mẫu nặng nhất, "
                f"{'autocast' if amp else 'fp32'}, checkpointing {'bật' if ckpt[0] else 'tắt'}, trần ảnh {max_px or 'không'})")
            break
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            b = loss = None
            torch.cuda.empty_cache()
            if not ckpt[0] and bs // 2 < 4:   # lô sắp < 4 mà chưa bật checkpointing: bật rồi dò lại từ lô đầy đủ
                enable_ckpt(model)
                bs = spec["train_bs"]
                log(f"lô < 4 khi không checkpointing → bật gradient checkpointing, dò lại từ lô {bs}")
                continue
            if bs > 1:
                bs //= 2
                continue
            caps = [c for c in caps if c < (max_px or float("inf"))]
            if not caps:
                raise RuntimeError("OOM ngay cả với lô 1 ở trần ảnh 0,8 MP: cần GPU lớn hơn")
            max_px = caps[0]
            log(f"lô 1 vẫn OOM → thu nhỏ ảnh > {max_px / 1e6:.1f} MP (chỉ ảnh lớn hơn trần; suy luận sau LoRA dùng cùng trần)")
    b = loss = None
    torch.cuda.empty_cache()
    bs = agree(bs, dist.ReduceOp.MIN)
    # Lô hiệu dụng giữ bằng spec["train_bs"] (như bản Colab A100) bằng tích luỹ gradient: lô nhỏ trên T4 không làm đổi
    # động học tối ưu, số bước vẫn ~500–1.000 nên đánh giá dev mỗi eval_steps bước không chiếm hàng giờ.
    accum = max(1, math.ceil(spec["train_bs"] / (bs * world)))
    # warmup 5% tổng số bước tối ưu, tính sẵn thành số nguyên: transformers 5.24 đã bỏ warmup_ratio
    warmup = max(1, round(0.05 * math.ceil(len(rows) / (bs * world * accum)) * epochs))
    log(f"lô {bs} × tích luỹ {accum} × {world} GPU = lô hiệu dụng {bs * accum * world}; warmup {warmup} bước")
    args =TrainingArguments(output_dir=f"{out_dir}/checkpoints", num_train_epochs=epochs, learning_rate=spec["lr"],
                             per_device_train_batch_size=bs, gradient_accumulation_steps=accum,
                             per_device_eval_batch_size=bs, warmup_steps=warmup, lr_scheduler_type="cosine",
                             bf16=bf16 and amp, fp16=amp and not bf16, tf32=bf16, logging_steps=10, eval_strategy="steps",
                             eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps, save_total_limit=2,
                             load_best_model_at_end=True, metric_for_best_model="eval_loss", remove_unused_columns=False,
                             dataloader_num_workers=max(1, min(8, (os.cpu_count() or 2) // world)),
                             dataloader_pin_memory=True, dataloader_persistent_workers=True, dataloader_prefetch_factor=4,
                             ddp_find_unused_parameters=True, report_to=[])   # an toàn với mô hình có tham số LoRA không dùng mỗi bước
    class Deadline(TrainerCallback):
        hit = False

        def on_step_end(self, args, state, control, **kw):
            late = int(bool(deadline) and time.time() > deadline)
            if agree(late, dist.ReduceOp.MAX):
                Deadline.hit = control.should_save = control.should_training_stop = True

    trainer = Trainer(model=model, args=args, train_dataset=rows, eval_dataset=dev_rows, data_collator=collate,
                      callbacks=[Deadline()])
    res = trainer.train(resume_from_checkpoint=bool(list(Path(f"{out_dir}/checkpoints").glob("checkpoint-*"))) or None)
    if Deadline.hit:
        log(f"hết giờ ở bước {trainer.state.global_step}/{trainer.state.max_steps}: đã lưu checkpoint, chạy lại để học tiếp")
        del trainer, model
        torch.cuda.empty_cache()
        return None
    if trainer.is_world_process_zero():
        model.save_pretrained(f"{out_dir}/adapter")
        json.dump({"base": spec["id"], "r": r, "alpha": alpha, "lr": spec["lr"], "epochs": epochs,
                   "train_rows": len(rows), "loss": res.training_loss, "best_eval_loss": trainer.state.best_metric,
                   "batch": bs, "grad_accum": accum, "gpus": world, "global_batch": bs * accum * world,
                   "max_pixels": max_px, "amp_fp16": amp and not bf16, "grad_ckpt": ckpt[0],
                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   "train_seconds": res.metrics.get("train_runtime"),
                   "log": trainer.state.log_history}, open(f"{out_dir}/adapter/ft_config.json", "w"), indent=1)
    del trainer, model
    torch.cuda.empty_cache()
    return f"{out_dir}/adapter"
