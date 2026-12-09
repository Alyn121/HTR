"""Gộp sẵn LoRA của các mô hình khóa luận và đẩy lên MỘT repo Hugging Face (mỗi mô hình một thư mục con).

    HF_TOKEN_WRITE=hf_... python -X utf8 -m tools.hf_release --kltn <thư mục KLTN trên Drive> \\
        [--repo unclelake/HTR] [--models gemma,qwen3_vl_8b,ocria_1,lightonocr_3_1b_hr,jev] [--gemma-merged <thư mục đã gộp>]

Chạy lại bao nhiêu lần cũng được: mô hình đã có trên HF thì bỏ qua; mỗi lần ghi (commit) ~10 GB nên bị ngắt giữa chừng
thì lần sau chỉ đẩy nốt các file còn thiếu. Gộp xong luôn KIỂM TRA trước khi đẩy: mô hình đọc từng ô nạp lại không thiếu
trọng số; JEV so điểm bản gộp với bản adapter (lệch > 0,02 → đẩy adapter thay bản gộp).
Dùng bởi notebooks/00_release/push_merged_to_hf.ipynb (Colab) và tools/vast/bootstrap_demo.sh (vast.ai).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

GEMMA_ID, GEMMA_TAG = "google/gemma-4-31B-it", "r16a32_lr1e-4_e2_lang"
CELLS = {"qwen3_vl_8b": "qwen3-vl-8b", "ocria_1": "ocria-1", "lightonocr_3_1b_hr": "lightonocr-3-1b-hr"}
SUB = {"gemma": "gemma-4-31b-it-lora-merged", **{m: f"{s}-lora-merged" for m, s in CELLS.items()},
       "jev": "jev-2b-lora-merged", "jev_adapter": "jev-2b-lora-adapter"}
COMMIT_BYTES = 10e9

ROOT_CARD = """---
license: other
license_name: mixed-apache-2.0-and-ocria-1-openrail-m
language:
  - vi
tags:
  - ocr
  - handwriting-recognition
  - vietnamese
  - lora
pipeline_tag: image-text-to-text
---
# HTR: nhận dạng chữ viết tay tiếng Việt trên phiếu bài giải

Trọng số của khóa luận tốt nghiệp **Lý Quốc An** (UET–VNU, 2026). Mã nguồn, pipeline 5 bước, notebook kèm log và web demo:
**https://github.com/Alyn121/HTR**

Mỗi thư mục là một mô hình **đã gộp sẵn adapter LoRA** của khóa luận (không cần `peft` khi suy luận):

| Thư mục | Mô hình gốc | Vai trò | Giấy phép gốc |
|---|---|---|---|
| `gemma-4-31b-it-lora-merged/` | google/gemma-4-31B-it | Mô hình chính của pipeline đề xuất (QLoRA r16/α32, bf16) | Apache-2.0 |
| `qwen3-vl-8b-lora-merged/` | Qwen/Qwen3-VL-8B-Instruct | Mô hình so sánh, đọc từng ô | Apache-2.0 |
| `ocria-1-lora-merged/` | llamaindex/OCRia-1 | Mô hình so sánh, đọc từng ô | OCRia-1 License (OpenRAIL-M), xem `ocria-1-lora-merged/LICENSE` |
| `lightonocr-3-1b-hr-lora-merged/` | lightonai/LightOnOCR-3-1B | Mô hình so sánh, đọc từng ô ở độ phân giải gốc (≤ 2352 px) | Apache-2.0 |
| `jev-2b-lora-*/` | openbmb/MiniCPM-OCR-Jev | AI Judge: điểm tin cậy ô và chọn Best-of-N | Apache-2.0 |
| `aux-models/` | — (tự huấn luyện) | U-Net v1–v4 tìm nét gạch xóa, bộ phân loại phiếu A/B: chép vào `models/` của repo GitHub | MIT |

## Tải và dùng

```python
from huggingface_hub import snapshot_download
path = snapshot_download("REPO_ID", allow_patterns="qwen3-vl-8b-lora-merged/*")
# transformers: AutoModelForImageTextToText.from_pretrained(f"{path}/qwen3-vl-8b-lora-merged")
```

Gemma phục vụ bằng vLLM như web demo: `vllm serve <đường dẫn>/gemma-4-31b-it-lora-merged --quantization fp8`.
Web demo trên vast.ai (`demo_web/start_vast.sh`) tải thẳng các bản này qua biến `DEMO_HF_REPO=REPO_ID` (mặc định).

## Lưu ý
- Mô hình được tinh chỉnh trên phiếu bài giải viết tay của sinh viên; dữ liệu huấn luyện không được công bố.
- Bản phái sinh từ OCRia-1 chịu mọi giới hạn sử dụng trong Attachment A của giấy phép OCRia-1.
"""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub_card(base: str, note: str) -> str:
    return (f"---\nbase_model: {base}\nlibrary_name: transformers\n---\n"
            f"`{base}` đã gộp sẵn adapter LoRA của khóa luận nhận dạng chữ viết tay tiếng Việt "
            f"(https://github.com/Alyn121/HTR). {note}\n")


class Repo:
    def __init__(self, repo: str, token: str):
        from huggingface_hub import HfApi
        self.api, self.repo = HfApi(token=token), repo
        self.api.create_repo(repo, private=False, exist_ok=True)

    def files(self) -> dict[str, int]:
        info = self.api.model_info(self.repo, files_metadata=True)
        return {s.rfilename: (s.size or 0) for s in info.siblings or []}

    def has(self, name: str) -> bool:
        f = self.files()
        return f"{name}/README.md" in f and (f"{name}/config.json" in f or f"{name}/adapter_config.json" in f)

    def push(self, folder: Path, name: str, base: str, note: str):
        """Đẩy folder → <repo>/<name>/, nhiều commit ~10 GB, bỏ qua file đã có cùng kích thước. README ghi sau cùng:
        thư mục chỉ được coi là xong (has()) khi mọi trọng số đã lên."""
        (folder / "README.md").write_text(sub_card(base, note), encoding="utf-8")
        have = self.files()
        todo = [p for p in sorted(folder.rglob("*")) if p.is_file() and ".cache" not in p.parts and p.name != "README.md"
                and have.get(f"{name}/{p.relative_to(folder).as_posix()}") != p.stat().st_size]
        log(f"đẩy {folder} → {self.repo}/{name}: {len(todo)} file, {sum(p.stat().st_size for p in todo) / 1e9:.1f} GB")
        batch, size = [], 0
        for p in todo + [None]:
            if p is not None:
                batch.append(p.relative_to(folder).as_posix())
                size += p.stat().st_size
            if batch and (p is None or size >= COMMIT_BYTES):
                self.api.upload_folder(repo_id=self.repo, folder_path=str(folder), path_in_repo=name, repo_type="model",
                                       allow_patterns=batch, commit_message=f"{name}: {len(batch)} file")
                log(f"  đã ghi {len(batch)} file ({size / 1e9:.1f} GB)")
                batch, size = [], 0
        self.api.upload_file(path_or_fileobj=str(folder / "README.md"), path_in_repo=f"{name}/README.md",
                             repo_id=self.repo, repo_type="model", commit_message=f"{name}: README")
        log("XONG", f"{self.repo}/{name}")

    def root_card(self):
        self.api.upload_file(path_or_fileobj=ROOT_CARD.replace("REPO_ID", self.repo).encode("utf-8"), path_in_repo="README.md",
                             repo_id=self.repo, repo_type="model", commit_message="Model card")
        log("XONG model card")


def merge_gemma(adapter: Path, out: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if (out / "config.json").exists() and (out / "tokenizer_config.json").exists():
        return out
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    dev = "cuda" if vram >= 70 else "cpu"   # bf16 ~62 GB: GPU 80/96 GB; không thì gộp trên RAM (Colab High-RAM / vast)
    log(f"gộp Gemma trên {dev} (VRAM {vram:.0f} GB)")
    b = AutoModelForImageTextToText.from_pretrained(GEMMA_ID, dtype=torch.bfloat16, device_map=dev)
    m = PeftModel.from_pretrained(b, str(adapter)).merge_and_unload()
    m.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    AutoProcessor.from_pretrained(GEMMA_ID).save_pretrained(out)
    return out


def merge_cell(m: str, adapter: Path, out: Path) -> Path:
    import transformers
    from tools.colab import ocr_bench as ob
    spec = dict(ob.MODELS[m])
    ob.native_bf16 = lambda: True   # gộp luôn ở bf16 (như trên A100), kể cả runtime chỉ có CPU; bản đẩy lên = bản demo dùng
    if not (out / "config.json").exists():
        log("gộp", m)
        model, proc = ob.load(spec, str(adapter), device="cpu")
        model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
        proc.save_pretrained(out)
        del model
        shutil.copy(adapter / "ft_config.json", out / "ft_config.json")   # max_pixels lúc train: demo dùng lại khi đọc
        if m == "ocria_1":   # OpenRAIL-M: bản phái sinh phải kèm nguyên văn giấy phép + giữ giới hạn sử dụng
            from huggingface_hub import hf_hub_download
            shutil.copy(hf_hub_download(spec["id"], "LICENSE"), out / "LICENSE")
    # kiểm tra: nạp lại đúng như ob.load (cùng lớp + key_mapping: transformers lưu trả về tên khoá của checkpoint gốc,
    # vd LightOnOCR language_model.model.*), không thiếu trọng số nào ngoài lm_head dùng chung
    cls = getattr(transformers, spec["cls"]) if spec.get("cls") else transformers.AutoModelForImageTextToText
    kw = {"key_mapping": spec["key_mapping"]} if spec.get("key_mapping") else {}
    _, info = cls.from_pretrained(out, output_loading_info=True, device_map="cpu", trust_remote_code=spec.get("trust", False), **kw)
    miss = sorted(k for k in info["missing_keys"] if "lm_head" not in k)
    extra = sorted(info["unexpected_keys"])
    assert not miss and not extra, (m, miss[:3], extra[:3])
    log(f"nạp lại {m}: đủ trọng số")
    return out


def merge_jev(adapter: Path, out: Path) -> tuple[str, Path]:
    """("jev", thư mục gộp) nếu điểm bản gộp khớp bản adapter (lệch < 0,02), không thì ("jev_adapter", adapter)."""
    import torch
    from PIL import Image, ImageDraw
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoProcessor
    from demo_web import judge as J
    proc = AutoProcessor.from_pretrained(J.JEV_ID, trust_remote_code=True)
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    items = []
    for txt, cand in (("In ra 55", "In ra 55"), ("x = 2y + 3", "$x = 2y + 3$"), ("Cau tra loi dung", "Hôm nay trời đẹp")):
        im = Image.new("RGB", (600, 90), "white")
        ImageDraw.Draw(im).text((10, 30), txt, fill="black")
        items.append((im, cand))

    def score(model):   # như Judge.score nhưng trên CPU
        cats = ["formula" if ("$" in s or "\\begin{" in s) else "text" for _, s in items]
        texts = [J._prompt(proc, s, c) for (_, s), c in zip(items, cats)]
        ims = [[J._cap(im.convert("RGB")), J._cap(J._render(s, c))] for (im, s), c in zip(items, cats)]
        try:
            enc = proc(text=texts, images=ims, padding=True, return_tensors="pt")
        except Exception:
            enc = proc(text=texts, images=[x for q in ims for x in q], padding=True, return_tensors="pt")
        with torch.inference_mode():
            o = model(**dict(enc))
        lg = o.logits if hasattr(o, "logits") else o[0]
        lg = lg[:, -1, :] if lg.ndim == 3 else lg
        pr = torch.sigmoid(lg.squeeze(-1).float()) if lg.shape[-1] == 1 else torch.softmax(lg.float(), -1)[:, 1]
        return [float(x) for x in pr.tolist()]

    def load(src):
        return AutoModelForSequenceClassification.from_pretrained(str(src), trust_remote_code=True,
                                                                  dtype=torch.bfloat16, device_map="cpu")

    peft_m = PeftModel.from_pretrained(load(J.JEV_ID), str(adapter)).eval()
    s_peft = score(peft_m)
    if not (out / "config.json").exists():
        peft_m.merge_and_unload().save_pretrained(out, safe_serialization=True)
        proc.save_pretrained(out)
    s_merged = score(load(out).eval())
    log("JEV điểm adapter:", [round(x, 3) for x in s_peft], "| bản gộp nạp lại:", [round(x, 3) for x in s_merged])
    if max(abs(a - b) for a, b in zip(s_peft, s_merged)) < 0.02:
        return "jev", out
    log("bản gộp lệch điểm → đẩy adapter thay bản gộp")
    cp = out.with_name("jev_adapter")   # chép ra ngoài: push() ghi README.md, không được ghi vào thư mục adapter trên Drive
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(adapter, cp)
    return "jev_adapter", cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kltn", required=True, help="thư mục KLTN (Drive): ft_lora/, ocr_bench/")
    ap.add_argument("--repo", default="unclelake/HTR")
    ap.add_argument("--models", default="gemma,qwen3_vl_8b,ocria_1,lightonocr_3_1b_hr,jev")
    ap.add_argument("--work", default="/content/hf_release", help="thư mục tạm cho bản gộp")
    ap.add_argument("--gemma-merged", help="đã có Gemma gộp sẵn (vd /content/merged_gemma_<tag> của web demo)")
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN_WRITE") or os.environ.get("HF_TOKEN")
    assert token, "cần HF_TOKEN_WRITE (token có quyền ghi)"
    kltn, work, repo = Path(a.kltn), Path(a.work), Repo(a.repo, token)
    failed = []
    for m in [x for x in a.models.split(",") if x]:
        try:
            if repo.has(SUB[m]) or (m == "jev" and repo.has(SUB["jev_adapter"])):
                log(f"{m}: đã có trên HF, bỏ qua")
                continue
            if m == "gemma":
                out = Path(a.gemma_merged) if a.gemma_merged else merge_gemma(kltn / f"ft_lora/{GEMMA_TAG}/adapter", work / "gemma")
                repo.push(out, SUB["gemma"], GEMMA_ID, f"Adapter `{GEMMA_TAG}` (QLoRA r16/α32, lr 1e-4, 2 epoch), bf16. "
                          "Web demo phục vụ bằng vLLM `--quantization fp8`. Giấy phép gốc: Apache-2.0.")
            elif m in CELLS:
                from tools.colab import ocr_bench as ob
                out = merge_cell(m, kltn / f"ocr_bench/kaggle_ocr_v1/{m}/lora_train/adapter", work / m)
                lic = (" **Giấy phép: OCRia-1 Model and Code License (OpenRAIL-M, LlamaIndex)**: xem `LICENSE`; mọi giới hạn "
                       "sử dụng ở Attachment A áp dụng cho bản phái sinh này. Thay đổi so với bản gốc: gộp adapter LoRA tinh "
                       "chỉnh trên dữ liệu chữ viết tay tiếng Việt.") if m == "ocria_1" else " Giấy phép gốc: Apache-2.0."
                repo.push(out, SUB[m], ob.MODELS[m]["id"],
                          "Đọc từng ô (cell-level OCR); `ft_config.json` giữ `max_pixels` lúc train." + lic)
                shutil.rmtree(out, ignore_errors=True)
            elif m == "jev":
                from demo_web.judge import JEV_ID
                kind, out = merge_jev(kltn / "ft_lora/jev_vi_htr_v2", work / "jev")
                note = ("AI Judge: chấm độ khớp ảnh ô ↔ văn bản ứng viên (đầu phân loại 2 lớp)." if kind == "jev"
                        else "Adapter LoRA + đầu phân loại (modules_to_save); nạp bằng PeftModel.")
                repo.push(out, SUB[kind], JEV_ID, note + " Giấy phép gốc: Apache-2.0.")
        except Exception as e:   # một mô hình lỗi không chặn các mô hình khác
            log(f"LỖI {m}: {type(e).__name__}: {e}")
            failed.append(m)
    repo.root_card()
    log("HOÀN TẤT" if not failed else f"XONG, LỖI: {failed} (chạy lại để thử tiếp)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
