"""AI Judge MiniCPM-OCR-Jev (2B) + LoRA jev_vi_htr_v2: điểm tin cậy cho mỗi (ảnh ô, văn bản ứng viên), không cần nhãn.

Đúng cách chấm lúc đánh giá (tools/colab/make_grpo_cdm_notebook.py, _score_split_jev; dev AUROC 0,893, chữ Việt 0,906):
ảnh 1 = ô viết tay GỐC (chưa che gạch, cạnh dài <= 1024), ảnh 2 = ứng viên vẽ thành ảnh (công thức: mathtext của
matplotlib; chữ: src.jev_judge.render_candidate_image), câu lệnh "Category: ... Judge whether ...", điểm = softmax lớp 1
(hoặc sigmoid khi đầu ra 1 chiều). Khác duy nhất: lúc đánh giá loại ô (formula/text) lấy từ NHÃN; ở đây không có nhãn
nên lấy từ chính văn bản ứng viên (có $ hoặc \\begin{ → formula).
"""
from __future__ import annotations

import io
import threading
from pathlib import Path

from PIL import Image

from src.jev_judge import render_candidate_image

JEV_ID = "openbmb/MiniCPM-OCR-Jev"


def _cap(im: Image.Image, max_edge: int = 1024) -> Image.Image:
    w, h = im.size
    m = max(w, h)
    return im if m <= max_edge else im.resize((max(1, round(w * max_edge / m)), max(1, round(h * max_edge / m))),
                                              Image.BILINEAR)


def _render(text: str, category: str) -> Image.Image:
    txt = (text or "").strip()
    if category == "formula" and ("$" in txt or "\\" in txt):
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            fig = Figure(figsize=(8.0, 2.2), dpi=140)
            FigureCanvasAgg(fig)
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.text(0.03, 0.5, txt if "$" in txt else f"${txt}$", fontsize=14, va="center", ha="left", color="black")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", pad_inches=0.12)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        except Exception:      # mathtext không dựng được công thức → vẽ chữ thường (như lúc đánh giá)
            pass
    return render_candidate_image(txt)


def _prompt(proc, cand_text: str, category: str) -> str:
    inst = (f"Category: {category}\nCompare the handwritten document region (Image 1) with the rendered OCR candidate "
            f"(Image 2) and candidate transcription:\n{(cand_text or '')[:1400]}\n"
            "Judge whether the OCR transcription accurately matches Image 1.")
    if getattr(proc, "chat_template", None):
        try:
            return proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                                                           {"type": "text", "text": inst}]}],
                                            tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return inst


class Judge:
    def __init__(self, adapter: Path, find_merged=None):
        """find_merged(): đường dẫn bản đã gộp sẵn LoRA (vd trên HF) hoặc None → dùng adapter."""
        self.adapter, self.model, self.proc, self.status = adapter, None, None, "chờ nạp"
        self.find_merged = find_merged or (lambda: None)

    def load(self):
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoProcessor
            self.status = "đang nạp"
            merged = self.find_merged()
            if not merged and not (self.adapter / "adapter_config.json").is_file():
                self.status = f"thiếu adapter ({self.adapter})"
                return
            proc = AutoProcessor.from_pretrained(JEV_ID, trust_remote_code=True)
            if getattr(proc, "tokenizer", None) is not None:
                proc.tokenizer.padding_side = "left"
                if proc.tokenizer.pad_token is None:
                    proc.tokenizer.pad_token = proc.tokenizer.eos_token
            last = None
            for cls in (AutoModelForSequenceClassification, AutoModel):   # cùng thứ tự thử như notebook
                try:
                    m = cls.from_pretrained(str(merged or JEV_ID), trust_remote_code=True, dtype=torch.bfloat16, device_map="cpu")
                    break
                except (TypeError, ValueError, RuntimeError) as e:
                    last = e
            else:
                raise RuntimeError(f"không nạp được {merged or JEV_ID}: {last}")
            self.model, self.proc = (m if merged else PeftModel.from_pretrained(m, str(self.adapter))).eval(), proc
            self.status = "sẵn sàng"
        except Exception as e:
            self.status = f"lỗi: {e}"[:300]

    def score(self, items: list[tuple[Image.Image, str]], lock: threading.Lock, bs: int = 8) -> list[float]:
        """[(ảnh ô gốc, văn bản ứng viên)] → điểm tin cậy 0..1. Lên GPU khi chấm (chung khóa với mô hình đọc từng ô)."""
        import torch
        out = []
        with lock:
            self.model.to("cuda")
            try:
                for i in range(0, len(items), bs):
                    chunk = items[i:i + bs]
                    cats = ["formula" if ("$" in t or "\\begin{" in t) else "text" for _, t in chunk]
                    texts = [_prompt(self.proc, t, c) for (_, t), c in zip(chunk, cats)]
                    imgs = [[_cap(im.convert("RGB")), _cap(_render(t, c))] for (im, t), c in zip(chunk, cats)]
                    try:
                        enc = self.proc(text=texts, images=imgs, padding=True, return_tensors="pt")
                    except Exception:
                        enc = self.proc(text=texts, images=[x for p in imgs for x in p], padding=True, return_tensors="pt")
                    enc = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in dict(enc).items()}
                    with torch.inference_mode():
                        o = self.model(**enc)
                    lg = o.logits if hasattr(o, "logits") else o[0]
                    lg = lg[:, -1, :] if lg.ndim == 3 else lg
                    p = torch.sigmoid(lg.squeeze(-1).float()) if lg.shape[-1] == 1 else torch.softmax(lg.float(), -1)[:, 1]
                    out += [float(x) for x in p.cpu().tolist()]
            finally:
                self.model.to("cpu")
                torch.cuda.empty_cache()
        return out
