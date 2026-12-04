"""Chạy bộ nhận diện từ bị gạch của Heil et al. (DenseNet121, 5 checkpoint, tiền xử lý PAD_INV) lên ảnh từ đã xuất,
gộp mức ô (ô có gạch nếu có >=1 từ P(gạch) >= ngưỡng), so với ConvMLP (P >= 0,5) trên cùng các ô.
Cần venv riêng có torch + torchvision; checkpoint lấy từ repo RaphaelaHeil/strikethrough-removal-cyclegans
(checkpoints.zip, thư mục strikethrough_identification), đặt cạnh script trong heil_dl/ hoặc chỉ bằng HEIL_CKPT.
    python -I -X utf8 heil_score.py <thư mục ảnh từ> dev [test ...]   (kết quả luận văn: Bảng tab:r-heil)"""
import json, os, sys
from math import ceil
from pathlib import Path

import torch
from PIL import Image
from torchvision import models
from torchvision.transforms import Compose, Grayscale, Resize, ToTensor

HERE = Path(__file__).resolve().parent
CK = sorted(Path(os.environ.get("HEIL_CKPT", HERE / "heil_dl/checkpoints/strikethrough_identification"))
            .glob("*/best_f1.pth"))


def pad_to_size(im, h=256, w=1024):  # PadToSize của Heil: giữ tỉ lệ, cao h, đệm trắng tới rộng w
    nw = min(w, ceil(im.width * h / im.height))
    out = Image.new("L", (w, h), 255)
    out.paste(im.resize((nw, h), Image.BICUBIC))
    return out


TF = Compose([pad_to_size, Resize((128, 512)), Grayscale(1), ToTensor()])


def model(p):
    m = models.densenet121(num_classes=2)
    c = m.features.conv0
    m.features.conv0 = torch.nn.Conv2d(1, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False)
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"])
    return m.eval().to(DEV)


DEV = "cuda" if torch.cuda.is_available() else "cpu"


def cm(pred, y):
    tp = sum(p and t for p, t in zip(pred, y)); fp = sum(p and not t for p, t in zip(pred, y))
    fn = sum(t and not p for p, t in zip(pred, y)); tn = len(y) - tp - fp - fn
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=round(pr, 4), recall=round(rc, 4),
                f1=round(2 * pr * rc / max(1e-9, pr + rc), 4), specificity=round(tn / max(1, tn + fp), 4))


def run(words, split, nets):
    cells = json.load(open(words / f"{split}.json", encoding="utf-8"))
    files = [w["f"] for c in cells for w in c["words"]]
    probs = []  # [n_word, n_ckpt] P(STRUCK) — lớp 0 là STRUCK trong code gốc
    with torch.no_grad(), torch.autocast(DEV, enabled=DEV == "cuda"):
        for i in range(0, len(files), 64):
            x = torch.stack([TF(Image.open(words / f).convert("RGB")) for f in files[i:i + 64]]).to(DEV)
            probs += torch.stack([n(x).float().softmax(1)[:, 0] for n in nets], 1).tolist()
            if i % 3200 == 0:
                print(split, i, "/", len(files), flush=True)
    k = 0
    for c in cells:
        c["heil"] = probs[k:k + len(c["words"])]; k += len(c["words"])
    y = [c["y"] for c in cells]
    cell_max = lambda j: [max((p[j] for p in c["heil"]), default=0.0) for c in cells]  # noqa: E731
    ens = [max((sum(p) / len(p) for p in c["heil"]), default=0.0) for c in cells]
    res = {"n_cells": len(cells), "n_pos": sum(y), "n_words": len(files),
           "ConvMLP (P>=0.5)": cm([c["mlp"] >= 0.5 for c in cells], y),
           "Heil ensemble (max word P>=0.5)": cm([e >= 0.5 for e in ens], y),
           "Heil per checkpoint": [cm([v >= 0.5 for v in cell_max(j)], y) for j in range(len(nets))],
           "Heil ensemble sweep": {t: cm([e >= t for e in ens], y) for t in (0.7, 0.9, 0.95, 0.99)},
           "words flagged (ens>=0.5)": sum(sum(p) / len(p) >= 0.5 for c in cells for p in c["heil"])}
    json.dump(cells, open(words / f"{split}_heil.json", "w", encoding="utf-8"), ensure_ascii=False)
    return res


if __name__ == "__main__":
    assert len(CK) == 5, CK
    nets = [model(p) for p in CK]
    words = Path(sys.argv[1]).resolve()
    out = {s: run(words, s, nets) for s in sys.argv[2:]}
    json.dump(out, open(words / "heil_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for s, r in out.items():
        print(s, r["n_cells"], "ô", r["n_pos"], "có gạch", r["n_words"], "từ")
        for k in ("ConvMLP (P>=0.5)", "Heil ensemble (max word P>=0.5)"):
            print(" ", k, r[k])
        for t, v in r["Heil ensemble sweep"].items():
            print("   t=", t, v)
