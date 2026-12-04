#!/usr/bin/env python
"""
Ghép ảnh viết tay gốc + kết quả OCR của từng model thành 1 ảnh, lưu vào thư mục
`inference/`. Mỗi ảnh ghép có: ảnh gốc ở trên, khối Ground Truth, rồi 1 khối cho mỗi
model (tên, CER/WER, prediction) viền màu theo mức CER (xanh <15% / vàng <40% / đỏ)
để soi nhanh model nào đọc đúng.

Mặc định chỉ ghép ảnh nằm trong TẬP CHUNG — đã eval thành công ở MỌI model trong
config — đúng tập dùng để so sánh trong report, nên ảnh ghép và số liệu báo cáo khớp
nhau. Không gọi API nào, chỉ đọc raw JSONL đã có và ảnh gốc trên đĩa.

    python build_inference_gallery.py                    # cả tập chung
    python build_inference_gallery.py --limit 20         # 20 ảnh đầu, thử nhanh
    python build_inference_gallery.py --sample-id 100237 # đúng 1 ảnh, để soi layout
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import yaml
from PIL import Image, ImageDraw, ImageFont
from rich.console import Console
from rich.progress import track

from src.inference import RawStore, evaluated_sample_ids
from src.metrics import calculate_sample_metrics

console = Console()
ROOT = Path(__file__).parent

FONT_DIR = Path(r"C:\Windows\Fonts")
FONT_REGULAR = FONT_DIR / "arial.ttf"      # Arial hỗ trợ đủ dấu tiếng Việt
FONT_BOLD = FONT_DIR / "arialbd.ttf"

CANVAS_W = 1000
PAD = 28
IMG_SIZE = 640
GAP = 18
BORDER_W = 6

INK = (26, 34, 48)
RULE = (223, 227, 233)
BG = (255, 255, 255)
GT_BG = (241, 243, 247)
GOOD = (25, 122, 90)
WARN = (180, 116, 27)
BAD = (178, 58, 47)
GRAY = (140, 148, 158)


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """Word-wrap theo bề rộng PIXEL thật — wrap theo số ký tự sẽ sai vì font không đều."""
    if not text.strip():
        return ["(rỗng)"]
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or ["(rỗng)"]


def _cer_color(cer: float) -> tuple:
    if cer < 0.15:
        return GOOD
    if cer < 0.40:
        return WARN
    return BAD


def find_image(images_dir: Path, split: str, sample_id: str) -> Optional[Path]:
    for ext in (".jpg", ".jpeg", ".png"):
        p = images_dir / split / f"{sample_id}{ext}"
        if p.exists():
            return p
    return None


def build_composite(
    sample_id: str,
    image_path: Path,
    ground_truth: str,
    per_model: dict,          # model_name -> (prediction, cer, wer, error)
    model_order: list[str],
) -> Image.Image:
    f_title = _font(FONT_BOLD, 26)
    f_label = _font(FONT_BOLD, 22)
    f_meta = _font(FONT_REGULAR, 20)
    f_body = _font(FONT_REGULAR, 24)

    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    body_w = CANVAS_W - 2 * PAD - (BORDER_W + 14)

    im = Image.open(image_path).convert("RGB")
    im.thumbnail((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    gt_lines = _wrap(probe, ground_truth, f_body, CANVAS_W - 2 * PAD - 28)
    blocks = []
    for m in model_order:
        pred, cer, wer, err = per_model.get(m, ("", None, None, "không có kết quả"))
        lines = _wrap(probe, (f"[LỖI] {err}" if err else pred), f_body, body_w)
        blocks.append((m, lines, cer, wer, err))

    # Đo trước tổng chiều cao để canvas vừa khít — không cắt, không thừa khoảng trắng.
    y = PAD + f_title.size + 10 + im.height + GAP
    y += f_label.size + 8 + len(gt_lines) * (f_body.size + 8) + GAP
    for _, lines, *_ in blocks:
        y += f_label.size + 10 + len(lines) * (f_body.size + 8) + GAP
    y += PAD

    canvas = Image.new("RGB", (CANVAS_W, y), BG)
    draw = ImageDraw.Draw(canvas)
    cy = PAD

    draw.text((PAD, cy), f"Ảnh #{sample_id}", font=f_title, fill=INK)
    cy += f_title.size + 10

    canvas.paste(im, ((CANVAS_W - im.width) // 2, cy))
    cy += im.height + GAP

    gt_h = f_label.size + 8 + len(gt_lines) * (f_body.size + 8)
    draw.rectangle([PAD, cy, CANVAS_W - PAD, cy + gt_h], fill=GT_BG)
    draw.text((PAD + 14, cy + 6), "GROUND TRUTH", font=f_label, fill=INK)
    ty = cy + f_label.size + 12
    for line in gt_lines:
        draw.text((PAD + 14, ty), line, font=f_body, fill=INK)
        ty += f_body.size + 8
    cy += gt_h + GAP

    for m, lines, cer, wer, err in blocks:
        color = GRAY if err else _cer_color(cer)
        h = f_label.size + 10 + len(lines) * (f_body.size + 8)
        draw.rectangle([PAD, cy, PAD + BORDER_W, cy + h], fill=color)
        draw.rectangle([PAD + BORDER_W, cy, CANVAS_W - PAD, cy + h], outline=RULE, width=1)
        draw.text((PAD + BORDER_W + 14, cy + 6), m, font=f_label, fill=INK)
        if not err:
            meta = f"CER {cer:.1%}  ·  WER {wer:.1%}"
            mw = draw.textlength(meta, font=f_meta)
            draw.text((CANVAS_W - PAD - 14 - mw, cy + 9), meta, font=f_meta, fill=color)
        ty = cy + f_label.size + 14
        for line in lines:
            draw.text((PAD + BORDER_W + 14, ty), line, font=f_body, fill=(BAD if err else INK))
            ty += f_body.size + 8
        cy += h + GAP

    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="inference")
    ap.add_argument("--limit", type=int, help="Chỉ ghép N ảnh đầu (theo thứ tự sample_id)")
    ap.add_argument("--sample-id", help="Chỉ ghép đúng 1 sample_id, để kiểm layout nhanh")
    ap.add_argument("--models", nargs="+", help="Chỉ dùng các model này (mặc định: theo config)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    models = args.models or cfg["models"]
    ds = cfg["dataset"]
    images_dir = ROOT / ds["images_dir"]
    split = ds.get("split", "val")
    raw_dir = ROOT / cfg.get("output", {}).get("dir", "results") / cfg.get("output", {}).get("raw_subdir", "raw")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    store = RawStore(str(raw_dir))
    by_model = {m: {p.sample_id: p for p in store.load(m)} for m in models}

    if args.sample_id:
        target = [args.sample_id]
    else:
        target = sorted(evaluated_sample_ids(models, str(raw_dir)), key=lambda s: (len(s), s))
        if args.limit:
            target = target[: args.limit]

    if not target:
        console.print("[red]✗[/red] Không có sample nào nằm trong tập chung của các model đã chọn.")
        return 1

    console.print(
        f"[blue]🖼[/blue] Ghép {len(target)} ảnh × {len(models)} model → {out_dir}/"
    )

    written = 0
    for sid in track(target, description="Ghép ảnh"):
        img_path = find_image(images_dir, split, sid)
        if img_path is None:
            console.print(f"[yellow]⚠[/yellow] Không tìm thấy ảnh gốc cho {sid}, bỏ qua")
            continue

        ground_truth = next(
            (by_model[m][sid].ground_truth for m in models if sid in by_model[m]), ""
        )

        per_model = {}
        for m in models:
            p = by_model[m].get(sid)
            if p is None:
                per_model[m] = ("", None, None, "chưa chấm")
            elif p.error:
                per_model[m] = ("", None, None, p.error[:200])
            else:
                sm = calculate_sample_metrics(sid, m, p.prediction, p.ground_truth)
                per_model[m] = (p.prediction, sm.cer, sm.wer, None)

        canvas = build_composite(sid, img_path, ground_truth, per_model, models)
        canvas.save(out_dir / f"{sid}.jpg", "JPEG", quality=90)
        written += 1

    console.print(f"[green]✓[/green] Đã ghi {written} ảnh vào {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
