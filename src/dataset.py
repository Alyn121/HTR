"""
Dataset Loader - Load ảnh JPG + labels TXT ghép cặp theo ID.

Cấu trúc dataset:
  images_dir/{split}/{id}.jpg
  labels_dir/{split}/{id}.txt

Ngoài việc load, module này còn:
  - `analyze_image()`: đo chất lượng ảnh (nét/sáng/tương phản/độ phân giải) để
    slice robustness trên ảnh THẬT mà không tốn thêm API call.
  - `make_degraded_variants()`: sinh bản ảnh XẤU có kiểm soát (mờ, nghiêng,
    thiếu sáng, scan rẻ) để đo robustness chủ động. Mỗi variant = thêm 1 API
    call/ảnh nên chỉ bật khi cần.
"""

from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import csv
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from rich.console import Console

console = Console()


@dataclass
class DataSample:
    """Một sample trong dataset."""
    sample_id: str          # VD: "100000" hoặc "100000@blur" cho variant
    image_path: str         # Đường dẫn đầy đủ tới file ảnh
    label_text: str         # Ground truth text từ file TXT
    variant: str = "original"
    quality: dict = field(default_factory=dict)  # kết quả analyze_image()
    content_type: str = ""                       # thể loại nội dung (xem classify_content_type)
    extra_images: list[str] = field(default_factory=list)  # các ảnh crop/tile phụ (dùng cho multi-scale tiling)


# ============================================================================
# Phân loại nội dung — chỉ dùng text label, không gọi API
# ============================================================================

# Pattern luyện chữ: cùng cụm ký tự lặp ≥ 3 lần liên tiếp ("M M M M", "bà bà bà")
_REPEAT_PATTERN = re.compile(
    r"(?:^|\s)(\S+)(?:\s+\1){2,}",  # nhóm \1 lặp ≥ 2 lần thêm (tổng ≥ 3)
    re.UNICODE,
)

# Keyword hành chính / công văn — normalize trước khi match
_ADMIN_KW = {
    "cộng hòa", "cộng hoà", "cộng hòa xã hội", "cộng hoà xã hội",
    "biên bản", "ubnd", "uỷ ban nhân dân", "ủy ban nhân dân",
    "nghị định", "quyết định", "thông báo", "đơn xin",
    "độc lập - tự do", "độc lập tự do",
    "chủ tịch", "phó chủ tịch", "giám đốc",
    "căn cứ", "điều", "khoản",
    "số:", "v/v:", "v/v",
    "hội đồng nhân dân", "mặt trận tổ quốc",
    "báo cáo", "tờ trình", "công văn",
    "giấy chứng nhận", "giấy chứng minh",
}

# Ký hiệu toán / khoa học
_MATH_SYMBOLS = re.compile(
    r"[=≥≤≠±∞∑∫√Δδ→⇒∈∉⊂⊃∀∃]"
    r"|\d+\s*[+\-×÷]\s*\d+"               # phép tính: 2 + 3
    r"|\d+/\d+"                             # phân số: 2/3
    r"|\b(?:cm|dm|km|mm|m²|m³|kg|mg|ml|Hz)\b"  # đơn vị
    r"|\b(?:sin|cos|tan|log|lim|max|min)\b"
    r"|\^\d"                                # lũy thừa: x^2
    r"|x²|x³"
    r"|\b[A-Z]{1,2}\s*=\s*\d"               # biến = số: a = 5
)
_MATH_KW = re.compile(
    r"\b(?:phương trình|bất phương trình|tam giác|hình (?:vuông|tròn|thang|chữ nhật|bình hành)"
    r"|diện tích|chu vi|thể tích|bán kính|đường kính"
    r"|nguyên tử|phân tử|hóa trị|oxit|axit|bazơ"
    r"|tính|giải|chứng minh|biểu thức|đa thức|nghiệm)\b",
    re.IGNORECASE,
)

# Từ tiếng Anh phổ biến (loại trừ từ xuất hiện trong cả 2 ngôn ngữ)
_EN_WORDS = re.compile(
    r"\b(?:the|is|are|was|were|have|has|had|will|would|can|could"
    r"|for|and|but|not|you|all|her|his|they|them|this|that"
    r"|with|from|about|what|when|where|which|how|who"
    r"|because|before|after|between|should|must|might"
    r"|very|much|many|some|any|more|most|other|each"
    r"|homework|exercise|answer|question|example|practice"
    r"|write|read|speak|listen|complete|choose|fill)\b",
    re.IGNORECASE,
)


def classify_content_type(label_text: str) -> str:
    """
    Phân loại thể loại nội dung từ ground truth text.

    Trả về 1 trong:
      - "luyện_chữ"      : tập viết, tô chữ lặp lại
      - "tiếng_anh"      : bài tập / đoạn văn tiếng Anh
      - "hành_chính"     : công văn, biên bản, quyết định
      - "toán_khoa_học"  : bài tập toán, lý, hóa
      - "thơ_văn_vần"    : thơ, ca dao, tục ngữ
      - "bài_văn"        : bài nghị luận, kể chuyện dài
      - "ghi_chú"        : text ngắn < 80 ký tự
      - "văn_bản_chung"  : mặc định

    Ưu tiên từ trên xuống — loại đặc trưng nhất xét trước.
    """
    text = (label_text or "").strip()
    if not text:
        return "ghi_chú"

    text_lower = text.lower()
    text_len = len(text)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    num_lines = len(lines)
    words = text_lower.split()
    num_words = len(words)

    # ── 1. Luyện chữ: ký tự / cụm từ lặp lại liên tiếp ─────────────────────
    if num_words >= 3:
        # Đếm unique words — nếu tỉ lệ unique thấp thì là luyện chữ
        unique_words = set(words)
        unique_ratio = len(unique_words) / num_words
        if unique_ratio < 0.25 and num_words >= 4:
            return "luyện_chữ"
        if _REPEAT_PATTERN.search(text):
            # Thêm điều kiện: text ngắn HOẶC phần lặp chiếm phần lớn
            if text_len < 200 or unique_ratio < 0.4:
                return "luyện_chữ"

    # ── 2. Tiếng Anh: tỉ lệ từ tiếng Anh ≥ 40% ────────────────────────────
    en_matches = len(_EN_WORDS.findall(text_lower))
    if num_words >= 5 and en_matches / num_words >= 0.30:
        return "tiếng_anh"

    # ── 3. Hành chính: ≥ 2 keyword đặc trưng ────────────────────────────────
    admin_hits = sum(1 for kw in _ADMIN_KW if kw in text_lower)
    if admin_hits >= 2:
        return "hành_chính"
    # Trường hợp mạnh: "Cộng hòa xã hội chủ nghĩa" ở đầu
    if text_lower.startswith("cộng h") or text_lower.startswith("cộng ho"):
        return "hành_chính"

    # ── 4. Toán / Khoa học: mật độ ký hiệu + keyword ───────────────────────
    math_sym_hits = len(_MATH_SYMBOLS.findall(text))
    math_kw_hits = len(_MATH_KW.findall(text_lower))
    if math_sym_hits >= 3 or (math_sym_hits >= 1 and math_kw_hits >= 1):
        return "toán_khoa_học"
    # Bài toán kiểu "Bài 1:", "Câu 2:" kèm số liệu
    if re.search(r"(?:bài|câu)\s*\d+", text_lower) and math_sym_hits >= 1:
        return "toán_khoa_học"

    # ── 5. Thơ / Văn vần: nhiều dòng ngắn ──────────────────────────────────
    if num_lines >= 4:
        avg_line_len = sum(len(ln) for ln in lines) / num_lines
        if avg_line_len < 45 and text_len < 600:
            return "thơ_văn_vần"

    # ── 6. Bài văn dài ─────────────────────────────────────────────────────
    if text_len >= 300:
        return "bài_văn"

    # ── 7. Ghi chú ngắn ───────────────────────────────────────────────────
    if text_len < 80:
        return "ghi_chú"

    # ── 8. Mặc định ───────────────────────────────────────────────────────
    return "văn_bản_chung"


def load_train_metadata(metadata_csv: str) -> dict[str, str]:
    """Load file metadata CSV đã tạo bởi classify_train.py → dict {sample_id: content_type}."""
    mapping: dict[str, str] = {}
    path = Path(metadata_csv)
    if not path.exists():
        return mapping
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[row["sample_id"]] = row.get("content_type", "")
    return mapping


# ============================================================================
# Load
# ============================================================================

def load_dataset(
    images_dir: str,
    labels_dir: str,
    split: str = "val",
    sample_size: Optional[int] = None,
    random_seed: int = 42,
    analyze_quality: bool = True,
    exclude_ids: Optional[set] = None,
    include_ids: Optional[set] = None,
) -> list[DataSample]:
    """
    Load dataset từ cặp thư mục images + labels.

    Args:
        images_dir: Thư mục gốc chứa ảnh (có subdir train/val)
        labels_dir: Thư mục gốc chứa labels (có subdir train/val)
        split: "train" hoặc "val"
        sample_size: Số lượng ảnh cần lấy (None = lấy hết)
        random_seed: Seed cho random sampling
        analyze_quality: Đo chất lượng ảnh (cần cho slice robustness)
        exclude_ids: Bỏ các ảnh này TRƯỚC khi lấy mẫu — dùng để không chấm lại ảnh đã
            eval xong, nên mỗi lần chạy mới lấy đúng N ảnh chưa từng chạy.
        include_ids: Chỉ xét đúng các ảnh này và bỏ qua sampling — dùng cho
            --report-only để dựng lại chính xác tập ảnh đã có kết quả.
    """
    img_dir = Path(images_dir) / split
    lbl_dir = Path(labels_dir) / split

    if not img_dir.exists():
        raise FileNotFoundError(f"Thư mục ảnh không tồn tại: {img_dir}")
    if not lbl_dir.exists():
        raise FileNotFoundError(f"Thư mục labels không tồn tại: {lbl_dir}")

    image_files = sorted(
        [f for f in img_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda f: _sort_key(f.stem),
    )

    console.print(
        f"[blue]📁[/blue] Tìm thấy [bold]{len(image_files)}[/bold] ảnh trong {img_dir}"
    )

    if include_ids is not None:
        image_files = [f for f in image_files if f.stem in include_ids]
        console.print(
            f"[blue]🎯[/blue] Giới hạn trong [bold]{len(image_files)}[/bold] ảnh chỉ định"
        )

    if exclude_ids:
        before = len(image_files)
        image_files = [f for f in image_files if f.stem not in exclude_ids]
        skipped = before - len(image_files)
        if skipped:
            console.print(
                f"[blue]⏭[/blue] Bỏ [bold]{skipped}[/bold] ảnh đã eval xong, "
                f"còn [bold]{len(image_files)}[/bold] ảnh chưa chạy"
            )
        if not image_files:
            console.print(
                "[yellow]⚠[/yellow] Mọi ảnh trong split này đã eval xong — "
                "không còn ảnh mới để chạy"
            )

    if sample_size is not None and sample_size < len(image_files):
        rng = random.Random(random_seed)
        image_files = rng.sample(image_files, sample_size)
        image_files.sort(key=lambda f: _sort_key(f.stem))
        console.print(
            f"[blue]🎲[/blue] Random sample [bold]{sample_size}[/bold] ảnh "
            f"(seed={random_seed})"
        )

    samples: list[DataSample] = []
    skipped = 0

    for img_path in image_files:
        sample_id = img_path.stem
        label_path = lbl_dir / f"{sample_id}.txt"

        if not label_path.exists():
            skipped += 1
            continue

        try:
            label_text = label_path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            label_text = label_path.read_text(encoding="utf-8-sig").strip()

        if not label_text:
            skipped += 1
            continue

        samples.append(DataSample(
            sample_id=sample_id,
            image_path=str(img_path),
            label_text=label_text,
            quality=analyze_image(img_path) if analyze_quality else {},
        ))

    if skipped:
        console.print(f"[yellow]⚠[/yellow] Bỏ qua {skipped} ảnh (thiếu label hoặc label rỗng)")

    console.print(f"[green]✓[/green] Loaded [bold]{len(samples)}[/bold] samples từ split '{split}'")
    return samples


def _sort_key(stem: str):
    """Sort theo số nếu được, fallback theo tên."""
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


# ============================================================================
# Chất lượng ảnh (robustness thụ động — miễn phí, trên ảnh thật)
# ============================================================================

def analyze_image(path) -> dict:
    """
    Đo 4 thuộc tính ảnh, dùng để bucket robustness:
      sharpness  variance của Laplacian — THẤP = mờ
      brightness mean grayscale 0..255 — THẤP = thiếu sáng
      contrast   std grayscale         — THẤP = ảnh bạc màu / scan kém
      pixels     w*h                   — THẤP = độ phân giải thấp

    ponytail: không đo góc nghiêng (skew) vì cần OpenCV/scipy chỉ để lấy 1 số đo.
    Muốn đo ảnh nghiêng thì dùng variant "skew" của make_degraded_variants().
    """
    try:
        with Image.open(path) as im:
            a = np.asarray(im.convert("L"), dtype=np.float32)
        h, w = a.shape
    except Exception as e:  # ảnh lỗi → không có quality, vẫn benchmark được
        console.print(f"[yellow]⚠[/yellow] Không đọc được ảnh {path}: {e}")
        return {}

    if h >= 3 and w >= 3:
        lap = (
            a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
        )
        sharpness = float(lap.var())
    else:
        sharpness = 0.0

    return {
        "width": w,
        "height": h,
        "pixels": w * h,
        "sharpness": round(sharpness, 2),
        "brightness": round(float(a.mean()), 2),
        "contrast": round(float(a.std()), 2),
    }


# ============================================================================
# Robustness chủ động — sinh ảnh xấu có kiểm soát
# ============================================================================

def _blur(im: Image.Image) -> Image.Image:
    return im.filter(ImageFilter.GaussianBlur(radius=max(1.0, min(im.size) / 120)))


def _skew(im: Image.Image) -> Image.Image:
    return im.rotate(5, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)


def _lowlight(im: Image.Image) -> Image.Image:
    im = ImageEnhance.Brightness(im).enhance(0.45)
    return ImageEnhance.Contrast(im).enhance(0.6)


def _lowres(im: Image.Image) -> Image.Image:
    small = im.resize((max(1, im.width // 3), max(1, im.height // 3)), Image.BILINEAR)
    return small.resize(im.size, Image.NEAREST)


# name -> (transform, jpeg_quality). jpeg_quality thấp = mô phỏng scan/ảnh nén rẻ.
DEGRADATIONS = {
    "blur": (_blur, 90),
    "skew": (_skew, 90),
    "lowlight": (_lowlight, 90),
    "lowres": (_lowres, 90),
    "jpeg_artifact": (lambda im: im, 15),
}


def make_degraded_variants(
    samples: list[DataSample],
    out_dir: str,
    variants: Optional[list[str]] = None,
) -> list[DataSample]:
    """
    Với mỗi sample, sinh 1 ảnh cho mỗi degradation và trả list DataSample mới
    (KHÔNG gồm ảnh gốc — caller tự nối nếu muốn so sánh).

    sample_id của variant = "{id}@{variant}" để report gom nhóm được.
    Ảnh đã tồn tại thì bỏ qua, nên chạy lại không tốn công.
    """
    names = variants or list(DEGRADATIONS)
    unknown = [n for n in names if n not in DEGRADATIONS]
    if unknown:
        raise ValueError(f"Degradation không tồn tại: {unknown}. Có: {list(DEGRADATIONS)}")

    root = Path(out_dir)
    out: list[DataSample] = []

    for name in names:
        transform, quality = DEGRADATIONS[name]
        vdir = root / name
        vdir.mkdir(parents=True, exist_ok=True)

        for s in samples:
            dst = vdir / f"{s.sample_id}.jpg"
            if not dst.exists():
                try:
                    with Image.open(s.image_path) as im:
                        transform(im.convert("RGB")).save(dst, "JPEG", quality=quality)
                except Exception as e:
                    console.print(f"[yellow]⚠[/yellow] Skip {name}/{s.sample_id}: {e}")
                    continue

            out.append(DataSample(
                sample_id=f"{s.sample_id}@{name}",
                image_path=str(dst),
                label_text=s.label_text,
                variant=name,
                quality=analyze_image(dst),
            ))

    console.print(
        f"[blue]🧪[/blue] Robustness: {len(out)} ảnh biến thể "
        f"({len(names)} loại × {len(samples)} ảnh) tại {root}"
    )
    return out


def _self_check():
    """Chạy: python -m src.dataset"""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        # Ảnh sắc nét (checkerboard) vs ảnh phẳng → sharpness phải chênh rõ
        sharp = (np.indices((60, 60)).sum(axis=0) % 2) * 255
        Image.fromarray(sharp.astype("uint8")).save(td / "sharp.png")
        Image.new("L", (60, 60), color=128).save(td / "flat.png")

        qs = analyze_image(td / "sharp.png")
        qf = analyze_image(td / "flat.png")
        assert qs["sharpness"] > qf["sharpness"], (qs, qf)
        assert qf["brightness"] == 128 and qf["contrast"] == 0
        assert qs["pixels"] == 3600

        s = DataSample("x", str(td / "sharp.png"), "abc")
        variants = make_degraded_variants([s], str(td / "deg"))
        assert len(variants) == len(DEGRADATIONS)
        assert {v.variant for v in variants} == set(DEGRADATIONS)
        assert all(v.label_text == "abc" for v in variants)   # label giữ nguyên
        assert all(Path(v.image_path).exists() for v in variants)
        # blur phải làm giảm sharpness, lowlight phải làm giảm brightness
        blurred = next(v for v in variants if v.variant == "blur")
        assert blurred.quality["sharpness"] < qs["sharpness"]
        dark = next(v for v in variants if v.variant == "lowlight")
        assert dark.quality["brightness"] < qs["brightness"]

    print("dataset.py: all checks passed")


if __name__ == "__main__":
    _self_check()
