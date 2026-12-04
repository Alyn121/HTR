"""
Chunking ảnh theo DÒNG: cắt trang chữ viết tay thành từng dòng rồi OCR từng dòng.

VÌ SAO TÁCH LÀM HAI GIAI ĐOẠN
=============================
Giai đoạn 1 (detect_lines.py) hỏi model vị trí từng dòng và cache lại; giai đoạn 2
(run_benchmark.py --chunk-lines) mới OCR từng dòng. Tách ra để kiểm tra chất lượng cắt
dòng bằng mắt TRƯỚC khi tiêu quota cho giai đoạn đắt gấp ~20 lần.

VÌ SAO KHÔNG PHẢI SỬA src/inference.py
======================================
Gemini trả box_2d dưới dạng TEXT JSON, rơi đúng vào PredictionResult.prediction. Nên bước
detect chỉ là một lần chạy run_models() với prompt khác, thừa hưởng nguyên si: cấp phát
quota theo cặp (key, model), retry, phân loại 429 PerDay, resume, ghi JSONL append-only.

HỆ TOẠ ĐỘ
=========
box_2d của Gemini là [y_min, x_min, y_max, x_max] — THỨ TỰ Y TRƯỚC — chuẩn hoá 0..1000 theo
TỪNG CHIỀU ĐỘC LẬP, không giữ tỉ lệ ảnh. Nên quy đổi hai chiều riêng:
    x_px = x/1000 * width,  y_px = y/1000 * height
LineBox trong module này thì ngược lại: luôn là PIXEL và theo thứ tự (x0, y0, x1, y1) cho
khớp PIL.Image.crop().
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw
from rich.console import Console

from .dataset import DataSample
from .inference import PredictionResult

console = Console()

LINE_ID_SEP = "@L"
LINECHUNK_SUFFIX = "+linechunk"

# Bóc từ '[' đầu tiên tới ']' cuối cùng: model hay bọc JSON trong ```json ... ```
_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)


@dataclass
class LineBox:
    """Box một dòng chữ, toạ độ PIXEL trên ảnh gốc."""
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class ManifestEntry:
    """Một ảnh đã detect xong: box, crop và cờ fallback."""
    sample_id: str
    width: int
    height: int
    n_lines: int
    boxes: list            # [[x0, y0, x1, y1], ...]
    crops: list            # đường dẫn file crop, cùng thứ tự với boxes
    fallback: bool
    # Default "" (không phải bắt buộc): manifest cũ ghi TRƯỚC khi field này tồn tại vẫn
    # phải load() được thay vì ném TypeError. "" cũng khác mọi detector_model thật, nên
    # entry cũ tự động bị coi là "khác detector đang chạy" ⇒ được detect lại đúng ý.
    detector: str = ""
    detected_at: str = ""

    @property
    def line_boxes(self) -> list[LineBox]:
        return [LineBox(*b) for b in self.boxes]


class Manifest:
    """
    manifest.jsonl append-only: mỗi ảnh detect xong ghi thêm một dòng.

    Cùng nguyên tắc với RawStore trong src/inference.py và vì cùng lý do: ghi lại cả file
    sau mỗi ảnh vừa xoá lịch sử vừa là I/O O(n²), còn append thì Ctrl+C giữa chừng không
    mất phần đã làm. Đọc lại giữ dòng MỚI NHẤT theo sample_id nên detect lại một ảnh chỉ
    cần ghi thêm, không phải sửa file.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, entry: ManifestEntry) -> None:
        if not entry.detected_at:
            entry.detected_at = datetime.now().isoformat(timespec="seconds")
        line = json.dumps(asdict(entry), ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()

    def load(self) -> dict[str, ManifestEntry]:
        """{sample_id: entry}, giữ dòng mới nhất. File chưa có → {}."""
        if not self.path.exists():
            return {}
        known = {f.name for f in fields(ManifestEntry)}
        out: dict[str, ManifestEntry] = {}
        # Theo khuôn mẫu RawStore: try/except OSError bao quanh toàn bộ vòng đọc,
        # vì file bị khoá hoặc lỗi đĩa giữa lúc đọc sẽ ném exception chứ không phải JSONDecodeError.
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for n, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        console.print(
                            f"[yellow]⚠[/yellow] Bỏ dòng {n} hỏng trong {self.path.name}"
                        )
                        continue
                    sid = str(row.get("sample_id") or "").strip()
                    if sid:
                        out[sid] = ManifestEntry(
                            **{k: v for k, v in row.items() if k in known}
                        )
        except OSError as e:
            console.print(f"[yellow]⚠[/yellow] Không đọc được {self.path}: {e}")
            return {}
        return out


def filter_boxes(
    boxes: list[LineBox],
    img_height: int,
    min_ratio: float = 0.01,
    max_ratio: float = 0.90,
) -> list[LineBox]:
    """
    Bỏ box nhiễu: quá thấp (chấm mực, nét thừa) hoặc quá cao (model trả box CẢ TRANG thay
    vì từng dòng). Bỏ luôn box bị bẹp ngang do làm tròn về pixel.
    """
    lo, hi = min_ratio * img_height, max_ratio * img_height
    return [b for b in boxes if b.x1 > b.x0 and lo <= b.height <= hi]


def merge_same_line_boxes(
    boxes: list[LineBox],
    overlap_ratio: float = 0.5,
) -> list[LineBox]:
    """
    Gộp các box thuộc CÙNG một dòng thành một box bao ngoài, trả về đã sắp trên → dưới.

    Bắt buộc phải có: model đôi khi trả theo TỪ dù prompt yêu cầu theo dòng. Không gộp thì
    một ảnh sinh ra hàng trăm crop mức-từ, và giai đoạn 2 nhân số request lên hàng chục lần
    — đủ để đốt sạch quota ngày trong vài phút.

    Tiêu chí cùng dòng: phần chồng lấn theo trục DỌC > overlap_ratio × chiều cao box thấp hơn.
    """
    out: list[LineBox] = []
    for b in sorted(boxes, key=lambda b: b.y0):
        if out:
            cur = out[-1]
            overlap = min(cur.y1, b.y1) - max(cur.y0, b.y0)
            if overlap > overlap_ratio * min(cur.height, b.height):
                out[-1] = LineBox(
                    x0=min(cur.x0, b.x0), y0=min(cur.y0, b.y0),
                    x1=max(cur.x1, b.x1), y1=max(cur.y1, b.y1),
                )
                continue
        out.append(b)
    return out


def merge_multi_pass_boxes(
    boxes1: list[LineBox],
    boxes2: list[LineBox],
    overlap_ratio: float = 0.7,
) -> list[LineBox]:
    """
    Gộp kết quả detect từ 2 lượt (multi-pass):
    - Dòng xuất hiện ở cả 2 lượt (overlap dọc > overlap_ratio): gộp thành một box bao ngoài (union)
    - Dòng chỉ xuất hiện ở 1 trong 2 lượt: GIỮ NGUYÊN (không bỏ sót bất kỳ dòng nào)
    - Sắp xếp lại từ trên xuống dưới và gộp chồng lấn nếu cần.
    """
    if not boxes1:
        return list(boxes2)
    if not boxes2:
        return list(boxes1)

    used2 = [False] * len(boxes2)
    merged: list[LineBox] = []

    for b1 in boxes1:
        cur_x0, cur_y0, cur_x1, cur_y1 = b1.x0, b1.y0, b1.x1, b1.y1
        for j, b2 in enumerate(boxes2):
            overlap_y = min(cur_y1, b2.y1) - max(cur_y0, b2.y0)
            min_h = min(cur_y1 - cur_y0, b2.height)
            if min_h > 0 and overlap_y > overlap_ratio * min_h:
                cur_x0 = min(cur_x0, b2.x0)
                cur_y0 = min(cur_y0, b2.y0)
                cur_x1 = max(cur_x1, b2.x1)
                cur_y1 = max(cur_y1, b2.y1)
                used2[j] = True
        merged.append(LineBox(cur_x0, cur_y0, cur_x1, cur_y1))

    for j, b2 in enumerate(boxes2):
        if not used2[j]:
            merged.append(b2)

    merged.sort(key=lambda b: b.y0)
    return merge_same_line_boxes(merged, overlap_ratio=0.5)


def parse_boxes(text: str, width: int, height: int) -> list[LineBox]:
    """
    Bóc mảng JSON box_2d từ text model trả về và đổi sang pixel.

    Box sai định dạng bị BỎ QUA chứ không làm hỏng cả ảnh: model chỉ cần lỗi một phần tử
    là mất trắng cả trang nếu ta ném lỗi ở đây.
    """
    m = _JSON_ARRAY.search(text or "")
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []

    out: list[LineBox] = []
    for item in items:
        raw = item.get("box_2d") if isinstance(item, dict) else item
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            continue
        try:
            y0n, x0n, y1n, x1n = (float(v) for v in raw)
        except (TypeError, ValueError):
            continue
        if not all(0 <= v <= 1000 for v in (y0n, x0n, y1n, x1n)):
            continue
        if y0n >= y1n or x0n >= x1n:
            continue
        out.append(LineBox(
            x0=int(x0n / 1000 * width),
            y0=int(y0n / 1000 * height),
            x1=int(x1n / 1000 * width),
            y1=int(y1n / 1000 * height),
        ))
    return out


def pad_and_clamp(
    boxes: list[LineBox],
    width: int,
    height: int,
    pad_ratio: float = 0.15,
) -> list[LineBox]:
    """
    Nới box ra pad_ratio × chiều cao dòng mỗi phía rồi kẹp vào biên ảnh.

    Padding không phải để cho đẹp: cắt sát quá là mất dấu thanh phía trên và nét móc phía
    dưới, mà mất dấu thanh trong tiếng Việt là mất nghĩa ("ma" ≠ "mà" ≠ "mã").
    """
    out: list[LineBox] = []
    for b in boxes:
        pad = int(b.height * pad_ratio)
        out.append(LineBox(
            x0=max(0, b.x0 - pad),
            y0=max(0, b.y0 - pad),
            x1=min(width, b.x1 + pad),
            y1=min(height, b.y1 + pad),
        ))
    return out


def clip_adjacent_overlap(boxes: list[LineBox]) -> list[LineBox]:
    """
    Cắt chồng lấn DỌC giữa các box liền kề (sau padding), chia tại midpoint.

    Padding nới mỗi box lên/xuống để giữ dấu thanh, nhưng trên ảnh 448px với 14 dòng, hai box
    liền kề nới vào nhau là chồng — cùng một vùng pixel bị crop vào CẢ HAI dòng, model đọc
    lặp, text ghép bị duplicate. Cắt ở giữa vùng chồng: mỗi dòng giữ nửa, không ai mất hết.
    """
    if len(boxes) <= 1:
        return boxes
    out = [LineBox(b.x0, b.y0, b.x1, b.y1) for b in boxes]
    for i in range(len(out) - 1):
        cur, nxt = out[i], out[i + 1]
        if cur.y1 > nxt.y0:  # chồng nhau
            mid = (cur.y1 + nxt.y0) // 2
            out[i] = LineBox(cur.x0, cur.y0, cur.x1, mid)
            out[i + 1] = LineBox(nxt.x0, mid, nxt.x1, nxt.y1)
    return out


def normalize_boxes(
    text: str,
    width: int,
    height: int,
    *,
    pad_ratio: float = 0.15,
    min_ratio: float = 0.01,
    max_ratio: float = 0.90,
    overlap_ratio: float = 0.5,
    max_lines: int = 80,
    min_crop_height: int = 0,
    single_box_area_threshold: float = 0.85,
    text_verify: str | None = None,
    multi_pass_overlap_ratio: float = 0.7,
) -> tuple[list[LineBox], bool]:
    """
    Chuỗi đầy đủ: parse → lọc nhiễu → gộp cùng dòng (đã sắp trên→dưới) →
    (nếu có text_verify: gộp multi-pass) → padding → kiểm tra fallback hậu padding →
    clip chồng lấn.

    Trả (boxes, fallback). fallback=True nghĩa là KHÔNG tin được kết quả detect, và box trả
    về là đúng một box phủ cả ảnh — tức ảnh đó chạy giai đoạn 2 y hệt pipeline toàn trang.
    Nhờ vậy hai pipeline luôn có cùng số ảnh để so sánh.

    Bốn điều kiện fallback:
      1. Không parse được box / quá nhiều box (> max_lines)       — detect thất bại
      2. Đa số box là box dọc (height > 1.5 * width)              — lỗi nhầm trục toạ độ (x↔y)
      3. Sau padding có box phủ ≥ single_box_area_threshold ảnh   — detect sai / ảnh bị xoay
      4. Chiều cao trung bình crop < min_crop_height pixel        — ảnh quá nhỏ để chunk (0 = tắt)
    """
    _full = [LineBox(0, 0, width, height)]

    boxes1 = parse_boxes(text, width, height)
    boxes1 = filter_boxes(boxes1, height, min_ratio, max_ratio)

    # Chống lỗi nhầm trục (x↔y) / box dọc trên kết quả detect thô:
    # Dòng chữ viết tay bình thường luôn có chiều rộng > chiều cao.
    # Nếu ≥40% số box bị dọc (height > 1.5 * width) thì chắc chắn detector nhầm trục → fallback.
    if len(boxes1) >= 2 and sum(1 for b in boxes1 if b.height > 1.5 * (b.x1 - b.x0)) > len(boxes1) * 0.4:
        return _full, True

    boxes1 = merge_same_line_boxes(boxes1, overlap_ratio)

    if text_verify:
        boxes2 = parse_boxes(text_verify, width, height)
        boxes2 = filter_boxes(boxes2, height, min_ratio, max_ratio)
        if len(boxes2) >= 2 and sum(1 for b in boxes2 if b.height > 1.5 * (b.x1 - b.x0)) > len(boxes2) * 0.4:
            boxes = boxes1
        else:
            boxes2 = merge_same_line_boxes(boxes2, overlap_ratio)
            boxes = merge_multi_pass_boxes(boxes1, boxes2, overlap_ratio=multi_pass_overlap_ratio)
    else:
        boxes = boxes1

    if not boxes or len(boxes) > max_lines:
        return _full, True

    padded = pad_and_clamp(boxes, width, height, pad_ratio)

    # FIX 1: Box phủ quá lớn so với diện tích trang (≥ single_box_area_threshold) →
    # detector trả cả trang thay vì từng dòng, hoặc ảnh bị xoay tạo box dị thường.
    if any((b.x1 - b.x0) * (b.y1 - b.y0) >= single_box_area_threshold * width * height for b in padded):
        return _full, True

    # FIX 2: crop quá nhỏ → hallucination nặng vì thiếu pixel + thiếu ngữ cảnh.
    # Trên ảnh 448px / 20 dòng, mỗi crop chỉ cao ~22px — model không đủ chi tiết để phân
    # biệt dấu thanh tiếng Việt và hay bịa text ("Luyện nét chữ" → "L'amour est un chic").
    if min_crop_height > 0:
        avg_h = sum(b.height for b in padded) / len(padded)
        if avg_h < min_crop_height:
            return _full, True

    # FIX 3: clip chồng lấn giữa box liền kề — padding khiến cùng vùng pixel bị crop vào
    # 2 dòng, model đọc lặp, text ghép bị duplicate.
    padded = clip_adjacent_overlap(padded)

    return padded, False


def crop_lines(
    image_path: str,
    boxes: list[LineBox],
    out_dir: str | Path,
    force: bool = False,
) -> list[str]:
    """
    Cắt từng dòng ra file `{i:03d}.jpg` trong out_dir, trả danh sách đường dẫn.

    File đã tồn tại thì bỏ qua, và chỉ mở ảnh gốc khi thật sự còn dòng phải cắt — chạy lại
    trên 3048 ảnh gần như không tốn gì.

    force=True: XOÁ SẠCH mọi file .jpg đang có trong out_dir rồi cắt lại toàn bộ từ `boxes`.
    Bắt buộc phải có: khi box đổi (detector mới, hoặc chỉnh pad_ratio rồi --recrop), crop cũ
    trên đĩa vẫn mở ra được — trông vẫn là ảnh hợp lệ — nhưng không còn khớp toạ độ trong
    manifest nữa, sai lệch âm thầm không có gì báo động. Ghi đè không đủ: nếu lượt trước có
    nhiều dòng hơn lượt này (VD 21 → 9), các file thừa `009.jpg..020.jpg` sẽ nằm lại làm rác
    và bị hiểu nhầm là crop hợp lệ của lượt mới. Nên phải XOÁ trước khi cắt lại, và chỉ xoá
    đúng `*.jpg` trong thư mục CỦA RIÊNG ảnh này — không đụng thư mục nào khác.

    Đánh số 3 chữ số để sắp xếp theo CHUỖI vẫn ra đúng thứ tự dòng, tránh bẫy "10" đứng
    trước "9" khi ghép lại ở giai đoạn 2.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for f in out_dir.glob("*.jpg"):
            f.unlink()
    paths = [out_dir / f"{i:03d}.jpg" for i in range(len(boxes))]

    todo = [(p, b) for p, b in zip(paths, boxes) if not p.exists()]
    if todo:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            for p, b in todo:
                rgb.crop(b.as_tuple()).save(p, "JPEG", quality=95)

    return [str(p) for p in paths]


def draw_preview(image_path: str, boxes: list[LineBox], out_path: str | Path) -> None:
    """
    Vẽ box + số thứ tự dòng lên ảnh gốc để kiểm tra chất lượng cắt dòng BẰNG MẮT trước khi
    tiêu quota cho giai đoạn 2. Không gọi API.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        canvas = im.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        for i, b in enumerate(boxes):
            draw.rectangle(b.as_tuple(), outline=(255, 0, 0), width=3)
            draw.text((b.x0 + 4, b.y0 + 2), str(i), fill=(255, 0, 0))
        canvas.save(out_path, "JPEG", quality=85)


def expand_to_line_samples(entry: ManifestEntry) -> list[DataSample]:
    """
    Biến một ảnh đã detect thành danh sách DataSample mức DÒNG, để chạy qua run_models()
    y như ảnh thường — nhờ vậy thừa hưởng nguyên si quota, retry và resume.

    label_text để RỖNG vì không có ground truth mức dòng. calculate_sample_metrics gắn
    failure_mode="empty_reference" cho ref rỗng, và calculate_aggregate_metrics loại đúng
    nhóm đó ra, nên các dòng lẻ KHÔNG làm bẩn số liệu tổng hợp.

    content_type "" (rỗng) cho dòng THẬT → rơi vào khoá prompt "default" (chính là
    LINE_PROMPT, prompt 1-DÒNG). Dùng prompt theo thể loại (bài_văn, hành_chính...) là sai,
    vì chúng đều mô tả một trang đầy đủ và sẽ xui model bịa thêm phần không có trong crop.

    NHƯNG khi entry.fallback=True, "crop" duy nhất của ảnh đó thật ra là CẢ TRANG (xem
    normalize_boxes: fallback trả về đúng 1 box phủ hết ảnh) — không phải một dòng. Nếu vẫn
    để content_type="" thì nó ăn nhầm LINE_PROMPT ("Ảnh này là MỘT DÒNG...") trên một trang
    có thể tới 40 dòng, trong khi spec (mục 6) yêu cầu ảnh fallback phải chạy Y HỆT pipeline
    toàn trang. Nên gán content_type="fullpage" — một khoá riêng để _run_chunked() trỏ nó
    sang đúng prompt toàn trang mặc định của config (cfg["prompts"]["default"]) thay vì
    LINE_PROMPT.
    """
    content_type = "fullpage" if entry.fallback else ""
    return [
        DataSample(
            sample_id=f"{entry.sample_id}{LINE_ID_SEP}{i:03d}",
            image_path=crop,
            label_text="",
            variant="linechunk",
            content_type=content_type,
        )
        for i, crop in enumerate(entry.crops)
    ]


def merge_chunk_results(
    chunk_results: list[PredictionResult],
    manifest: dict[str, ManifestEntry],
    originals: dict[str, DataSample],
    model_name: str,
) -> tuple[list[PredictionResult], list[str]]:
    """
    Ghép kết quả mức dòng thành một PredictionResult cho mỗi ảnh.

    QUY TẮC QUAN TRỌNG: ảnh nào CHƯA đủ mọi dòng thành công thì KHÔNG sinh row.
    SampleMetrics không có field error — dòng lỗi chỉ thành failure_mode="api_error" nhưng
    VẪN được tính vào aggregate (chỉ "empty_reference" bị loại). Ghi row thiếu dòng sẽ thổi
    CER của pipeline chunk lên vì lỗi hạ tầng chứ không phải vì model đọc sai — đúng loại
    sai số đã từng đẩy CER từ 19% lên 39% (xem docstring src/inference.py).
    Bỏ qua cũng cho resume miễn phí: lần chạy sau run_models tự nhặt lại các dòng thiếu.

    Trả (merged, incomplete_ids).
    """
    by_base: dict[str, dict[int, PredictionResult]] = {}
    for r in chunk_results:
        if r.error or LINE_ID_SEP not in r.sample_id:
            continue
        base, _, idx = r.sample_id.rpartition(LINE_ID_SEP)
        try:
            by_base.setdefault(base, {})[int(idx)] = r
        except ValueError:
            continue

    merged: list[PredictionResult] = []
    incomplete: list[str] = []

    for base, entry in manifest.items():
        if base not in originals:
            continue
        got = by_base.get(base, {})

        # PHẢI SỬA 9: n_lines == 0 → range(0) rỗng nên vòng kiểm tra "đủ dòng" bên dưới coi
        # như đã đủ (any() trên rỗng = False), rồi lọt xuống `parts = []` và
        # `max(p.attempts for p in parts)` ném ValueError trên iterable rỗng — SAU KHI đã
        # tiêu quota OCR cho các ảnh khác trong cùng lượt chạy. Ảnh không có dòng nào thì
        # không có gì để ghép, nên coi thẳng là thiếu dòng.
        if entry.n_lines == 0 or any(i not in got for i in range(entry.n_lines)):
            incomplete.append(base)
            continue

        parts = [got[i] for i in range(entry.n_lines)]

        # IMPORTANT 4: prediction rỗng không đồng nghĩa "dòng thật sự trống". Bị chặn
        # SAFETY, hết MAX_TOKENS, hay NO_CANDIDATE cũng trả prediction="" nhưng KHÔNG có
        # `error` (chỉ lỗi HTTP/mạng mới gắn error) — nên trước đây các dòng này lọt qua
        # kiểm tra "đủ dòng" ở trên, rồi biến mất câm lặng ở bước lọc rỗng bên dưới, làm
        # mất nội dung thật mà quy tắc "ảnh thiếu dòng thì không ghép" không bắt được (vì
        # nó tưởng đã có đủ n_lines phần tử). Chỉ CHẤP NHẬN dòng rỗng khi finish_reason ==
        # "STOP" (crop nhiều khả năng thật sự là dòng trắng); mọi lý do khác coi cả ảnh là
        # thiếu dòng, giống hệt cách xử lý dòng lỗi API ở trên.
        if any(not p.prediction.strip() and p.finish_reason != "STOP" for p in parts):
            incomplete.append(base)
            continue

        lines = [p.prediction.strip() for p in parts if p.prediction.strip()]
        odd = sorted({p.finish_reason for p in parts
                      if p.finish_reason and p.finish_reason != "STOP"})

        merged.append(PredictionResult(
            sample_id=base,
            model_name=f"{model_name}{LINECHUNK_SUFFIX}",
            prediction="\n".join(lines),
            ground_truth=originals[base].label_text,
            # TỔNG latency các dòng = chi phí tính toán cho ảnh, KHÔNG phải wall-clock:
            # các dòng chạy song song nên thời gian thực tế thấp hơn nhiều.
            latency_ms=sum(p.latency_ms for p in parts),
            prompt_tokens=sum(p.prompt_tokens for p in parts),
            output_tokens=sum(p.output_tokens for p in parts),
            thought_tokens=sum(p.thought_tokens for p in parts),
            total_tokens=sum(p.total_tokens for p in parts),
            finish_reason="|".join(odd) or "STOP",
            variant="linechunk",
            attempts=max(p.attempts for p in parts),
        ))

    return merged, incomplete


def _self_check():
    """Chạy: py -3 -m src.chunking"""
    import tempfile

    # ── parse_boxes ────────────────────────────────────────────────────────
    W, H = 1000, 1830   # tỉ lệ hai chiều KHÁC nhau → bắt lỗi quy đổi nhầm chiều

    boxes = parse_boxes('[{"box_2d": [0, 0, 100, 500]}]', W, H)
    assert len(boxes) == 1, boxes
    # y: 100/1000*1830 = 183 ; x: 500/1000*1000 = 500
    assert boxes[0].as_tuple() == (0, 0, 500, 183), boxes[0]

    # Bọc trong markdown vẫn phải bóc được
    wrapped = '```json\n[{"box_2d": [10, 20, 60, 900]}]\n```'
    assert len(parse_boxes(wrapped, W, H)) == 1

    # Phần tử là mảng trần (không có khoá box_2d) vẫn chấp nhận
    assert len(parse_boxes('[[10, 20, 60, 900]]', W, H)) == 1

    # JSON hỏng / không có mảng → rỗng, KHÔNG ném lỗi
    assert parse_boxes("xin lỗi tôi không thấy dòng nào", W, H) == []
    assert parse_boxes('[{"box_2d": [1, 2,', W, H) == []
    assert parse_boxes("", W, H) == []

    # Box sai: ngoài 0..1000, toạ độ ngược, thiếu số → bị loại, box đúng vẫn giữ
    mixed = ('[{"box_2d": [0, 0, 100, 500]},'
             ' {"box_2d": [0, 0, 100, 1200]},'
             ' {"box_2d": [300, 0, 100, 500]},'
             ' {"box_2d": [0, 0, 100]}]')
    assert len(parse_boxes(mixed, W, H)) == 1

    # ── filter_boxes ───────────────────────────────────────────────────────
    tall = LineBox(0, 0, 900, int(0.95 * H))      # box cả trang → loại
    tiny = LineBox(0, 100, 900, 100 + 5)          # 5px < 1% * 1830 = 18px → loại
    good = LineBox(0, 200, 900, 260)
    flat = LineBox(500, 300, 500, 360)            # x0 == x1 sau khi làm tròn → loại
    kept = filter_boxes([tall, tiny, good, flat], H)
    assert kept == [good], kept

    # ── merge_same_line_boxes ──────────────────────────────────────────────
    # 3 box mức-TỪ cùng một dòng → gộp thành 1 box bao ngoài
    w1 = LineBox(50, 200, 200, 260)
    w2 = LineBox(210, 202, 400, 258)
    w3 = LineBox(410, 198, 600, 262)
    merged = merge_same_line_boxes([w3, w1, w2])   # đầu vào xáo trộn
    assert len(merged) == 1, merged
    assert merged[0].as_tuple() == (50, 198, 600, 262), merged[0]

    # Hai dòng tách biệt → giữ nguyên 2, và phải được sắp trên → dưới
    l1 = LineBox(50, 200, 900, 260)
    l2 = LineBox(50, 300, 900, 360)
    two = merge_same_line_boxes([l2, l1])
    assert len(two) == 2 and two[0].y0 < two[1].y0, two

    # Chồng nhẹ (10px trên box cao 60px = 17% < 50%) → vẫn là 2 dòng
    l3 = LineBox(50, 250, 900, 310)
    assert len(merge_same_line_boxes([l1, l3])) == 2

    # ── merge_multi_pass_boxes ─────────────────────────────────────────────
    # Pass 1: dòng 1 (100..160), dòng 2 (200..260)
    # Pass 2: dòng 1 xê xích nhẹ (105..162, overlap >70%), sót dòng 2, tìm thấy dòng 3 (300..360)
    p1 = [LineBox(50, 100, 800, 160), LineBox(50, 200, 800, 260)]
    p2 = [LineBox(40, 105, 820, 162), LineBox(50, 300, 800, 360)]
    mp_merged = merge_multi_pass_boxes(p1, p2, overlap_ratio=0.7)
    assert len(mp_merged) == 3, f"phải có 3 dòng (1 gộp, 2 giữ nguyên, 3 mới), got {len(mp_merged)}"
    # Dòng 1 phải là union: x0=40, y0=100, x1=820, y1=162
    assert mp_merged[0].as_tuple() == (40, 100, 820, 162), mp_merged[0]
    # Dòng 2 từ pass 1 không bị mất
    assert mp_merged[1].y0 == 200
    # Dòng 3 từ pass 2 không bị mất
    assert mp_merged[2].y0 == 300

    # Một trong 2 pass rỗng → giữ nguyên pass kia
    assert len(merge_multi_pass_boxes([], p2)) == 2
    assert len(merge_multi_pass_boxes(p1, [])) == 2

    # ── pad_and_clamp ──────────────────────────────────────────────────────
    # box cao 60px, pad_ratio 0.15 → nới 9px mỗi phía
    padded = pad_and_clamp([LineBox(100, 200, 900, 260)], W, H, 0.15)
    assert padded[0].as_tuple() == (91, 191, 909, 269), padded[0]

    # Sát biên: không được tràn ra ngoài ảnh
    edge = pad_and_clamp([LineBox(0, 0, W, 60), LineBox(0, H - 60, W, H)], W, H, 0.15)
    assert edge[0].x0 == 0 and edge[0].y0 == 0, edge[0]
    assert edge[1].x1 == W and edge[1].y1 == H, edge[1]

    # ── normalize_boxes ────────────────────────────────────────────────────
    good_json = '[{"box_2d": [100, 50, 140, 950]}, {"box_2d": [160, 50, 200, 950]}]'
    nb, fallback = normalize_boxes(good_json, W, H)
    assert len(nb) == 2 and not fallback, (nb, fallback)

    # JSON hỏng → fallback: đúng MỘT box phủ cả ảnh (bằng hành vi pipeline toàn trang)
    nb, fallback = normalize_boxes("không đọc được", W, H)
    assert fallback and len(nb) == 1 and nb[0].as_tuple() == (0, 0, W, H), (nb, fallback)

    # Quá nhiều dòng → nghi model trả theo từ → fallback.
    # Box phải đủ CAO để sống sót filter_boxes và đủ THƯA để không bị gộp, nếu không test
    # sẽ "pass" vì lý do khác (bị lọc hết thành rỗng) chứ không phải vì chạm max_lines.
    many = "[" + ",".join(
        '{"box_2d": [%d, 0, %d, 900]}' % (i * 90, i * 90 + 60) for i in range(10)
    ) + "]"
    nb, fallback = normalize_boxes(many, W, H, max_lines=5)
    assert fallback and len(nb) == 1, (len(nb), fallback)
    # Cùng dữ liệu đó nhưng nới trần thì phải giữ đủ 10 dòng — chứng minh 10 box này hợp lệ
    nb, fallback = normalize_boxes(many, W, H, max_lines=80)
    assert not fallback and len(nb) == 10, (len(nb), fallback)

    # ── FIX 1: single_box_area_threshold ───────────────────────────────────
    # 1 box phủ 100% ảnh (y 0→1000, x 0→1000) → fallback dù trước đây bị lọt
    full_box = '[{"box_2d": [5, 5, 995, 995]}]'  # gần 100% ảnh
    nb, fallback = normalize_boxes(full_box, W, H, single_box_area_threshold=0.85)
    assert fallback, f"1 box gần 100% ảnh phải fallback, got fallback={fallback}"
    assert nb[0].as_tuple() == (0, 0, W, H), nb[0]

    # 1 box nhỏ (30% ảnh) → KHÔNG fallback: đây là ảnh chỉ có 1 dòng thật
    small_box = '[{"box_2d": [400, 200, 500, 800]}]'  # ~6% ảnh theo diện tích (do H lớn hơn)
    nb, fallback = normalize_boxes(small_box, W, H, single_box_area_threshold=0.60)
    assert not fallback, f"1 box nhỏ KHÔNG nên fallback, got fallback={fallback}"
    assert len(nb) == 1

    # 2 box nhưng 1 box chiếm 75% ảnh (ví dụ ảnh bị xoay/detect lỗi) → PHẢI fallback
    mixed_huge = '[{"box_2d": [10, 10, 800, 950]}, {"box_2d": [850, 50, 950, 950]}]'
    nb, fallback = normalize_boxes(mixed_huge, 448, 448, single_box_area_threshold=0.60)
    assert fallback, f"2 box có 1 box chiếm >60% ảnh phải fallback, got fallback={fallback}"
    assert len(nb) == 1

    # ── FIX 2: min_crop_height ─────────────────────────────────────────────
    # 20 dòng trên ảnh nhỏ → avg crop height ~35px → fallback khi threshold=40
    small_img_json = "[" + ",".join(
        '{"box_2d": [%d, 50, %d, 950]}' % (i * 50, i * 50 + 40)
        for i in range(20)
    ) + "]"
    nb, fallback = normalize_boxes(small_img_json, 448, 448, min_crop_height=40)
    assert fallback, f"avg crop < 40px phải fallback, got fallback={fallback}"

    # Cùng dữ liệu nhưng threshold=0 (tắt) → KHÔNG fallback
    nb, fallback = normalize_boxes(small_img_json, 448, 448, min_crop_height=0)
    assert not fallback, "min_crop_height=0 KHÔNG nên fallback"

    # ── FIX 3: clip_adjacent_overlap ───────────────────────────────────────
    # 2 box chồng nhau 20px → clip tại midpoint
    overlapping = [LineBox(0, 100, 900, 220), LineBox(0, 200, 900, 320)]
    clipped = clip_adjacent_overlap(overlapping)
    assert len(clipped) == 2
    assert clipped[0].y1 == 210, f"midpoint phải là (220+200)//2=210, got {clipped[0].y1}"
    assert clipped[1].y0 == 210, f"box 2 phải bắt đầu từ midpoint, got {clipped[1].y0}"
    assert clipped[0].y1 <= clipped[1].y0, "sau clip không được chồng nhau"

    # 2 box không chồng → giữ nguyên
    separate = [LineBox(0, 100, 900, 200), LineBox(0, 300, 900, 400)]
    sep_clipped = clip_adjacent_overlap(separate)
    assert sep_clipped[0].y1 == 200 and sep_clipped[1].y0 == 300

    # 1 box → trả nguyên
    assert clip_adjacent_overlap([LineBox(0, 0, 100, 100)]) == [LineBox(0, 0, 100, 100)]

    # ── normalize_boxes: multi-pass (text_verify) ──────────────────────────
    # Pass 1: dòng 1 (100..160)
    # Pass 2: dòng 2 (200..260)
    # Multi-pass phải cho ra 2 dòng!
    p1_json = '[{"box_2d": [100, 50, 160, 950]}]'
    p2_json = '[{"box_2d": [200, 50, 260, 950]}]'
    nb_mp, fb_mp = normalize_boxes(p1_json, W, H, text_verify=p2_json)
    assert not fb_mp and len(nb_mp) == 2, f"multi-pass phải ra 2 dòng, got {len(nb_mp)}"

    # ── Vertical boxes protection (chống lỗi nhầm trục x↔y) ────────────────
    # Model trả các dải đứng (y từ 50..900, x từ 100..150) → phải fallback!
    vert_json = "[" + ",".join(
        '{"box_2d": [50, %d, 900, %d]}' % (i * 100, i * 100 + 50)
        for i in range(5)
    ) + "]"
    nb_vert, fb_vert = normalize_boxes(vert_json, W, H)
    assert fb_vert, "đa số box dọc phải kích hoạt fallback!"
    assert len(nb_vert) == 1 and nb_vert[0].as_tuple() == (0, 0, W, H)

    # ── crop_lines / draw_preview / Manifest (I/O, chạy trong thư mục tạm) ──
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        src_img = td / "page.jpg"
        Image.new("RGB", (W, H), color=(255, 255, 255)).save(src_img)

        two_lines = [LineBox(0, 100, 900, 160), LineBox(0, 300, 900, 360)]
        crops = crop_lines(str(src_img), two_lines, td / "crops" / "page")
        assert len(crops) == 2, crops
        assert all(Path(c).exists() for c in crops), crops
        with Image.open(crops[0]) as c0:
            assert c0.size == (900, 60), c0.size
        # Tên file 3 chữ số: sắp theo CHUỖI vẫn đúng thứ tự dòng (001 < 010 < 100)
        assert Path(crops[0]).name == "000.jpg" and Path(crops[1]).name == "001.jpg"

        # Chạy lại không lỗi và không đổi kết quả (đã có file thì bỏ qua)
        assert crop_lines(str(src_img), two_lines, td / "crops" / "page") == crops

        # ── force=True: box đổi (CRITICAL 1) + lượt mới ÍT dòng hơn lượt cũ (CRITICAL 2) ──
        # Lượt cũ có 2 dòng cao 60px (000.jpg, 001.jpg). Lượt mới chỉ 1 dòng, cao 200px,
        # toạ độ khác hẳn. force=True phải: (a) 000.jpg bị cắt LẠI theo box mới — không
        # phải file cũ giữ nguyên — và (b) 001.jpg (rác của lượt cũ, không còn box tương
        # ứng) phải bị XOÁ, không được nằm lại gây hiểu nhầm.
        one_line = [LineBox(0, 0, 900, 200)]
        forced = crop_lines(str(src_img), one_line, td / "crops" / "page", force=True)
        assert len(forced) == 1 and Path(forced[0]).name == "000.jpg", forced
        with Image.open(forced[0]) as c0:
            assert c0.size == (900, 200), c0.size   # (a) đã cắt lại theo box MỚI
        assert not (td / "crops" / "page" / "001.jpg").exists(), \
            "(b) file thừa của lượt cũ phải bị xoá khi force=True"

        draw_preview(str(src_img), two_lines, td / "preview.jpg")
        assert (td / "preview.jpg").exists()

        # ManifestEntry dựng từ dict THIẾU khoá "detector" (manifest.jsonl ghi từ TRƯỚC
        # khi field này tồn tại) không được ném TypeError, và phải lùi về "" — mô phỏng
        # đúng những gì Manifest.load() làm: ManifestEntry(**{k: v for k, v in row.items()
        # if k in known}), row ở đây thiếu "detector".
        legacy_row = {
            "sample_id": "9999", "width": W, "height": H, "n_lines": 1,
            "boxes": [[0, 0, W, H]], "crops": ["c/000.jpg"], "fallback": False,
        }
        legacy_entry = ManifestEntry(**legacy_row)
        assert legacy_entry.detector == "", legacy_entry.detector

        man = Manifest(td / "manifest.jsonl")
        assert man.load() == {}
        man.append(ManifestEntry(
            sample_id="10042", width=W, height=H, n_lines=2,
            boxes=[list(b.as_tuple()) for b in two_lines], crops=crops,
            fallback=False, detector="test-model",
        ))
        loaded = man.load()
        assert set(loaded) == {"10042"}, loaded
        assert loaded["10042"].n_lines == 2
        assert loaded["10042"].detected_at, "phải tự điền thời điểm detect"
        assert [b.as_tuple() for b in loaded["10042"].line_boxes] == \
               [b.as_tuple() for b in two_lines]

        # Append-only: ghi lại cùng sample_id thì bản MỚI NHẤT thắng
        man.append(ManifestEntry(
            sample_id="10042", width=W, height=H, n_lines=1,
            boxes=[[0, 0, W, H]], crops=[crops[0]],
            fallback=True, detector="test-model",
        ))
        again = man.load()
        assert len(again) == 1 and again["10042"].fallback is True, again

        # OSError handling: Manifest trỏ vào thư mục (không phải file) → load() xử lý OSError và trả {}
        # Chứng minh Manifest.load() theo khuôn mẫu RawStore: không ném exception khi file bị khoá/lỗi đĩa
        bad_manifest = Manifest(td / "is_dir")
        (td / "is_dir").mkdir()  # Tạo thư mục thay vì file
        assert bad_manifest.load() == {}, "load() phải xử lý OSError và trả {} thay vì ném exception"

    # ── expand_to_line_samples ─────────────────────────────────────────────
    entry = ManifestEntry(
        sample_id="10042", width=W, height=H, n_lines=3,
        boxes=[[0, 0, 900, 60]] * 3,
        crops=["c/000.jpg", "c/001.jpg", "c/002.jpg"],
        fallback=False, detector="test-model",
    )
    subs = expand_to_line_samples(entry)
    assert [s.sample_id for s in subs] == ["10042@L000", "10042@L001", "10042@L002"], subs
    assert all(s.label_text == "" for s in subs), "không có ground truth mức dòng"
    assert all(s.content_type == "" for s in subs), "phải rơi vào prompt 1-dòng mặc định"
    assert all(s.variant == "linechunk" for s in subs)

    # fallback: đúng 1 sub-sample trỏ vào crop cả trang, và content_type PHẢI là "fullpage"
    # (IMPORTANT 3) — nếu không nó sẽ ăn nhầm LINE_PROMPT trên một ảnh 10-40 dòng.
    fb_entry = ManifestEntry(
        sample_id="9", width=W, height=H, n_lines=1, boxes=[[0, 0, W, H]],
        crops=["c/000.jpg"], fallback=True, detector="test-model",
    )
    fb_subs = expand_to_line_samples(fb_entry)
    assert len(fb_subs) == 1
    assert fb_subs[0].content_type == "fullpage", fb_subs[0].content_type

    # ── merge_chunk_results ────────────────────────────────────────────────
    def _pred(sid, text, lat=100.0, ptok=10, otok=5, err=None, finish_reason="STOP"):
        return PredictionResult(
            sample_id=sid, model_name="m", prediction=text, ground_truth="",
            latency_ms=lat, prompt_tokens=ptok, output_tokens=otok,
            thought_tokens=1, total_tokens=ptok + otok, finish_reason=finish_reason,
            variant="linechunk", error=err,
        )

    originals = {"10042": DataSample("10042", "p.jpg", "dòng một\ndòng hai\ndòng ba")}
    man_map = {"10042": entry}

    # Đầu vào XÁO TRỘN → vẫn phải ghép đúng thứ tự dòng
    got, incomplete = merge_chunk_results(
        [_pred("10042@L002", "dòng ba"), _pred("10042@L000", "dòng một"),
         _pred("10042@L001", "dòng hai")],
        man_map, originals, "gemini-x",
    )
    assert incomplete == [], incomplete
    assert len(got) == 1, got
    assert got[0].prediction == "dòng một\ndòng hai\ndòng ba", repr(got[0].prediction)
    assert got[0].sample_id == "10042"
    assert got[0].model_name == "gemini-x+linechunk"
    assert got[0].ground_truth == "dòng một\ndòng hai\ndòng ba"
    assert got[0].prompt_tokens == 30 and got[0].output_tokens == 15
    assert got[0].latency_ms == 300.0, "latency là TỔNG các dòng"
    assert got[0].error is None

    # Dòng rỗng bị bỏ, không tạo dòng trắng giả
    got2, _ = merge_chunk_results(
        [_pred("10042@L000", "dòng một"), _pred("10042@L001", "   "),
         _pred("10042@L002", "dòng ba")],
        man_map, originals, "gemini-x",
    )
    assert got2[0].prediction == "dòng một\ndòng ba", repr(got2[0].prediction)

    # THIẾU dòng → KHÔNG sinh row (để lỗi hạ tầng không bị tính thành lỗi đọc của model)
    got3, incomplete3 = merge_chunk_results(
        [_pred("10042@L000", "dòng một"), _pred("10042@L001", "dòng hai")],
        man_map, originals, "gemini-x",
    )
    assert got3 == [] and incomplete3 == ["10042"], (got3, incomplete3)

    # Dòng LỖI cũng tính là thiếu
    got4, incomplete4 = merge_chunk_results(
        [_pred("10042@L000", "dòng một"), _pred("10042@L001", "", err="HTTP 500"),
         _pred("10042@L002", "dòng ba")],
        man_map, originals, "gemini-x",
    )
    assert got4 == [] and incomplete4 == ["10042"], (got4, incomplete4)

    # IMPORTANT 4: dòng rỗng vì bị chặn SAFETY (không có `error`, chỉ có finish_reason) vẫn
    # phải bị coi là THIẾU — không được ghép, không được âm thầm biến mất khỏi text.
    got5, incomplete5 = merge_chunk_results(
        [_pred("10042@L000", "dòng một"),
         _pred("10042@L001", "", finish_reason="SAFETY"),
         _pred("10042@L002", "dòng ba")],
        man_map, originals, "gemini-x",
    )
    assert got5 == [] and incomplete5 == ["10042"], (got5, incomplete5)

    # Tương tự với hết MAX_TOKENS
    got6, incomplete6 = merge_chunk_results(
        [_pred("10042@L000", "dòng một"),
         _pred("10042@L001", "", finish_reason="MAX_TOKENS"),
         _pred("10042@L002", "dòng ba")],
        man_map, originals, "gemini-x",
    )
    assert got6 == [] and incomplete6 == ["10042"], (got6, incomplete6)

    # Nhưng dòng rỗng với finish_reason="STOP" (crop nhiều khả năng THẬT SỰ trống) thì vẫn
    # ghép bình thường — chính là test `got2` ở trên (mặc định finish_reason="STOP") — dòng
    # đó chỉ bị loại khỏi text ghép, ảnh không bị đẩy vào incomplete.
    assert got2[0].prediction == "dòng một\ndòng ba", repr(got2[0].prediction)

    # PHẢI SỬA 9: n_lines == 0 → phải vào incomplete, KHÔNG được ném ValueError từ
    # max(p.attempts for p in parts) trên parts rỗng.
    zero_entry = ManifestEntry(
        sample_id="zero", width=W, height=H, n_lines=0, boxes=[], crops=[],
        fallback=False, detector="test-model",
    )
    originals_zero = {"zero": DataSample("zero", "p.jpg", "bất kỳ")}
    got7, incomplete7 = merge_chunk_results(
        [], {"zero": zero_entry}, originals_zero, "gemini-x",
    )
    assert got7 == [] and incomplete7 == ["zero"], (got7, incomplete7)

    # ── base_model_name ────────────────────────────────────────────────────
    from .metrics import base_model_name
    assert base_model_name("gemini-3.5-flash-lite+linechunk") == "gemini-3.5-flash-lite"
    assert base_model_name("gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"

    print("chunking.py: all checks passed")


if __name__ == "__main__":
    _self_check()
