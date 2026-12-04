"""Phân vùng bố cục cắm rút được (Full / MultiscaleTile / RuledGrid / VlmAutoLayout),
sắp xếp thứ tự đọc XY-Cut và cắt vùng có padding an toàn.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from src.blocks_flex import detect_blocks_flex
from src.blocks_v8 import bottom_handwriting_extent
from src.page_prep import split_page
from src.pipeline.backends import encode_pil_jpeg
from src.pipeline.interfaces import LayoutStrategy, VLMBackend, VLMRequest
from src.pipeline.ir import BBox, Region, RegionType
from src.tiling import compute_vertical_tile_boxes

VLM_LAYOUT_PROMPT = (
    "Phân tích bố cục trang tài liệu trong ảnh. Xác định các vùng nội dung chính "
    "(title, paragraph, text, table, form_field, formula, margin_note, figure) theo thứ tự đọc tự nhiên. "
    "Trả về DUY NHẤT một mảng JSON hợp lệ (không giải thích thêm), mỗi phần tử có dạng:\n"
    '{"type": "<loại_vùng>", "label": "<nhãn ngắn nếu có>", "bbox": [x0, y0, x1, y1]}\n'
    "Trong đó bbox là tọa độ chuẩn hóa [0..1000] theo chiều rộng và chiều cao ảnh."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def _merge_bands(intervals: list[tuple[int, int]]) -> list[tuple[int, int, list[int]]]:
    """Gộp các khoảng 1D giao nhau thành dải tách biệt kèm chỉ số phần tử thuộc mỗi dải."""
    indexed = sorted(enumerate(intervals), key=lambda item: (item[1][0], item[1][1]))
    bands: list[tuple[int, int, list[int]]] = []
    for orig_idx, (lo, hi) in indexed:
        if not bands or lo >= bands[-1][1]:
            bands.append((lo, hi, [orig_idx]))
        else:
            prev_lo, prev_hi, idxs = bands[-1]
            idxs.append(orig_idx)
            bands[-1] = (prev_lo, max(prev_hi, hi), idxs)
    return bands


def _xy_cut_order(regions: list[Region]) -> list[Region]:
    """Sắp xếp đệ quy: ưu tiên tách cột dọc (X-cut) nếu không bị vùng toàn trang chặn;
    ngược lại tách dải ngang (Y-cut) để tách tiêu đề/footer toàn trang khỏi thân nhiều cột."""
    if len(regions) <= 1:
        return list(regions)

    x_bands = _merge_bands([(r.bbox.x0, r.bbox.x1) for r in regions])
    if len(x_bands) >= 2:
        ordered: list[Region] = []
        for _, _, idxs in x_bands:
            ordered.extend(_xy_cut_order([regions[i] for i in idxs]))
        return ordered

    y_bands = _merge_bands([(r.bbox.y0, r.bbox.y1) for r in regions])
    if len(y_bands) >= 2:
        first = [regions[i] for i in y_bands[0][2]]
        rest = [regions[i] for _, _, idxs in y_bands[1:] for i in idxs]
        if len(_merge_bands([(r.bbox.x0, r.bbox.x1) for r in rest])) >= 2:
            return _xy_cut_order(first) + _xy_cut_order(rest)
        ordered = []
        for _, _, idxs in y_bands:
            ordered.extend(_xy_cut_order([regions[i] for i in idxs]))
        return ordered

    return sorted(regions, key=lambda r: (r.bbox.y0, r.bbox.x0))


def sort_reading_order(regions: Sequence[Region]) -> list[Region]:
    """Sắp xếp danh sách `Region` theo thứ tự đọc XY-Cut (đẩy `MARGIN_NOTE` xuống cuối)."""
    main = [r for r in regions if r.region_type != RegionType.MARGIN_NOTE]
    margins = sorted(
        (r for r in regions if r.region_type == RegionType.MARGIN_NOTE),
        key=lambda r: (r.bbox.y0, r.bbox.x0),
    )
    ordered = _xy_cut_order(main) + margins
    for idx, region in enumerate(ordered):
        region.reading_order = idx
    return ordered


def crop_regions(
    image: Image.Image,
    regions: Sequence[Region],
    *,
    pad_x: int = 8,
    pad_y: int = 10,
    out_dir: Path | None = None,
) -> list[Image.Image]:
    """Cắt ảnh từng vùng từ ảnh gốc độ phân giải cao với padding an toàn (không cắt cụt dấu/mũ)."""
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    crops: list[Image.Image] = []
    for region in regions:
        if region.region_type in (RegionType.PAGE, RegionType.TILE, RegionType.EXAM_CELL):
            box = region.bbox.clamp(image.width, image.height)
        else:
            box = region.bbox.pad(pad_x, pad_y, image.width, image.height)
        crop = image.crop(box.as_tuple())
        if out_dir is not None:
            dest = out_dir / f"{region.region_id}.png"
            crop.save(dest)
            region.crop_path = dest
        crops.append(crop)
    return crops


class FullPageLayout:
    """Chiến lược nguyên trang (1 vùng bao trọn toàn bộ trang)."""

    name = "full"

    def detect(self, image: Image.Image, image_path: Path, **kwargs: Any) -> list[Region]:
        return [
            Region(
                region_id="r0",
                region_type=RegionType.PAGE,
                bbox=BBox(0, 0, image.width, image.height),
                reading_order=0,
            )
        ]


class MultiscaleTileLayout:
    """Cắt trang thành các dải ngang có gối đầu (kế thừa `src.tiling`)."""

    def __init__(self, n_tiles: int = 2, overlap_ratio: float = 0.15) -> None:
        self.n_tiles = max(1, n_tiles)
        self.overlap_ratio = overlap_ratio
        self.name = f"tile_{self.n_tiles}"

    def detect(self, image: Image.Image, image_path: Path, **kwargs: Any) -> list[Region]:
        boxes = compute_vertical_tile_boxes(
            image.width, image.height, n_tiles=self.n_tiles, overlap_ratio=self.overlap_ratio
        )
        return [
            Region(
                region_id=f"t{idx}",
                region_type=RegionType.TILE,
                bbox=BBox(tb.x0, tb.y0, tb.x1, tb.y1),
                reading_order=idx,
                label=f"tile_{idx + 1}",
            )
            for idx, tb in enumerate(boxes)
        ]


class RuledGridLayout:
    """Adapter bọc `blocks_flex` + `page_prep` + `blocks_v8` (giữ nguyên SHA256 các tệp cũ)."""

    def __init__(
        self,
        kind: str = "A",
        include_margin: bool = True,
        fallback_to_tile: bool = False,
    ) -> None:
        self.kind = kind
        self.include_margin = include_margin
        self.fallback_to_tile = fallback_to_tile
        self.name = f"grid_{kind}"

    def detect(self, image: Image.Image, image_path: Path, **kwargs: Any) -> list[Region]:
        work_dir = kwargs.get("work_dir")
        active_path = Path(image_path)
        layout_meta: dict[str, Any] = {"layout": "flex"}

        if work_dir is not None:
            boxes, active_path, layout_meta = split_page(active_path, self.kind, Path(work_dir))
        else:
            boxes = detect_blocks_flex(active_path)

        if not boxes:
            if self.fallback_to_tile:
                return MultiscaleTileLayout().detect(image, image_path, **kwargs)
            return FullPageLayout().detect(image, image_path, **kwargs)

        active_w, active_h = image.size
        if active_path != Path(image_path):
            with Image.open(active_path) as prep_im:
                active_w, active_h = prep_im.size

        regions: list[Region] = []
        for idx, (y0, y1) in enumerate(boxes):
            meta: dict[str, Any] = {"cell_index": idx, "kind": self.kind}
            if idx == 0:
                meta["layout_info"] = layout_meta
                if active_path != Path(image_path):
                    meta["prepared_image_path"] = str(active_path)
            regions.append(
                Region(
                    region_id=f"c{idx}",
                    region_type=RegionType.EXAM_CELL,
                    bbox=BBox(0, y0, active_w, y1).clamp(active_w, active_h),
                    reading_order=idx,
                    metadata=meta,
                )
            )

        if self.include_margin:
            ext = bottom_handwriting_extent(active_path, boxes)
            if ext.get("has_ink") and ext.get("margin_bbox"):
                mx0, my0, mx1, my1 = ext["margin_bbox"]
                regions.append(
                    Region(
                        region_id="margin",
                        region_type=RegionType.MARGIN_NOTE,
                        bbox=BBox(mx0, my0, mx1, my1).clamp(active_w, active_h),
                        reading_order=len(regions),
                        label="ngoai_khung",
                        metadata={"margin_extent": ext},
                    )
                )
        return regions


_TYPE_ALIASES: dict[str, RegionType] = {
    "title": RegionType.TITLE,
    "heading": RegionType.TITLE,
    "header": RegionType.TITLE,
    "paragraph": RegionType.PARAGRAPH,
    "text": RegionType.TEXT,
    "table": RegionType.TABLE,
    "form_field": RegionType.FORM_FIELD,
    "field": RegionType.FORM_FIELD,
    "formula": RegionType.FORMULA,
    "equation": RegionType.FORMULA,
    "math": RegionType.FORMULA,
    "margin_note": RegionType.MARGIN_NOTE,
    "margin": RegionType.MARGIN_NOTE,
    "figure": RegionType.FIGURE,
    "exam_cell": RegionType.EXAM_CELL,
}


def parse_vlm_layout_json(raw_text: str, img_w: int, img_h: int, min_box_px: int = 16) -> list[Region]:
    """Tách mảng JSON bố cục từ phản hồi VLM và quy đổi `bbox [0..1000]` về tọa độ pixel."""
    text = (raw_text or "").strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []

    regions: list[Region] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or "bbox" not in item:
            continue
        try:
            bbox = BBox.from_norm_1000(item["bbox"], img_w, img_h)
        except (TypeError, ValueError):
            continue
        if bbox.width < min_box_px or bbox.height < min_box_px:
            continue
        raw_type = str(item.get("type") or "text").strip().lower()
        rtype = _TYPE_ALIASES.get(raw_type, RegionType.TEXT)
        label = str(item.get("label") or "").strip()
        regions.append(
            Region(
                region_id=f"r{idx}",
                region_type=rtype,
                bbox=bbox,
                label=label,
            )
        )
    return sort_reading_order(regions)


class VlmAutoLayout:
    """Layout tổng quát dùng chính VLM sinh `bbox [0..1000]` cho mọi loại ảnh/biểu mẫu."""

    name = "auto"

    def __init__(self, backend: VLMBackend | None = None, min_box_px: int = 16) -> None:
        self.backend = backend
        self.min_box_px = min_box_px

    def detect(self, image: Image.Image, image_path: Path, **kwargs: Any) -> list[Region]:
        if self.backend is None:
            return FullPageLayout().detect(image, image_path, **kwargs)
        img_bytes, mime = encode_pil_jpeg(image, max_width=1600)
        resp = self.backend.generate(
            VLMRequest(
                images=[(img_bytes, mime)],
                prompt=VLM_LAYOUT_PROMPT,
                temperature=0.0,
                max_tokens=2048,
            )
        )
        if resp.error:
            return FullPageLayout().detect(image, image_path, **kwargs)
        regions = parse_vlm_layout_json(resp.text, image.width, image.height, min_box_px=self.min_box_px)
        if not regions:
            return FullPageLayout().detect(image, image_path, **kwargs)
        return regions


def create_layout_strategy(
    name: str,
    *,
    backend: VLMBackend | None = None,
    kind: str = "A",
    n_tiles: int = 2,
    fallback_to_tile: bool = False,
) -> LayoutStrategy:
    key = name.strip().lower()
    if key == "full":
        return FullPageLayout()
    if key == "tile":
        return MultiscaleTileLayout(n_tiles=n_tiles)
    if key == "grid":
        return RuledGridLayout(kind=kind, fallback_to_tile=fallback_to_tile)
    if key == "auto":
        return VlmAutoLayout(backend=backend)
    raise ValueError(f"Layout strategy không hợp lệ: {name!r} (chọn: full | tile | grid | auto)")
