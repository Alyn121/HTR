"""Canonical Document Intermediate Representation (IR) cho pipeline OCR thống nhất.

Dùng chung cho cả văn bản tự do (GĐ1), phiếu bài giải (GĐ2), và tài liệu tổng quát
(biểu mẫu, tài liệu nhiều cột, công thức, chú thích lề).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence


class RegionType(str, Enum):
    PAGE = "page"
    TILE = "tile"
    EXAM_CELL = "exam_cell"
    TITLE = "title"
    PARAGRAPH = "paragraph"
    TEXT = "text"
    TABLE = "table"
    FORM_FIELD = "form_field"
    FORMULA = "formula"
    MARGIN_NOTE = "margin_note"
    FIGURE = "figure"


@dataclass(frozen=True)
class BBox:
    """Hộp bao tọa độ pixel `(x0, y0, x1, y1)` theo gốc ảnh."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    def clamp(self, img_w: int, img_h: int) -> BBox:
        x0 = max(0, min(int(self.x0), img_w))
        y0 = max(0, min(int(self.y0), img_h))
        x1 = max(x0, min(int(self.x1), img_w))
        y1 = max(y0, min(int(self.y1), img_h))
        return BBox(x0, y0, x1, y1)

    def pad(self, px_x: int, px_y: int, img_w: int, img_h: int) -> BBox:
        return BBox(
            self.x0 - px_x,
            self.y0 - px_y,
            self.x1 + px_x,
            self.y1 + px_y,
        ).clamp(img_w, img_h)

    def to_norm_1000(self, img_w: int, img_h: int) -> list[int]:
        if img_w <= 0 or img_h <= 0:
            return [0, 0, 0, 0]
        return [
            max(0, min(1000, round(self.x0 * 1000 / img_w))),
            max(0, min(1000, round(self.y0 * 1000 / img_h))),
            max(0, min(1000, round(self.x1 * 1000 / img_w))),
            max(0, min(1000, round(self.y1 * 1000 / img_h))),
        ]

    @classmethod
    def from_norm_1000(cls, coords: Sequence[float | int], img_w: int, img_h: int) -> BBox:
        if len(coords) != 4:
            raise ValueError(f"bbox phải có đúng 4 phần tử [x0, y0, x1, y1], nhận {len(coords)}")
        nx0, ny0, nx1, ny1 = [max(0.0, min(1000.0, float(v))) for v in coords]
        if nx1 < nx0:
            nx0, nx1 = nx1, nx0
        if ny1 < ny0:
            ny0, ny1 = ny1, ny0
        return cls(
            round(nx0 * img_w / 1000.0),
            round(ny0 * img_h / 1000.0),
            round(nx1 * img_w / 1000.0),
            round(ny1 * img_h / 1000.0),
        ).clamp(img_w, img_h)


@dataclass
class Region:
    """Một vùng nội dung đã định vị trên trang."""

    region_id: str
    region_type: RegionType
    bbox: BBox
    reading_order: int = 0
    label: str = ""
    crop_path: Path | None = None
    signals: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    clean_text: str = ""
    deleted_spans: list[str] = field(default_factory=list)
    audit_flags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, img_w: int | None = None, img_h: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "region_id": self.region_id,
            "region_type": self.region_type.value,
            "bbox": list(self.bbox.as_tuple()),
            "reading_order": self.reading_order,
            "label": self.label,
            "raw_text": self.raw_text,
            "clean_text": self.clean_text,
            "deleted_spans": list(self.deleted_spans),
            "audit_flags": list(self.audit_flags),
            "signals": dict(self.signals),
            "metadata": dict(self.metadata),
        }
        if img_w and img_h:
            out["bbox_norm_1000"] = self.bbox.to_norm_1000(img_w, img_h)
        if self.crop_path is not None:
            out["crop_path"] = str(self.crop_path)
        return out


@dataclass
class PageIR:
    """Biểu diễn trung gian của một trang ảnh sau khi qua các tầng pipeline."""

    page_id: str
    image_path: Path
    width: int
    height: int
    layout_strategy: str
    prepared_image_path: Path | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)
    regions: list[Region] = field(default_factory=list)
    raw_page_text: str = ""
    clean_page_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "image_path": str(self.image_path),
            "prepared_image_path": str(self.prepared_image_path) if self.prepared_image_path else None,
            "width": self.width,
            "height": self.height,
            "layout_strategy": self.layout_strategy,
            "quality": dict(self.quality),
            "geometry": dict(self.geometry),
            "regions": [r.to_dict(self.width, self.height) for r in self.regions],
            "raw_page_text": self.raw_page_text,
            "clean_page_text": self.clean_page_text,
            "metadata": dict(self.metadata),
        }


@dataclass
class DocumentIR:
    """Tập các trang thuộc một tài liệu đầu vào."""

    doc_id: str
    pages: list[PageIR] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "pages": [p.to_dict() for p in self.pages],
            "metadata": dict(self.metadata),
        }
