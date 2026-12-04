"""Hậu xử lý có chốt an toàn và các bộ xuất đa định dạng từ `DocumentIR`."""

from __future__ import annotations

import json
import re
import unicodedata

from src.pipeline.interfaces import DocumentExporter
from src.pipeline.ir import DocumentIR, RegionType
from src.postprocess import strip_markup
from src.postprocess_v8 import pre_fix_v8, v3_canon_cell_with_trace

_MULTI_SPACE = re.compile(r"[ \t]+")


def postprocess_region_text(raw: str, *, mode: str = "general") -> tuple[str, list[str], list[str]]:
    """Chuẩn hóa text một vùng theo `mode` (`general` | `math` | `exam`).

    Trả về `(clean_text, deleted_spans, applied_rules)`.
    """
    text = unicodedata.normalize("NFC", raw or "").strip()
    if not text:
        return "", [], []

    if mode in ("exam", "math"):
        fixed = pre_fix_v8(text)
        clean_raw, del_stats = strip_markup(fixed)
        deleted = list(del_stats.get("deleted") or [])
        canon_text, rules, rollback, _ = v3_canon_cell_with_trace(clean_raw)
        if rollback:
            rules = [*rules, f"rollback:{rollback}"]
        return canon_text.strip(), deleted, rules

    clean_raw, del_stats = strip_markup(text)
    deleted = list(del_stats.get("deleted") or [])
    lines = [_MULTI_SPACE.sub(" ", ln).strip() for ln in clean_raw.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln)
    rules = ["unicode_nfc", "strip_markup"]
    return cleaned, deleted, rules


class PlainTextExporter:
    name = "text"

    def export(self, doc: DocumentIR) -> str:
        page_blocks: list[str] = []
        for page in doc.pages:
            chunks = [r.clean_text for r in page.regions if r.clean_text]
            page_blocks.append("\n".join(chunks))
        if len(page_blocks) <= 1:
            return page_blocks[0] if page_blocks else ""
        return "\n\n".join(f"--- Page {i + 1} ---\n{blk}" for i, blk in enumerate(page_blocks))


class MarkdownExporter:
    name = "markdown"

    def export(self, doc: DocumentIR) -> str:
        page_blocks: list[str] = []
        for page in doc.pages:
            parts: list[str] = []
            for r in page.regions:
                txt = r.clean_text.strip()
                if not txt:
                    continue
                if r.region_type == RegionType.TITLE:
                    parts.append(f"## {txt}")
                elif r.region_type == RegionType.FORMULA:
                    parts.append(txt if txt.startswith("$") else f"$$\n{txt}\n$$")
                elif r.region_type in (RegionType.FORM_FIELD, RegionType.EXAM_CELL) and r.label:
                    parts.append(f"**{r.label}:** {txt}")
                elif r.region_type == RegionType.MARGIN_NOTE:
                    parts.append(f"> [Margin] {txt}")
                else:
                    parts.append(txt)
            page_blocks.append("\n\n".join(parts))
        if len(page_blocks) <= 1:
            return page_blocks[0] if page_blocks else ""
        return "\n\n---\n\n".join(page_blocks)


class GroundedJsonExporter:
    name = "json"

    def export(self, doc: DocumentIR) -> str:
        return json.dumps(doc.to_dict(), ensure_ascii=False, indent=2)


class ExamSheetExporter:
    name = "exam"

    def export(self, doc: DocumentIR) -> str:
        page_blocks: list[str] = []
        for page in doc.pages:
            lines: list[str] = []
            cell_num = 0
            for r in page.regions:
                if r.region_type == RegionType.MARGIN_NOTE:
                    label = r.label if r.label and r.label != "ngoai_khung" else "?"
                else:
                    cell_num += 1
                    label = r.label or str(cell_num)
                body = r.clean_text.strip()
                if body:
                    lines.append(f"Câu {label}: {body}")
                else:
                    lines.append(f"Câu {label}: [BLANK]")
            page_blocks.append("\n".join(lines))
        return "\n\n".join(page_blocks)


def create_exporter(name: str) -> DocumentExporter:
    key = name.strip().lower()
    if key == "text":
        return PlainTextExporter()
    if key == "markdown":
        return MarkdownExporter()
    if key == "json":
        return GroundedJsonExporter()
    if key == "exam":
        return ExamSheetExporter()
    raise ValueError(f"Định dạng xuất không hợp lệ: {name!r} (chọn: text | markdown | json | exam)")
