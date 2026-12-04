"""Bộ điều phối 5 tầng thống nhất (`HybridOCRPipeline`) chạy trên mọi loại ảnh & bố cục."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from src.dataset import analyze_image
from src.pipeline.backends import encode_pil_jpeg
from src.pipeline.interfaces import DocumentExporter, LayoutStrategy, VLMBackend, VLMRequest
from src.pipeline.ir import DocumentIR, PageIR, Region, RegionType
from src.pipeline.layout import crop_regions
from src.pipeline.postprocess import MarkdownExporter, postprocess_region_text
from src.pipeline.signals import extract_region_signals, render_som_2d

_HYBRID_TAG_RE = re.compile(r"(?m)^\s*\[#(\d+|M)\]\s*:?\s*(.*)$")


def _prompt_for_region(region: Region, strike_mode: str = "off") -> str:
    strike_note = (
        " Chữ/công thức bị gạch xóa đã được che màu nền: KHÔNG chép phần đã gạch."
        if strike_mode == "erase"
        else " Chữ/công thức có nét gạch xóa đè lên bọc trong <del>...</del>."
    )
    if region.region_type == RegionType.TABLE:
        return (
            "Chép lại chính xác bảng trong ảnh thành bảng Markdown hoặc HTML, giữ nguyên số liệu và chữ tiếng Việt."
            " Chỉ xuất nội dung bảng, không giải thích."
        )
    if region.region_type == RegionType.FORMULA:
        return (
            "Chép lại chính xác công thức toán học trong ảnh bằng LaTeX (đặt trong $...$ hoặc $$...$$)."
            " Chỉ xuất công thức, không giải thích."
        )
    if region.region_type == RegionType.FORM_FIELD:
        return (
            "Chép lại chính xác nhãn trường và giá trị viết tay/in trong vùng biểu mẫu này."
            " Nếu có ô chọn ghi [x] hoặc [ ]; nếu trống ghi [BLANK]." + strike_note
        )
    if region.region_type in (RegionType.EXAM_CELL, RegionType.MARGIN_NOTE):
        return (
            "Chép lại nguyên văn nội dung viết tay tiếng Việt trong ảnh (giữ nguyên lỗi chính tả nếu có, "
            "công thức đặt trong $...$, ô trống ghi [BLANK])." + strike_note
        )
    return (
        "Chép lại toàn bộ văn bản trong ảnh một cách trung thực (tiếng Việt giữ nguyên dấu thanh, "
        "công thức toán viết bằng LaTeX trong $...$). Chỉ xuất nội dung, không giải thích."
    )


def _build_hybrid_prompt(regions: Sequence[Region], active_indices: Sequence[int], strike_mode: str) -> str:
    tags = [
        "[#M]" if regions[i].region_type == RegionType.MARGIN_NOTE else f"[#{i + 1}]"
        for i in active_indices
    ]
    strike_note = (
        " Phần bị gạch xóa đã che màu nền: bỏ qua không chép."
        if strike_mode == "erase"
        else " Chữ bị gạch ngang/chéo bọc trong <del>...</del>."
    )
    return (
        "Ảnh đầu tiên là toàn trang có gắn thẻ vị trí; các ảnh tiếp theo là vùng cắt độ phân giải cao "
        f"tương ứng lần lượt với các thẻ {', '.join(tags)}.\n"
        "Hãy chép lại chính xác nội dung từng vùng (giữ nguyên dấu tiếng Việt, công thức toán đặt trong $...$, "
        "vùng trống ghi [BLANK])." + strike_note + "\n"
        "Xuất kết quả theo đúng định dạng từng khối:\n"
        + "\n".join(f"{tag}\n<nội dung vùng {tag}>" for tag in tags)
    )


def _parse_hybrid_output(raw_text: str, regions: Sequence[Region], active_indices: Sequence[int]) -> dict[int, str]:
    """Tách văn bản VLM có gắn thẻ `[#1]`, `[#2]`, `[#M]` về đúng chỉ số `Region`."""
    tag_to_idx: dict[str, int] = {}
    for i in active_indices:
        key = "M" if regions[i].region_type == RegionType.MARGIN_NOTE else str(i + 1)
        tag_to_idx[key] = i

    matches = list(_HYBRID_TAG_RE.finditer(raw_text or ""))
    if not matches:
        if len(active_indices) == 1:
            return {active_indices[0]: (raw_text or "").strip()}
        return {}

    parsed: dict[int, str] = {}
    for pos, m in enumerate(matches):
        tag_key = m.group(1)
        if tag_key not in tag_to_idx:
            continue
        start = m.end()
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(raw_text)
        inline = m.group(2).strip()
        tail = raw_text[start:end].strip()
        body = f"{inline}\n{tail}".strip() if inline and tail else (inline or tail)
        parsed[tag_to_idx[tag_key]] = body
    return parsed


class HybridOCRPipeline:
    """Pipeline OCR lai 5 tầng: Quality/Prep → Layout/Crop → Signals/Strike → VLM → Postprocess/Export."""

    def __init__(
        self,
        layout: LayoutStrategy,
        backend: VLMBackend | None = None,
        exporter: DocumentExporter | None = None,
        *,
        read_mode: str = "hybrid",
        enable_signals: bool = False,
        strike_mode: str = "off",
        erase_grow: bool = False,
        enable_som: bool = True,
        postprocess_mode: str = "general",
        dl_suite: tuple[Any, Any, Any, Any] | None = None,
        strike_seg: Any | None = None,
    ) -> None:
        self.layout = layout
        self.backend = backend
        self.exporter = exporter or MarkdownExporter()
        self.read_mode = read_mode
        self.enable_signals = enable_signals
        self.strike_mode = strike_mode
        self.erase_grow = erase_grow
        self.enable_som = enable_som
        self.postprocess_mode = postprocess_mode
        self.dl_suite = dl_suite
        self.strike_seg = strike_seg

    def process_page(
        self,
        image_path: str | Path,
        *,
        page_id: str | None = None,
        work_dir: str | Path | None = None,
        save_crops: bool = False,
    ) -> PageIR:
        path = Path(image_path)
        pid = page_id or path.stem
        quality = analyze_image(path)

        with Image.open(path) as im:
            src_image = im.convert("RGB")
        w, h = src_image.size

        # Stage 2: Layout + Reading Order + Crop
        regions = self.layout.detect(src_image, path, work_dir=work_dir)
        active_path = path
        if regions and isinstance(regions[0].metadata, dict) and regions[0].metadata.get("prepared_image_path"):
            active_path = Path(regions[0].metadata["prepared_image_path"])
            with Image.open(active_path) as prep_im:
                src_image = prep_im.convert("RGB")
                w, h = src_image.size

        crop_dir = Path(work_dir) / "crops" / pid if (work_dir and save_crops) else None
        crops = crop_regions(src_image, regions, out_dir=crop_dir)

        # Stage 3: Visual Signals & Strike Processing
        processed_crops: list[Image.Image] = []
        for idx, (region, crop) in enumerate(zip(regions, crops)):
            if self.enable_signals or self.strike_mode != "off":
                proc_crop, sigs = extract_region_signals(
                    crop,
                    dl_suite=self.dl_suite,
                    strike_seg=self.strike_seg,
                    strike_mode=self.strike_mode,
                    erase_grow=self.erase_grow,
                    check_qbox=(idx == 0 and region.region_type == RegionType.EXAM_CELL),
                )
                region.signals.update(sigs)
                processed_crops.append(proc_crop)
            else:
                processed_crops.append(crop)

        # Stage 4: VLM Recognition
        raw_page_text = ""
        if self.backend is not None and self.read_mode != "layout_only" and regions:
            if self.read_mode == "per_region" or len(regions) == 1:
                for region, crop in zip(regions, processed_crops):
                    if region.signals.get("blank_candidate"):
                        region.raw_text = ""
                        region.audit_flags.append("skipped_blank")
                        continue
                    img_bytes, mime = encode_pil_jpeg(crop)
                    resp = self.backend.generate(
                        VLMRequest(
                            images=[(img_bytes, mime)],
                            prompt=_prompt_for_region(region, strike_mode=self.strike_mode),
                        )
                    )
                    if resp.error:
                        region.audit_flags.append(f"backend_error:{resp.error}")
                    else:
                        region.raw_text = resp.text
            else:
                active_indices = [i for i, r in enumerate(regions) if not r.signals.get("blank_candidate")]
                for i, r in enumerate(regions):
                    if i not in active_indices:
                        r.audit_flags.append("skipped_blank")
                if active_indices:
                    overview = render_som_2d(src_image, regions) if self.enable_som else src_image
                    images_payload = [encode_pil_jpeg(overview, max_width=1600)]
                    images_payload.extend(encode_pil_jpeg(processed_crops[i]) for i in active_indices)
                    prompt = _build_hybrid_prompt(regions, active_indices, self.strike_mode)
                    resp = self.backend.generate(VLMRequest(images=images_payload, prompt=prompt))
                    if resp.error:
                        for i in active_indices:
                            regions[i].audit_flags.append(f"backend_error:{resp.error}")
                    else:
                        raw_page_text = resp.text
                        mapped = _parse_hybrid_output(resp.text, regions, active_indices)
                        for i in active_indices:
                            regions[i].raw_text = mapped.get(i, "")
                            if i not in mapped:
                                regions[i].audit_flags.append("unmapped_hybrid_region")

        # Stage 5: Postprocess & Export
        for region in regions:
            clean, deleted, rules = postprocess_region_text(region.raw_text, mode=self.postprocess_mode)
            region.clean_text = clean
            region.deleted_spans = deleted
            if rules:
                region.metadata["postprocess_rules"] = rules

        page = PageIR(
            page_id=pid,
            image_path=path,
            prepared_image_path=active_path if active_path != path else None,
            width=w,
            height=h,
            layout_strategy=self.layout.name,
            quality=quality,
            regions=regions,
            raw_page_text=raw_page_text,
        )
        page.clean_page_text = self.exporter.export(DocumentIR(doc_id=pid, pages=[page]))
        return page

    def process_document(
        self,
        image_paths: Sequence[str | Path],
        *,
        doc_id: str = "document",
        work_dir: str | Path | None = None,
        save_crops: bool = False,
    ) -> DocumentIR:
        pages = [
            self.process_page(p, work_dir=work_dir, save_crops=save_crops)
            for p in image_paths
        ]
        return DocumentIR(doc_id=doc_id, pages=pages)
