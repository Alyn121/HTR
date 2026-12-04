"""Gói kiến trúc Pipeline OCR thống nhất (`src.pipeline`)."""

from src.pipeline.backends import GeminiRestBackend, OpenAICompatBackend, encode_pil_jpeg
from src.pipeline.interfaces import DocumentExporter, LayoutStrategy, VLMBackend, VLMRequest, VLMResponse
from src.pipeline.ir import BBox, DocumentIR, PageIR, Region, RegionType
from src.pipeline.layout import (
    FullPageLayout,
    MultiscaleTileLayout,
    RuledGridLayout,
    VlmAutoLayout,
    create_layout_strategy,
    crop_regions,
    sort_reading_order,
)
from src.pipeline.orchestrator import HybridOCRPipeline
from src.pipeline.postprocess import (
    ExamSheetExporter,
    GroundedJsonExporter,
    MarkdownExporter,
    PlainTextExporter,
    create_exporter,
    postprocess_region_text,
)
from src.pipeline.registry import MODEL_REGISTRY, ModelSpec, get_model_spec, list_models
from src.pipeline.signals import extract_region_signals, render_som_2d

__all__ = [
    "BBox",
    "DocumentExporter",
    "DocumentIR",
    "ExamSheetExporter",
    "FullPageLayout",
    "GeminiRestBackend",
    "GroundedJsonExporter",
    "HybridOCRPipeline",
    "LayoutStrategy",
    "MODEL_REGISTRY",
    "MarkdownExporter",
    "ModelSpec",
    "MultiscaleTileLayout",
    "OpenAICompatBackend",
    "PageIR",
    "PlainTextExporter",
    "Region",
    "RegionType",
    "RuledGridLayout",
    "VLMBackend",
    "VLMRequest",
    "VLMResponse",
    "VlmAutoLayout",
    "create_exporter",
    "create_layout_strategy",
    "crop_regions",
    "encode_pil_jpeg",
    "extract_region_signals",
    "get_model_spec",
    "list_models",
    "postprocess_region_text",
    "render_som_2d",
    "sort_reading_order",
]
