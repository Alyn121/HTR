"""Các giao diện (Protocol) và kiểu thông điệp chuẩn giữa các tầng của pipeline OCR."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from PIL import Image

from src.pipeline.ir import DocumentIR, Region


@dataclass
class VLMRequest:
    """Yêu cầu suy luận đa phương thức gửi tới VLMBackend."""

    images: list[tuple[bytes, str]]
    prompt: str
    system_instruction: str | None = None
    temperature: float | None = 0.0
    thinking_level: str | None = None
    media_resolution: str | None = None
    max_tokens: int = 4096


@dataclass
class VLMResponse:
    """Kết quả chuẩn hóa trả về từ VLMBackend."""

    text: str
    finish_reason: str = "STOP"
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    latency_ms: float = 0.0
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LayoutStrategy(Protocol):
    """Phát hiện và phân vùng bố cục trang thành danh sách `Region`."""

    name: str

    def detect(self, image: Image.Image, image_path: Path, **kwargs: Any) -> list[Region]: ...


@runtime_checkable
class VLMBackend(Protocol):
    """Backend gọi mô hình ngôn ngữ thị giác (Gemini REST, vLLM / OpenAI-compatible, v.v.)."""

    name: str

    def generate(self, request: VLMRequest) -> VLMResponse: ...


@runtime_checkable
class DocumentExporter(Protocol):
    """Chuyển `DocumentIR` thành định dạng đầu ra đích (Markdown, JSON, Text, Exam)."""

    name: str

    def export(self, doc: DocumentIR) -> str: ...
