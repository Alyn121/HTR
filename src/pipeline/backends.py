"""Backend VLM hợp nhất: Gemini REST (xoay vòng 2D key-model) và OpenAI-compatible (vLLM / Ollama)."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from typing import Any

from PIL import Image

from src.api_router import APIKeyRouter
from src.inference import _build_payload, _extract_text, _post, _read_error
from src.pipeline.interfaces import VLMRequest, VLMResponse

RETRYABLE_HTTP = {429, 500, 502, 503, 504}


def encode_pil_jpeg(image: Image.Image, max_width: int = 2000, quality: int = 92) -> tuple[bytes, str]:
    """Chuyển ảnh PIL sang JPEG bytes (tự thu nhỏ nếu rộng hơn `max_width`)."""
    im = image
    if max_width > 0 and im.width > max_width:
        new_h = max(1, round(im.height * max_width / im.width))
        im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
    if im.mode != "RGB":
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), "image/jpeg"


class GeminiRestBackend:
    """Backend gọi Gemini REST API (`?key=`) qua `APIKeyRouter`."""

    def __init__(
        self,
        model: str = "gemini-3.1-flash-lite",
        router: APIKeyRouter | None = None,
        timeout: int = 180,
        max_attempts: int = 5,
    ) -> None:
        self.model = model
        self.name = f"gemini:{model}"
        self._router = router
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._blocked: set[str] = set()

    @property
    def router(self) -> APIKeyRouter:
        if self._router is None:
            self._router = APIKeyRouter.from_env()
        return self._router

    def generate(self, request: VLMRequest) -> VLMResponse:
        thinking = None if self.model.startswith("gemma") else request.thinking_level
        payload = _build_payload(
            request.images,
            "image/jpeg",
            request.prompt,
            thinking_level=thinking,
            system_instruction=request.system_instruction,
            temperature=request.temperature,
            media_resolution=request.media_resolution,
        )
        t0 = time.monotonic()
        last_err = "no_attempts"
        for attempt in range(1, self.max_attempts + 1):
            slot = self.router.pick_key(self.model, exclude=self._blocked)
            if slot is None:
                wait_s = min(self.router.min_wait(self.model, exclude=self._blocked), 15.0)
                if wait_s <= 0:
                    return VLMResponse(text="", error="no_available_credentials", latency_ms=(time.monotonic() - t0) * 1000)
                time.sleep(wait_s)
                continue
            try:
                body = _post(self.model, slot.key, payload, timeout=self.timeout)
                self.router.report_success(slot.key, self.model)
                text, finish = _extract_text(body)
                usage = body.get("usageMetadata") or {}
                prompt_tok = int(usage.get("promptTokenCount") or 0)
                thought_tok = int(usage.get("thoughtsTokenCount") or 0)
                out_tok = int(usage.get("candidatesTokenCount") or 0) + thought_tok
                return VLMResponse(
                    text=text,
                    finish_reason=finish or "STOP",
                    prompt_tokens=prompt_tok,
                    output_tokens=out_tok,
                    thought_tokens=thought_tok,
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                    raw=body,
                )
            except urllib.error.HTTPError as exc:
                info = _read_error(exc)
                last_err = f"HTTP_{exc.code}"
                if exc.code in (401, 403, 404) or (exc.code == 429 and "perday" in info.quota_id.lower()):
                    self._blocked.add(slot.name)
                elif exc.code == 429:
                    self.router.report_rate_limit(
                        slot.key, self.model, cooldown=info.retry_delay, quota_id=info.quota_id
                    )
                elif exc.code in RETRYABLE_HTTP:
                    self.router.cooldown_key(slot.key, self.model, min(2**attempt, 20.0))
                else:
                    return VLMResponse(text="", error=f"{last_err}: {info.message[:160]}")
            except (OSError, json.JSONDecodeError) as exc:
                last_err = type(exc).__name__
                self.router.cooldown_key(slot.key, self.model, min(2**attempt, 15.0))
        return VLMResponse(
            text="",
            error=last_err,
            latency_ms=round((time.monotonic() - t0) * 1000, 2),
        )


class OpenAICompatBackend:
    """Backend gọi máy chủ OpenAI-compatible `/chat/completions` (vLLM, SGLang, Ollama)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: int = 180,
        max_attempts: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"openai:{model}"
        self.api_key = api_key
        self.timeout = timeout
        self.max_attempts = max_attempts

    def _build_body(self, request: VLMRequest) -> bytes:
        content: list[dict[str, Any]] = []
        for raw_bytes, mime in request.images:
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        content.append({"type": "text", "text": request.prompt})
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        if request.system_instruction:
            messages.insert(0, {"role": "system", "content": request.system_instruction})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def generate(self, request: VLMRequest) -> VLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload = self._build_body(request)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        t0 = time.monotonic()
        last_err = "no_attempts"
        for attempt in range(1, self.max_attempts + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                choice = (body.get("choices") or [{}])[0]
                text = (choice.get("message") or {}).get("content") or ""
                finish = str(choice.get("finish_reason") or "stop")
                usage = body.get("usage") or {}
                return VLMResponse(
                    text=text,
                    finish_reason=finish,
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    output_tokens=int(usage.get("completion_tokens") or 0),
                    latency_ms=round((time.monotonic() - t0) * 1000, 2),
                    raw=body,
                )
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP_{exc.code}"
                if exc.code not in RETRYABLE_HTTP or attempt == self.max_attempts:
                    break
                time.sleep(min(2**attempt, 10.0))
            except (OSError, json.JSONDecodeError) as exc:
                last_err = type(exc).__name__
                if attempt == self.max_attempts:
                    break
                time.sleep(min(2**attempt, 10.0))
        return VLMResponse(
            text="",
            error=last_err,
            latency_ms=round((time.monotonic() - t0) * 1000, 2),
        )
