"""
Inference Engine - Gọi Gemini REST API cho OCR chữ viết tay.

QUAN TRỌNG — vì sao gọi REST trực tiếp mà không dùng SDK `google-genai`:
    SDK truyền API key qua header `x-goog-api-key`. Key dạng mới (prefix `AQ.…`) bị
    backend trả 401 UNAUTHENTICATED / ACCESS_TOKEN_TYPE_UNSUPPORTED với header đó, nhưng
    CHẤP NHẬN khi truyền qua query param `?key=`. Đã kiểm chứng:
        GET /v1beta/models?key=<key>                -> 200
        GET /v1beta/models + x-goog-api-key: <key>  -> 401 ACCESS_TOKEN_TYPE_UNSUPPORTED
    Nên ở đây dùng `urllib` (stdlib) + `?key=`. Bỏ luôn được dependency google-genai.


GIẢI THUẬT LẬP LỊCH
===================
Tài nguyên: N key × M model = N·M **cặp độc lập**, mỗi cặp có quota riêng (quota free
tier của Gemini là per-project-per-model). Với 12 key × 4 model × 5 RPM = 240 request/phút.

Bất biến cấp phát:
    cặp (key, model) được cấp phát  ⟺  requests_in_window(key, model, 60s) < rpm

Đếm NGAY LÚC GỬI (không phải lúc nhận) → tối đa `rpm` request đồng thời trên mỗi cặp và
tự động đúng nhịp rpm/phút. Không cần giới hạn in-flight nào khác.

Vòng điều phối (1 luồng điều phối + pool luồng gửi request):

    while còn việc hoặc còn request đang bay:
        for mỗi cặp (key, model) theo thứ tự ưu tiên:
            nếu cặp còn quota ∧ model còn ảnh chờ ∧ key không bị 403 với model đó:
                lấy 1 ảnh, ghi nhận vào cửa sổ, submit vào pool
        nếu không cấp phát được gì:
            ngủ đúng bằng min(thời điểm cặp sớm nhất có quota) − now

Thứ tự ưu tiên: model theo đúng thứ tự trong `models`, trong cùng model chọn key có ít
request nhất trong cửa sổ. Cả M model chạy đồng thời vì quota tách theo model.

Vì sao KHÔNG dùng "mỗi key một worker" như bản trước: worker là tài nguyên khan hiếm, và
worker bị giữ lại chờ một cặp đã hết quota. Đo thực tế: 8 worker chia cho 4 model làm 2
model nặng chiếm chỗ mà gần như không tiến (2/175 sau 78 phút), model lite bị bỏ dở ở 87%.
Ở đây cặp hết quota chỉ đơn giản là không được cấp phát, không chiếm luồng nào.


GHI KẾT QUẢ — APPEND ONLY
=========================
`results/raw/{model}_predictions.jsonl` là nguồn sự thật, mở chế độ append: mỗi ảnh xong
ghi thêm 1 dòng JSON, KHÔNG bao giờ ghi lại cả file. Ba lợi ích: giữ lịch sử mọi lần chạy
(field `run_at`), an toàn khi Ctrl+C, và bỏ được kiểu ghi lại nguyên file sau từng sample
(vốn là O(n²) I/O). Mỗi dòng có `ground_truth` cạnh `prediction` nên đối chiếu được ngay.

Resume: đọc file, giữ dòng MỚI NHẤT cho mỗi `sample_id`; dòng có `error` coi như chưa xong
để chạy lại. Sample bị hoãn do hết quota NGÀY thì không ghi dòng nào — lần sau tự nhặt lại.

QUOTA NGÀY: 429 kèm `quotaId` chứa `PerDay` nghĩa là hết ngân sách ngày của model đó,
reset vào nửa đêm giờ Pacific. Retry là vô nghĩa → dispatcher bỏ hẳn model đó khỏi lượt
chạy và báo rõ, thay vì quay vòng hàng giờ trông như bị treo.
"""

from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import base64
import csv
import json
import mimetypes
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import (
    BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TaskProgressColumn,
    TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)

from .api_router import APIKeyRouter
from .dataset import DataSample
from .metrics import compute_cer

console = Console()

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
REQUEST_TIMEOUT = 180
RETRYABLE_STATUS = {500, 502, 503, 504}

# 403/404 là lỗi của CẶP (model, key), không phải lỗi của sample: nhiều key thuộc project
# chưa được cấp quyền model mới → "403 Your project has been denied access", hoặc project
# mới không còn được dùng model cũ → "404 no longer available to new users".
KEY_BLOCKING_STATUS = {403, 404}

# 429 KHÔNG tính vào max_retries: nó là "quay lại sau", không phải lỗi của sample. Nếu tính
# vào thì một đợt hết quota sẽ xoá sample khỏi dataset (đã từng mất 10 sample và đẩy CER
# giả tạo từ 19% lên 39%). Vẫn cần một trần để không quay vòng vô hạn khi quota ngày cạn.
MAX_RATE_LIMIT_REQUEUE = 200

MAX_DISPATCH_SLEEP = 1.0    # trần thời gian ngủ mỗi vòng điều phối
DEFAULT_CONCURRENCY = 64

_INT_COLUMNS = ("prompt_tokens", "output_tokens", "thought_tokens", "total_tokens",
                "attempts")


@dataclass
class _SampleMeta:
    """Metadata nhẹ cho mỗi sample — không giữ ảnh trong RAM."""
    image_path: str
    mime: str
    content_type: str
    extra_images: list[str] = field(default_factory=list)


@dataclass
class PredictionResult:
    """Kết quả OCR cho 1 sample."""
    sample_id: str
    model_name: str
    prediction: str
    ground_truth: str
    latency_ms: float               # thời gian 1 request (không tính thời gian chờ quota)
    prompt_tokens: int = 0          # gồm cả token của ảnh
    output_tokens: int = 0          # candidates + thoughts (đều tính giá output)
    thought_tokens: int = 0         # phần thinking, tách ra để thấy nó ăn bao nhiêu tiền
    total_tokens: int = 0
    finish_reason: str = ""         # STOP / MAX_TOKENS / SAFETY... giải thích pred rỗng
    variant: str = "original"
    attempts: int = 1
    error: Optional[str] = None


# ============================================================================
# Raw store — append only
# ============================================================================

class RawStore:
    """
    Một file JSONL / model, mở chế độ append: mỗi ảnh xong ghi thêm 1 dòng JSON.
    Vừa là bản ghi thô vừa là checkpoint.

    Vì sao JSONL mà không phải JSON hay CSV:
      - JSON (bản cũ) phải ghi lại TOÀN BỘ file sau mỗi ảnh → xoá lịch sử các lần chạy
        trước, và là I/O O(n²).
      - CSV append được nhưng text OCR tiếng Việt có ký tự xuống dòng bên trong ô, mở
        bằng editor thì rất khó đối chiếu câu nào với câu nào.
      - JSONL append được, mỗi dòng độc lập, `ground_truth` và `prediction` nằm cạnh
        nhau có tên field rõ ràng, xuống dòng escape thành \\n nên không vỡ dòng.

    An toàn khi nhiều luồng ghi (có lock) và flush ngay để Ctrl+C không mất dòng.
    """

    def __init__(self, raw_dir: str):
        self.dir = Path(raw_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def path(self, model_name: str) -> Path:
        return self.dir / f"{_safe(model_name)}_predictions.jsonl"

    def append(self, result: PredictionResult):
        row = {"run_at": datetime.now().isoformat(timespec="seconds")}
        row.update(asdict(result))
        row["latency_ms"] = round(result.latency_ms, 1)
        line = json.dumps(row, ensure_ascii=False)
        with self._lock:
            with open(self.path(result.model_name), "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()

    def load(self, model_name: str) -> list[PredictionResult]:
        """
        Đọc kết quả đã có. Giữ dòng MỚI NHẤT cho mỗi sample_id (lần chạy sau ghi đè
        logic lần trước mà không cần sửa file).
        """
        path = self.path(model_name)
        self._import_legacy(model_name, path)
        if not path.exists():
            return []

        latest: dict[str, PredictionResult] = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                for n, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        console.print(
                            f"[yellow]⚠[/yellow] Bỏ dòng {n} hỏng trong {path.name}"
                        )
                        continue
                    sid = str(row.get("sample_id") or "").strip()
                    if sid:
                        latest[sid] = _from_row(row)
        except OSError as e:
            console.print(f"[yellow]⚠[/yellow] Không đọc được {path}: {e}")
            return []
        return list(latest.values())

    def done_ids(self, model_name: str) -> set:
        """sample_id đã có kết quả THÀNH CÔNG (không lỗi) cho model này."""
        return {p.sample_id for p in self.load(model_name) if not p.error}

    def all_ids(self, model_name: str) -> set:
        """Mọi sample_id từng xuất hiện trong raw của model này, kể cả dòng lỗi."""
        return {p.sample_id for p in self.load(model_name)}

    def _import_legacy(self, model_name: str, path: Path):
        """
        Nhập dữ liệu của các định dạng cũ MỘT LẦN, để không mất phần đã chạy:
          - `{model}_checkpoint.json`  (bản ghi lại toàn bộ file, đã bỏ)
          - `{model}_predictions.csv`  (bản append CSV, đã bỏ vì khó đọc)
        Chỉ nhập khi file JSONL chưa tồn tại.
        """
        if path.exists():
            return
        safe = _safe(model_name)
        rows: list[dict] = []

        legacy_json = self.dir / f"{safe}_checkpoint.json"
        if legacy_json.exists():
            try:
                rows += json.loads(legacy_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                console.print(f"[yellow]⚠[/yellow] Bỏ qua {legacy_json.name}: {e}")

        legacy_csv = self.dir / f"{safe}_predictions.csv"
        if legacy_csv.exists():
            try:
                with open(legacy_csv, "r", encoding="utf-8-sig", newline="") as f:
                    rows += list(csv.DictReader(f))
            except (OSError, csv.Error) as e:
                console.print(f"[yellow]⚠[/yellow] Bỏ qua {legacy_csv.name}: {e}")

        if not rows:
            return
        console.print(
            f"[blue]⇪[/blue] Nhập {len(rows)} dòng dữ liệu cũ sang {path.name}"
        )
        for r in rows:
            self.append(_from_row(r))


def _from_row(row: dict) -> PredictionResult:
    """Bỏ field lạ + ép kiểu, để cả CSV và checkpoint JSON cũ đều đọc được."""
    data = {k: v for k, v in row.items() if k in _FIELDS}
    if "model" in row and "model_name" not in data:
        data["model_name"] = row["model"]
    for k in _INT_COLUMNS:
        if k in data:
            data[k] = int(float(data[k] or 0))
    if "latency_ms" in data:
        data["latency_ms"] = float(data["latency_ms"] or 0)
    data["error"] = (data.get("error") or "") or None
    for k in ("prediction", "ground_truth", "finish_reason"):
        data.setdefault(k, "")
        data[k] = data[k] or ""
    return PredictionResult(**data)


_FIELDS = {f.name for f in fields(PredictionResult)}


def load_predictions(model_name: str, raw_dir: str) -> list[PredictionResult]:
    """Đọc kết quả đã có, KHÔNG gọi API. Dùng cho --report-only."""
    return RawStore(raw_dir).load(model_name)


def evaluated_sample_ids(models: list[str], raw_dir: str) -> set:
    """
    Ảnh coi là ĐÃ EVAL XONG = có kết quả thành công ở TẤT CẢ model trong `models`.

    Dùng để loại khỏi pool trước khi lấy mẫu, nên mỗi lần chạy mới sẽ lấy N ảnh chưa
    từng chạy. Lấy giao (chứ không phải hợp) là điều kiện để KHÔNG phá resume: ảnh mới
    xong 3/4 model vẫn nằm trong pool để lần sau làm nốt model còn thiếu.
    """
    store = RawStore(raw_dir)
    sets = [store.done_ids(m) for m in models]
    return set.intersection(*sets) if sets else set()


def evaluated_any_ids(models: list[str], raw_dir: str) -> set:
    """Hợp mọi sample_id đã có trong raw — dùng cho --report-only."""
    store = RawStore(raw_dir)
    out: set = set()
    for m in models:
        out |= store.all_ids(m)
    return out


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_").replace(":", "_")


# ============================================================================
# Payload / HTTP
# ============================================================================

def _build_payload(
    image_input: bytes | list[tuple[bytes, str]],
    mime: str,
    prompt: str,
    thinking_level: Optional[str],
    system_instruction: Optional[str],
    temperature: Optional[float] = None,
    media_resolution: Optional[str] = None,
) -> bytes:
    """
    Dùng `thinkingLevel` chứ KHÔNG dùng `thinkingBudget`: đã kiểm chứng
    `thinkingBudget: 0` trả 400 INVALID_ARGUMENT trên gemini-3.5-flash-lite và
    gemini-3.6-flash, còn `thinkingLevel: "low"` chạy trên mọi model đã test.

    Hỗ trợ Multi-Image:
      Nếu image_input là bytes: gửi 1 ảnh đơn (chuẩn cũ).
      Nếu image_input là list[(img_bytes, mime)]: gửi nhiều ảnh (Multi-Scale Tiling).
    """
    if isinstance(image_input, list):
        img_list = image_input
    else:
        img_list = [(image_input, mime)]

    parts: list[dict] = []
    for b, m in img_list:
        parts.append({
            "inline_data": {
                "mime_type": m,
                "data": base64.b64encode(b).decode(),
            }
        })
    parts.append({"text": prompt})

    payload: dict = {
        "contents": [{
            "role": "user",
            "parts": parts,
        }]
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    gen: dict = {}
    if temperature is not None:
        gen["temperature"] = temperature
    if media_resolution is not None:
        if media_resolution not in ("low", "medium", "high"):
            raise ValueError(f"media_resolution không hợp lệ: {media_resolution!r}")
        gen["mediaResolution"] = f"MEDIA_RESOLUTION_{media_resolution.upper()}"
    if thinking_level:
        # "budget:N" → thinkingBudget=N (trần token suy luận; đã kiểm chứng 3.5-flash-lite nhận 24576
        # và suy luận nhiều hơn "high"). Giá trị khác → thinkingLevel như cũ.
        if str(thinking_level).startswith("budget:"):
            tc = {"thinkingBudget": int(str(thinking_level).split(":", 1)[1])}
        else:
            tc = {"thinkingLevel": thinking_level}
        gen["thinkingConfig"] = tc
    if gen:
        payload["generationConfig"] = gen
    return json.dumps(payload).encode()


def _post(model_name: str, api_key: str, payload: bytes, timeout: float) -> dict:
    """POST generateContent. Raise urllib.error.HTTPError để caller phân loại status."""
    req = urllib.request.Request(
        f"{API_BASE}/models/{model_name}:generateContent?key={api_key}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _extract_text(body: dict) -> tuple[str, str]:
    """Trả (text, finish_reason). Model thinking có thể hết token trước khi trả text."""
    candidates = body.get("candidates") or []
    if not candidates:
        block = (body.get("promptFeedback") or {}).get("blockReason", "NO_CANDIDATE")
        return "", str(block)
    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    # Bóc tách thẻ <answer> hoặc <output> (cần cho Gemma khi suy luận CoT trong candidate text)
    m = re.search(r"<(?:answer|output)>(.*?)</(?:answer|output)>", text, re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    else:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip(), str(cand.get("finishReason", ""))


@dataclass
class _ErrorInfo:
    status: str = ""
    message: str = ""
    retry_delay: Optional[float] = None   # RetryInfo.retryDelay do server chỉ định
    quota_id: str = ""                    # QuotaFailure.violations[].quotaId


def _read_error(e: urllib.error.HTTPError) -> _ErrorInfo:
    """Đọc body lỗi, lấy cả retryDelay và quotaId — server biết rõ hơn ta đoán."""
    try:
        err = json.loads(e.read()).get("error", {})
    except Exception:
        return _ErrorInfo(message=str(e.reason or ""))

    info = _ErrorInfo(status=str(err.get("status", "")), message=str(err.get("message", "")))
    for d in err.get("details") or []:
        t = str(d.get("@type", ""))
        if t.endswith("RetryInfo"):
            try:
                info.retry_delay = float(str(d.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                pass
        elif t.endswith("QuotaFailure"):
            info.quota_id = str((d.get("violations") or [{}])[0].get("quotaId", ""))
    return info


# ============================================================================
# Một lần gọi
# ============================================================================

@dataclass
class _Outcome:
    result: Optional[PredictionResult] = None
    rate_limited: bool = False    # 429 theo PHÚT — quay lại sau, không tính max_retries
    day_exhausted: bool = False   # 429 theo NGÀY — retry vô nghĩa, phải dừng model đó
    transient: bool = False       # 5xx / timeout / JSON lỗi — CÓ tính vào max_retries
    key_blocked: bool = False     # key không dùng được với model này


def _attempt(
    sample: DataSample,
    model_name: str,
    router: APIKeyRouter,
    api_key: str,
    payload: bytes,
    attempt_no: int,
    timeout: float,
) -> _Outcome:
    """Gọi API đúng 1 lần. Không sửa hàng đợi, không sleep — dispatcher quyết định."""
    try:
        start = time.time()
        body = _post(model_name, api_key, payload, timeout)
        latency_ms = (time.time() - start) * 1000
        router.report_success(api_key, model_name)

        text, finish_reason = _extract_text(body)
        u = body.get("usageMetadata") or {}
        thoughts = int(u.get("thoughtsTokenCount") or 0)

        return _Outcome(result=PredictionResult(
            sample_id=sample.sample_id,
            model_name=model_name,
            prediction=text,
            ground_truth=sample.label_text,
            latency_ms=latency_ms,
            prompt_tokens=int(u.get("promptTokenCount") or 0),
            output_tokens=int(u.get("candidatesTokenCount") or 0) + thoughts,
            thought_tokens=thoughts,
            total_tokens=int(u.get("totalTokenCount") or 0),
            finish_reason=finish_reason,
            variant=sample.variant,
            attempts=attempt_no,
        ))

    except urllib.error.HTTPError as e:
        info = _read_error(e)

        if e.code in KEY_BLOCKING_STATUS:
            return _Outcome(key_blocked=True)

        if e.code == 429:
            # Quota NGÀY cạn thì retry hoàn toàn vô nghĩa — reset theo nửa đêm giờ
            # Pacific, cách đó nhiều giờ. Phải dừng model, không quay vòng.
            if "perday" in info.quota_id.lower():
                return _Outcome(day_exhausted=True)
            router.report_rate_limit(
                api_key, model_name,
                cooldown=info.retry_delay, quota_id=info.quota_id,
            )
            return _Outcome(rate_limited=True)

        if e.code in RETRYABLE_STATUS:
            router.cooldown_key(api_key, model_name, min(2 ** attempt_no, 30),
                                f"HTTP {e.code} {info.status}")
            return _Outcome(transient=True)

        router.report_error(api_key, f"HTTP {e.code}: {info.status} {info.message}"[:200])
        return _Outcome(result=_failed(
            sample, model_name, f"HTTP {e.code}: {info.status} {info.message}", attempt_no
        ))

    except (OSError, json.JSONDecodeError) as e:
        # Bắt OSError, KHÔNG chỉ urllib.error.URLError: urlopen() chỉ bọc lỗi socket
        # thành URLError ở giai đoạn GỬI. Lỗi khi ĐỌC response (getresponse) propagate
        # thô — VD ConnectionResetError [WinError 10054]. URLError / TimeoutError /
        # ConnectionResetError đều là subclass của OSError.
        router.cooldown_key(api_key, model_name, min(2 ** attempt_no, 30),
                            type(e).__name__)
        return _Outcome(transient=True)


def _failed(sample: DataSample, model_name: str, msg: str, attempt_no: int) -> PredictionResult:
    return PredictionResult(
        sample_id=sample.sample_id, model_name=model_name, prediction="",
        ground_truth=sample.label_text, latency_ms=0,
        variant=sample.variant, attempts=attempt_no, error=msg[:500],
    )


# ============================================================================
# Trạng thái mỗi model
# ============================================================================

@dataclass
class _ModelState:
    model_name: str
    queue: deque
    timeout: float
    day_exhausted: bool = False                      # hết quota NGÀY → bỏ model này
    blocked_keys: set = field(default_factory=set)
    attempts: dict = field(default_factory=dict)     # sample_id -> số lần lỗi TẠM
    requeues: dict = field(default_factory=dict)     # sample_id -> số lần bị 429 hoãn
    done_results: list = field(default_factory=list)
    cers: list = field(default_factory=list)
    tokens: int = 0
    errors: int = 0
    total: int = 0
    first_start: float = 0.0
    last_end: float = 0.0
    task_id: Optional[int] = None

    @property
    def done(self) -> int:
        return len(self.done_results)

    def stats_text(self) -> str:
        avg = f"{sum(self.cers) / len(self.cers):.1%}" if self.cers else "—"
        s = f"CER~{avg} · {self.tokens / 1000:.1f}k tok"
        return s + (f" · [red]{self.errors} lỗi" if self.errors else "")


# ============================================================================
# Runner
# ============================================================================

def run_models(
    samples: list[DataSample],
    models: list[str],
    router: APIKeyRouter,
    prompts: dict[str, str],
    raw_dir: str,
    max_retries: int = 5,
    thinking_level: Optional[str] = None,
    system_instruction: Optional[str] = None,
    concurrency: Optional[int] = None,
    timeouts: Optional[dict] = None,
    overrides: Optional[dict] = None,
) -> dict[str, tuple[list[PredictionResult], float]]:
    """
    Chạy OCR cho nhiều model đồng thời, cấp phát theo quota từng cặp (key, model).
    Xem phần GIẢI THUẬT LẬP LỊCH ở đầu file.

    Args:
        concurrency: trần số request đang bay. None = 64. Nhịp thực tế do quota từng
            cặp quyết định, tham số này chỉ chặn số luồng.
        timeouts: {model_name: giây} — timeout riêng theo model, thiếu thì `default`.
        thinking_level: None = để model tự quyết (đo được 3207 token thinking cho 1 ảnh
            trên gemini-3.5-flash). "low" = giảm mạnh, chạy trên mọi model đã test.
        system_instruction: buộc model chỉ xuất text OCR, không thêm lời dẫn.
        overrides: {model_name: {prompts, thinking_level, system_instruction}} — đè giá trị
            chung cho riêng model đó (prompts gộp theo khoá content_type).

    Returns:
        {model_name: (predictions, wall_seconds)}. Các model chạy đồng thời nên
        `wall_seconds` chồng lấn → `throughput_rpm` chỉ để tham khảo; so tốc độ model
        thì dùng p50/p95 latency.
    """
    store = RawStore(raw_dir)
    states: dict[str, _ModelState] = {}
    wanted = {s.sample_id for s in samples}

    for m in models:
        existing = store.load(m)
        # Sample từng lỗi API KHÔNG tính là đã xong — chạy lại, nếu không thì một lần
        # 401/timeout sẽ khoá sample đó lại mãi.
        ok = [p for p in existing if not p.error]
        failed = len(existing) - len(ok)
        done_ids = {p.sample_id for p in ok}
        pending = [s for s in samples if s.sample_id not in done_ids]

        if existing:
            msg = f"[blue]📋[/blue] {m}: {len(done_ids)} đã xong, còn {len(pending)}"
            if failed:
                msg += f" (chạy lại {failed} sample lỗi)"
            console.print(msg)

        st = _ModelState(
            model_name=m, queue=deque(pending), total=len(pending),
            timeout=_timeout_for(m, timeouts),
        )
        # Chỉ giữ sample thuộc tập đang chạy: raw CSV có thể còn dòng của lần chạy trước
        # với sample_size khác (cùng seed nhưng rng.sample(n) cho tập khác) → nếu lấy hết
        # thì report bị lẫn sample lạ.
        st.done_results = [p for p in ok if p.sample_id in wanted]
        states[m] = st

    sample_meta = _prepare_metadata(samples)

    pairs = router.total_keys * len(models)
    n_conc = max(1, concurrency or DEFAULT_CONCURRENCY)
    total_pending = sum(s.total for s in states.values())
    console.print(
        f"\n[bold cyan]🔍 {len(models)} model × {len(samples)} ảnh[/bold cyan] — "
        f"{total_pending} request cần chạy\n"
        f"[dim]{router.total_keys} key × {len(models)} model = {pairs} cặp × "
        f"{router.rpm_limit} RPM = {pairs * router.rpm_limit} request/phút lý thuyết · "
        f"trần {n_conc} request đồng thời[/dim]\n"
    )

    if total_pending:
        _dispatch(states, models, router, sample_meta, prompts,
                 thinking_level, system_instruction, store, max_retries, n_conc, overrides)

    out = {}
    for m, st in states.items():
        wall = max(0.0, st.last_end - st.first_start) if st.first_start else 0.0
        out[m] = (st.done_results, wall)
    return out


def _timeout_for(model_name: str, timeouts: Optional[dict]) -> float:
    """Timeout riêng theo model; thiếu thì dùng `default`, thiếu cả thì REQUEST_TIMEOUT."""
    t = timeouts or {}
    return float(t.get(model_name, t.get("default", REQUEST_TIMEOUT)))


def _prepare_metadata(samples: list[DataSample]) -> dict[str, _SampleMeta]:
    """
    Lưu metadata nhẹ, KHÔNG đọc ảnh vào RAM.
    Payload được build on-the-fly khi dispatch — 100K ảnh × 60KB = 6GB nếu giữ cả.
    """
    out = {}
    for s in samples:
        mime = mimetypes.guess_type(s.image_path)[0] or "image/jpeg"
        extra = getattr(s, "extra_images", []) or []
        out[s.sample_id] = _SampleMeta(s.image_path, mime, s.content_type, extra)
    return out


def _build_payload_for(
    meta: _SampleMeta,
    prompts: dict[str, str],
    thinking_level: Optional[str],
    system_instruction: Optional[str],
    model_name: str,
    overrides: Optional[dict] = None,
) -> bytes:
    """
    Build payload on-the-fly: đọc ảnh từ đĩa + chọn prompt theo content_type.
    Gemma không hỗ trợ thinkingLevel → tự bỏ.
    Hỗ trợ Multi-Image: nếu có meta.extra_images thì gửi cả ảnh gốc lẫn các tiles phóng to.
    """
    # model_overrides.<model> (config): prompt / thinking / system instruction riêng cho model này,
    # khoá nào không ghi thì dùng chung.
    ov = (overrides or {}).get(model_name) or {}
    own = ov.get("prompts") or {}
    prompt = (own.get(meta.content_type) or prompts.get(meta.content_type)
              or own.get("default") or prompts.get("default", ""))
    thinking_level = ov.get("thinking_level", thinking_level)
    system_instruction = ov.get("system_instruction", system_instruction)
    image_bytes = Path(meta.image_path).read_bytes()
    effective_thinking = None if "gemma" in model_name else thinking_level

    if meta.extra_images:
        images = [(image_bytes, meta.mime)]
        for p in meta.extra_images:
            extra_mime = mimetypes.guess_type(p)[0] or "image/jpeg"
            images.append((Path(p).read_bytes(), extra_mime))
        return _build_payload(images, meta.mime, prompt, effective_thinking, system_instruction)
    else:
        return _build_payload(image_bytes, meta.mime, prompt, effective_thinking, system_instruction)


def _dispatch(
    states: dict[str, _ModelState],
    models: list[str],
    router: APIKeyRouter,
    sample_meta: dict[str, _SampleMeta],
    prompts: dict[str, str],
    thinking_level: Optional[str],
    system_instruction: Optional[str],
    store: RawStore,
    max_retries: int,
    n_conc: int,
    overrides: Optional[dict] = None,
):
    """Vòng điều phối: cấp phát mọi cặp (key, model) còn quota cho tới khi hết việc."""
    lock = threading.Lock()
    inflight = 0
    stop = False

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.fields[model]}"),
        BarColumn(bar_width=20),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("còn"),
        TimeRemainingColumn(),
        TextColumn("• [green]{task.fields[stats]}"),
        console=console,
        refresh_per_second=4,
    ) as progress:
        for m in models:
            st = states[m]
            if st.total:
                st.task_id = progress.add_task(
                    "run", total=st.total, model=m, stats="chờ…"
                )

        def finish(st: _ModelState, result: PredictionResult):
            """Ghi kết quả cuối cùng của 1 sample. Gọi khi đang giữ lock."""
            store.append(result)
            st.done_results.append(result)
            if result.error:
                st.errors += 1
            else:
                st.cers.append(compute_cer(result.prediction, result.ground_truth))
            st.tokens += result.total_tokens or (result.prompt_tokens + result.output_tokens)
            st.last_end = time.time()
            progress.update(st.task_id, advance=1, stats=st.stats_text())

        def run_one(slot, st: _ModelState, sample: DataSample, attempt_no: int):
            nonlocal inflight
            try:
                meta = sample_meta[sample.sample_id]
                payload = _build_payload_for(
                    meta, prompts, thinking_level, system_instruction, st.model_name,
                    overrides,
                )
                outcome = _attempt(
                    sample, st.model_name, router, slot.key,
                    payload, attempt_no, st.timeout,
                )
            except Exception as e:
                # Sample đã bị lấy khỏi hàng đợi — không để exception làm mất nó.
                progress.console.print(
                    f"[red]✗[/red] {slot.name}/{st.model_name} lỗi ngoài dự kiến: "
                    f"{type(e).__name__}: {e}"
                )
                outcome = _Outcome(transient=True)

            with lock:
                inflight -= 1

                if outcome.day_exhausted:
                    st.queue.appendleft(sample)      # để dành cho lần chạy sau
                    if not st.day_exhausted:
                        st.day_exhausted = True
                        progress.console.print(
                            f"[red]⛔[/red] {st.model_name}: HẾT QUOTA NGÀY "
                            f"(GenerateRequestsPerDayPerProjectPerModel-FreeTier). "
                            f"Bỏ {len(st.queue)} ảnh còn lại — retry hôm nay là vô nghĩa."
                        )
                    return

                if outcome.key_blocked:
                    st.blocked_keys.add(slot.key)
                    st.queue.appendleft(sample)
                    n = len(st.blocked_keys)
                    progress.console.print(
                        f"[red]⊘[/red] {slot.name} không dùng được với {st.model_name} "
                        f"({n}/{router.total_keys} key bị chặn)"
                    )
                    if n >= router.total_keys:
                        progress.console.print(
                            f"[red]✗[/red] {st.model_name}: cả {router.total_keys} key "
                            f"đều bị chặn — bỏ {len(st.queue)} sample còn lại"
                        )
                        while st.queue:
                            s = st.queue.popleft()
                            finish(st, _failed(
                                s, st.model_name,
                                f"Mọi API key ({router.total_keys}) đều bị 403/404 với "
                                f"model {st.model_name} — project chưa được cấp quyền",
                                1,
                            ))
                    return

                if outcome.rate_limited:
                    n = st.requeues.get(sample.sample_id, 0) + 1
                    st.requeues[sample.sample_id] = n
                    if n >= MAX_RATE_LIMIT_REQUEUE:
                        finish(st, _failed(
                            sample, st.model_name,
                            f"Bị hoãn {n} lần do rate limit — quota có thể đã cạn theo ngày",
                            attempt_no,
                        ))
                    else:
                        st.queue.append(sample)
                    return

                if outcome.transient:
                    st.attempts[sample.sample_id] = attempt_no
                    if attempt_no >= max_retries:
                        finish(st, _failed(
                            sample, st.model_name,
                            f"Max retries ({max_retries}) exceeded", attempt_no,
                        ))
                    else:
                        st.queue.append(sample)
                    return

                finish(st, outcome.result)

        with ThreadPoolExecutor(max_workers=n_conc, thread_name_prefix="ocr") as pool:
            try:
                while True:
                    with lock:
                        pending = any(
                            st.queue and not st.day_exhausted for st in states.values()
                        )
                        if not pending and inflight == 0:
                            break
                        assigned = _assign(states, models, router, inflight, n_conc)
                        for slot, st, sample, attempt_no in assigned:
                            inflight += 1
                            if not st.first_start:
                                st.first_start = time.time()
                        idle_wait = 0.0
                        if not assigned:
                            idle_wait = _time_until_capacity(states, models, router)

                    for slot, st, sample, attempt_no in assigned:
                        pool.submit(run_one, slot, st, sample, attempt_no)

                    if not assigned:
                        time.sleep(min(max(idle_wait, 0.05), MAX_DISPATCH_SLEEP))
            except KeyboardInterrupt:
                stop = True
                raise

    for m in models:
        st = states[m]
        if st.total:
            wall = max(0.0, st.last_end - st.first_start)
            avg = f"{sum(st.cers) / len(st.cers):.2%}" if st.cers else "—"
            console.print(
                f"[dim]  ↳ {m}: {st.total - len(st.queue)}/{st.total} ảnh · "
                f"{wall / 60:.1f} phút · CER~{avg} · {st.tokens:,} token · "
                f"{st.errors} lỗi[/dim]"
            )

    parked = [m for m in models if states[m].day_exhausted]
    if parked:
        console.print()
        console.print(f"[bold red]⛔ Hết quota NGÀY[/bold red] cho: {', '.join(parked)}")
        console.print(
            "[dim]Quota free tier reset vào nửa đêm giờ Pacific (khoảng 14–15h giờ VN). "
            "Chạy lại đúng lệnh này sau mốc đó để tiếp tục — phần đã xong đã lưu trong "
            "raw JSONL.[/dim]"
        )
    left = sum(len(states[m].queue) for m in models if not states[m].day_exhausted)
    if left and not stop:
        console.print(
            f"[red]✗[/red] Còn {left} request chưa chạy. Chạy lại cùng lệnh để tiếp tục "
            f"(raw JSONL đã lưu phần xong)."
        )


def _assign(
    states: dict[str, _ModelState],
    models: list[str],
    router: APIKeyRouter,
    inflight: int,
    n_conc: int,
) -> list[tuple]:
    """
    Cấp phát tối đa số cặp (key, model) còn quota. GỌI KHI ĐANG GIỮ LOCK.

    Ưu tiên model theo thứ tự `models`; trong cùng model chọn key ít request nhất trong
    cửa sổ để trải đều. Quota được ghi nhận NGAY ở đây (lúc gửi), nên `rpm` vừa là trần
    tốc độ vừa là trần số request đồng thời trên mỗi cặp.
    """
    out: list[tuple] = []
    budget = n_conc - inflight
    if budget <= 0:
        return out

    for m in models:
        st = states[m]
        if not st.queue or st.day_exhausted:
            continue
        candidates = sorted(
            (s for s in router.slots if s.key not in st.blocked_keys),
            key=lambda s: s.requests_in_window(m),
        )
        for slot in candidates:
            if not st.queue or budget <= 0:
                break
            if not router.ready(slot, m):
                continue
            sample = st.queue.popleft()
            router.take(slot, m)
            attempt_no = st.attempts.get(sample.sample_id, 0) + 1
            out.append((slot, st, sample, attempt_no))
            budget -= 1
    return out


def _time_until_capacity(
    states: dict[str, _ModelState],
    models: list[str],
    router: APIKeyRouter,
) -> float:
    """
    Bao lâu nữa mới có cặp (key, model) còn việc được cấp phát. Ngủ đúng bằng con số này
    thay vì poll mù — cặp nào hồi quota sớm nhất thì vòng sau bắt được ngay.
    """
    best = MAX_DISPATCH_SLEEP
    now = time.time()
    for m in models:
        st = states[m]
        if not st.queue or st.day_exhausted:
            continue
        for slot in router.slots:
            if slot.key in st.blocked_keys:
                continue
            cd = max(0.0, slot.cooldown_until(m) - now)
            # Cửa sổ trượt: request cũ nhất rời cửa sổ thì có thêm 1 suất
            oldest = slot.oldest_request(m)
            win = max(0.0, oldest + 60.0 - now) if oldest else 0.0
            best = min(best, max(cd, win))
    return best
