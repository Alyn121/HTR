"""
API Key Router - Quản lý pool API keys với tự động rotation.

QUAN TRỌNG — trạng thái theo CẶP (key, model), không phải theo key:
    Quota free tier của Gemini là per-project-per-model. Nếu cho cả key nghỉ khi nó
    bị 429 ở model A thì model B mất luôn key đó dù model B còn nguyên quota riêng.
    Với 4 model, cách đó làm 12 key nguội hết trong ~2 phút và pipeline chỉ biết chờ.
    Nên cả cooldown lẫn cửa sổ đếm RPM đều tính riêng cho từng (key, model)
    → 12 key × 4 model = 48 slot độc lập.

Cơ chế:
- Chọn key ít request nhất trong sliding window CỦA MODEL ĐANG CHẠY
- Tự chuyển key khi gần đạt RPM limit (pre-emptive)
- Cooldown khi 429, ưu tiên `RetryInfo.retryDelay` do server chỉ định
- `exclude` để loại key bị 403/404 với model đó
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from rich.console import Console

console = Console()

WINDOW_SECONDS = 60.0

# Cooldown khởi điểm khi server KHÔNG trả RetryInfo.retryDelay.
# Đo được: quota là của project và dùng chung mọi key (12 key cùng 429 trong vài
# giây), nên phạt cứng 65s mỗi key làm cả pool tối đen lâu hơn mức cần thiết. Cửa sổ
# quota trượt dần nên capacity hồi lại từng chút. Vì vậy bắt đầu nhỏ rồi tự dò lên.
BASE_COOLDOWN = 5.0


@dataclass
class _Usage:
    """Trạng thái của 1 key với 1 model cụ thể."""
    timestamps: deque = field(default_factory=deque)
    cooldown_until: float = 0.0
    penalty: float = 0.0        # cooldown hiện tại khi server không nói retryDelay


@dataclass
class KeySlot:
    """Wrap 1 API key với tracking metadata theo từng model."""
    key: str
    name: str                      # VD: "GEMINI_API_KEY_1"
    usage: dict = field(default_factory=dict)   # model_name -> _Usage
    total_requests: int = 0
    total_errors: int = 0
    disabled: bool = False

    def _u(self, model: str) -> _Usage:
        return self.usage.setdefault(model, _Usage())

    def is_cooling_down(self, model: str) -> bool:
        return self.disabled or time.time() < self._u(model).cooldown_until

    def cooldown_until(self, model: str) -> float:
        return self._u(model).cooldown_until

    def requests_in_window(self, model: str, window: float = WINDOW_SECONDS) -> int:
        """Đếm số request của (key, model) này trong sliding window."""
        u = self._u(model)
        cutoff = time.time() - window
        while u.timestamps and u.timestamps[0] < cutoff:
            u.timestamps.popleft()
        return len(u.timestamps)

    def oldest_request(self, model: str, window: float = WINDOW_SECONDS) -> float:
        """
        Timestamp của request cũ nhất còn trong cửa sổ, 0 nếu cửa sổ rỗng.
        Dispatcher dùng để tính CHÍNH XÁC bao lâu nữa cặp này có thêm 1 suất quota:
        `oldest + 60 - now`. Nhờ vậy không phải poll mù.
        """
        self.requests_in_window(model, window)      # dọn timestamp cũ trước
        u = self._u(model)
        return u.timestamps[0] if u.timestamps else 0.0

    def record_request(self, model: str):
        self._u(model).timestamps.append(time.time())
        self.total_requests += 1

    def set_cooldown(self, model: str, seconds: float):
        self._u(model).cooldown_until = time.time() + seconds
        self.total_errors += 1

    def raise_penalty(self, model: str, cap: float) -> float:
        """Gấp đôi cooldown tự dò của (key, model) này. Dùng khi server không nói rõ."""
        u = self._u(model)
        u.penalty = min(max(u.penalty * 2, BASE_COOLDOWN), cap)
        return u.penalty

    def ease_penalty(self, model: str):
        """Request thành công → giảm nửa cooldown tự dò, không về 0 để tránh dao động."""
        u = self._u(model)
        if u.penalty:
            u.penalty = max(BASE_COOLDOWN, u.penalty / 2)


class APIKeyRouter:
    """
    Router quản lý pool API keys với rate limiting theo từng (key, model).

    Sử dụng:
        router = APIKeyRouter(rpm_limit=15, cooldown_seconds=65)
        key = router.get_key(model)                  # None nếu mọi key bị exclude
        router.report_success(key, model)
        router.report_rate_limit(key, model, cooldown=..., quota_id=...)
    """

    def __init__(
        self,
        rpm_limit: int = 15,
        cooldown_seconds: float = 65.0,
        max_retries: int = 5,
    ):
        self.rpm_limit = rpm_limit
        self.cooldown_seconds = cooldown_seconds
        self.max_retries = max_retries
        self.slots: list[KeySlot] = []
        # rpm hiệu dụng theo TỪNG MODEL, tự dò bằng AIMD: 429 → giảm nửa, chạy êm →
        # tăng 1. Cần thiết vì `rpm_limit` trong config chỉ là hạn mức ghi trên giấy;
        # thực tế các key dùng chung quota project nên trần thật thấp hơn nhiều. Đo:
        # 24 sample tốn 77 request và 49 lần 429 khi cứ tin rpm_limit=5.
        self._model_rpm: dict = {}
        self._streak: dict = {}         # model -> số request thành công liên tiếp
        self._rpm_lock = threading.Lock()
        self._load_keys()

    def _load_keys(self):
        """Load API keys từ environment variables (GEMINI_API_KEY_1, _2, ...)."""
        pattern = re.compile(r"^GEMINI_API_KEY_(\d+)$")
        found = [
            (name, value.split("#")[0].strip())
            for name, value in os.environ.items()
            if pattern.match(name) and value and value.split("#")[0].strip() != "your_key_here"
        ]
        found.sort(key=lambda kv: int(kv[0].rsplit("_", 1)[1]))

        if not found:
            single = os.environ.get("GEMINI_API_KEY", "").strip()
            if single and single != "your_key_here":
                found = [("GEMINI_API_KEY", single)]

        if not found:
            raise ValueError(
                "Không tìm thấy API key nào! "
                "Hãy set GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... trong file .env"
            )

        self.slots = [KeySlot(key=k, name=n) for n, k in found]
        console.print(
            f"[green]✓[/green] Loaded [bold]{len(self.slots)}[/bold] API key(s): "
            f"{', '.join(s.name for s in self.slots)}"
        )

    @property
    def total_keys(self) -> int:
        return len(self.slots)

    # ------------------------------------------------------------------
    # Chọn key
    # ------------------------------------------------------------------

    def effective_rpm(self, model: str) -> int:
        """rpm hiệu dụng đang dùng cho model này (tự dò, xem `_model_rpm`)."""
        with self._rpm_lock:
            return self._model_rpm.setdefault(model, self.rpm_limit)

    def _shrink_rpm(self, model: str):
        """429 → giảm nửa rpm của model đó (sàn 1)."""
        with self._rpm_lock:
            cur = self._model_rpm.setdefault(model, self.rpm_limit)
            new = max(1, math.ceil(cur / 2))
            self._streak[model] = 0
            if new < cur:
                self._model_rpm[model] = new
                console.print(f"[cyan]⚙[/cyan] {model}: rpm {cur} → {new} (gặp 429)")

    def _grow_rpm(self, model: str, after: int = 20):
        """Chạy êm `after` request liên tiếp → thử nới rpm thêm 1, trần là rpm_limit."""
        with self._rpm_lock:
            cur = self._model_rpm.setdefault(model, self.rpm_limit)
            n = self._streak.get(model, 0) + 1
            self._streak[model] = n
            if n >= after and cur < self.rpm_limit:
                self._model_rpm[model] = cur + 1
                self._streak[model] = 0
                console.print(f"[cyan]⚙[/cyan] {model}: rpm {cur} → {cur + 1} (chạy êm)")

    def ready(self, slot: KeySlot, model: str) -> bool:
        """
        Cặp (key, model) này còn suất để cấp phát ngay không? Dispatcher chỉ cần
        câu trả lời này; việc chọn key do nó quyết định.
        """
        return (
            not slot.is_cooling_down(model)
            and slot.requests_in_window(model) < self.effective_rpm(model)
        )

    def take(self, slot: KeySlot, model: str):
        """Ghi nhận 1 request sắp gửi bằng cặp (key, model) này."""
        slot.record_request(model)

    # ------------------------------------------------------------------
    # Báo kết quả
    # ------------------------------------------------------------------

    def report_success(self, key: str, model: str):
        slot = self._find_slot_by_key(key)
        if slot:
            slot.ease_penalty(model)
        self._grow_rpm(model)

    def cooldown_key(self, key: str, model: str, seconds: float, reason: str = ""):
        """Cho cặp (key, model) nghỉ. Dùng cho cả 429 và lỗi 5xx."""
        slot = self._find_slot_by_key(key)
        if slot:
            slot.set_cooldown(model, max(seconds, 1.0))
            if reason:
                console.print(
                    f"[yellow]⏸[/yellow] {slot.name}/{model} nghỉ {seconds:.0f}s — {reason}"
                )

    def report_rate_limit(
        self,
        key: str,
        model: str,
        retry_count: int = 0,
        cooldown: Optional[float] = None,
        quota_id: str = "",
    ) -> float:
        """
        Báo cặp (key, model) bị rate limit (429).

        Args:
            cooldown: thời gian do SERVER chỉ định (RetryInfo.retryDelay) — ưu tiên
                hơn hằng số `cooldown_seconds` trong config.
            quota_id: QuotaFailure.violations[].quotaId, VD
                "GenerateRequestsPerMinutePerProjectPerModel-FreeTier". Dùng để biết
                429 này là giới hạn theo PHÚT hay theo NGÀY.

        Returns:
            Số giây nên chờ trước khi retry sample đó (exponential backoff).
        """
        self._shrink_rpm(model)

        slot = self._find_slot_by_key(key)
        if slot:
            if cooldown is None:
                # Server không nói chờ bao lâu → tự dò: 5s, 10s, 20s… trần là
                # cooldown_seconds. Thành công thì giảm nửa (xem ease_penalty).
                wait = slot.raise_penalty(model, self.cooldown_seconds)
                note = " [dim](tự dò)[/dim]"
            else:
                wait = max(cooldown, 1.0)
                note = " [dim](theo retryDelay của server)[/dim]"
            slot.set_cooldown(model, wait)
            console.print(
                f"[red]⚠[/red] {slot.name}/{model} hit rate limit → "
                f"cooldown {wait:.0f}s{note}"
            )

        return min(2 ** retry_count, 60)

    def report_error(self, key: str, error: str):
        """Lỗi khác (không phải rate limit). Nếu là 401/403 thì vô hiệu hoá key vĩnh viễn."""
        slot = self._find_slot_by_key(key)
        if slot:
            slot.total_errors += 1
            if any(err_code in error for err_code in ("401", "UNAUTHENTICATED", "403", "PERMISSION_DENIED", "CONSUMER_SUSPENDED")):
                slot.disabled = True
                console.print(f"[bold red]⛔ {slot.name} bị lỗi xác thực/quyền (401/403), đã loại khỏi pool.[/bold red]")
            else:
                console.print(f"[red]✗[/red] {slot.name} error: {error}")

    def _find_slot_by_key(self, key: str) -> Optional[KeySlot]:
        for slot in self.slots:
            if slot.key == key:
                return slot
        return None

    def get_stats(self) -> dict:
        """Thống kê tổng quan về key usage."""
        return {
            "total_keys": len(self.slots),
            "keys": [
                {
                    "name": s.name,
                    "total_requests": s.total_requests,
                    "total_errors": s.total_errors,
                    "cooling_models": sorted(
                        m for m in s.usage if s.is_cooling_down(m)
                    ),
                }
                for s in self.slots
            ],
        }

    # ------------------------------------------------------------------

    def _self_check(self):
        """Chạy: python -m src.api_router"""
        keys = [s.key for s in self.slots]
        assert len(keys) >= 2, "cần ít nhất 2 key trong .env để test"
        k0 = keys[0]
        s0, s1 = self.slots[0], self.slots[1]
        A, B = "model-a", "model-b"

        assert self.ready(s0, A) and self.ready(s1, A)

        # ĐIỂM CỐT LÕI: cooldown của (k0, A) không được ảnh hưởng tới model B,
        # cũng không ảnh hưởng tới key khác.
        self.cooldown_key(k0, A, 30)
        assert s0.is_cooling_down(A)
        assert not s0.is_cooling_down(B), "cooldown bị rò sang model khác!"
        assert not self.ready(s0, A)
        assert self.ready(s0, B), "key này vẫn phải dùng được cho model B"
        assert self.ready(s1, A), "cooldown bị rò sang key khác!"
        assert 25 < s0.cooldown_until(A) - time.time() <= 30
        assert s0.cooldown_until(B) == 0.0

        # cửa sổ RPM cũng phải tách theo model
        s0.record_request(B)
        s0.record_request(B)
        assert s0.requests_in_window(B) == 2
        assert s0.requests_in_window("model-c") == 0, "window bị rò sang model khác!"

        # chạm rpm hiệu dụng thì không ready nữa, nhưng model khác không liên can
        self.rpm_limit = 2
        self._model_rpm.clear()
        assert not self.ready(s0, B)
        assert self.ready(s0, "model-c")

        # AIMD: 429 giảm nửa rpm CỦA MODEL ĐÓ, model khác không đổi
        self.rpm_limit = 8
        self._model_rpm.clear()
        self._streak.clear()
        assert self.effective_rpm(A) == 8
        for expect in (4, 2, 1, 1):
            self.report_rate_limit(k0, A, cooldown=1)
            assert self.effective_rpm(A) == expect, (self.effective_rpm(A), expect)
        assert self.effective_rpm(B) == 8, "giảm rpm bị rò sang model khác!"

        # Chạy êm 20 request liên tiếp thì nới thêm 1
        for _ in range(19):
            self.report_success(k0, A)
        assert self.effective_rpm(A) == 1, "chưa đủ 20 lần thì chưa nới"
        self.report_success(k0, A)
        assert self.effective_rpm(A) == 2, self.effective_rpm(A)
        # 429 giữa chuỗi thì reset chuỗi thành công
        for _ in range(10):
            self.report_success(k0, A)
        self.report_rate_limit(k0, A, cooldown=1)
        for _ in range(10):
            self.report_success(k0, A)
        assert self.effective_rpm(A) == 1, "429 phải reset streak"

        # Cooldown tự dò khi server không trả retryDelay: 5 → 10 → 20 … trần
        # cooldown_seconds; thành công thì giảm nửa, không về 0.
        self.cooldown_seconds = 30
        s1.usage.clear()
        u = s1._u(A)
        for expect in (5, 10, 20, 30, 30):
            self.report_rate_limit(s1.key, A)          # không truyền cooldown
            assert u.penalty == expect, (u.penalty, expect)
        self.report_success(s1.key, A)
        assert u.penalty == 15, u.penalty
        for _ in range(5):
            self.report_success(s1.key, A)
        assert u.penalty == BASE_COOLDOWN, "giảm nửa không được xuống dưới BASE"
        # retryDelay của server thì bỏ qua cơ chế tự dò
        self.report_rate_limit(s1.key, A, cooldown=3)
        assert u.penalty == BASE_COOLDOWN, "có retryDelay thì không tăng phạt"
        assert 1 < u.cooldown_until - time.time() <= 3

        print("api_router.py: all checks passed")


if __name__ == "__main__":
    from pathlib import Path

    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent.parent / ".env")
    APIKeyRouter()._self_check()
