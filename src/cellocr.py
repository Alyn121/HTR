"""OCR theo Ô/KHỐI cho phiếu bài làm (xem src/cells.py cho lý do cắt).

Luồng mỗi ảnh:
  split → ô trống bỏ qua (không gọi API) → OCR từng ô (pass 1) → [soát lại với ảnh + bản nháp (pass 2)]
  → hậu xử lý → ghép "Câu <số>: <nội dung>" đúng định dạng nhãn.
Phiếu B: thêm 1 request đọc 2 ô vuông số câu; không đọc được → "?".

Cache append-only: mỗi lời gọi ghi 1 dòng JSONL (key = ảnh|ô|bước|model) nên chạy lại là resume,
và có thể chấm lại offline mà không tốn API.
"""

from __future__ import annotations

import io
import json
import re
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .api_router import APIKeyRouter
from .cells import Cell
from .inference import _build_payload, _extract_text, _post, _read_error
from .postprocess import postprocess

RETRYABLE = {500, 502, 503, 504}


def _jpeg(im, max_w: int = 2000) -> bytes:
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)))
    b = io.BytesIO()
    im.convert("RGB").save(b, "JPEG", quality=93)
    return b.getvalue()


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, dict] = {}
        self.lock = threading.Lock()
        if path.exists():
            for ln in path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    self.data[r["key"]] = r

    def put(self, key: str, text: str, **extra):
        r = {"key": key, "text": text, **extra}
        with self.lock:
            self.data[key] = r
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


class CellOCR:
    def __init__(self, router: APIKeyRouter, model: str, store: Store, cfg: dict, timeout: float = 120):
        self.router, self.model, self.store, self.cfg = router, model, store, cfg
        self.timeout = timeout
        self.lock = threading.Lock()
        self.blocked: set[str] = set()
        self.tokens = 0

    # ---- một lời gọi, có chờ quota + retry ----------------------------------
    def _call(self, images: list[bytes], prompt: str, max_attempts: int = 8) -> tuple[str, dict]:
        thinking = None if self.model.startswith("gemma") else self.cfg.get("thinking_level")
        payload = _build_payload([(b, "image/jpeg") for b in images], "image/jpeg", prompt,
                                 thinking, self.cfg.get("system_instruction"),
                                 self.cfg.get("temperature"), self.cfg.get("media_resolution"))
        return self._send(payload, max_attempts)

    def _send(self, payload: bytes, max_attempts: int = 8) -> tuple[str, dict]:
        """Gửi payload dựng sẵn (vd few-shot nhiều lượt) với cùng cơ chế chờ quota + retry."""
        fails = 0
        while True:
            slot = None
            with self.lock:
                for s in self.router.slots:
                    if s.name not in self.blocked and self.router.ready(s, self.model):
                        slot = s
                        self.router.take(s, self.model)
                        break
            if slot is None:
                time.sleep(0.5)
                continue
            try:
                t0 = time.time()
                body = _post(self.model, slot.key, payload, self.timeout)
                self.router.report_success(slot.key, self.model)
                text, finish = _extract_text(body)
                u = body.get("usageMetadata") or {}
                self.tokens += int(u.get("totalTokenCount") or 0)
                if not text and fails < 2:       # rỗng bất thường (thinking hết token) → thử lại
                    fails += 1
                    continue
                thought = int(u.get("thoughtsTokenCount") or 0)
                return text, {"latency_ms": round((time.time() - t0) * 1000), "finish": finish,
                              "tokens": int(u.get("totalTokenCount") or 0),
                              "prompt_tokens": int(u.get("promptTokenCount") or 0),
                              "thought_tokens": thought,
                              "output_tokens": int(u.get("candidatesTokenCount") or 0) + thought}
            except urllib.error.HTTPError as e:
                info = _read_error(e)
                if e.code in (403, 404):
                    self.blocked.add(slot.name)
                elif e.code == 429:
                    if "perday" in info.quota_id.lower():
                        self.blocked.add(slot.name)
                    else:
                        self.router.report_rate_limit(slot.key, self.model,
                                                      cooldown=info.retry_delay, quota_id=info.quota_id)
                else:
                    fails += 1
                    self.router.cooldown_key(slot.key, self.model, min(2 ** fails, 30))
                    if e.code not in RETRYABLE and fails >= max_attempts:
                        return "", {"error": f"HTTP {e.code} {info.message[:100]}"}
            except (OSError, json.JSONDecodeError):
                fails += 1
                self.router.cooldown_key(slot.key, self.model, min(2 ** fails, 30))
            if fails >= max_attempts:
                return "", {"error": "max_attempts"}

    # ---- đọc 1 ô ------------------------------------------------------------
    def read_cell(self, sid: str, loai: str, cell: Cell, verify: bool) -> str:
        if cell.empty:
            return ""
        k1 = f"{sid}|{cell.key}|p1|{self.model}"
        if k1 not in self.store.data:
            text, meta = self._call([_jpeg(cell.image)], self.cfg["cell_prompt"][loai])
            self.store.put(k1, text, **meta)
        text = self.store.data[k1]["text"]
        if verify and text.strip():
            k2 = f"{sid}|{cell.key}|p2|{self.model}"
            if k2 not in self.store.data:
                p = self.cfg["verify_prompt"][loai].replace("{draft}", text)
                t2, meta = self._call([_jpeg(cell.image)], p)
                self.store.put(k2, t2 or text, **meta)
            text = self.store.data[k2]["text"]
        return _clean_cell(text, cell.label)

    def read_digits(self, sid: str, cell: Cell) -> str:
        k = f"{sid}|{cell.key}|dig|{self.model}"
        if k not in self.store.data:
            text, meta = self._call([_jpeg(cell.digits, 800)], self.cfg["digits_prompt"])
            self.store.put(k, text, **meta)
        m = re.findall(r"[0-9?]", self.store.data[k]["text"])
        digits = "".join(m[:2])
        return digits if re.fullmatch(r"\d\d", digits) else "?"

    def read_page(self, sid: str, loai: str, cells: list[Cell], verify: bool) -> str:
        blocks = []
        for c in cells:
            body = self.read_cell(sid, loai, c, verify)
            label = c.label or self.read_digits(sid, c)
            blocks.append(f"Câu {label}: {body}".rstrip())
        return postprocess("\n".join(blocks), f"phieu_{loai}")


def _clean_cell(text: str, label: str) -> str:
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip())
    t = re.sub(r"^\s*Câu\s*[\d?]*\s*:\s*", "", t)          # model lỡ lặp nhãn
    if re.fullmatch(r"\s*(\[?\s*(trống|empty)\s*\]?|\(trống\)|—|-)\s*", t, re.I):
        return ""
    return t.strip()


def run_pages(items, ocr: CellOCR, verify: bool, workers: int = 24, progress=print) -> dict[str, str]:
    """items: [(sid, loai, cells)] → {sid: dự đoán trang}."""
    out: dict[str, str] = {}
    done = [0]

    def one(it):
        sid, loai, cells = it
        out[sid] = ocr.read_page(sid, loai, cells, verify)
        done[0] += 1
        if done[0] % 10 == 0:
            progress(f"  {done[0]}/{len(items)} ảnh · {ocr.tokens / 1000:.0f}k token")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, items))
    return out
