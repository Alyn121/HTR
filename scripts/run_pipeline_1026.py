"""Chạy scripts/run_pipeline_v5.py trên data/baigiai_2026_10_26_run1453 mà KHÔNG sửa file runner.

python -X utf8 scripts/run_pipeline_1026.py --config <yaml> --out <dir> [--workers N] [--prepare-only]

Runner ghi digest của chính nó vào manifest nên sửa nó sẽ làm hỏng việc chạy tiếp các run cũ. Wrapper này:
1. thay tiền tố đường dẫn dữ liệu trong bộ nhớ (cùng hành vi, cùng manifest);
2. thay BoundedClient.send bằng resilient_send: HTTP 429 (rate limit theo phút) KHÔNG tính vào max_attempts,
   chỉ chờ rồi thử lại tới hết page_timeout, giống dispatcher cũ trong src/inference.py. Runner gốc đếm mỗi 429
   là một lần thử nên với 22 key, 3 lần thử cháy hết trong vài giây và trang bị ghi lỗi oan.
   Lỗi 500/502/503/504 (Google quá tải) cũng nghỉ chung có backoff 2s→60s và được tối đa 5 lần thử thay vì 3.
Kết quả khi thành công giống hệt runner gốc; chỉ khác lúc gặp 429.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

RUNNER = Path(__file__).resolve().with_name("run_pipeline_v5.py")
TRUST_OLD = 'len(crops) == {"A": 5, "B": 3}[kind]'  # điều kiện cố định 5/3 ô của runner gốc; --flex-blocks thay bằng ALLOWED_BLOCKS
OLD, NEW = '"data/baigiai/', '"data/baigiai_2026_10_26_run1453/'
EXPECTED_REFS = 6  # metadata x2, images, task_context, labels x2; runner đổi thì dừng thay vì chạy sai dữ liệu
MIN_BACKOFF, MAX_BACKOFF = 2.0, 25.0
MIN_DISPATCH_GAP, MAX_DISPATCH_GAP = 1.5, 15.0
SERVER_STATUS = {500, 502, 503, 504}  # server Google quá tải/lỗi: nghỉ chung có backoff, cho tối đa SERVER_ATTEMPTS lần
SERVER_ATTEMPTS = 5
KEPT_429_RECEIPTS = 3  # chỉ giữ vài receipt 429 đầu để record không phình; tổng số nằm ở trường rate_limited
MAX_REDO = 1  # --output-fixes: gọi lại tối đa 1 lần khi đầu ra hỏng (needs_retry)
FIXES_VERSION = "v1"  # đổi khi pre_fix/post_fix/needs_retry đổi hành vi; ghi vào block_mode.json để không trộn kết quả


_B = chr(92)  # dấu gạch ngược; tránh rò escape khi file đi qua shell
_TAG = re.compile(r"</?\s*(?!del\b)[A-Za-zÀ-ỹ]+\s*>")                      # <tex>, </tex>, <ins>, <phải>… (giữ <del>)
_LATEX_DEL = re.compile(_B * 2 + r"langle\s*(/?)\s*del\s*" + _B * 2 + r"rangle")  # \langle del\rangle trong công thức
_HEADER = re.compile(r"(?m)^\s*Câu\s+(\d+|\?)\s*:")
_HEADER_NO_COLON = re.compile(r"(?m)^(\s*)Câu\s+(\d+|\?)[ \t]+(?=\S)")
_ANY_HEADER = re.compile(r"(?m)^\s*Câu\s+(\d+|\?)")
_BLANK_B = re.compile(r"^Câu \?:\s*$")
_LATEXIFIED = re.compile(_B * 2 + r"(space|hphantom|vphantom|phantom)(?![A-Za-z])|"
                         + _B * 2 + r"(hat|bar|dot|tilde|acute|grave|breve)\{[A-Za-zà-ỹ]\}")


def pre_fix(raw: str) -> str:
    """Sửa định dạng TRƯỚC postprocess của runner: thẻ lạ, <del> bị viết thành \\langle del\\rangle, tiêu đề thiếu ':'."""
    t = _LATEX_DEL.sub(lambda m: f"<{m.group(1)}del>", raw)
    t = _TAG.sub("", t)
    if not _HEADER.search(t):  # chỉ khi cả trang không có tiêu đề hợp lệ: tránh đụng chữ "Câu 1 ..." trong bài làm
        t = _HEADER_NO_COLON.sub(lambda m: f"{m.group(1)}Câu {m.group(2)}: ", t)
    return t


def post_fix(text: str, raw: str, content_type: str) -> str:
    """Sửa SAU postprocess: phiếu B trống bị nở thành 3 khối (luật của bộ cũ) → giữ đúng số khối model đã trả."""
    lines = text.splitlines()
    if content_type == "phieu_B" and lines and all(_BLANK_B.match(ln) for ln in lines):
        n = len(_ANY_HEADER.findall(raw))
        if 0 < n < len(lines):
            return "\n".join(lines[:n])
    return text


def needs_retry(text: str) -> str | None:
    """Lý do gọi lại một lần nếu đầu ra hỏng kiểu không sửa được bằng hậu xử lý; None nếu ổn."""
    if len(_LATEXIFIED.findall(text)) >= 3:
        return "latexified_text"
    if text.strip() and not _ANY_HEADER.search(text):
        return "no_headers"
    return None


_REPEAT = re.compile(r"(.{8,200}?)(?:\s*\1){2,}", re.S)


def trim_repetition(text: str) -> tuple[str, int]:
    """Gộp đoạn lặp liên tiếp (>= 3 lần) còn 1 lần. Trả (văn bản, số đoạn đã gộp)."""
    return _REPEAT.subn(r"\1", text)


def _shared_pause(self, hint):
    """Cả client nghỉ chung + tăng giãn cách gửi (AIMD) để tránh thundering herd khi hết giờ nghỉ."""
    now = time.monotonic()
    with self.lock:
        if now >= getattr(self, "pause_until", 0.0):
            self.backoff = min(max(getattr(self, "backoff", 0.0) * 2, MIN_BACKOFF), MAX_BACKOFF)
            wait = hint if hint is not None else self.backoff
            self.pause_until = now + wait
            step = min(MIN_DISPATCH_GAP, wait)
            cap = min(MAX_DISPATCH_GAP, MAX_BACKOFF)
            self.dispatch_gap = min(max(getattr(self, "dispatch_gap", 0.0) * 1.5, step), cap)


def resilient_send(self, payload, ns):
    """Thay BoundedClient.send. `ns` là namespace của runner (_post, _read_error, _extract_text, urllib, json)."""
    cfg, model = self.cfg, self.cfg["model"]
    base_gap = float(cfg.get("min_dispatch_gap", 0.0))
    started = time.monotonic()
    deadline = started + cfg["page_timeout"]
    receipts, attempts, limited, server_fail = [], 0, 0, 0
    redo, fallback = 0, None  # gọi lại tối đa MAX_REDO lần khi đầu ra hỏng; giữ bản đầu làm dự phòng
    last_error = "quota_wait_timeout"
    while attempts < cfg["max_attempts"] and server_fail < SERVER_ATTEMPTS and time.monotonic() < deadline:
        # Cổng giãn cách nguyên tử: kết hợp pause_until và next_dispatch_at trong lock để chỉ nhả từng luồng
        # một thay vì mọi luồng thức dậy đập API cùng giây (thundering herd).
        slot = None
        wait_for = 0.0
        with self.lock:
            now = time.monotonic()
            gate = max(getattr(self, "pause_until", 0.0), getattr(self, "next_dispatch_at", 0.0))
            if gate > now:
                wait_for = gate - now
            else:
                usable = [s for s in self.router.slots if s.name not in self.blocked]
                if not usable:
                    return "", {"error": "no_available_credentials", "attempt_receipts": receipts}
                rr = getattr(self, "_rr_idx", 0) % len(usable)
                ordered = usable[rr:] + usable[:rr]
                for offset, s in enumerate(ordered):
                    if self.router.ready(s, model):
                        self.router.take(s, model)
                        self._rr_idx = (rr + offset + 1) % len(usable)
                        gap = max(base_gap, getattr(self, "dispatch_gap", 0.0))
                        if gap > 0:
                            self.next_dispatch_at = now + gap
                        slot = s
                        break
        if wait_for > 0:
            time.sleep(min(wait_for, 0.5))
            continue
        if slot is None:
            time.sleep(.5)
            continue
        t0 = time.monotonic()
        receipt = {"attempt": attempts + 1, "key_name": slot.name}
        counts = True
        try:
            body = ns["_post"](model, slot.key, payload, max(1, min(cfg["request_timeout"], deadline - t0)))
            self.router.report_success(slot.key, model)
            with self.lock:
                self.backoff = self.backoff / 2 if getattr(self, "backoff", 0.0) > 1 else 0.0
                cur_gap = getattr(self, "dispatch_gap", 0.0)
                if cur_gap > base_gap:
                    self.dispatch_gap = max(base_gap, cur_gap * 0.85)
            text, finish = ns["_extract_text"](body)
            usage = body.get("usageMetadata") or {}
            receipt.update(status=200, finish_reason=finish,
                           prompt_tokens=int(usage.get("promptTokenCount") or 0),
                           output_tokens=int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0),
                           thought_tokens=int(usage.get("thoughtsTokenCount") or 0))
            last_error = None if text.strip() and finish != "MAX_TOKENS" else "empty_or_truncated_response"
        except ns["urllib"].error.HTTPError as exc:
            info = ns["_read_error"](exc)
            receipt.update(status=exc.code, quota_id=info.quota_id)
            last_error = f"HTTP_{exc.code}"
            if exc.code in (401, 403, 404) or (exc.code == 429 and "perday" in info.quota_id.lower()):
                with self.lock:
                    self.blocked.add(slot.name)
            elif exc.code == 429:
                counts = False
                limited += 1
                self.router.report_rate_limit(slot.key, model, cooldown=info.retry_delay, quota_id=info.quota_id)
                _shared_pause(self, info.retry_delay)
            elif exc.code in SERVER_STATUS:
                counts = False
                server_fail += 1
                self.router.cooldown_key(slot.key, model, 5)
                _shared_pause(self, None)
            else:
                self.router.cooldown_key(slot.key, model, 5)
            text, finish = "", ""
        except OSError as exc:
            # Lỗi mạng / SSL write timeout thoáng qua: cho retry như lỗi server (tối đa SERVER_ATTEMPTS) + nghỉ ngắn
            last_error = type(exc).__name__
            receipt["error_type"] = last_error
            counts = False
            server_fail += 1
            self.router.cooldown_key(slot.key, model, 5)
            _shared_pause(self, None)
            text, finish = "", ""
        except ns["json"].JSONDecodeError as exc:
            # Exception text can contain a request URL/API key: log type only.
            last_error = type(exc).__name__
            receipt["error_type"] = last_error
            self.router.cooldown_key(slot.key, model, 5)
            text, finish = "", ""
        receipt["latency_ms"] = round((time.monotonic() - t0) * 1000, 2)
        if counts:
            attempts += 1
            receipts.append(receipt)
        elif receipt.get("status") in SERVER_STATUS or receipt.get("error_type") or limited <= KEPT_429_RECEIPTS:
            receipts.append(receipt)
        if finish == "MAX_TOKENS" and text.strip():
            # Hết token vì lặp vô hạn: temperature 0 thì gọi lại ra y hệt (lượt 20261114: 3 lần × ~10 phút rồi
            # timeout cả trang). Gộp đoạn lặp và nhận luôn; hết token mà không lặp thì vẫn gọi lại như cũ.
            trimmed, n_rep = trim_repetition(text)
            if n_rep:
                receipt["degenerate"] = f"loop_trimmed:{n_rep}"
                text, last_error = trimmed, None
        if last_error is None and redo < (MAX_REDO if getattr(self, "redo_on_bad", False) else 0) and (why := needs_retry(text)):
            redo += 1
            receipt["degenerate"] = why
            fallback = fallback or (text, finish, receipt["latency_ms"])
            continue
        if last_error is None:
            return text, {"error": None, "finish_reason": finish, "attempt_receipts": receipts, "rate_limited": limited,
                          "degenerate_retries": redo, "server_errors": server_fail,
                          "latency_ms": receipt["latency_ms"], "wall_ms": (time.monotonic() - started) * 1000,
                          **{k: sum(x.get(k, 0) for x in receipts) for k in ["prompt_tokens", "output_tokens", "thought_tokens"]}}
        if receipt.get("status") == 400:
            break
    if fallback:  # lần gọi lại thất bại: dùng bản đầu (hỏng nhưng còn hơn trang trống)
        text, finish, latency = fallback
        return text, {"error": None, "finish_reason": finish, "attempt_receipts": receipts, "rate_limited": limited,
                      "degenerate_retries": redo, "server_errors": server_fail, "latency_ms": latency,
                      "wall_ms": (time.monotonic() - started) * 1000,
                      **{k: sum(x.get(k, 0) for x in receipts) for k in ["prompt_tokens", "output_tokens", "thought_tokens"]}}
    return "", {"error": last_error, "attempt_receipts": receipts, "rate_limited": limited, "server_errors": server_fail,
                "wall_ms": (time.monotonic() - started) * 1000}


def gemini_to_openai(payload: bytes, model: str) -> dict:
    """Payload generateContent (src/inference._build_payload) → body /v1/chat/completions của vLLM.
    Ảnh đứng trước chữ như payload gốc (Gemma khuyên đặt ảnh trước). mediaResolution bỏ qua: ngân sách token ảnh
    của Gemma đặt ở server (--mm-processor-kwargs) hoặc qua VLLM_MAX_SOFT_TOKENS."""
    g = json.loads(payload)
    content = []
    for part in g["contents"][0]["parts"]:
        if "inline_data" in part:
            d = part["inline_data"]
            content.append({"type": "image_url", "image_url": {"url": f"data:{d['mime_type']};base64,{d['data']}"}})
        else:
            content.append({"type": "text", "text": part["text"]})
    messages = [{"role": "user", "content": content}]
    if "systemInstruction" in g:
        messages.insert(0, {"role": "system", "content": "".join(p["text"] for p in g["systemInstruction"]["parts"])})
    gen = g.get("generationConfig", {})
    body = {"model": model, "messages": messages, "max_tokens": int(os.environ.get("VLLM_MAX_TOKENS", "4096"))}
    if gen.get("temperature") is not None:
        body["temperature"] = gen["temperature"]
    if "thinkingConfig" in gen:
        body["chat_template_kwargs"] = {"enable_thinking": True}
    elif os.environ.get("VLLM_DISABLE_THINKING"):   # Qwen3.5/OCRia: template mặc định bật suy nghĩ → tắt như lúc đọc ô
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if os.environ.get("VLLM_MAX_SOFT_TOKENS"):
        body["mm_processor_kwargs"] = {"max_soft_tokens": int(os.environ["VLLM_MAX_SOFT_TOKENS"])}
    return body


def openai_to_gemini(body: dict) -> dict:
    """Phản hồi chat completions → dạng generateContent để _extract_text và resilient_send dùng nguyên."""
    choice = (body.get("choices") or [{}])[0]
    finish = {"length": "MAX_TOKENS", "stop": "STOP"}.get(choice.get("finish_reason"), str(choice.get("finish_reason")))
    usage = body.get("usage") or {}
    return {"candidates": [{"content": {"parts": [{"text": (choice.get("message") or {}).get("content") or ""}]},
                            "finishReason": finish}],
            "usageMetadata": {"promptTokenCount": usage.get("prompt_tokens", 0),
                              "candidatesTokenCount": usage.get("completion_tokens", 0)}}


def openai_post(base: str):
    """Thay src.inference._post: gọi server OpenAI-compatible (vLLM). api_key của router bị bỏ qua, không gửi đi."""
    def post(model_name, api_key, payload, timeout):
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
                                     data=json.dumps(gemini_to_openai(payload, model_name)).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return openai_to_gemini(json.loads(r.read()))
    return post


DATASETS = {"run1453": NEW, "baigiai": OLD,  # baigiai = giữ nguyên data/baigiai (bộ 721 trang)
            "unlabeled": '"data/baigiai_2026_10_26_unlabeled/'}  # 410 trang chưa có nhãn (labels/test là file rỗng giữ chỗ)


def remap_source(source: str, dataset: str = "run1453") -> str:
    """Mã runner → trỏ dữ liệu sang bộ được chọn (mặc định: bộ 1453 trang)."""
    found = source.count(OLD)
    if found != EXPECTED_REFS:
        raise SystemExit(f"Runner đã đổi: thấy {found} tham chiếu {OLD!r}, cần {EXPECTED_REFS}. Kiểm tra lại wrapper.")
    if dataset not in DATASETS:
        raise SystemExit(f"--dataset không hợp lệ: {dataset!r}")
    return source.replace(OLD, DATASETS[dataset])


def _mode_marker(out_dir: Path, flex: bool, detector_sha: str | None, fixes: bool = False, backend: str | None = None,
                 dataset: str = "run1453"):
    """Mỗi thư mục output chỉ một chế độ (cắt ô, sửa đầu ra): runner không ghi chế độ vào manifest nên tự chặn trộn."""
    marker = out_dir / "block_mode.json"
    want = {"flex_blocks": flex, "detector_sha256": detector_sha}
    if fixes:  # thư mục cũ không có khoá này nên dấu của chúng vẫn khớp khi không bật cờ
        want["output_fixes"] = FIXES_VERSION
    if backend:
        want["backend"] = backend
    if dataset != "run1453":  # thư mục cũ (bộ 1453) không có khoá này
        want["dataset"] = dataset
    if marker.exists():
        have = json.loads(marker.read_text(encoding="utf-8"))
        if have != want:
            raise SystemExit(f"{out_dir} đã chạy với chế độ cắt ô khác ({have}); dùng --out mới, không trộn.")
        return
    preds = out_dir / "predictions.jsonl"
    if (flex or fixes or backend) and preds.exists() and preds.stat().st_size:
        raise SystemExit(f"{out_dir} đã có kết quả chế độ khác; dùng --out mới cho --flex-blocks/--output-fixes.")
    out_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(want), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--flex-blocks", action="store_true", help="cắt ô bằng src/blocks_flex.py (mẫu phiếu mới)")
    cli.add_argument("--output-fixes", action="store_true", help="pre_fix/post_fix + gọi lại 1 lần khi đầu ra hỏng")
    cli.add_argument("--openai-base", help="gọi server OpenAI-compatible (vLLM), vd http://localhost:8000/v1")
    cli.add_argument("--out")
    cli.add_argument("--dataset", default="run1453", choices=list(DATASETS),
                     help="run1453 = data/baigiai_2026_10_26_run1453 (mặc định); baigiai = bộ 721 trang data/baigiai; "
                          "unlabeled = 410 trang chưa có nhãn (scripts/build_unlabeled_dataset.py)")
    known, rest = cli.parse_known_args(sys.argv[1:])
    flex, fixes, base = known.flex_blocks, known.output_fixes, known.openai_base
    if base:
        if not known.out:
            raise SystemExit("--openai-base cần --out mới (không trộn với kết quả Gemini API).")
        os.environ.setdefault("GEMINI_API_KEY", "vllm-local")  # router cần ≥1 key; key này không được gửi đi
    source = remap_source(RUNNER.read_text(encoding="utf-8"), known.dataset)
    detector_sha = None
    if flex:
        if source.count(TRUST_OLD) != 1:
            raise SystemExit(f"Runner đã đổi: không thấy đúng một điều kiện {TRUST_OLD!r}. Kiểm tra lại wrapper.")
        if not known.out:
            raise SystemExit("--flex-blocks cần --out để đánh dấu chế độ của thư mục kết quả.")
        source = source.replace(TRUST_OLD, "len(crops) in ALLOWED_BLOCKS[kind]")
        detector_sha = hashlib.sha256((RUNNER.parents[1] / "src" / "blocks_flex.py").read_bytes()).hexdigest()
    if known.out:
        _mode_marker(RUNNER.parents[1] / known.out, flex, detector_sha, fixes, "vllm" if base else None, known.dataset)
    ns = {"__file__": str(RUNNER), "__name__": "run_pipeline_v5"}  # khác __main__ nên chưa tự chạy main()
    exec(compile(source, str(RUNNER), "exec"), ns)
    if flex:  # runner đã đặt ROOT vào sys.path khi exec nên import src.* được
        from src.blocks_flex import ALLOWED_BLOCKS, crop_blocks_flex
        ns["crop_blocks"], ns["ALLOWED_BLOCKS"] = crop_blocks_flex, ALLOWED_BLOCKS
    if fixes:
        original = ns["postprocess"]
        ns["postprocess"] = lambda raw, content_type="": post_fix(original(pre_fix(raw), content_type), raw, content_type)
        ns["BoundedClient"].redo_on_bad = True
    if base:
        ns["_post"] = openai_post(base)
    ns["BoundedClient"].send = lambda self, payload: resilient_send(self, payload, ns)
    drop = {"--flex-blocks", "--output-fixes"}
    argv = sys.argv[1:]
    for flag in ("--dataset",):  # bỏ "--dataset X" / "--dataset=X" trước khi giao cho runner
        if any(a.startswith(flag) for a in argv):
            i = next(i for i, a in enumerate(argv) if a.startswith(flag))
            argv = argv[:i] + argv[i + (1 if "=" in argv[i] else 2):]
    if base:  # bỏ "--openai-base URL" hoặc "--openai-base=URL" trước khi giao cho runner
        i = next(i for i, a in enumerate(argv) if a.startswith("--openai-base"))
        argv = argv[:i] + argv[i + (1 if "=" in argv[i] else 2):]
    sys.argv = [str(RUNNER)] + [a for a in argv if a not in drop]
    return ns["main"]()


if __name__ == "__main__":
    raise SystemExit(main())
