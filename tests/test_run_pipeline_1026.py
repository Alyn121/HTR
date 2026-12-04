import json
import threading
import urllib.error
from types import SimpleNamespace

from scripts import run_pipeline_1026 as w


class Router:
    def __init__(self, n=3):
        self.slots = [SimpleNamespace(name=f"k{i}", key=f"secret{i}") for i in range(n)]

    def ready(self, slot, model):
        return True

    def take(self, slot, model):
        pass

    def report_success(self, key, model):
        pass

    def report_rate_limit(self, key, model, cooldown=None, quota_id=""):
        pass

    def cooldown_key(self, key, model, seconds, reason=""):
        pass


def client(max_attempts=3, page_timeout=5.0, keys=3):
    cfg = {"model": "m", "page_timeout": page_timeout, "request_timeout": 5, "max_attempts": max_attempts}
    return SimpleNamespace(cfg=cfg, router=Router(keys), lock=threading.Lock(), blocked=set())


def http(code):
    return urllib.error.HTTPError("http://x", code, "err", {}, None)


def ns_for(outcomes, quota_id=""):
    calls = []

    def post(model, key, payload, timeout):
        calls.append(key)
        out = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if isinstance(out, int):
            raise http(out)
        return {"text": out}

    return {"_post": post, "_extract_text": lambda body: (body["text"], "STOP"),
            "_read_error": lambda e: SimpleNamespace(quota_id=quota_id, retry_delay=0.01),
            "urllib": urllib, "json": json}, calls


def test_429_does_not_consume_attempts():
    ns, calls = ns_for([429] * 5 + ["ok"])
    text, info = w.resilient_send(client(max_attempts=3), b"{}", ns)
    assert text == "ok" and info["error"] is None
    assert info["rate_limited"] == 5 and len(calls) == 6
    assert len(info["attempt_receipts"]) <= w.KEPT_429_RECEIPTS + 1


def test_only_429_until_timeout_reports_http_429():
    ns, calls = ns_for([429])
    text, info = w.resilient_send(client(page_timeout=0.3), b"{}", ns)
    assert text == "" and info["error"] == "HTTP_429"
    assert info["rate_limited"] >= 1
    assert len(info["attempt_receipts"]) <= w.KEPT_429_RECEIPTS


def test_other_errors_still_limited_by_max_attempts():
    ns, calls = ns_for([418])
    text, info = w.resilient_send(client(max_attempts=3), b"{}", ns)
    assert info["error"] == "HTTP_418" and len(calls) == 3
    assert info["rate_limited"] == 0 and info["server_errors"] == 0


def test_server_errors_back_off_and_get_five_tries(monkeypatch):
    monkeypatch.setattr(w, "MIN_BACKOFF", 0.01)
    monkeypatch.setattr(w, "MAX_BACKOFF", 0.05)
    ns, calls = ns_for([503] * 4 + ["ok"])
    c = client(max_attempts=3)
    text, info = w.resilient_send(c, b"{}", ns)
    assert text == "ok" and info["error"] is None
    assert info["server_errors"] == 4 and len(calls) == 5
    assert c.pause_until > 0  # đã từng nghỉ chung
    assert c.backoff == 0.0   # thành công thì backoff về 0


def test_server_errors_exhaust_after_five_tries(monkeypatch):
    monkeypatch.setattr(w, "MIN_BACKOFF", 0.01)
    monkeypatch.setattr(w, "MAX_BACKOFF", 0.05)
    ns, calls = ns_for([500])
    _, info = w.resilient_send(client(max_attempts=3), b"{}", ns)
    assert info["error"] == "HTTP_500" and len(calls) == w.SERVER_ATTEMPTS
    assert info["server_errors"] == w.SERVER_ATTEMPTS
    assert [r["status"] for r in info["attempt_receipts"]] == [500] * w.SERVER_ATTEMPTS


def test_per_day_429_blocks_key_and_stops():
    ns, calls = ns_for([429], quota_id="GenerateRequestsPerDayPerProjectPerModel")
    c = client(keys=1)
    _, info = w.resilient_send(c, b"{}", ns)
    assert c.blocked == {"k0"} and info["error"] in ("no_available_credentials", "HTTP_429")
    assert len(calls) == 1


def test_mode_marker_blocks_mixing_tiles_and_flex(tmp_path):
    import pytest
    out = tmp_path / "run"
    w._mode_marker(out, False, None)                       # lần đầu: ghi dấu chế độ tiles
    w._mode_marker(out, False, None)                       # cùng chế độ: ok
    with pytest.raises(SystemExit):
        w._mode_marker(out, True, "abc")                   # đổi sang flex trên thư mục tiles: chặn
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "predictions.jsonl").write_text('{"sample_id": "x"}\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        w._mode_marker(tmp_path / "old", True, "abc")      # thư mục cũ đã có kết quả tiles, chưa có dấu


def test_mode_marker_flex_requires_same_detector(tmp_path):
    import pytest
    w._mode_marker(tmp_path / "f", True, "sha1")
    w._mode_marker(tmp_path / "f", True, "sha1")
    with pytest.raises(SystemExit):
        w._mode_marker(tmp_path / "f", True, "sha2")       # detector đã đổi: không trộn kết quả


B = chr(92)


def test_pre_fix_strips_foreign_tags_keeps_del_and_fixes_del_in_math():
    assert w.pre_fix("Câu 1: <tex>$P=8$</tex> <del>x</del>") == "Câu 1: $P=8$ <del>x</del>"
    raw = f"Câu 14: ${B}langle del{B}rangle 5 {B}langle/del{B}rangle -6$"
    assert w.pre_fix(raw) == "Câu 14: $<del> 5 </del> -6$"


def test_pre_fix_adds_missing_colon_only_when_no_valid_header():
    assert w.pre_fix("Câu 11 a, x\nCâu 12 b, y") == "Câu 11: a, x\nCâu 12: b, y"
    keep = "Câu 11: Câu 1 trong đề hỏi"
    assert w.pre_fix(keep) == keep                       # đã có tiêu đề hợp lệ: không đụng chữ trong bài


def test_post_fix_keeps_model_block_count_for_blank_sheet_b():
    assert w.post_fix("Câu ?:\nCâu ?:\nCâu ?:", "Câu ?:\nCâu ?:", "phieu_B") == "Câu ?:\nCâu ?:"
    assert w.post_fix("Câu 21: a\nCâu ?:", "x", "phieu_B") == "Câu 21: a\nCâu ?:"   # có nội dung: giữ nguyên


def test_needs_retry_detects_latexified_text_and_missing_headers():
    assert w.needs_retry(f"Câu 1: ch{B}hphantom{{o}}n {B}space ph {B}space m{B}bar{{o}}i") == "latexified_text"
    assert w.needs_retry("chỉ có chữ, không có tiêu đề") == "no_headers"
    assert w.needs_retry("Câu 1: $x_1$ bình thường") is None


def test_degenerate_output_retried_once_then_good_answer_returned():
    ns, calls = ns_for([f"Câu 1: a {B}space b {B}space c {B}space", "Câu 1: tốt"])
    c = client()
    c.redo_on_bad = True
    text, info = w.resilient_send(c, b"{}", ns)
    assert text == "Câu 1: tốt" and info["degenerate_retries"] == 1 and len(calls) == 2


def test_degenerate_retry_failure_falls_back_to_first_answer():
    first = f"Câu 1: a {B}space b {B}space c {B}space"
    ns, calls = ns_for([first, 418])
    c = client(max_attempts=2)
    c.redo_on_bad = True
    text, info = w.resilient_send(c, b"{}", ns)
    assert text == first and info["error"] is None and info["degenerate_retries"] == 1


def test_no_retry_without_flag():
    ns, calls = ns_for([f"Câu 1: a {B}space b {B}space c {B}space", "Câu 1: tốt"])
    text, info = w.resilient_send(client(), b"{}", ns)
    assert len(calls) == 1 and info["degenerate_retries"] == 0


def test_mode_marker_tracks_output_fixes(tmp_path):
    import pytest
    w._mode_marker(tmp_path / "x", False, None, fixes=True)
    with pytest.raises(SystemExit):
        w._mode_marker(tmp_path / "x", False, None, fixes=False)


def test_remap_source_keeps_721_set_paths_and_marker_separates_datasets(tmp_path):
    import pytest
    src = w.RUNNER.read_text(encoding="utf-8")
    assert w.remap_source(src, "baigiai") == src                     # bộ 721: giữ data/baigiai
    assert w.NEW in w.remap_source(src) and w.OLD not in w.remap_source(src)
    w._mode_marker(tmp_path / "x", False, None, fixes=True, backend="vllm", dataset="baigiai")
    with pytest.raises(SystemExit):                                    # không trộn kết quả hai bộ
        w._mode_marker(tmp_path / "x", False, None, fixes=True, backend="vllm")
    un = w.remap_source(src, "unlabeled")                              # 410 trang chưa nhãn
    assert un.count('"data/baigiai_2026_10_26_unlabeled/') == w.EXPECTED_REFS and w.OLD not in un
    with pytest.raises(SystemExit):
        w.remap_source(src, "khong_co")


def test_receipts_never_contain_key():
    ns, _ = ns_for([429, "ok"])
    _, info = w.resilient_send(client(), b"{}", ns)
    assert "secret" not in json.dumps(info)


def test_gemini_to_openai_keeps_image_order_system_and_temperature(monkeypatch):
    from src.inference import _build_payload
    monkeypatch.delenv("VLLM_MAX_SOFT_TOKENS", raising=False)
    payload = _build_payload([(b"img1", "image/png"), (b"img2", "image/png")], "image/png", "Chép", None, "Bạn là OCR", 0.0, "medium")
    body = w.gemini_to_openai(payload, "gemma-4-31b-it")
    assert body["model"] == "gemma-4-31b-it" and body["temperature"] == 0.0 and body["max_tokens"] == 4096
    assert body["messages"][0] == {"role": "system", "content": "Bạn là OCR"}
    parts = body["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "image_url", "text"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and parts[2]["text"] == "Chép"
    assert "chat_template_kwargs" not in body and "mm_processor_kwargs" not in body
    monkeypatch.setenv("VLLM_MAX_SOFT_TOKENS", "1120")
    body = w.gemini_to_openai(_build_payload(b"x", "image/png", "p", "low", None), "m")
    assert body["mm_processor_kwargs"] == {"max_soft_tokens": 1120}
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    monkeypatch.setenv("VLLM_DISABLE_THINKING", "1")   # Qwen3.5/OCRia qua pipeline: tắt suy nghĩ khi không yêu cầu
    assert w.gemini_to_openai(payload, "m")["chat_template_kwargs"] == {"enable_thinking": False}


def test_openai_post_against_local_server_maps_response_and_never_sends_key():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from src.inference import _build_payload, _extract_text
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = self.rfile.read(int(self.headers["Content-Length"])).decode()
            out = json.dumps({"choices": [{"message": {"content": "Câu 11: $x^2$"}, "finish_reason": "length"}],
                              "usage": {"prompt_tokens": 1200, "completion_tokens": 30}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        post = w.openai_post(f"http://127.0.0.1:{srv.server_port}/v1/")
        body = post("m", "SECRET-KEY", _build_payload(b"img", "image/png", "p", None, None), 5)
    finally:
        srv.shutdown()
    assert seen["path"] == "/v1/chat/completions" and "SECRET-KEY" not in seen["body"]
    assert _extract_text(body) == ("Câu 11: $x^2$", "MAX_TOKENS")
    assert body["usageMetadata"] == {"promptTokenCount": 1200, "candidatesTokenCount": 30}


def test_round_robin_keys_and_urlerror_retried_up_to_server_attempts(monkeypatch):
    monkeypatch.setattr(w, "MIN_BACKOFF", 0.005)
    monkeypatch.setattr(w, "MAX_BACKOFF", 0.02)
    monkeypatch.setattr(w, "MIN_DISPATCH_GAP", 0.005)
    seen = []

    def post(model, key, payload, timeout):
        seen.append(key)
        if len(seen) <= 4:
            raise urllib.error.URLError("write timed out")
        return {"text": "ok"}

    ns = {"_post": post, "_extract_text": lambda body: (body["text"], "STOP"),
          "_read_error": lambda e: SimpleNamespace(quota_id="", retry_delay=0.005),
          "urllib": urllib, "json": json}
    c = client(max_attempts=3, keys=3)
    text, info = w.resilient_send(c, b"{}", ns)
    assert text == "ok" and info["error"] is None
    assert info["server_errors"] == 4
    # Round-robin spreads across k0, k1, k2 instead of pinning k0
    assert seen[:3] == ["secret0", "secret1", "secret2"]

