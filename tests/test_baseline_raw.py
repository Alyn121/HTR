"""scripts/run_baseline_raw.py: gửi đúng 1 ảnh + câu lệnh, ghi nguyên văn, chạy tiếp và thử lại trang lỗi."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from scripts import run_baseline_raw as rb

SEEN = []


class Fake(BaseHTTPRequestHandler):
    fail_first = set()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body["messages"][0]["content"])
        if len(SEEN) in Fake.fail_first:
            self.send_response(500)
            self.end_headers()
            return
        out = {"choices": [{"message": {"content": "Câu 11: $x^{2}$ <del>a</del>"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_raw_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(rb.time, "sleep", lambda s: None)
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/v1"
    Fake.fail_first = {1, 2, 3}  # trang đầu lỗi cả 3 lượt → ghi lỗi; lần chạy sau phải thử lại đúng trang đó
    args = ["--openai-base", base, "--model", "m", "--splits", "test", "--limit", "3", "--out", str(tmp_path),
            "--workers", "1", "--retries", "2"]
    assert rb.main(args) == 1
    recs = [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 3 and recs[0]["error"] and not recs[1]["error"]
    # đúng 1 ảnh nguyên trang + 1 câu lệnh mỗi yêu cầu
    assert [c["type"] for c in SEEN[-1]] == ["image_url", "text"]
    assert SEEN[-1][0]["image_url"]["url"].startswith("data:image/png;base64,")
    # đầu ra giữ nguyên văn, không hậu xử lý
    assert recs[1]["prediction"] == recs[1]["raw_prediction"] == "Câu 11: $x^{2}$ <del>a</del>"

    Fake.fail_first = set()
    n_before = len(SEEN)
    assert rb.main(args) == 0
    assert len(SEEN) - n_before == 1  # chỉ chạy lại trang lỗi
    srv.shutdown()
