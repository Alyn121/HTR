"""HTTP (stdlib) + luồng nền (supervisor, lịch sử, chỉ số) cho dashboard. Chỉ bind 127.0.0.1."""
from __future__ import annotations

import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from dashboard import data

STATIC = Path(__file__).resolve().parent / "static"
STATIC_FILES = {"/": "index.html", "/index.html": "index.html", "/static/app.js": "app.js", "/static/style.css": "style.css"}
HISTORY_EVERY = 60  # giây


class App:
    """Gói trạng thái dùng chung giữa các request."""

    def __init__(self, auto=False):
        self.monitor = data.Monitor(auto)
        self.metrics = data.MetricsService()

    def start_threads(self):
        def tick():  # chạy kể cả khi không ai mở trang: supervisor (nếu --auto) + lưu lịch sử
            while True:
                try:
                    if self.monitor.auto:
                        self.monitor.status()
                    self.monitor.record_history()
                except Exception as e:  # luồng nền không được chết
                    print("tick lỗi:", e, flush=True)
                time.sleep(HISTORY_EVERY)
        threading.Thread(target=tick, daemon=True, name="supervise").start()
        self.metrics.start()

    # --- JSON API ---
    def api(self, name, arg, q):
        if name in ("progress", "status"):
            return self.monitor.progress()
        if name == "metrics":
            return self.metrics.snapshot()
        if name == "history":
            return data.bucket_history(data.read_history(data.HISTORY_PATH))
        if name == "pages":
            def _param(k):
                return (q.get(k) or [""])[0]

            return data.pages_list(self.metrics, _param("model"), _param("filter"), _param("lop"), _param("bai"))
        if name == "page" and data.valid_sid(arg):
            return data.page_detail(arg)
        if name == "results":
            return data.results_tables()
        if name == "gt":
            return data.gt_status()
        return None


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype, cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path, cache="no-store"):
            ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(200, Path(path).read_bytes(), ctype, cache)

        def _json(self, obj):
            self._send(200, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _404(self):
            self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_GET(self):
            port = self.server.server_address[1]
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self._send(403, b"forbidden host", "text/plain; charset=utf-8")  # chặn DNS rebinding
            u = urlsplit(self.path)
            path = unquote(u.path)  # '..%2F' → '../' trước khi so với whitelist
            try:
                if path in STATIC_FILES:
                    return self._file(STATIC / STATIC_FILES[path])
                if path.startswith("/api/"):
                    name, _, arg = path[5:].partition("/")
                    out = app.api(name, arg, parse_qs(u.query))
                    return self._404() if out is None else self._json(out)
                if path.startswith("/img/"):
                    p = data.img_path(path[5:])
                    return self._file(p, "max-age=3600") if p and p.is_file() else self._404()
                p = data.adjudication_asset(path)
                if p:
                    return self._file(p, "max-age=3600" if p.suffix != ".html" else "no-store")
                self._404()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except data.BadRequest:
                self._send(400, b"bad request", "text/plain; charset=utf-8")
            except Exception as e:  # chi tiết chỉ ghi ở server, không trả cho client
                print(f"GET {self.path} lỗi: {type(e).__name__}: {e}", flush=True)
                self._send(500, b"internal error", "text/plain; charset=utf-8")

        def log_message(self, *a):
            pass

    return H


def make_server(port, app):
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))


def serve(port, auto):
    app = App(auto)
    app.start_threads()
    print(f"Mở http://127.0.0.1:{port}  (auto={'on' if auto else 'off'})", flush=True)
    make_server(port, app).serve_forever()
