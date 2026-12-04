"""Dashboard theo dõi OCR v6 (tiến độ, lỗi, chỉ số, kết quả, GT v2.1) + tự chạy lại khi hết quota.

python -X utf8 scripts/progress_dashboard.py [--auto] [--port 8765]
Mở http://127.0.0.1:8765 . --auto: lượt nào xong mà còn trang lỗi thì tự chạy lại
(lượt toàn 429 → chờ COOLDOWN_MIN phút rồi thử). Mỗi model chỉ chạy model đó (không trộn).
Logic nằm trong package dashboard/ (data.py, server.py, static/).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard.data import COOLDOWN_MIN, next_try, summarize  # noqa: E402,F401  (giữ API cũ)
from dashboard.server import serve  # noqa: E402


def _selftest():
    rows = [{"sample_id": "a", "error": "HTTP_429"}, {"sample_id": "b", "error": None},
            {"sample_id": "a", "error": None}, {"sample_id": "c", "error": "HTTP_429"}]
    s = summarize(rows, 4, 2)
    assert (s["ok"], s["pending"], s["errors"], s["pass_ok"], s["pass_429"]) == (2, 2, {"HTTP_429": 1}, 1, 1)
    assert next_try(s, 100.0, 200.0) == 100.0 + COOLDOWN_MIN * 60   # 50% 429 → chờ
    assert next_try(summarize(rows[:3], 4, 3), 100.0, 200.0) == 200.0  # có tiến triển → chạy ngay
    assert next_try(summarize(rows, 2, 0) | {"pending": 0}, 0, 0) is None


if __name__ == "__main__":
    _selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    serve(a.port, a.auto)
