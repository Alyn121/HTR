"""Web đối chiếu ảnh bài làm ↔ kết quả OCR (chạy trên máy bạn, chỉ nghe ở 127.0.0.1, không cần cài thêm gì).

python -X utf8 tools/review_web/server.py [--port 8765] [--results results_1026_vllm]
Rồi mở http://127.0.0.1:8765

- Tự tìm mọi predictions.jsonl dưới --results (kể cả thư mục lồng, vd report_<run>/lora). Chọn trong giao diện: run "mới" và run "cũ".
- Trang có nhãn (data/gt_v3/final) hiện thêm nhãn + so sánh từng từ + cer_norm; trang chưa có nhãn
  (data/baigiai_2026_10_26_unlabeled) chỉ đối chiếu kết quả với ảnh.
- Đánh dấu đúng/sai/nghi vấn + ghi chú lưu ở data/review_marks.jsonl (dòng cuối của mỗi trang thắng). Không sửa nhãn.
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import re
import sys
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ID_RE = re.compile(r"^lop\d{2}_bai\d{2}_\d{4}$")
TOKEN_RE = re.compile(r"\S+|\n")
IMG_DIRS = {"run1453": ROOT / "data/baigiai_2026_10_26_run1453/images/test",
            "baigiai": ROOT / "data/baigiai/images/test",
            "unlabeled": ROOT / "data/baigiai_2026_10_26_unlabeled/images/test"}
GT_DIR = ROOT / "data/gt_v3/final"
SPLITS = ROOT / "data/gt_v3/splits.json"
MARKS = ROOT / "data/review_marks.jsonl"
STATUSES = {"ok", "sai", "nghi"}


def valid_id(sid: str) -> bool:
    return bool(ID_RE.match(sid))


def tokens(text: str) -> list[str]:
    """Từ + ký tự xuống dòng; bỏ $ để không phạt khác biệt cách bọc công thức (giống cer_norm)."""
    return TOKEN_RE.findall(text.replace("$", ""))


def diff_tokens(a: str, b: str) -> tuple[list, list]:
    """So sánh từng từ: trả ([[tok, tag]...] cho a, [[tok, tag]...] cho b); tag = eq | del | ins | rep."""
    ta, tb = tokens(a), tokens(b)
    out_a, out_b = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op == "equal":
            out_a += [[t, "eq"] for t in ta[i1:i2]]
            out_b += [[t, "eq"] for t in tb[j1:j2]]
        elif op == "delete":
            out_a += [[t, "del"] for t in ta[i1:i2]]
        elif op == "insert":
            out_b += [[t, "ins"] for t in tb[j1:j2]]
        else:
            out_a += [[t, "rep"] for t in ta[i1:i2]]
            out_b += [[t, "rep"] for t in tb[j1:j2]]
    return out_a, out_b


class Store:
    def __init__(self, results: Path):
        self.results = results
        self.cache_runs: dict = {}
        self.cache_cer: dict = {}
        self.img_cache: OrderedDict = OrderedDict()
        self.images = {}
        for name, d in IMG_DIRS.items():
            if d.exists():
                for p in d.glob("*.png"):
                    self.images.setdefault(p.stem, (name, p))
        self.split_of = {}
        if SPLITS.exists():
            for sp, ids in json.loads(SPLITS.read_text(encoding="utf-8"))["ids"].items():
                for i in ids:
                    self.split_of[i] = sp
        self._score = None

    # ----- run (predictions.jsonl) -----
    def runs(self) -> dict[str, Path]:
        found = {}
        if self.results.exists():
            for p in self.results.rglob("predictions.jsonl"):
                if len(p.relative_to(self.results).parts) <= 4:
                    found[p.parent.relative_to(self.results).as_posix()] = p
        return found

    def read_run(self, name: str) -> dict:
        path = self.runs().get(name)
        if path is None:
            return {}
        st = path.stat()
        key = (st.st_mtime, st.st_size)
        hit = self.cache_runs.get(name)
        if hit and hit[0] == key:
            return hit[1]
        rows = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            sid = r.get("sample_id")
            if sid and (not r.get("error") or sid not in rows):  # bản OK cuối cùng thắng
                rows[sid] = r
        self.cache_runs[name] = (key, rows)
        return rows

    # ----- nhãn + điểm -----
    def gt_text(self, sid: str):
        p = GT_DIR / f"{sid}.json"
        if not p.exists():
            return None
        from scripts.revise_baigiai_gt import render
        return render(json.loads(p.read_text(encoding="utf-8")))

    def cer(self, sid: str, pred: str):
        """cer_norm (%) của một trang; None nếu chưa có nhãn."""
        p = GT_DIR / f"{sid}.json"
        if not p.exists():
            return None
        if self._score is None:
            from scripts.score_run1453 import norm_edits
            self._score = norm_edits
        k = (sid, hash(pred))
        if k not in self.cache_cer:
            e, n = self._score(json.loads(p.read_text(encoding="utf-8")), pred)
            self.cache_cer[k] = 100 * e / max(n, 1)
        return self.cache_cer[k]

    # ----- đánh dấu -----
    def marks(self) -> dict:
        out = {}
        if MARKS.exists():
            for line in MARKS.read_text(encoding="utf-8").splitlines():
                try:
                    m = json.loads(line)
                    out[m["id"]] = m
                except (ValueError, KeyError):
                    continue
        return out

    def add_mark(self, sid: str, status: str, note: str, run: str):
        if not valid_id(sid) or status not in STATUSES:
            raise ValueError("id hoặc trạng thái không hợp lệ")
        MARKS.parent.mkdir(parents=True, exist_ok=True)
        with MARKS.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": sid, "status": status, "note": note[:2000], "run": run,
                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")

    # ----- ảnh -----
    def image_bytes(self, sid: str, width: int) -> bytes | None:
        hit = self.images.get(sid)
        if not hit:
            return None
        k = (sid, width)
        if k in self.img_cache:
            self.img_cache.move_to_end(k)
            return self.img_cache[k]
        from PIL import Image
        im = Image.open(hit[1]).convert("RGB")
        if width and im.width > width:
            im = im.resize((width, round(im.height * width / im.width)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        self.img_cache[k] = buf.getvalue()
        if len(self.img_cache) > 48:
            self.img_cache.popitem(last=False)
        return self.img_cache[k]

    # ----- API -----
    def page_list(self, new: str, base: str) -> list[dict]:
        rn, rb, marks = self.read_run(new), self.read_run(base), self.marks()
        ids = sorted(set(self.images) | set(rn) | set(rb))
        out = []
        for sid in ids:
            n, b = rn.get(sid), rb.get(sid)
            has_gt = (GT_DIR / f"{sid}.json").exists()
            out.append({
                "id": sid, "set": self.images[sid][0] if sid in self.images else "?",
                "split": self.split_of.get(sid, "" if has_gt else "chưa nhãn"), "lop": sid.split("_")[0],
                "has_gt": has_gt, "has_new": bool(n and not n.get("error")), "has_base": bool(b and not b.get("error")),
                "error_new": (n or {}).get("error"), "flags": (n or {}).get("structure_flags") or [],
                "cer_new": self.cer(sid, n["prediction"]) if n and not n.get("error") else None,
                "cer_base": self.cer(sid, b["prediction"]) if b and not b.get("error") else None,
                "mark": (marks.get(sid) or {}).get("status")})
        return out

    def page_detail(self, sid: str, new: str, base: str) -> dict:
        n, b = self.read_run(new).get(sid), self.read_run(base).get(sid)
        gt = self.gt_text(sid)
        pick = lambda r: None if r is None else {"text": r.get("prediction", ""), "error": r.get("error"),
                                                  "flags": r.get("structure_flags") or [], "mode": r.get("mode_used"),
                                                  "kind": r.get("phieu")}
        d = {"id": sid, "set": self.images[sid][0] if sid in self.images else "?",
             "split": self.split_of.get(sid, "" if gt is not None else "chưa nhãn"),
             "gt": gt, "new": pick(n), "base": pick(b), "mark": self.marks().get(sid)}
        new_text = n.get("prediction") if n and not n.get("error") else None
        if new_text is not None:
            if gt is not None:
                ref_name, ref = "nhãn", gt
            elif b and not b.get("error"):
                ref_name, ref = "cũ", b["prediction"]
            else:
                ref_name, ref = None, None
            if ref is not None:
                a_t, b_t = diff_tokens(ref, new_text)
                d["diff"] = {"ref": ref_name, "a": a_t, "b": b_t}
        return d


class Handler(BaseHTTPRequestHandler):
    store: Store

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def log_message(self, *a):  # im lặng
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/runs":
                runs = self.store.runs()
                return self._json({"runs": [{"name": n, "pages": len(self.store.read_run(n))} for n in sorted(runs)]})
            if u.path == "/api/pages":
                return self._json(self.store.page_list(q.get("new", ""), q.get("base", "")))
            if u.path.startswith("/api/page/"):
                sid = u.path.rsplit("/", 1)[1]
                if not valid_id(sid):
                    return self._json({"error": "id không hợp lệ"}, 400)
                return self._json(self.store.page_detail(sid, q.get("new", ""), q.get("base", "")))
            if u.path.startswith("/img/"):
                sid = u.path.rsplit("/", 1)[1]
                if not valid_id(sid):
                    return self._send(400, b"bad id", "text/plain")
                data = self.store.image_bytes(sid, int(q.get("w", "1600")))
                if data is None:
                    return self._send(404, b"no image", "text/plain")
                return self._send(200, data, "image/jpeg", "max-age=3600")
            return self._send(404, b"not found", "text/plain")
        except Exception as exc:  # lỗi một trang không làm sập server
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self):
        if urlparse(self.path).path != "/api/mark":
            return self._send(404, b"not found", "text/plain")
        try:
            m = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            self.store.add_mark(m["id"], m["status"], m.get("note", ""), m.get("run", ""))
            return self._json({"ok": True})
        except (ValueError, KeyError) as exc:
            return self._json({"error": str(exc)}, 400)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--results", default="results_1026_vllm")
    a = ap.parse_args(argv)
    Handler.store = Store(ROOT / a.results)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    runs = Handler.store.runs()
    print(f"http://127.0.0.1:{a.port}  |  {len(Handler.store.images)} ảnh, {len(runs)} run: {', '.join(sorted(runs)) or '(chưa có)'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
