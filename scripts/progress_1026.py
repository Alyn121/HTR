"""Trang web theo dõi tiến độ chạy API trên bộ 1453 trang (chỉ đọc, bind 127.0.0.1).

python -X utf8 scripts/progress_1026.py [--port 8766]
Đọc results_1026_run1453/<model>/predictions.jsonl theo kiểu tăng dần (chỉ phần mới ghi thêm) nên nhẹ dù file lớn.
CER so với nhãn GT chưa xác minh bởi người (có ô ambiguous) → chỉ để tham khảo.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rapidfuzz.distance import Levenshtein  # noqa: E402
from src.metrics import normalize_text  # noqa: E402

DATA = ROOT / "data" / "baigiai_2026_10_26_run1453"
OUT_ROOT = ROOT / "results_1026_v7"  # v6 (tiles): --root results_1026_run1453
MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemma-4-31b-it", "gemma-4-26b-a4b-it"]
RUNNING_WITHIN, RATE_WINDOW = 150, 600  # giây


def err_key(e):
    e = str(e or "")
    if e in ("HTTP_429", "HTTP_500", "HTTP_503"):
        return e[5:]
    return "timeout" if "timeout" in e.lower() else "other"


class Run:
    """Đọc tăng dần predictions.jsonl; giữ bản OK mới nhất mỗi trang (bản lỗi chỉ giữ khi chưa có OK)."""

    def __init__(self, name):
        self.name, self.path, self.offset = name, OUT_ROOT / name / "predictions.jsonl", 0
        self.latest, self.err_rows, self.recent = {}, collections.Counter(), collections.deque(maxlen=40)
        self.samples = collections.deque()

    def refresh(self):
        try:
            size = self.path.stat().st_size
        except OSError:
            return
        if size < self.offset:  # file bị thay → đọc lại từ đầu
            self.offset, self.latest, self.err_rows = 0, {}, collections.Counter()
        with self.path.open("rb") as f:
            f.seek(self.offset)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # bỏ dòng đang ghi dở
        self.offset += end
        for line in chunk[:end].decode("utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            sid, e = r.get("sample_id"), r.get("error")
            if e:
                self.err_rows[err_key(e)] += 1
            if e and sid in self.latest:
                continue
            entry = {"error": e, "edit": None, "ref": None, "tok": (r.get("prompt_tokens") or 0) + (r.get("output_tokens") or 0)}
            if not e:
                ref = normalize_text(r.get("ground_truth") or "")
                entry.update(edit=Levenshtein.distance(ref, normalize_text(r.get("prediction") or "")), ref=len(ref))
                self.recent.append({"sid": sid, "cer": 100 * entry["edit"] / entry["ref"] if entry["ref"] else None,
                                    "flags": r.get("structure_flags") or []})
            self.latest[sid] = entry

    def sample(self, now):
        ok = sum(1 for v in self.latest.values() if not v["error"])
        self.samples.append((now, ok))
        while self.samples and now - self.samples[0][0] > RATE_WINDOW:
            self.samples.popleft()

    def view(self, total, now):
        ok_entries = [v for v in self.latest.values() if not v["error"]]
        ok = len(ok_entries)
        failed = collections.Counter(err_key(v["error"]) for v in self.latest.values() if v["error"])
        (t0, o0), (t1, o1) = (self.samples[0], self.samples[-1]) if self.samples else ((now, ok), (now, ok))
        rate = (o1 - o0) / ((t1 - t0) / 60) if t1 > t0 else 0.0
        log = OUT_ROOT / f"{self.name}.log"
        try:
            last = max(log.stat().st_mtime, self.path.stat().st_mtime if self.path.exists() else 0)
            lines = [ln for ln in log.read_bytes()[-8192:].decode("utf-8", errors="replace").splitlines()
                     if "API_KEY" not in ln and ln.strip()][-6:]
        except OSError:
            last, lines = 0, []
        running = now - last < RUNNING_WITHIN
        state = "done" if ok >= total else "running" if running else "waiting" if last else "not_started"
        edit, ref = sum(v["edit"] for v in ok_entries), sum(v["ref"] for v in ok_entries)
        return {"name": self.name, "ok": ok, "total": total, "pending": total - ok, "failed_pages": dict(failed),
                "err_rows": dict(self.err_rows), "state": state, "rate_per_min": round(rate, 2),
                "eta_min": round((total - ok) / rate) if rate > 0 and ok < total else None,
                "cer": round(100 * edit / ref, 2) if ref else None, "tokens": sum(v["tok"] for v in ok_entries),
                "last_write": last or None, "log": lines}


class App:
    def __init__(self):
        with open(DATA / "metadata.csv", encoding="utf-8", newline="") as f:
            self.total = sum(1 for _ in csv.DictReader(f))
        self.runs = [Run(m) for m in MODELS]
        self.lock = threading.Lock()

    def tick(self):
        with self.lock:
            now = time.time()
            for r in self.runs:
                r.refresh()
                r.sample(now)

    def start(self):
        def loop():
            while True:
                try:
                    self.tick()
                except Exception as e:  # luồng nền không được chết
                    print("tick lỗi:", type(e).__name__, e, flush=True)
                time.sleep(5)
        threading.Thread(target=loop, daemon=True).start()

    def progress(self):
        with self.lock:
            now = time.time()
            runs = [r.view(self.total, now) for r in self.runs]
            recent = [dict(x, model=r.name) for r in self.runs for x in list(r.recent)[-6:]]
        return {"now": now, "total": self.total, "runs": runs, "recent": recent}


PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiến độ API 1453 trang</title><style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2330;--mut:#667085;--line:#e3e6eb;--ok:#1a7f4b;--run:#2563eb;--warn:#b45309;--bad:#b42318}
@media(prefers-color-scheme:dark){:root{--bg:#0f1319;--card:#171c25;--fg:#e6e9ef;--mut:#9aa4b2;--line:#273043;--ok:#3ecf8e;--run:#6ea8ff;--warn:#f0b35a;--bad:#ff7b72}}
*{box-sizing:border-box}body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,Segoe UI,sans-serif}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mut);margin-bottom:14px}.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(340px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.row{display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.name{font-weight:600}.badge{font-size:12px;padding:1px 8px;border-radius:99px;border:1px solid var(--line);color:var(--mut)}
.running{color:var(--run);border-color:var(--run)}.done{color:var(--ok);border-color:var(--ok)}.waiting{color:var(--warn);border-color:var(--warn)}
.bar{height:10px;background:var(--line);border-radius:6px;overflow:hidden;margin:10px 0 6px}.bar i{display:block;height:100%;background:var(--run);transition:width .6s}
.bar.done i{background:var(--ok)}.big{font-size:22px;font-weight:650}.mut{color:var(--mut)}.stats{display:grid;grid-template-columns:1fr 1fr;gap:4px 12px;margin-top:8px}
.err{color:var(--bad)}pre{margin:10px 0 0;padding:8px;background:var(--bg);border-radius:6px;font:11px/1.4 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-all;max-height:110px;overflow:auto}
table{width:100%;border-collapse:collapse;margin-top:8px}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);font-size:13px}th{color:var(--mut);font-weight:500}
section{margin-top:18px}
</style></head><body><h1>Tiến độ chạy API — 1453 trang đã có GT final</h1><div class="sub" id="sub">Đang tải…</div>
<div class="card"><div class="row"><span class="big" id="all">–</span><span class="mut" id="allsub"></span></div><div class="bar" id="allbar"><i></i></div></div>
<section><div class="grid" id="grid"></div></section>
<section><h1 style="font-size:15px">Trang vừa xong (CER chuẩn hoá, tham khảo)</h1><div class="card"><table><thead><tr><th>Model</th><th>Trang</th><th>CER %</th><th>Cảnh báo cấu trúc</th></tr></thead><tbody id="recent"></tbody></table></div></section>
<script>
const $=s=>document.querySelector(s),LBL={running:"đang chạy",done:"xong",waiting:"đang chờ/thử lại",not_started:"chưa chạy"};
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
const ago=t=>t?Math.max(0,Math.round(Date.now()/1000-t))+"s trước":"–";
const fmtEta=m=>m==null?"–":m>=60?Math.floor(m/60)+"h"+String(m%60).padStart(2,"0")+"′":m+"′";
const errs=o=>Object.entries(o||{}).map(([k,v])=>k+":"+v).join(" ")||"không";
function card(r){const c=el("div","card"),h=el("div","row");h.append(el("span","name",r.name),el("span","badge "+r.state,LBL[r.state]));
const p=r.total?100*r.ok/r.total:0,b=el("div","bar"+(r.state==="done"?" done":"")),i=el("i");i.style.width=p.toFixed(1)+"%";b.append(i);
const n=el("div","row");n.append(el("span","big",r.ok+" / "+r.total),el("span","mut",p.toFixed(1)+"%"));
const s=el("div","stats");[["Tốc độ",r.rate_per_min+" trang/phút"],["Còn ~",fmtEta(r.eta_min)],["CER (tham khảo)",r.cer==null?"–":r.cer+"%"],["Ghi gần nhất",ago(r.last_write)],
["Trang đang lỗi",errs(r.failed_pages)],["Dòng lỗi tích lũy",errs(r.err_rows)],["Token",r.tokens.toLocaleString("vi")]].forEach(([k,v])=>{const d=el("div");d.append(el("span","mut",k+": "),el("span",k.includes("lỗi")&&v!=="không"?"err":"",v));s.append(d)});
const l=el("pre",null,r.log.join("\\n")||"(chưa có log)");c.append(h,b,n,s,l);return c}
async function tick(){try{const d=await (await fetch("/api/progress",{cache:"no-store"})).json();
const ok=d.runs.reduce((a,r)=>a+r.ok,0),tot=d.total*d.runs.length;$("#all").textContent=ok+" / "+tot+" lượt trang";
$("#allsub").textContent=d.runs.filter(r=>r.state==="done").length+"/"+d.runs.length+" model xong";$("#allbar i").style.width=(100*ok/tot).toFixed(1)+"%";
$("#sub").textContent="Cập nhật "+new Date(d.now*1000).toLocaleTimeString("vi")+" · tự làm mới mỗi 3 giây";
const g=$("#grid");g.replaceChildren(...d.runs.map(card));
$("#recent").replaceChildren(...d.recent.map(x=>{const tr=el("tr");[x.model,x.sid,x.cer==null?"–":x.cer.toFixed(1),(x.flags||[]).join(", ")||"–"].forEach(v=>tr.append(el("td",null,v)));return tr}))}
catch(e){$("#sub").textContent="Mất kết nối tới server: "+e}}
tick();setInterval(tick,3000);
</script></body></html>"""


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            port = self.server.server_address[1]
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self._send(403, b"forbidden host", "text/plain")  # chặn DNS rebinding
            try:
                if self.path in ("/", "/index.html"):
                    return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                if self.path == "/api/progress":
                    return self._send(200, json.dumps(app.progress(), ensure_ascii=False).encode("utf-8"),
                                      "application/json; charset=utf-8")
                self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # chi tiết chỉ ghi ở server
                print(f"GET {self.path} lỗi: {type(e).__name__}: {e}", flush=True)
                self._send(500, b"internal error", "text/plain")

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--root", type=Path, help="thư mục kết quả (mặc định results_1026_v7), vd results_1026_run1453 cho v6")
    a = ap.parse_args()
    if a.root:
        global OUT_ROOT
        OUT_ROOT = a.root if a.root.is_absolute() else ROOT / a.root
    app = App()
    app.tick()
    app.start()
    print(f"Mở http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app)).serve_forever()


if __name__ == "__main__":
    main()
