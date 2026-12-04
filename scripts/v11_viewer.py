"""Trang duyệt kết quả OCR theo từng bài: ảnh gốc, nhãn gt_v3 (kèm đoạn không chắc và phán quyết lại),
dự đoán Gemini 3.1 / 3.5 Flash-Lite (v11) và Gemma LoRA (v10), so khác theo từ ở chế độ chặt hoặc theo ý nghĩa.

    python -X utf8 scripts/v11_viewer.py [--port 8770]

Chỉ bind 127.0.0.1. Trạng thái người duyệt (trang đã xem, cách đọc tự sửa cho đoạn không chắc) ghi vào
results_1026_v8/v11_viewer_state/{reviewed,span_edits}.json — KHÔNG ghi đè data/gt_v3/final.
Ba chỉ số mỗi trang: chặt (CER whole_page), cer_norm, ý nghĩa (cer_norm + bỏ kiểu bỏ dấu, hoa/thường, dấu câu;
chấm trên nhãn đã áp cách đọc đúng của các đoạn không chắc: bạn sửa > Haiku v11 > lượt v9).
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import difflib
import functools
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from dashboard.data import extra_cell_rows  # noqa: E402
from scripts.error_report import LABEL, classify, new_style_tones  # noqa: E402
from scripts.evaluate_gt_v2 import evaluate_page  # noqa: E402
from scripts.revise_baigiai_gt import render  # noqa: E402
from scripts.score_run1453 import STRUCK, load_pages, load_predictions, merge_margin, norm_key  # noqa: E402
from src.metrics import normalize_text  # noqa: E402

R8 = ROOT / "results_1026_v8"
MODELS = [
    {"key": "g31", "name": "Gemini 3.1 Flash-Lite",
     "files": [R8 / "v11_gemini-3.1-flash-lite_final" / d / "predictions.jsonl" for d in ("run1453", "baigiai")]},
    {"key": "g35", "name": "Gemini 3.5 Flash-Lite",
     "files": [R8 / "v11_gemini-3.5-flash-lite_final" / d / "predictions.jsonl" for d in ("run1453", "baigiai")]},
    {"key": "gemma", "name": "Gemma-4-31B LoRA (v10)",
     "files": [R8 / "v10_full_erase_page_20261120" / "report" / "merged" / "predictions.jsonl"]},
]
GT_DIR = ROOT / "data" / "gt_v3" / "final"
SPLITS = ROOT / "data" / "gt_v3" / "splits.json"
IMG_DIRS = {"run1453": ROOT / "data" / "baigiai_2026_10_26_run1453" / "images", "baigiai": ROOT / "data" / "baigiai" / "images"}
OLD_ADJ = R8 / "v9_full_erase_20261119" / "unsure_adj2"
NEW_ADJ = R8 / "v11_gemini_unsure_adj"
STATE = R8 / "v11_viewer_state"
REVIEWED_F, EDITS_F = STATE / "reviewed.json", STATE / "span_edits.json"
HTML = Path(__file__).with_name("v11_viewer.html")

FMT = {"khoang_trang", "xuong_dong", "dinh_dang_tex", "kieu_bo_dau", "hoa_thuong", "dau_cau"}
WORD = re.compile(r"(?<![\\A-Za-zÀ-ỹ])[^\W\d_]{2,}")         # từ ≥2 chữ cái, không phải lệnh \LaTeX
SENT = re.compile(r"(?<!\d)[.,]|[.,](?!\d)|[;:!?…\"“”‘’]")   # dấu câu; chỉ giữ . , GIỮA hai chữ số (0,9) và ngoặc
TOKEN = re.compile(r"\n|\S+")
MAX_TEXT, MAX_BODY = 1000, 100_000

PAGES: dict = {}
PRED: dict = {}
SPANS: dict = collections.defaultdict(list)   # (sid, cell) -> [span]
SPAN_BY_ID: dict = {}
META: dict = {}
IMAGES: dict = {}
ROWS: dict = {}                                # sid -> dòng danh sách
SPLIT_OF: dict = {}
REVIEWED: dict = {}
EDITS: dict = {}
LOCK = threading.Lock()


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def read_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p: Path, obj) -> None:
    """Ghi nguyên tử (file tạm rồi thay) để tắt ngang không làm hỏng file trạng thái."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def lenient(t: str) -> str:
    """Khoá 'ý nghĩa': norm_key (bỏ $, gạch xoá, LaTeX tương đương, khoảng trắng, hoa/thường) + kiểu bỏ dấu,
    dấu câu (trừ dấu thập phân và ngoặc)."""
    t = new_style_tones(STRUCK.sub(" ", t or ""))
    t = WORD.sub(lambda m: m.group(0).lower(), t)
    return norm_key(SENT.sub(" ", t))


def diff(ref: str, pred: str, gach: list, meaning: bool) -> list:
    """Đoạn so khác theo từ (giữ xuống dòng). op: eq | fmt (chỉ khác trình bày) | chg (khác, kèm loại lỗi)."""
    ta, tb = TOKEN.findall(ref or ""), TOKEN.findall(pred or "")
    key = (lambda t: "" if t == "\n" else lenient(t)) if meaning else (lambda t: t)
    ka, kb = [key(t) for t in ta], [key(t) for t in tb]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        a, b = ta[i1:i2], tb[j1:j2]
        if op == "equal":
            out.append({"op": "eq" if a == b else "fmt", "a": a, "b": b})
            continue
        if meaning and "".join(ka[i1:i2]) == "".join(kb[j1:j2]):
            out.append({"op": "fmt", "a": a, "b": b})
            continue
        aa, bb = " ".join(x for x in a if x != "\n"), " ".join(x for x in b if x != "\n")
        cat = "xuong_dong" if not aa and not bb else classify(aa, bb, gach)
        group, name = LABEL[cat]
        out.append({"op": "chg", "a": a, "b": b, "cat": name, "group": group, "fmtcat": cat in FMT})
    return out


def apply_edit(s: dict) -> None:
    """Cách đọc đúng của một đoạn: bản người duyệt sửa (nếu có) > phán quyết tự động."""
    e = EDITS.get(s["id"])
    if e:
        s.update(final=e["final"], source="Bạn sửa", conf=None, note=e.get("note", ""), edited=True)
    else:
        s.update(final=s["auto_final"], source=s["auto_source"], conf=s["auto_conf"], note="", edited=False)


def adjusted_text(sid: str, idx: int, text: str, unreadable: str | None = "") -> str:
    """noi_dung với các đoạn không chắc thay bằng cách đọc đúng; đoạn không đọc được -> `unreadable`
    (None = giữ cách đọc của nhãn)."""
    for s in sorted(SPANS.get((sid, idx), []), key=lambda s: -s["start"]):
        t = s["final"] if s["final"] is not None else (s["reading"] if unreadable is None else unreadable)
        text = text[:s["start"]] + t + text[s["end"]:]
    return text


def adjusted_page(sid: str, unreadable: str | None = "") -> dict:
    page = PAGES[sid]
    return {**page, "cau": [{**c, "noi_dung": adjusted_text(sid, i, c.get("noi_dung") or "", unreadable)}
                            for i, c in enumerate(page["cau"])]}


def load_spans() -> None:
    """Đoạn không chắc của nhãn + phán quyết tự động (Haiku v11 nếu có, không thì lượt v9)."""
    if not (OLD_ADJ / "_key.json").exists():
        return
    old_key = json.loads((OLD_ADJ / "_key.json").read_text(encoding="utf-8"))
    old = {r["item_id"]: r for r in csv.DictReader((OLD_ADJ / "spans.csv").open(encoding="utf-8-sig"))}
    new_key = read_json(NEW_ADJ / "_key.json", {})
    verdict = {}
    for f in sorted(NEW_ADJ.glob("verdict_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                v = json.loads(line)
                verdict[v["item_id"]] = v
            except (ValueError, KeyError):
                continue
    for iid, it in old_key.items():
        o, k = old.get(iid, {}), new_key.get(iid, it)
        v = verdict.get(iid) if iid in new_key else None
        picked = []
        if v:
            ch = v.get("choice", "")
            final = None if ch == "KHONG_DOC_DUOC" else (v.get("text") or "") if ch == "KHAC" else k["texts"].get(ch, it["gt_reading"])
            source, conf, picked = "Haiku (v11)", v.get("conf"), k["options"].get(ch, [ch])
        else:
            final = None if o.get("status") == "KHONG_DOC_DUOC" else o.get("final", it["gt_reading"])
            source, conf = "Lượt cũ (v9)", o.get("conf1")
        s = {"id": iid, "sid": it["sid"], "cell": it["cell"], "start": it["start"], "end": it["end"],
             "reading": it["gt_reading"], "auto_final": final, "auto_source": source, "auto_conf": conf, "picked": picked,
             "options": [{"text": k["texts"][x], "from": k["options"][x]} for x in k["texts"]]}
        apply_edit(s)
        SPANS[(it["sid"], it["cell"])].append(s)
        SPAN_BY_ID[iid] = s


def pair(a: str, b: str) -> list:
    return [Levenshtein.distance(a, b), len(a)]


def row_for(sid: str, no: int) -> dict:
    page = PAGES[sid]
    ref = render(page)
    refs = (normalize_text(ref), norm_key(ref), lenient(render(adjusted_page(sid))))
    m = {}
    for mk, preds in PRED.items():
        p = preds.get(sid)
        m[mk] = None if p is None else pair(refs[0], normalize_text(p)) + pair(refs[1], norm_key(p)) + pair(refs[2], lenient(p))
    spans = [s for i in range(len(page["cau"])) for s in SPANS.get((sid, i), [])]
    return {"no": no, "sid": sid, "split": SPLIT_OF.get(sid, "?"), "ds": META.get(sid, "?"), "cells": len(page["cau"]),
            "unsure": len(spans), "edited": sum(s["edited"] for s in spans), "reviewed": sid in REVIEWED, "m": m}


def load() -> None:
    PAGES.update(load_pages(GT_DIR))
    REVIEWED.update(read_json(REVIEWED_F, {}))
    EDITS.update(read_json(EDITS_F, {}))
    for m in MODELS:
        PRED[m["key"]] = {}
        for f in m["files"]:
            if f.exists():
                PRED[m["key"]].update(load_predictions(f))
    load_spans()
    SPLIT_OF.update({s: k for k, v in json.loads(SPLITS.read_text(encoding="utf-8"))["ids"].items() for s in v})
    for ds, d in IMG_DIRS.items():
        for p in d.rglob("*.png"):
            if p.stem in PAGES and p.stem not in IMAGES:
                IMAGES[p.stem] = p
                META[p.stem] = ds
    for no, sid in enumerate(sorted(PAGES), 1):
        ROWS[sid] = row_for(sid, no)


def margin_map(page: dict) -> tuple[list, set]:
    """Chỉ số câu gốc -> chỉ số câu sau merge_margin, và tập câu ngoài khung không số bị gộp vào câu trên
    (cùng điều kiện với score_run1453.merge_margin)."""
    to, merged, k = [], set(), -1
    for i, c in enumerate(page["cau"]):
        if c.get("vung") == "ngoai_khung" and not c.get("so_cau") and k >= 0:
            merged.add(i)
        else:
            k += 1
        to.append(k)
    return to, merged


def cell_cost(page: dict, pred: str) -> int:
    """Tổng lỗi 'ý nghĩa' theo câu của một cách ghép câu (kể cả câu thừa)."""
    cost = sum(Levenshtein.distance(lenient(c["reference"]), lenient(c["prediction"] if c["kind"] == "matched" else ""))
               for c in evaluate_page(page, pred, sensitivity=False)["cells"])
    return cost + sum(len(lenient(e["prediction"])) for e in extra_cell_rows(page, pred))


@functools.lru_cache(maxsize=256)
def detail(sid: str) -> dict:
    page, adj = PAGES[sid], adjusted_page(sid, unreadable=None)
    to, merged_set = margin_map(page)
    cells = [{"idx": i, "so_cau": str(c.get("so_cau") or "?"), "vung": c.get("vung"), "trong": bool(c.get("trong")),
              "text": c.get("noi_dung") or "", "gach_xoa": c.get("gach_xoa") or [], "ghi_chu": c.get("ghi_chu") or "",
              "spans": sorted(SPANS.get((sid, i), []), key=lambda s: s["start"])} for i, c in enumerate(page["cau"])]
    models = {}
    for m in MODELS:
        raw = PRED[m["key"]].get(sid)
        if raw is None:
            models[m["key"]] = None
            continue
        clean = STRUCK.sub(" ", raw)
        # Chữ ngoài khung không số: pipeline --merge-margin ghép vào câu trên. Model ghi chung hay ghi riêng đều
        # được: lấy cách ghép nhãn ít lỗi hơn cho model này.
        use_merge = bool(merged_set) and cell_cost(merge_margin(adjusted_page(sid)), clean) < cell_cost(adjusted_page(sid), clean)
        base, adjb = (merge_margin(page), merge_margin(adj)) if use_merge else (page, adj)
        ev = {c["cell"]: c for c in evaluate_page(base, clean, sensitivity=False)["cells"]}
        host_of = {to[i]: i for i in range(len(page["cau"])) if i not in merged_set}
        out = {}
        for i in range(len(page["cau"])):
            j = to[i] if use_merge else i
            if use_merge and i in merged_set:
                out[i] = {"kind": "merged", "into": str(page["cau"][host_of[j]].get("so_cau") or "?")}
                continue
            c = ev[j]
            gx = base["cau"][j].get("gach_xoa") or []
            fixed = adjb["cau"][j].get("noi_dung") or ""
            out[i] = {"head": c["pred_head"], "kind": c["kind"], "text": c["prediction"],
                      "with_margin": use_merge and any(to[k] == j and k in merged_set for k in merged_set),
                      "strict": diff(c["reference"], c["prediction"], gx, False),
                      "meaning": diff(fixed, c["prediction"], gx, True)}
        extras = [{"head": e["pred_head"], "text": e["prediction"]} for e in extra_cell_rows(base, clean)]
        models[m["key"]] = {"raw": raw, "cells": out, "extras": extras, "margin_merged": use_merge}
    return {**ROWS[sid], "file": page.get("file"), "loai_phieu": page.get("loai_phieu"), "cells": cells, "models": models}


def set_reviewed(sid: str, on: bool) -> None:
    with LOCK:
        if on:
            REVIEWED[sid] = {"at": now()}
        else:
            REVIEWED.pop(sid, None)
        write_json(REVIEWED_F, REVIEWED)
        ROWS[sid]["reviewed"] = on


def set_span(iid: str, final, note: str, reset: bool) -> dict:
    s = SPAN_BY_ID[iid]
    with LOCK:
        if reset:
            EDITS.pop(iid, None)
        else:
            EDITS[iid] = {"sid": s["sid"], "cell": s["cell"], "reading": s["reading"],
                          "final": None if final is None else str(final)[:MAX_TEXT], "note": str(note or "")[:500], "at": now()}
        write_json(EDITS_F, EDITS)
        apply_edit(s)
        ROWS[s["sid"]] = row_for(s["sid"], ROWS[s["sid"]]["no"])
        detail.cache_clear()
    return ROWS[s["sid"]]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if "json" in ctype or "html" in ctype else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code: int = 200):
        self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        url = urlsplit(self.path)
        sid = {k: v[0] for k, v in parse_qs(url.query).items()}.get("sid", "")
        try:
            if url.path in ("/", "/index.html"):
                self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/pages":
                self.json({"models": [{"key": m["key"], "name": m["name"]} for m in MODELS],
                           "pages": sorted(ROWS.values(), key=lambda r: r["no"]),
                           "state_dir": str(STATE.relative_to(ROOT))})
            elif url.path == "/api/page":
                self.json(detail(sid)) if sid in PAGES else self.json({"error": "không có trang"}, 404)
            elif url.path == "/img":
                p = IMAGES.get(sid)  # chỉ phục vụ ảnh đã lập chỉ mục -> không có path traversal
                self.send(200, p.read_bytes(), "image/png") if p else self.json({"error": "không có ảnh"}, 404)
            else:
                self.json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        # Header tự đặt buộc trình duyệt preflight CORS (server không trả lời) -> trang web lạ không POST hộ được.
        if self.headers.get("X-Viewer") != "1":
            return self.json({"error": "forbidden"}, 403)
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self.json({"error": "quá lớn"}, 413)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.json({"error": "JSON lỗi"}, 400)
        path = urlsplit(self.path).path
        if path == "/api/review":
            sid = body.get("sid")
            if sid not in PAGES:
                return self.json({"error": "không có trang"}, 404)
            set_reviewed(sid, bool(body.get("reviewed")))
            return self.json({"ok": True, "row": ROWS[sid], "reviewed_count": len(REVIEWED)})
        if path == "/api/span":
            iid = body.get("id")
            if iid not in SPAN_BY_ID:
                return self.json({"error": "không có đoạn"}, 404)
            row = set_span(iid, body.get("final"), body.get("note", ""), bool(body.get("reset")))
            return self.json({"ok": True, "row": row, "edits_count": len(EDITS)})
        return self.json({"error": "not found"}, 404)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    print("Đang nạp nhãn, dự đoán, phán quyết…", flush=True)
    load()
    print(f"{len(PAGES)} trang, {len(IMAGES)} ảnh, {len(SPAN_BY_ID)} đoạn không chắc, {len(REVIEWED)} trang đã xem, "
          f"{len(EDITS)} đoạn đã sửa · " + ", ".join(f"{k}={len(v)}" for k, v in PRED.items()), flush=True)
    print(f"Trạng thái duyệt: {STATE}", flush=True)
    print(f"Mở http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
