"""Thu thập dữ liệu + chỉ số cho dashboard theo dõi OCR (chỉ đọc; ghi duy nhất _progress_history.jsonl).

Hàm thuần + cache theo (mtime, size). Phần nặng (evaluate_gt_v2, error_report) import trễ để
`summarize`/`next_try` dùng được mà không kéo cả pipeline đánh giá.
"""
from __future__ import annotations

import collections
import csv
import difflib
import hashlib
import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNS = [  # (tên, config, thư mục kết quả, log)
    ("gemini-3.1-flash-lite", "results_v6_dev/_configs/t-minimal_temp-0.0_res-medium.yaml",
     "results_v6_full/gemini-3.1-flash-lite", "results_v6_full_g31.log"),
    ("gemma-4-31b-it", "results_v6_dev/_configs/full-gemma-4-31b-it-t300.yaml",
     "results_v6_full/gemma-4-31b-it-t300", "results_v6_full_gemma31_loop.log"),
    ("gemini-3.5-flash-lite", "results_v6_dev/_configs/full-gemini-3.5-flash-lite.yaml",
     "results_v6_full/gemini-3.5-flash-lite", "results_v6_full_g35.log"),
    ("gemma-4-26b-a4b-it", "results_v6_dev/_configs/full-gemma-4-26b-a4b-it.yaml",
     "results_v6_full/gemma-4-26b-a4b-it", "results_v6_full_gemma26_loop.log"),
]
MODELS = [r[0] for r in RUNS]
BASELINE = "guard_consensus"
RUNNING_IF_WRITTEN_WITHIN = 150   # giây; runner ghi mỗi trang xong
COOLDOWN_MIN = 45
WORKERS = 3
RATE_WINDOW = 900                 # giây
HISTORY_PATH = ROOT / "results_v6_full/_progress_history.jsonl"
GT_DIR = ROOT / "data/baigiai_gt_v2"
GT21 = ROOT / "data/baigiai_gt_v2_1"
METADATA = ROOT / "data/baigiai/metadata.csv"
DEV_IDS = ROOT / "data/baigiai/dev_ids.txt"
IMG_DIR = ROOT / "data/baigiai/images/test"
CROP_DIR = ROOT / "data/baigiai_dl_v1/images"
ADJ_HTML = GT21 / "draft/adjudication.html"
class BadRequest(Exception):
    pass


ERR_KEYS = ["429", "503", "500", "timeout", "other"]
BOOT_REPS, BOOT_SEED, BOOT_MIN_PAGES = 1000, 20261021, 20
METRICS_MIN_INTERVAL = 180        # giây giữa 2 lần tính lại
FALLBACK_BASELINE = ROOT / "results_quality_cascade_20261015/v5_guard_consensus.jsonl"
EVAL_JSON = ROOT / "results_gt_v2_semantic_20261020/evaluation.json"
SID_RE = re.compile(r"^lop(\d+)_bai(\d+)_\d+$")
NO_CER = {"xuong_dong", "sai_so_cau"}   # loại lỗi không đổi CER (hoa/thường đã bị normalize_text xóa)


def err_key(e):
    e = str(e or "")
    if e in ("HTTP_429", "HTTP_503", "HTTP_500"):
        return e[5:]
    return "timeout" if "timeout" in e.lower() else "other"


# ---------------------------------------------------------------- dự đoán (cache theo mtime)
_runs_cache, _runs_lock = {}, threading.Lock()


def load_run(path):
    """Đọc predictions.jsonl (chịu dòng ghi dở). Trả {rows, latest, err_counts, mtime}.

    latest[sid]: bản OK mới nhất, nếu chưa có OK thì bản lỗi đầu tiên (cùng quy tắc summarize).
    """
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return {"rows": [], "latest": {}, "err_counts": {}, "mtime": 0}
    key = (st.st_mtime_ns, st.st_size)
    with _runs_lock:
        hit = _runs_cache.get(path)
        if hit and hit[0] == key:
            return hit[1]
        rows, latest, errs = [], {}, collections.Counter()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # dòng đang ghi dở
            sid, e = r.get("sample_id"), r.get("error")
            rows.append({"sample_id": sid, "error": e})
            if e:
                errs[err_key(e)] += 1
            if not e or sid not in latest:
                latest[sid] = {"sample_id": sid, "error": e, "prediction": r.get("prediction"),
                               "prompt_tokens": r.get("prompt_tokens"), "output_tokens": r.get("output_tokens")}
        out = {"rows": rows, "latest": latest, "err_counts": dict(errs), "mtime": st.st_mtime}
        _runs_cache[path] = (key, out)
        return out


def read_rows(path):
    return load_run(path)["rows"]


def summarize(rows, expected, last_pass_n):
    """Trạng thái mới nhất mỗi trang (ưu tiên bản OK) + thống kê lượt gần nhất (last_pass_n dòng cuối)."""
    latest = {}
    for r in rows:
        if not r["error"] or r["sample_id"] not in latest:
            latest[r["sample_id"]] = r
    ok = sum(1 for r in latest.values() if not r["error"])
    errors = collections.Counter(r["error"] for r in latest.values() if r["error"])
    tail = rows[-last_pass_n:] if last_pass_n else []
    return {"expected": expected, "ok": ok, "errors": dict(errors), "pending": expected - ok,
            "pass_n": len(tail), "pass_ok": sum(1 for r in tail if not r["error"]),
            "pass_429": sum(1 for r in tail if r["error"] == "HTTP_429")}


def next_try(s, last_write, now):
    """Khi nào nên chạy lại lượt chưa xong. None = đã xong."""
    if s["pending"] <= 0:
        return None
    if s["pass_n"] == 0:
        return now
    stalled = s["pass_ok"] == 0 or s["pass_429"] / s["pass_n"] >= 0.5
    return last_write + COOLDOWN_MIN * 60 if stalled else now


def last_invocation(out_dir):
    p = Path(out_dir) / "invocations.jsonl"
    if not p.exists():
        return {}
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    try:
        return json.loads(lines[-1]) if lines else {}
    except json.JSONDecodeError:
        return {}


def tail_log(path, n=6, root=ROOT):
    p = Path(root) / path
    if not p.exists():
        return []
    with p.open("rb") as f:  # chỉ đọc ~16 KB cuối: log có thể rất dài
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 16384))
        text = f.read().decode("utf-8", errors="replace")
    return [ln for ln in text.splitlines() if "cooldown" not in ln][-n:]


# ---------------------------------------------------------------- lịch sử tiến độ
def append_history(path, ts, model, ok, errors):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": ts, "model": model, "ok": ok, "errors": errors}, ensure_ascii=False) + "\n")


def read_history(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and {"ts", "model", "ok"} <= r.keys():
            out.append(r)
    return out


def bucket_history(records, max_points=240):
    """Gộp lịch sử thành ≤ max_points mốc. errors trong file là số bản ghi lỗi TÍCH LŨY → trả delta mỗi mốc."""
    if not records:
        return {"models": [], "series": {}, "errors": [], "bucket_s": 0, "t0": None, "t1": None}
    t0, t1 = min(r["ts"] for r in records), max(r["ts"] for r in records)
    bucket = max(60, math.ceil((t1 - t0) / max_points)) if t1 > t0 else 60
    by_model = collections.defaultdict(dict)
    for r in sorted(records, key=lambda r: r["ts"]):
        by_model[r["model"]][int((r["ts"] - t0) // bucket)] = r  # bản cuối mỗi mốc
    series, errors = {}, []
    for m, buckets in by_model.items():
        series[m] = [[r["ts"], r["ok"]] for _, r in sorted(buckets.items())]
        prev = None
        for _, r in sorted(buckets.items()):
            cur = r.get("errors") or {}
            if prev is not None:
                d = {k: max(0, cur.get(k, 0) - prev.get(k, 0)) for k in set(cur) | set(prev)}
                d = {k: v for k, v in d.items() if v}
                errors.append({"ts": r["ts"], "model": m, "d": d})
            prev = cur
    return {"models": [m for m in MODELS if m in series] + [m for m in series if m not in MODELS],
            "series": series, "errors": sorted(errors, key=lambda e: e["ts"]), "bucket_s": bucket, "t0": t0, "t1": t1}


# ---------------------------------------------------------------- metadata / GT
_meta_cache = {}


def metadata():
    """[(sample_id, phiếu)] theo thứ tự metadata.csv (cache theo mtime)."""
    st = METADATA.stat()
    if _meta_cache.get("k") != st.st_mtime_ns:
        with open(METADATA, encoding="utf-8-sig") as f:
            rows = [(r["sample_id"], str(r.get("content_type", "")).replace("phieu_", "")) for r in csv.DictReader(f)]
        _meta_cache.update(k=st.st_mtime_ns, rows=rows, ids={r[0] for r in rows})
    return _meta_cache["rows"]


def valid_sid(sid):
    metadata()
    return isinstance(sid, str) and sid in _meta_cache["ids"]


_gt = {}
_gt_lock = threading.Lock()


def get_gt():
    with _gt_lock:
        if "v" not in _gt:
            from scripts.evaluate_gt_v2 import load_frozen_gt
            _gt["v"] = load_frozen_gt(GT_DIR)
        return _gt["v"]


def dev_ids():
    return set(DEV_IDS.read_text(encoding="utf-8").split()) if DEV_IDS.exists() else set()


def baseline_path():
    try:
        p = Path(json.loads(EVAL_JSON.read_text(encoding="utf-8"))["input_runs"][BASELINE]["path"])
        if p.exists():
            return p
    except (OSError, KeyError, ValueError):
        pass
    return FALLBACK_BASELINE


# ---------------------------------------------------------------- chỉ số
def _sha1(s):
    return hashlib.sha1((s or "").encode("utf-8")).hexdigest()


def _cer(e, r):
    return 100 * e / r if r else None


def extra_cell_rows(page, pred):
    """Ô thừa của dự đoán (evaluate_page không trả) → dòng kind='extra' cho error_report.page_errors."""
    from scripts.eval_preds import align, split_cells
    pcells, _ = split_cells(pred)
    pairs = align([str(c.get("so_cau") or "?") for c in page["cau"]], [h for h, _ in pcells])
    used = {j for _, j in pairs}
    return [{"cell": -1, "gt_head": None, "pred_head": h, "kind": "extra", "reference": "", "prediction": t}
            for j, (h, t) in enumerate(pcells) if j not in used]


class Metrics:
    """Chấm dự đoán trên GT v2 đóng băng, cache theo (tag, sample_id, sha1 dự đoán)."""

    def __init__(self, pages, dev):
        self.pages, self.dev, self.cache = pages, set(dev), {}

    def entry(self, tag, sid, pred):
        pred = pred or ""
        key = (tag, sid, _sha1(pred))
        if key in self.cache:
            return self.cache[key]
        from rapidfuzz.distance import Levenshtein
        from scripts.error_report import page_errors
        from scripts.evaluate_gt_v2 import evaluate_page
        from scripts.run_v6_grid import crossout_leak
        from src.metrics import normalize_text
        page = self.pages[sid]
        ev = evaluate_page(page, pred, sensitivity=False)
        cells = ev.pop("cells") + extra_cell_rows(page, pred)
        errs = []
        for kind, _lab, a, b in page_errors({"cells": cells}, page["cau"]):
            edit = 0 if kind in NO_CER else Levenshtein.distance(normalize_text(a), normalize_text(b))
            errs.append((kind, edit))
        wp = ev["whole_page"]
        e = {"ev": ev, "leak": crossout_leak(page, pred), "errs": errs,
             "cer": _cer(wp["edit_chars"], wp["reference_chars"])}
        self.cache[key] = e
        return e

    @staticmethod
    def _compact(agg, leak):
        out = {k: {"edit_chars": agg[k]["edit_chars"], "reference_chars": agg[k]["reference_chars"],
                   "cer_pct": agg[k]["cer_pct"]}
               for k in ("whole_page", "content_verbatim", "content_eq_diagnostic", "content_semantic")}
        s = agg["structure"]
        out["structure"] = {k: s.get(k, 0) for k in (
            "empty_answer_filled", "nonempty_answer_omitted", "wrong_question_numbers",
            "question_number_errors_physical", "missing_cells", "extra_cells")}
        out["structure"]["crossout_leak"] = leak
        return out

    @staticmethod
    def _bootstrap(em, rm, eb, rb):
        """Δ CER (mô hình − baseline) điểm %, khoảng 95% bootstrap ghép cặp theo trang."""
        import numpy as np
        em, rm, eb, rb = (np.asarray(x, dtype=float) for x in (em, rm, eb, rb))
        n = len(em)
        idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_REPS, n))
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 100 * em[idx].sum(1) / rm[idx].sum(1) - 100 * eb[idx].sum(1) / rb[idx].sum(1)
        d = d[np.isfinite(d)]
        point = _cer(em.sum(), rm.sum()) - _cer(eb.sum(), rb.sum()) if rm.sum() and rb.sum() else None
        if point is None or not len(d):
            return None
        return {"delta": float(point), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}

    def scope(self, ids, ents_m, ents_b):
        from scripts.evaluate_gt_v2 import aggregate
        ids = sorted(ids)
        am = aggregate({s: ents_m[s]["ev"] for s in ids}, ids)
        ab = aggregate({s: ents_b[s]["ev"] for s in ids}, ids)
        out = {"pages": len(ids),
               "model": self._compact(am, sum(ents_m[s]["leak"] for s in ids)),
               "baseline": self._compact(ab, sum(ents_b[s]["leak"] for s in ids)), "delta": {}}
        if len(ids) >= BOOT_MIN_PAGES:
            for name, get in (("whole_page", lambda e, s: e[s]["ev"]["whole_page"]),
                              ("content_semantic", lambda e, s: e[s]["ev"]["content_semantic"])):
                out["delta"][name] = self._bootstrap(
                    [get(ents_m, s)["edit_chars"] for s in ids], [get(ents_m, s)["reference_chars"] for s in ids],
                    [get(ents_b, s)["edit_chars"] for s in ids], [get(ents_b, s)["reference_chars"] for s in ids])
        errs = {}
        for side, ents in (("model", ents_m), ("baseline", ents_b)):
            c = collections.defaultdict(lambda: [0, 0])
            for s in ids:
                for kind, edit in ents[s]["errs"]:
                    c[kind][0] += 1
                    c[kind][1] += edit
            errs[side] = dict(c)
        out["errors"] = errs
        return out

    def run(self, tag, preds, base_preds, base_tag=BASELINE):
        """preds/base_preds: {sid: prediction} (preds = các trang model đã xong). → {pages, scopes, page_cer}."""
        ents_m = {s: self.entry(tag, s, p) for s, p in preds.items() if s in self.pages}
        ents_b = {s: self.entry(base_tag, s, base_preds.get(s, "")) for s in ents_m}
        ids = set(ents_m)
        scopes = {"all": ids, "dev": ids & self.dev, "nondev": ids - self.dev}
        return {"pages": len(ids),
                "scopes": {k: self.scope(v, ents_m, ents_b) for k, v in scopes.items()},
                "page_cer": {s: e["cer"] for s, e in ents_m.items()}}


class MetricsService:
    """Tính chỉ số nền: lần đầu ngay, sau đó khi predictions đổi nhưng không dày hơn METRICS_MIN_INTERVAL."""

    def __init__(self, runs=RUNS):
        self.runs = runs
        self.state = {"status": "pending", "computed_at": None, "data": None, "error": None}
        self.page_cer, self.base_cer = {}, {}
        self._sig, self._last, self._m, self._base = None, 0.0, None, None

    def signature(self):
        sig = []
        for _n, _c, out, _l in self.runs:
            try:
                st = (ROOT / out / "predictions.jsonl").stat()
                sig.append((st.st_mtime_ns, st.st_size))
            except OSError:
                sig.append(None)
        return tuple(sig)

    def compute(self):
        from scripts.evaluate_gt_v2 import load_prediction_run
        from scripts.error_report import CATS
        pages, manifest = get_gt()
        if self._m is None:
            self._m = Metrics(pages, dev_ids())
            brecs = load_prediction_run(baseline_path(), pages, manifest)[0]
            self._base = {s: ("" if not r or r.get("error") else (r.get("prediction") or "")) for s, r in brecs.items()}
        base = {s: self._base.get(s, "") for s in pages}
        models, page_cer = {}, {}
        for name, _c, out, _l in self.runs:
            latest = load_run(ROOT / out / "predictions.jsonl")["latest"]
            preds = {s: (r["prediction"] or "") for s, r in latest.items() if not r["error"] and s in pages}
            res = self._m.run(name, preds, base)
            page_cer[name] = res.pop("page_cer")
            models[name] = res
        base_cer = {s: self._m.entry(BASELINE, s, base[s])["cer"] for s in pages}
        data = {"baseline": BASELINE, "models": models, "cats": [{"key": k, "group": g, "name": n} for k, g, n in CATS],
                "no_cer": sorted(NO_CER | {"hoa_thuong"}), "boot": {"reps": BOOT_REPS, "min_pages": BOOT_MIN_PAGES}}
        self.page_cer, self.base_cer = page_cer, base_cer
        self.state = {"status": "ready", "computed_at": time.time(), "data": data, "error": None}

    def step(self, now=None):
        now = now or time.time()
        sig = self.signature()
        if self._sig is not None and (sig == self._sig or now - self._last < METRICS_MIN_INTERVAL):
            return False
        self._last = now
        try:
            self.compute()
            self._sig = sig
        except Exception as e:  # không để luồng nền chết; thử lại sau METRICS_MIN_INTERVAL
            self.state = {**self.state, "status": "error" if self.state["data"] is None else "ready",
                          "error": f"{type(e).__name__}: {e}"}
            self._sig = sig
        return True

    def start(self):
        def loop():
            while True:
                self.step()
                time.sleep(5)
        threading.Thread(target=loop, daemon=True, name="metrics").start()

    def snapshot(self):
        return dict(self.state)


# ---------------------------------------------------------------- bảng trang / chi tiết trang
def pages_list(svc, model="", flt="", lop="", bai=""):
    if model and model not in MODELS:
        raise BadRequest("unknown model")
    metadata()
    loaded = {m: load_run(ROOT / out / "predictions.jsonl")["latest"] for m, _c, out, _l in RUNS}
    rows = []
    for sid, phieu in _meta_cache["rows"]:
        mm = SID_RE.match(sid)
        if not mm or (lop and mm[1] != lop) or (bai and mm[2] != bai):
            continue
        models, base = {}, svc.base_cer.get(sid)
        for m in MODELS:
            r = loaded[m].get(sid)
            st = "pending" if r is None else ("error" if r["error"] else "ok")
            cer = svc.page_cer.get(m, {}).get(sid) if st == "ok" else None
            models[m] = {"status": st, "error": r["error"] if r else None, "cer": cer,
                         "delta": None if cer is None or base is None else cer - base}
        sel = [model] if model else MODELS
        if model and models[model]["status"] != "ok" and flt != "api_error":
            continue
        if flt == "api_error" and not any(models[m]["status"] == "error" for m in sel):
            continue
        if flt == "worse" and not any((models[m]["delta"] or 0) > 0 for m in sel):
            continue
        rows.append({"sid": sid, "lop": mm[1], "bai": mm[2], "phieu": phieu, "models": models, "base_cer": base})
    return {"rows": rows, "metrics_ready": svc.state["status"] == "ready"}


def word_diff(ref, pred):
    def tok(s):
        return re.findall(r"\S+|\n", s or "")

    ta, tb = tok(ref), tok(pred)
    return [[op, ta[i1:i2], tb[j1:j2]]
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes()]


def gt_segments(cell):
    """noi_dung chia thành [(text, None | {alts, why})] theo các đoạn khong_chac định vị được."""
    from scripts.evaluate_gt_v2 import nth_occurrence
    text = cell.get("noi_dung") or ""
    spans = []
    for item in cell.get("khong_chac") or []:
        if item.get("truong", "noi_dung") != "noi_dung" or not item.get("doan"):
            continue
        span, n = item["doan"], item.get("lan_xuat_hien")
        pos = nth_occurrence(text, span, n) if n else text.find(span)
        if pos < 0:
            pos = text.lower().find(span.lower())
        if pos >= 0:
            spans.append((pos, pos + len(span), {"alts": item.get("phuong_an_khac") or [], "why": item.get("ly_do") or ""}))
    spans.sort()
    out, cur = [], 0
    for s, e, info in spans:
        if s < cur:
            continue  # chồng lấp: bỏ
        if s > cur:
            out.append([text[cur:s], None])
        out.append([text[s:e], info])
        cur = e
    if cur < len(text) or not out:
        out.append([text[cur:], None])
    return out


def page_detail(sid):
    from rapidfuzz.distance import Levenshtein
    from scripts.eval_preds import align_physical, split_cells
    from scripts.evaluate_gt_v2 import evaluate_page
    from src.metrics import normalize_text
    pages, _ = get_gt()
    page = pages[sid]
    gh = [str(c.get("so_cau") or "?") for c in page["cau"]]
    gt = [{"head": h, "segments": gt_segments(c), "gach_xoa": c.get("gach_xoa") or [], "note": c.get("ghi_chu") or "",
           "blank": bool(c.get("trong"))} for h, c in zip(gh, page["cau"])]
    runs = []
    sources = [(m, ROOT / out / "predictions.jsonl") for m, _c, out, _l in RUNS] + [(BASELINE, baseline_path())]
    for name, path in sources:
        if name == BASELINE:
            from scripts.evaluate_gt_v2 import load_prediction_run
            rec = load_prediction_run(path, pages, get_gt()[1])[0].get(sid)
        else:
            rec = load_run(path)["latest"].get(sid)
        if rec is None:
            runs.append({"name": name, "status": "pending"})
            continue
        if rec.get("error"):
            runs.append({"name": name, "status": "error", "error": rec["error"]})
            continue
        pred = rec.get("prediction") or ""
        pcells, pre = split_cells(pred)
        pairs = dict(align_physical(gh, [h for h, _ in pcells]))
        cells = []
        for i, c in enumerate(page["cau"]):
            ph, pt = pcells[pairs[i]] if i in pairs else (None, "")
            ref = c.get("noi_dung") or ""
            cells.append({"head": ph, "text": pt, "missing": i not in pairs,
                          "edit": Levenshtein.distance(normalize_text(ref), normalize_text(pt)),
                          "ref": len(normalize_text(ref)), "diff": word_diff(ref, pt)})
        used = set(pairs.values())
        wp = evaluate_page(page, pred, sensitivity=False)["whole_page"]
        runs.append({"name": name, "status": "ok", "cells": cells, "preamble": pre,
                     "extras": [{"head": h, "text": t} for j, (h, t) in enumerate(pcells) if j not in used],
                     "wp": {**wp, "cer": _cer(wp["edit_chars"], wp["reference_chars"])}})
    return {"sid": sid, "lop": page.get("lop"), "bai": page.get("bai"), "phieu": page.get("loai_phieu"),
            "gt": gt, "runs": runs}


# ---------------------------------------------------------------- tab Kết quả / GT v2.1
_file_cache = {}


def _cached(name, paths, build):
    key = tuple((str(p), p.stat().st_mtime_ns if p.exists() else None) for p in paths)
    hit = _file_cache.get(name)
    if hit and hit[0] == key:
        return hit[1]
    val = build()
    _file_cache[name] = (key, val)
    return val


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def results_tables():
    grid_p = ROOT / "results_v6_dev/grid.csv"
    dec_p = ROOT / "results_v6_dev/DECISION.md"
    comp_p = ROOT / "results_gt_v2_semantic_20261020/comparison.csv"

    def build():
        def rd(p, enc):
            if not p.exists():
                return []
            with open(p, encoding=enc, newline="") as f:
                return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]
        return {"grid": rd(grid_p, "utf-8-sig"),
                "decision": dec_p.read_text(encoding="utf-8") if dec_p.exists() else "",
                "comparison": rd(comp_p, "utf-8-sig")}
    return _cached("results", [grid_p, dec_p, comp_p], build)


def gt_status():
    raw = list((GT21 / "blind_reads/raw").glob("*.json"))
    merged = GT21 / "draft/ground_truth_blind_merged.jsonl"
    cpx = GT21 / "draft/can_phan_xu.json"
    tmpl = GT21 / "draft/adjudication_decisions_template.json"
    adj = GT21 / "draft/ground_truth_adjudicated.jsonl"
    adj_log = adj.with_name(adj.name + ".adjudication_log.json")

    def build():
        keys = set()
        for p in raw:
            try:
                keys |= set(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
        alts = items = 0
        cells, pg = set(), set()
        if merged.exists():
            for line in merged.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                page = json.loads(line)
                sid = Path(page["file"]).stem
                for i, c in enumerate(page["cau"]):
                    for it in c.get("khong_chac") or []:
                        n = sum(1 for v in (it.get("nguon_phuong_an") or {}).values() if v == "blind_read_2")
                        if n:
                            alts += n
                            items += 1
                            cells.add((sid, i))
                            pg.add(sid)
        entries = json.loads(cpx.read_text(encoding="utf-8")) if cpx.exists() else []
        decisions = json.loads(tmpl.read_text(encoding="utf-8")) if tmpl.exists() else []
        auto = sum(1 for d in decisions if d.get("decision") == "keep_gt" and str(d.get("note", "")).startswith("tự động"))
        out = {"blind_cells": len(keys), "blind_pages": len({k.split("|")[0] for k in keys}),
               "alt_total": alts, "alt_items": items, "alt_cells": len(cells), "alt_pages": len(pg),
               "can_phan_xu": {"total": len(entries), "by_reason": dict(collections.Counter(e.get("reason", "?") for e in entries))},
               "auto_keep_gt": auto, "adjudication": {"status": "none"},
               "adjudication_url": "/adjudication" if ADJ_HTML.exists() else None}
        if adj.exists() and adj_log.exists():
            log = json.loads(adj_log.read_text(encoding="utf-8"))
            out["adjudication"] = {"status": "done", "counts": log.get("counts", {}), "undecided": len(log.get("undecided", [])),
                                   "skipped": len(log.get("skipped", [])), "refused": len(log.get("refused", []))}
        else:
            out["adjudication"]["pending_human"] = max(0, len(entries) - auto)
        return out
    return _cached("gt", [merged, cpx, tmpl, adj, adj_log, *raw[:1], GT21 / "blind_reads/raw"], build)


# ---------------------------------------------------------------- phục vụ file tĩnh (whitelist)
_ASSET_RE = re.compile(r"[A-Za-z0-9_]+\.(png|jpg)")


def img_path(sid):
    """/img/<sample_id> → ảnh trang; sample_id phải nằm trong metadata (chặn path traversal)."""
    return IMG_DIR / f"{sid}.png" if valid_sid(sid) else None


def adjudication_asset(path):
    """Đường dẫn adjudication.html dùng: /adjudication, /baigiai/images/test/<sid>.png, /baigiai_dl_v1/images/<tên>.jpg|png.

    Chỉ trả file nếu khớp whitelist; mọi đường dẫn khác (kể cả có '..') → None.
    """
    if path == "/adjudication":
        return ADJ_HTML if ADJ_HTML.exists() else None
    for prefix, folder in (("/baigiai/images/test/", IMG_DIR), ("/baigiai_dl_v1/images/", CROP_DIR)):
        if path.startswith(prefix):
            name = path[len(prefix):]
            if _ASSET_RE.fullmatch(name) and (folder == CROP_DIR or valid_sid(name.rsplit(".", 1)[0])):
                p = folder / name
                return p if p.is_file() else None
    return None


# ---------------------------------------------------------------- giám sát + supervisor
class Monitor:
    def __init__(self, auto, runs=RUNS):
        self.auto, self.runs = auto, runs
        self.procs = {}
        self.history = collections.defaultdict(collections.deque)
        self.expected = len(metadata())
        self.lock = threading.Lock()
        self._seed_rates()

    def _seed_rates(self):  # để tốc độ có ngay sau khi khởi động lại
        recs = read_history(HISTORY_PATH)
        cutoff = time.time() - RATE_WINDOW
        for r in recs:
            if r["ts"] >= cutoff:
                self.history[r["model"]].append((r["ts"], r["ok"]))

    def run_status(self, name, cfg, out, log, now):
        out_dir = ROOT / out
        pred = out_dir / "predictions.jsonl"
        run = load_run(pred)
        inv = last_invocation(out_dir)
        p = inv.get("pending_ids")
        s = summarize(run["rows"], self.expected, len(p) if isinstance(p, list) else int(p or 0))
        last_write = pred.stat().st_mtime if pred.exists() else 0
        proc = self.procs.get(name)
        running = (proc is not None and proc.poll() is None) or (now - last_write < RUNNING_IF_WRITTEN_WITHIN)
        nt = None if running else next_try(s, last_write, now)
        hist = self.history[name]
        hist.append((now, s["ok"]))
        while hist and now - hist[0][0] > RATE_WINDOW:
            hist.popleft()
        rate = (hist[-1][1] - hist[0][1]) / ((hist[-1][0] - hist[0][0]) / 60) if len(hist) > 1 and hist[-1][0] > hist[0][0] else 0.0
        if s["pending"] <= 0:
            state = "done"
        elif running:
            state = "running"
        elif nt and nt > now:
            state = "cooldown"
        else:
            state = "idle"
        return {**s, "name": name, "state": state, "running": running, "last_write": last_write,
                "next_try": nt, "rate_per_min": round(rate, 2),
                "eta_min": round(s["pending"] / rate) if rate > 0 else None, "log": tail_log(log),
                "err_rows": dict(run["err_counts"]), "err_rows_total": sum(run["err_counts"].values())}

    def status(self):
        now = time.time()
        with self.lock:
            runs = [self.run_status(*r, now) for r in self.runs]
            if self.auto:
                for (name, cfg, out, log), st in zip(self.runs, runs):
                    if st["state"] == "idle":
                        self.launch(name, cfg, out, log)
                        st["state"], st["running"] = "running", True
        return {"now": now, "auto": self.auto, "cooldown_min": COOLDOWN_MIN, "runs": runs}

    def progress(self):
        d = self.status()
        runs = d["runs"]
        pending = [r for r in runs if r["pending"] > 0]
        etas = [r["eta_min"] for r in pending]
        nts = [r["next_try"] for r in runs if r["state"] == "cooldown" and r["next_try"]]
        by_type = collections.Counter()
        for r in runs:
            by_type.update(r["err_rows"])
        d["overview"] = {"ok_total": sum(r["ok"] for r in runs), "models": len(runs), "expected_total": sum(r["expected"] for r in runs),
                         "err_rows_total": sum(by_type.values()), "err_rows_by_type": dict(by_type),
                         "err_pages": sum(sum(r["errors"].values()) for r in runs),
                         "eta_min": None if not pending else (max(etas) if all(e is not None for e in etas) else None),
                         "next_retry": min(nts) if nts else None}
        return d

    def record_history(self, now=None):
        now = now or time.time()
        for name, _c, out, _l in self.runs:
            run = load_run(ROOT / out / "predictions.jsonl")
            s = summarize(run["rows"], self.expected, 0)
            append_history(HISTORY_PATH, now, name, s["ok"], run["err_counts"])

    def launch(self, name, cfg, out, log):
        f = open(ROOT / log, "a", encoding="utf-8")
        self.procs[name] = subprocess.Popen(
            [sys.executable, "-X", "utf8", "scripts/run_pipeline_v5.py", "--config", cfg, "--out", out,
             "--workers", str(WORKERS)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
