"""Live local monitoring dashboard for v11 Gemini 3.1 & 3.5 Flash-Lite pipeline runs.

Includes live CER_norm, WER_norm, CER_raw (thesis gt_v3 standard), ETA progress timeline,
22-key health matrix, stage timings, and live tail with per-page CER/WER.

Usage:
    python -X utf8 scripts/v11_dashboard.py --port 8765
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rapidfuzz.distance import Levenshtein  # noqa: E402
from scripts.revise_baigiai_gt import render  # noqa: E402
from scripts.score_run1453 import load_pages, norm_key  # noqa: E402
from scripts.thesis_final_numbers import words as norm_words  # noqa: E402
from src.metrics import normalize_text  # noqa: E402

RESULTS_ROOT = ROOT / "results_1026_v8"
GT_DIR = ROOT / "data" / "gt_v3" / "final"
SPLITS_PATH = ROOT / "data" / "gt_v3" / "splits.json"
THESIS_REF_PATH = RESULTS_ROOT / "final_thesis" / "final_numbers.json"

MODELS = [
    {
        "id": "gemini-3.1-flash-lite",
        "label": "Gemini 3.1 Flash-Lite",
        "dir": RESULTS_ROOT / "v11_gemini-3.1-flash-lite_final",
        "color": "#3b82f6",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash-Lite",
        "dir": RESULTS_ROOT / "v11_gemini-3.5-flash-lite_final",
        "color": "#a855f7",
    },
]

DATASETS = [
    {"name": "run1453", "total": 1453, "label": "run1453 (1,453 trang)"},
    {"name": "baigiai", "total": 721, "label": "baigiai (721 trang)"},
]
TOTAL_ALL_PAGES = sum(d["total"] for d in DATASETS)

# --- Ground Truth preloaded once at startup (cached in memory) ---
_GT_READY = threading.Event()
_GT_REF: dict[str, tuple[str, list[str], str]] = {}  # sid -> (norm_key_str, norm_words_list, raw_norm_str)
_SPLITS_MAP: dict[str, str] = {}  # sid -> train/dev/test
_THESIS_REF: dict = {}
_SCORE_CACHE: dict[tuple[str, str], tuple[int, int, int, int, int, int]] = {}  # (sid, md5) -> (ce, cn, we, wn, re, rn)
_SCORE_LOCK = threading.Lock()

# --- Background process scanner + rolling throughput history ---
_PROC_LOCK = threading.Lock()
_PROC_CACHE: dict[str, list[dict]] = {}
_PROC_UPDATED: float = 0.0
_RATE_HIST: dict[str, collections.deque] = {m["id"]: collections.deque(maxlen=180) for m in MODELS}


def _load_gt_background() -> None:
    global _THESIS_REF
    try:
        pages = load_pages(GT_DIR)
        ref_map: dict[str, tuple[str, list[str], str]] = {}
        for sid, page in pages.items():
            txt = render(page)
            ref_map[sid] = (norm_key(txt), norm_words(txt), normalize_text(txt))
        _GT_REF.update(ref_map)
        if SPLITS_PATH.exists():
            sp = json.loads(SPLITS_PATH.read_text(encoding="utf-8")).get("ids", {})
            for split_name, id_list in sp.items():
                for sid in id_list:
                    _SPLITS_MAP[sid] = split_name
        if THESIS_REF_PATH.exists():
            _THESIS_REF = json.loads(THESIS_REF_PATH.read_text(encoding="utf-8"))
        print(f"[v11 Dashboard] Loaded GT v3: {len(_GT_REF)} pages", flush=True)
    except Exception as e:
        print(f"[v11 Dashboard] GT load warning: {e}", flush=True)
    finally:
        _GT_READY.set()


def _score_one(sid: str, pred: str) -> tuple[int, int, int, int, int, int] | None:
    ref = _GT_REF.get(sid)
    if ref is None:
        return None
    h = hashlib.md5(pred.encode("utf-8", errors="ignore")).hexdigest()
    ck = (sid, h)
    with _SCORE_LOCK:
        hit = _SCORE_CACHE.get(ck)
    if hit is not None:
        return hit
    ref_nk, ref_w, ref_raw = ref
    ce = Levenshtein.distance(ref_nk, norm_key(pred))
    cn = len(ref_nk)
    we = Levenshtein.distance(ref_w, norm_words(pred))
    wn = len(ref_w)
    re_ = Levenshtein.distance(ref_raw, normalize_text(pred))
    rn = len(ref_raw)
    val = (ce, cn, we, wn, re_, rn)
    with _SCORE_LOCK:
        _SCORE_CACHE[ck] = val
    return val


def _scan_processes_loop() -> None:
    global _PROC_CACHE, _PROC_UPDATED
    ps_cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name LIKE '%python%'\" "
        "| Where-Object { $_.CommandLine -like '*run_pipeline_v8.py*' } "
        "| Select-Object ProcessId, CreationDate, CommandLine "
        "| ConvertTo-Json -Compress"
    )
    while True:
        try:
            cp = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=10,
            )
            raw = (cp.stdout or "").strip()
            items = []
            if raw:
                parsed = json.loads(raw)
                items = parsed if isinstance(parsed, list) else [parsed]
            by_model: dict[str, list[dict]] = {m["id"]: [] for m in MODELS}
            for it in items:
                cmd = it.get("CommandLine") or ""
                pid = it.get("ProcessId")
                created = it.get("CreationDate") or ""
                started_ts = None
                if isinstance(created, str) and "/Date(" in created:
                    try:
                        ms = int(created.split("/Date(")[1].split(")")[0].split("+")[0].split("-")[0])
                        started_ts = ms / 1000.0
                    except Exception:
                        started_ts = None
                ds = "unknown"
                parts = cmd.split()
                for i, tok in enumerate(parts):
                    if tok == "--dataset" and i + 1 < len(parts):
                        ds = parts[i + 1]
                for m in MODELS:
                    if m["id"] in cmd:
                        by_model[m["id"]].append({
                            "pid": pid,
                            "dataset": ds,
                            "started_ts": started_ts,
                            "cmd": cmd,
                        })
            with _PROC_LOCK:
                _PROC_CACHE = by_model
                _PROC_UPDATED = time.time()
        except Exception:
            pass
        time.sleep(10)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return out


def _short_err(err: str) -> str:
    if not err:
        return "-"
    s = err.replace("RuntimeError: VLM pass1 lỗi: ", "").strip()
    return s or err


def _session_ok_count(model_dir: Path, ds_name: str) -> tuple[int | None, float | None]:
    """Count OK pages logged in the latest fixed session log (for accurate post-fix speed/ETA)."""
    logs = sorted(model_dir.glob(f"{ds_name}_fixed_a*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not logs:
        return None, None
    p = logs[0]
    try:
        raw = p.read_bytes()
        txt = raw.decode("utf-16", errors="replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="replace")
        ok_n = sum(1 for l in txt.splitlines() if ": OK " in l)
        return ok_n, p.stat().st_ctime
    except OSError:
        return None, None


def _compute_metrics_from_preds(ok_preds: dict[str, str]) -> dict:
    if not _GT_READY.is_set() or not ok_preds:
        return {
            "gt_matched": 0,
            "cer_norm": None,
            "wer_norm": None,
            "cer_raw": None,
            "exact_match": 0,
            "cer_buckets": [0, 0, 0, 0],
            "wer_buckets": [0, 0, 0, 0],
            "by_split": {},
            "per_page": {},
        }

    ce = cn = we = wn = re_ = rn = em = 0
    cb = [0, 0, 0, 0]  # <5, 5-10, 10-20, >=20
    wb = [0, 0, 0, 0]
    sp_acc: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # n, ce, cn, we, wn
    per_page: dict[str, dict] = {}
    matched = 0

    for sid, pred in ok_preds.items():
        sc = _score_one(sid, pred)
        if sc is None:
            continue
        matched += 1
        c1, n1, w1, m1, r1, k1 = sc
        ce += c1
        cn += n1
        we += w1
        wn += m1
        re_ += r1
        rn += k1
        if c1 == 0:
            em += 1
        p_cer = 100.0 * c1 / max(n1, 1)
        p_wer = 100.0 * w1 / max(m1, 1)
        cb[sum(p_cer >= b for b in (5, 10, 20))] += 1
        wb[sum(p_wer >= b for b in (5, 10, 20))] += 1
        sp = _SPLITS_MAP.get(sid, "other")
        acc = sp_acc[sp]
        acc[0] += 1
        acc[1] += c1
        acc[2] += n1
        acc[3] += w1
        acc[4] += m1
        per_page[sid] = {
            "cer": round(p_cer, 2),
            "wer": round(p_wer, 2),
            "split": sp,
        }

    by_split = {}
    for sp in ("train", "dev", "test"):
        if sp in sp_acc:
            n_sp, sce, scn, swe, swn = sp_acc[sp]
            by_split[sp] = {
                "pages": n_sp,
                "cer_norm": round(100.0 * sce / scn, 2) if scn else None,
                "wer_norm": round(100.0 * swe / swn, 2) if swn else None,
            }

    return {
        "gt_matched": matched,
        "cer_norm": round(100.0 * ce / cn, 2) if cn else None,
        "wer_norm": round(100.0 * we / wn, 2) if wn else None,
        "cer_raw": round(100.0 * re_ / rn, 2) if rn else None,
        "exact_match": em,
        "exact_match_pct": round(100.0 * em / matched, 1) if matched else 0.0,
        "cer_buckets": cb,
        "wer_buckets": wb,
        "by_split": by_split,
        "per_page": per_page,
    }


def _collect_dataset_stats(model_dir: Path, ds_name: str, total: int) -> tuple[dict, dict[str, str]]:
    ds_dir = model_dir / ds_name
    if not ds_dir.exists():
        return {
            "dataset": ds_name,
            "total": total,
            "started": False,
            "unique_ok": 0,
            "unique_fail": 0,
            "unique_attempted": 0,
            "total_stage_entries": 0,
            "ok_entries": 0,
            "fail_entries": 0,
            "remaining_ok": total,
            "pct_ok": 0.0,
            "pct_attempted": 0.0,
            "error_types": {},
            "status_counts": {},
            "keys": [],
            "buckets": [],
            "recent": [],
            "timings": {},
            "last_update_ts": None,
            "last_ok_ts": None,
            "last_ok_id": None,
            "by_lop": {},
            "metrics": _compute_metrics_from_preds({}),
        }, {}

    stages = _read_jsonl(ds_dir / "stage_log.jsonl")
    preds = _read_jsonl(ds_dir / "predictions.jsonl")

    # Latest OK prediction per sample_id
    ok_preds: dict[str, str] = {}
    status_counts = collections.Counter()
    key_stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for p in preds:
        sid = p.get("sample_id")
        if sid and not p.get("error") and isinstance(p.get("prediction"), str):
            ok_preds[sid] = p["prediction"]
        for r in p.get("attempt_receipts") or []:
            st = str(r.get("status"))
            kn = r.get("key_name") or "unknown"
            status_counts[st] += 1
            key_stats[kn][st] += 1

    metrics = _compute_metrics_from_preds(ok_preds)
    per_page = metrics.pop("per_page", {})

    ok_ids: set[str] = set(ok_preds.keys())
    all_ids: set[str] = set(ok_preds.keys())
    err_types = collections.Counter()
    ok_entries = 0
    fail_entries = 0
    by_lop_ok = collections.Counter()
    by_lop_fail = collections.Counter()
    last_ok_id = None
    t_s1, t_s2, t_s2b, t_s3_ok, t_s3_fail = [], [], [], [], []

    for s in stages:
        sid = s.get("sample_id", "")
        if sid:
            all_ids.add(sid)
        is_ok = bool(s.get("ok"))
        lop = sid.split("_")[0] if "_" in sid else "other"
        if is_ok:
            ok_entries += 1
            if sid:
                ok_ids.add(sid)
                last_ok_id = sid
            by_lop_ok[lop] += 1
            if s.get("stage3_pass1_ms") is not None:
                t_s3_ok.append(float(s["stage3_pass1_ms"]))
        else:
            fail_entries += 1
            err_types[_short_err(s.get("error", "Unknown"))] += 1
            by_lop_fail[lop] += 1
            if s.get("stage3_pass1_ms") is not None:
                t_s3_fail.append(float(s["stage3_pass1_ms"]))
        if s.get("stage1_layout_ms") is not None:
            t_s1.append(float(s["stage1_layout_ms"]))
        if s.get("stage2_dl_ms") is not None:
            t_s2.append(float(s["stage2_dl_ms"]))
        if s.get("stage2b_ms") is not None:
            t_s2b.append(float(s["stage2b_ms"]))

    def _key_sort(k: str):
        tail = k.rsplit("_", 1)[-1]
        return (0, int(tail)) if tail.isdigit() else (1, k)

    keys_list = []
    for kn in sorted(key_stats.keys(), key=_key_sort):
        c = key_stats[kn]
        c200 = c.get("200", 0)
        c429 = c.get("429", 0)
        cnone = c.get("None", 0)
        cother = sum(v for k2, v in c.items() if k2 not in ("200", "429", "None"))
        tot_k = c200 + c429 + cnone + cother
        keys_list.append({
            "key": kn.replace("GEMINI_API_KEY_", "KEY_"),
            "full_key": kn,
            "ok": c200,
            "r429": c429,
            "net_err": cnone,
            "other": cother,
            "total": tot_k,
            "ok_rate": round(100.0 * c200 / tot_k, 1) if tot_k else 0.0,
        })

    buckets = []
    bucket_size = 25
    for i in range(0, len(stages), bucket_size):
        chunk = stages[i : i + bucket_size]
        c_ok = sum(1 for x in chunk if x.get("ok"))
        buckets.append({
            "label": f"{i+1}-{i+len(chunk)}",
            "start": i + 1,
            "end": i + len(chunk),
            "ok": c_ok,
            "fail": len(chunk) - c_ok,
            "total": len(chunk),
        })

    recent = []
    for s in reversed(stages[-25:]):
        sid = s.get("sample_id", "")
        pm = per_page.get(sid) if s.get("ok") else None
        recent.append({
            "sample_id": sid,
            "ok": bool(s.get("ok")),
            "error": _short_err(s.get("error", "")) if not s.get("ok") else "OK",
            "cer": pm["cer"] if pm else None,
            "wer": pm["wer"] if pm else None,
            "split": pm["split"] if pm else _SPLITS_MAP.get(sid, ""),
            "s1_ms": round(float(s.get("stage1_layout_ms") or 0), 0),
            "s2_ms": round(float(s.get("stage2_dl_ms") or 0), 0),
            "s2b_ms": round(float(s.get("stage2b_ms") or 0), 0),
            "s3_s": round(float(s.get("stage3_pass1_ms") or 0) / 1000.0, 1),
            "boxes": s.get("boxes"),
        })

    def _avg(arr):
        return round(sum(arr) / len(arr), 1) if arr else None

    stage_p = ds_dir / "stage_log.jsonl"
    trace_p = ds_dir / "trace_v8.jsonl"
    last_update_ts = stage_p.stat().st_mtime if stage_p.exists() else None
    last_ok_ts = trace_p.stat().st_mtime if trace_p.exists() else None

    unique_ok = len(ok_ids)
    unique_attempted = len(all_ids)
    unique_fail = len(all_ids - ok_ids)
    lops = sorted(set(by_lop_ok.keys()) | set(by_lop_fail.keys()))
    by_lop = {lp: {"ok": by_lop_ok[lp], "fail": by_lop_fail[lp]} for lp in lops}

    return {
        "dataset": ds_name,
        "total": total,
        "started": True,
        "unique_ok": unique_ok,
        "unique_fail": unique_fail,
        "unique_attempted": unique_attempted,
        "total_stage_entries": len(stages),
        "ok_entries": ok_entries,
        "fail_entries": fail_entries,
        "remaining_ok": max(0, total - unique_ok),
        "pct_ok": round(100.0 * unique_ok / total, 2) if total else 0.0,
        "pct_attempted": round(100.0 * unique_attempted / total, 2) if total else 0.0,
        "error_types": dict(err_types),
        "status_counts": dict(status_counts),
        "keys": keys_list,
        "buckets": buckets,
        "recent": recent,
        "timings": {
            "s1_avg_ms": _avg(t_s1),
            "s2_avg_ms": _avg(t_s2),
            "s2b_avg_ms": _avg(t_s2b),
            "s3_ok_avg_s": round(_avg(t_s3_ok) / 1000.0, 1) if t_s3_ok else None,
            "s3_fail_avg_s": round(_avg(t_s3_fail) / 1000.0, 1) if t_s3_fail else None,
        },
        "last_update_ts": last_update_ts,
        "last_ok_ts": last_ok_ts,
        "last_ok_id": last_ok_id,
        "by_lop": by_lop,
        "metrics": metrics,
    }, ok_preds


def collect_snapshot() -> dict:
    now = time.time()
    with _PROC_LOCK:
        procs = dict(_PROC_CACHE)
        proc_updated = _PROC_UPDATED

    models_out = []
    all_ok_preds_by_model: dict[str, dict[str, str]] = {}

    for m in MODELS:
        mdir: Path = m["dir"]
        drv_path = mdir / "driver.log"
        drv_lines = []
        if drv_path.exists():
            drv_lines = [
                l.strip()
                for l in drv_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if l.strip()
            ][-12:]

        ds_map = {}
        combined_preds: dict[str, str] = {}
        for ds in DATASETS:
            ds_stat, ok_preds = _collect_dataset_stats(mdir, ds["name"], ds["total"])
            ds_map[ds["name"]] = ds_stat
            combined_preds.update(ok_preds)
        all_ok_preds_by_model[m["id"]] = combined_preds

        m_procs = procs.get(m["id"], [])
        running = len(m_procs) > 0
        started_ts = m_procs[0]["started_ts"] if (m_procs and m_procs[0].get("started_ts")) else None
        active_ds = m_procs[0]["dataset"] if m_procs else ("baigiai" if ds_map["baigiai"]["started"] else "run1453")
        cur = ds_map.get(active_ds) or ds_map["run1453"]

        # Track rolling OK count history in memory
        total_ok_all = sum(d["unique_ok"] for d in ds_map.values())
        hist = _RATE_HIST[m["id"]]
        if not hist or now - hist[-1][0] >= 5.0:
            hist.append((now, total_ok_all))

        # Best live OK/min speed:
        # 1) Prefer current post-fix session log rate (exact OK count since current session started)
        # 2) Fallback to overall file span rate
        sess_ok, sess_start = _session_ok_count(mdir, active_ds)
        sess_base_ts = started_ts or sess_start
        sess_elapsed_min = max(0.0, (now - sess_base_ts) / 60.0) if sess_base_ts else None
        sess_ok_rpm = round(sess_ok / sess_elapsed_min, 2) if (sess_ok is not None and sess_elapsed_min and sess_elapsed_min >= 0.5) else None

        stage_file = mdir / active_ds / "stage_log.jsonl"
        total_elapsed_min = max(0.1, (now - stage_file.stat().st_ctime) / 60.0) if stage_file.exists() else (sess_elapsed_min or 0.1)
        overall_ok_rpm = round(cur["unique_ok"] / total_elapsed_min, 2) if total_elapsed_min > 0.1 else None
        attempt_rpm = round(cur["total_stage_entries"] / total_elapsed_min, 2) if total_elapsed_min > 0.1 else None

        # Choose effective OK rate for ETA (prefer live session rate once >= 2 min elapsed and > 0)
        eff_ok_rpm = sess_ok_rpm if (sess_ok_rpm and sess_ok_rpm > 0 and sess_elapsed_min and sess_elapsed_min >= 1.5) else overall_ok_rpm
        rem_ds = cur["remaining_ok"]
        rem_all = max(0, TOTAL_ALL_PAGES - total_ok_all)
        eta_ds_min = round(rem_ds / eff_ok_rpm, 1) if (eff_ok_rpm and eff_ok_rpm > 0) else None
        eta_all_min = round(rem_all / eff_ok_rpm, 1) if (eff_ok_rpm and eff_ok_rpm > 0) else None
        finish_ds_ts = (now + eta_ds_min * 60.0) if eta_ds_min is not None else None
        finish_all_ts = (now + eta_all_min * 60.0) if eta_all_min is not None else None

        recent_ok_25 = sum(1 for r in cur["recent"] if r["ok"])
        recent_n = len(cur["recent"])

        combined_metrics = _compute_metrics_from_preds(combined_preds)
        combined_metrics.pop("per_page", None)

        models_out.append({
            "id": m["id"],
            "label": m["label"],
            "color": m["color"],
            "running": running,
            "pids": [p["pid"] for p in m_procs],
            "active_dataset": active_ds,
            "started_ts": started_ts,
            "session_elapsed_min": round(sess_elapsed_min, 1) if sess_elapsed_min is not None else None,
            "total_elapsed_min": round(total_elapsed_min, 1),
            "session_ok_count": sess_ok,
            "session_ok_per_min": sess_ok_rpm,
            "overall_ok_per_min": overall_ok_rpm,
            "effective_ok_per_min": eff_ok_rpm,
            "attempt_per_min": attempt_rpm,
            "total_ok_all": total_ok_all,
            "total_all_pages": TOTAL_ALL_PAGES,
            "pct_ok_all": round(100.0 * total_ok_all / TOTAL_ALL_PAGES, 2),
            "eta_ds_min": eta_ds_min,
            "eta_all_min": eta_all_min,
            "finish_ds_ts": finish_ds_ts,
            "finish_all_ts": finish_all_ts,
            "recent_ok_rate": round(100.0 * recent_ok_25 / recent_n, 1) if recent_n else 0.0,
            "recent_ok_count": recent_ok_25,
            "recent_count": recent_n,
            "driver_log": drv_lines,
            "combined_metrics": combined_metrics,
            "datasets": ds_map,
        })

    # Head-to-head comparison on common OK pages between 3.1 and 3.5
    p31 = all_ok_preds_by_model.get("gemini-3.1-flash-lite", {})
    p35 = all_ok_preds_by_model.get("gemini-3.5-flash-lite", {})
    common_ids = sorted(set(p31) & set(p35))
    head_to_head = None
    if common_ids and _GT_READY.is_set():
        m31 = _compute_metrics_from_preds({s: p31[s] for s in common_ids})
        m35 = _compute_metrics_from_preds({s: p35[s] for s in common_ids})
        pp31, pp35 = m31.pop("per_page", {}), m35.pop("per_page", {})
        w31 = sum(1 for s in common_ids if s in pp31 and s in pp35 and pp31[s]["cer"] < pp35[s]["cer"])
        w35 = sum(1 for s in common_ids if s in pp31 and s in pp35 and pp35[s]["cer"] < pp31[s]["cer"])
        tie = len(common_ids) - w31 - w35
        head_to_head = {
            "common_pages": len(common_ids),
            "g31": {"cer_norm": m31["cer_norm"], "wer_norm": m31["wer_norm"], "cer_raw": m31["cer_raw"], "wins": w31},
            "g35": {"cer_norm": m35["cer_norm"], "wer_norm": m35["wer_norm"], "cer_raw": m35["cer_raw"], "wins": w35},
            "ties": tie,
        }

    return {
        "server_ts": now,
        "server_time_str": datetime.datetime.fromtimestamp(now).strftime("%H:%M:%S %d/%m/%Y"),
        "proc_updated_ts": proc_updated,
        "gt_ready": _GT_READY.is_set(),
        "gt_total": len(_GT_REF),
        "thesis_ref": {
            "cuoi_cer": (_THESIS_REF.get("cer") or {}).get("toan_bo", {}).get("cuoi"),
            "cuoi_wer": (_THESIS_REF.get("wer") or {}).get("cuoi"),
            "baseline_cer": (_THESIS_REF.get("cer") or {}).get("toan_bo", {}).get("baseline"),
            "baseline_wer": (_THESIS_REF.get("wer") or {}).get("baseline"),
        },
        "head_to_head": head_to_head,
        "models": models_out,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>v11 Pipeline Live Monitor — Progress, ETA, CER & WER</title>
<style>
  :root {
    --bg: #0b0f17;
    --card: #121826;
    --card2: #171f30;
    --border: #232e44;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --blue: #3b82f6;
    --purple: #a855f7;
    --cyan: #06b6d4;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px 22px 42px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 13px; line-height: 1.45;
  }
  .wrap { max-width: 1460px; margin: 0 auto; }
  .header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border); margin-bottom: 16px;
  }
  .title { font-size: 19px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .pulse {
    width: 10px; height: 10px; border-radius: 99px; background: var(--ok);
    box-shadow: 0 0 0 0 rgba(34,197,94,0.7); animation: pulse 1.8s infinite;
  }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(34,197,94,0.7); }
    70% { box-shadow: 0 0 0 9px rgba(34,197,94,0); }
    100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
  }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 5px 10px; color: var(--muted); font-size: 12px; display: inline-flex; align-items: center; gap: 6px;
  }
  button, select {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 11px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--blue); }
  .alert-banner {
    background: rgba(239, 68, 68, 0.11); border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 10px; padding: 10px 14px; margin-bottom: 14px;
    display: flex; align-items: flex-start; gap: 10px; font-size: 12.5px;
  }
  .alert-banner strong { color: #fca5a5; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  @media (max-width: 1020px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px;
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; flex-wrap: wrap;
  }
  .model-name { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .badge {
    font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 99px;
    border: 1px solid transparent; display: inline-flex; align-items: center; gap: 5px;
  }
  .badge.live { background: rgba(34,197,94,0.14); color: #4ade80; border-color: rgba(34,197,94,0.35); }
  .badge.stop { background: rgba(148,163,184,0.14); color: #cbd5e1; border-color: rgba(148,163,184,0.3); }
  .badge.warn { background: rgba(245,158,11,0.14); color: #fbbf24; border-color: rgba(245,158,11,0.35); }
  .badge.err { background: rgba(239,68,68,0.15); color: #f87171; border-color: rgba(239,68,68,0.35); }

  /* ETA Progress Box */
  .eta-box {
    background: var(--card2); border: 1px solid var(--border); border-radius: 10px;
    padding: 11px 13px; margin: 10px 0 12px;
  }
  .eta-top {
    display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px;
    margin-bottom: 6px;
  }
  .eta-big { font-size: 14px; font-weight: 700; color: var(--text); font-variant-numeric: tabular-nums; }
  .eta-meta {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    font-size: 11.5px; color: var(--muted); margin-top: 6px; font-variant-numeric: tabular-nums;
  }
  .bar-track {
    height: 14px; background: #1e293b; border-radius: 99px; overflow: hidden; display: flex;
    border: 1px solid var(--border); position: relative;
  }
  .bar-track.sm { height: 9px; }
  .bar-ok { background: linear-gradient(90deg, #16a34a, #22c55e); transition: width 0.4s; }
  .bar-fail { background: linear-gradient(90deg, #b91c1c, #ef4444); opacity: 0.72; transition: width 0.4s; }
  .bar-all { background: linear-gradient(90deg, #0284c7, #06b6d4); transition: width 0.4s; }

  .kpi-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; margin: 10px 0; }
  @media (max-width: 620px) { .kpi-row { grid-template-columns: repeat(2, 1fr); } }
  .kpi {
    background: var(--card2); border: 1px solid var(--border); border-radius: 9px; padding: 8px 10px;
  }
  .kpi .lbl { font-size: 11px; color: var(--muted); }
  .kpi .val { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
  .kpi .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .sec-title {
    font-size: 11.5px; font-weight: 600; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.04em; margin: 12px 0 7px; display: flex; justify-content: space-between; align-items: center;
  }
  .bucket-strip { display: flex; gap: 4px; align-items: flex-end; height: 50px; padding: 3px 0; }
  .bucket-col {
    flex: 1; min-width: 12px; max-width: 30px; display: flex; flex-direction: column;
    align-items: center; gap: 2px; height: 100%; justify-content: flex-end;
  }
  .bucket-bar {
    width: 100%; height: 38px; background: #1e293b; border-radius: 4px; overflow: hidden;
    display: flex; flex-direction: column-reverse; border: 1px solid rgba(255,255,255,0.05);
  }
  .bucket-lbl { font-size: 9.5px; color: var(--muted); font-variant-numeric: tabular-nums; }

  .tabs { display: flex; gap: 6px; margin: 16px 0 12px; border-bottom: 1px solid var(--border); padding-bottom: 8px; flex-wrap: wrap; }
  .tab {
    padding: 6px 13px; border-radius: 8px; background: transparent; border: 1px solid transparent;
    color: var(--muted); font-weight: 600; font-size: 12.5px; cursor: pointer;
  }
  .tab.active { background: var(--card2); border-color: var(--border); color: var(--text); }

  .key-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap: 7px; }
  .key-cell {
    background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 7px 8px;
    font-size: 11px; font-variant-numeric: tabular-nums;
  }
  .key-cell .kn { font-weight: 700; display: flex; justify-content: space-between; margin-bottom: 4px; }
  .key-mini { height: 5px; background: #1e293b; border-radius: 99px; overflow: hidden; display: flex; margin: 4px 0; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  tr:hover td { background: rgba(255,255,255,0.02); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .c-ok { color: #4ade80; }
  .c-err { color: #f87171; }
  .c-warn { color: #fbbf24; }
  .c-cyan { color: #38bdf8; }
  .c-muted { color: var(--muted); }
  .hidden { display: none; }
  .dist-bar { display: flex; height: 14px; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); margin: 6px 0; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">
        <span class="pulse" id="liveDot"></span>
        v11 Pipeline Live Monitor — Progress, ETA, CER &amp; WER
      </div>
      <div class="c-muted" style="font-size:12px;margin-top:3px;">
        Pipeline: <span class="mono">run_pipeline_v8.py (workers=4 + AIMD)</span> · Strike: <span class="mono">erase (unet_reused)</span> · GT: <span class="mono" id="gtInfo">gt_v3/final</span>
      </div>
    </div>
    <div class="controls">
      <div class="pill">Cập nhật: <strong id="lastTime" class="mono" style="color:var(--text)">--:--:--</strong></div>
      <label class="pill" style="cursor:pointer;">
        <input type="checkbox" id="autoChk" checked /> Auto-refresh
      </label>
      <select id="intervalSel">
        <option value="3000">3s</option>
        <option value="5000" selected>5s</option>
        <option value="10000">10s</option>
        <option value="30000">30s</option>
      </select>
      <button id="refreshBtn">↻ Làm mới</button>
    </div>
  </div>

  <div id="alertArea"></div>

  <!-- Main Model Cards (Progress + ETA + CER/WER) -->
  <div class="grid-2" id="modelCards"></div>

  <!-- Tabs -->
  <div class="tabs">
    <button class="tab active" data-tab="quality">🎯 Chất lượng CER / WER &amp; So sánh</button>
    <button class="tab" data-tab="recent">📜 Luồng trang gần nhất (kèm CER/WER)</button>
    <button class="tab" data-tab="keys">🔑 Sức khỏe 22 API Keys</button>
    <button class="tab" data-tab="errors">⚠️ Lỗi &amp; Stage Timing</button>
  </div>

  <div id="tab-quality" class="space-y-4"></div>
  <div id="tab-recent" class="grid-2 hidden"></div>
  <div id="tab-keys" class="grid-2 hidden"></div>
  <div id="tab-errors" class="grid-2 hidden"></div>
</div>

<script>
let currentTab = 'quality';
let timer = null;

document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    currentTab = btn.dataset.tab;
    document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
    ['quality', 'recent', 'keys', 'errors'].forEach(t => {
      document.getElementById('tab-' + t).classList.toggle('hidden', t !== currentTab);
    });
  });
});

function fmtTime(ts) {
  if (!ts) return '—';
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString('vi-VN', { hour12: false });
}
function fmtClockDate(ts) {
  if (!ts) return '—';
  const d = new Date(ts * 1000);
  const now = new Date();
  const hhmm = d.toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', hour12: false });
  if (d.toDateString() === now.toDateString()) return hhmm + ' hôm nay';
  return hhmm + ' ngày ' + d.getDate() + '/' + (d.getMonth() + 1);
}
function fmtAgo(ts, now) {
  if (!ts) return '—';
  const s = Math.max(0, Math.round(now - ts));
  if (s < 60) return s + 's trước';
  if (s < 3600) return Math.floor(s / 60) + 'p ' + (s % 60) + 's trước';
  return Math.floor(s / 3600) + 'h ' + Math.floor((s % 3600) / 60) + 'p trước';
}
function fmtDur(m) {
  if (m === null || m === undefined) return '—';
  if (m < 60) return Math.round(m) + ' phút';
  const h = Math.floor(m / 60);
  const mm = Math.round(m % 60);
  return h + 'h ' + (mm < 10 ? '0' : '') + mm + 'p';
}
function fmtPct(v) {
  return (v === null || v === undefined) ? '—' : v.toFixed(2) + '%';
}
function cerColor(v) {
  if (v === null || v === undefined) return '';
  if (v < 8) return 'c-ok';
  if (v < 15) return 'c-warn';
  return 'c-err';
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function render(data) {
  const now = data.server_ts;
  document.getElementById('lastTime').textContent = data.server_time_str;
  document.getElementById('gtInfo').textContent = data.gt_ready ? `gt_v3/final (${data.gt_total.toLocaleString()} trang)` : 'đang nạp gt_v3...';

  // Alert banner based on RECENT 25-page health
  const badModels = data.models.filter(m => m.running && m.recent_count >= 5 && m.recent_ok_rate < 30);
  document.getElementById('alertArea').innerHTML = badModels.length ? `
    <div class="alert-banner">
      <div style="font-size:16px;">🚨</div>
      <div>
        <strong>Cảnh báo tỉ lệ OK gần đây thấp:</strong>
        ${badModels.map(m => `<strong>${esc(m.label)}</strong> (${m.recent_ok_count}/${m.recent_count} OK trong ${m.recent_count} trang gần nhất)`).join(' · ')}.
      </div>
    </div>` : '';

  // Main Model Cards
  document.getElementById('modelCards').innerHTML = data.models.map(m => {
    const ds = m.datasets[m.active_dataset] || m.datasets.run1453;
    const met = ds.metrics || {};
    const pctOk = ds.pct_ok;
    const pctFail = ds.total ? +(100 * ds.unique_fail / ds.total).toFixed(2) : 0;
    const recentClass = m.recent_ok_rate < 30 ? 'err' : (m.recent_ok_rate < 70 ? 'warn' : 'live');
    const speedStr = m.effective_ok_per_min ? `${m.effective_ok_per_min} OK/phút (~${Math.round(m.effective_ok_per_min * 60)}/giờ)` : 'đang đo...';
    const sessNote = (m.session_ok_count !== null && m.session_elapsed_min !== null)
      ? `Phiên sau fix: +${m.session_ok_count} OK trong ${fmtDur(m.session_elapsed_min)}`
      : `Đã chạy: ${fmtDur(m.total_elapsed_min)}`;

    const bucketsHtml = (ds.buckets || []).map(b => {
      const okH = b.total ? Math.round(100 * b.ok / b.total) : 0;
      const failH = b.total ? 100 - okH : 0;
      return `
        <div class="bucket-col" title="Trang ${b.label}: ${b.ok} OK / ${b.fail} lỗi">
          <div class="bucket-bar">
            <div style="height:${okH}%;background:var(--ok);"></div>
            <div style="height:${failH}%;background:var(--err);opacity:0.8;"></div>
          </div>
          <div class="bucket-lbl">${b.start}</div>
        </div>`;
    }).join('');

    return `
      <div class="card">
        <div class="card-head">
          <div class="model-name">
            <span class="dot" style="background:${m.color}"></span>
            ${esc(m.label)}
          </div>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            ${m.running
              ? `<span class="badge live">● RUNNING · PID ${m.pids.join(',')}</span>`
              : `<span class="badge stop">○ STOPPED</span>`}
            <span class="badge ${recentClass}">25 trang gần nhất: ${m.recent_ok_count}/${m.recent_count} OK (${m.recent_ok_rate}%)</span>
          </div>
        </div>

        <!-- Live CER / WER + Progress KPIs -->
        <div class="kpi-row">
          <div class="kpi">
            <div class="lbl">CER chuẩn hoá (gt_v3)</div>
            <div class="val ${cerColor(met.cer_norm)}">${fmtPct(met.cer_norm)}</div>
            <div class="sub">CER thô: ${fmtPct(met.cer_raw)}</div>
          </div>
          <div class="kpi">
            <div class="lbl">WER chuẩn hoá (gt_v3)</div>
            <div class="val ${cerColor(met.wer_norm ? met.wer_norm / 2.5 : null)}">${fmtPct(met.wer_norm)}</div>
            <div class="sub">Trên ${met.gt_matched || 0} trang OK</div>
          </div>
          <div class="kpi">
            <div class="lbl">Hoàn thành (${m.active_dataset})</div>
            <div class="val c-ok">${ds.unique_ok} <span style="font-size:12px;color:var(--muted);font-weight:500;">/ ${ds.total}</span></div>
            <div class="sub">${pctOk}% xong · ${ds.unique_fail} chờ retry</div>
          </div>
          <div class="kpi">
            <div class="lbl">Trang OK gần nhất</div>
            <div class="val" style="font-size:14px;padding-top:3px;">${fmtTime(ds.last_ok_ts)}</div>
            <div class="sub mono">${esc(ds.last_ok_id || '—')} (${fmtAgo(ds.last_ok_ts, now)})</div>
          </div>
        </div>

        <!-- Dedicated Progress + ETA Bar -->
        <div class="eta-box">
          <div class="eta-top">
            <div class="eta-big">⏱ Ước tính còn lại (${m.active_dataset}): <span class="c-cyan">${fmtDur(m.eta_ds_min)}</span></div>
            <div class="mono" style="font-size:12px;color:var(--muted);">Dự kiến xong ${m.active_dataset}: <strong style="color:var(--text);">${fmtClockDate(m.finish_ds_ts)}</strong></div>
          </div>
          <div class="bar-track" title="Xanh: ${ds.unique_ok} OK (${pctOk}%) | Đỏ: ${ds.unique_fail} chờ retry (${pctFail}%)">
            <div class="bar-ok" style="width:${pctOk}%"></div>
            <div class="bar-fail" style="width:${pctFail}%"></div>
          </div>
          <div class="eta-meta">
            <span>Tốc độ hiện tại: <strong style="color:var(--text);">${speedStr}</strong></span>
            <span>${sessNote}</span>
          </div>

          <div style="margin-top:9px;padding-top:8px;border-top:1px solid var(--border);">
            <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:4px;">
              <span class="c-muted">Tổng cả 2 tập (<span class="mono">run1453 + baigiai</span>): <strong style="color:var(--text);">${m.total_ok_all} / ${m.total_all_pages}</strong> (${m.pct_ok_all}%)</span>
              <span class="mono c-cyan">ETA tổng: <strong>${fmtDur(m.eta_all_min)}</strong> (${fmtClockDate(m.finish_all_ts)})</span>
            </div>
            <div class="bar-track sm">
              <div class="bar-all" style="width:${m.pct_ok_all}%"></div>
            </div>
          </div>
        </div>

        <div class="sec-title">
          <span>Nhịp OK (xanh) vs Lỗi (đỏ) theo nhóm 25 trang</span>
          <span class="mono c-muted">Cập nhật log: ${fmtTime(ds.last_update_ts)}</span>
        </div>
        <div class="bucket-strip">${bucketsHtml || '<span class="c-muted">Chưa có dữ liệu</span>'}</div>
      </div>`;
  }).join('');

  // Tab 1: CER / WER Quality & Head-to-Head Comparison
  const h2h = data.head_to_head;
  const tref = data.thesis_ref || {};
  const h2hCard = `
    <div class="card" style="margin-bottom:16px;">
      <div class="card-head">
        <div class="model-name" style="font-size:15px;">⚖️ So sánh trực tiếp CER &amp; WER (chuẩn gt_v3 luận văn)</div>
        <span class="c-muted mono">Tham chiếu luận văn (2,173 trang): Baseline ${fmtPct(tref.baseline_cer)} / ${fmtPct(tref.baseline_wer)} · Gemma cuối ${fmtPct(tref.cuoi_cer)} / ${fmtPct(tref.cuoi_wer)}</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Mô hình / Phạm vi</th>
            <th>Số trang OK</th>
            <th>CER chuẩn hoá</th>
            <th>WER chuẩn hoá</th>
            <th>CER thô</th>
            <th>Exact Match</th>
            <th>Thắng đối đầu (trang chung)</th>
          </tr>
        </thead>
        <tbody>
          ${data.models.map(m => {
            const cm = m.combined_metrics || {};
            const is31 = m.id.includes('3.1');
            const wins = h2h ? (is31 ? h2h.g31.wins : h2h.g35.wins) : '—';
            return `
              <tr>
                <td><span class="dot" style="background:${m.color};margin-right:6px;"></span><strong>${esc(m.label)}</strong> (tất cả trang đã xong)</td>
                <td class="mono">${cm.gt_matched || 0}</td>
                <td class="mono ${cerColor(cm.cer_norm)}"><strong>${fmtPct(cm.cer_norm)}</strong></td>
                <td class="mono"><strong>${fmtPct(cm.wer_norm)}</strong></td>
                <td class="mono c-muted">${fmtPct(cm.cer_raw)}</td>
                <td class="mono">${cm.exact_match || 0} (${cm.exact_match_pct || 0}%)</td>
                <td class="mono">${h2h ? `${wins} / ${h2h.common_pages} (hoà ${h2h.ties})` : '—'}</td>
              </tr>`;
          }).join('')}
          ${h2h ? `
            <tr style="background:rgba(56,189,248,0.06);">
              <td class="c-cyan"><strong>Đối đầu cùng tập ${h2h.common_pages} trang chung — Gemini 3.1 vs 3.5</strong></td>
              <td class="mono">${h2h.common_pages}</td>
              <td class="mono">3.1: <strong class="${cerColor(h2h.g31.cer_norm)}">${fmtPct(h2h.g31.cer_norm)}</strong> · 3.5: <strong class="${cerColor(h2h.g35.cer_norm)}">${fmtPct(h2h.g35.cer_norm)}</strong></td>
              <td class="mono">3.1: <strong>${fmtPct(h2h.g31.wer_norm)}</strong> · 3.5: <strong>${fmtPct(h2h.g35.wer_norm)}</strong></td>
              <td class="mono c-muted">3.1: ${fmtPct(h2h.g31.cer_raw)} · 3.5: ${fmtPct(h2h.g35.cer_raw)}</td>
              <td class="mono c-muted">—</td>
              <td class="mono c-cyan">3.1 thắng ${h2h.g31.wins} · 3.5 thắng ${h2h.g35.wins}</td>
            </tr>` : ''}
        </tbody>
      </table>
    </div>`;

  const distCards = `<div class="grid-2">${data.models.map(m => {
    const cm = m.combined_metrics || {};
    const tot = cm.gt_matched || 0;
    const cb = cm.cer_buckets || [0,0,0,0];
    const wb = cm.wer_buckets || [0,0,0,0];
    const colors = ['#22c55e', '#84cc16', '#f59e0b', '#ef4444'];
    const labels = ['< 5%', '5–10%', '10–20%', '≥ 20%'];
    const renderDist = (arr) => `
      <div class="dist-bar">
        ${arr.map((v, i) => `<div style="width:${tot ? (100*v/tot) : 0}%;background:${colors[i]}" title="${labels[i]}: ${v} trang"></div>`).join('')}
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);" class="mono">
        ${arr.map((v, i) => `<span><span style="color:${colors[i]}">■</span> ${labels[i]}: <strong style="color:var(--text)">${v}</strong> (${tot ? (100*v/tot).toFixed(0) : 0}%)</span>`).join('')}
      </div>`;
    const spRows = Object.entries(cm.by_split || {}).map(([sp, v]) => `
      <tr><td class="mono">${esc(sp)}</td><td class="mono">${v.pages}</td><td class="mono ${cerColor(v.cer_norm)}">${fmtPct(v.cer_norm)}</td><td class="mono">${fmtPct(v.wer_norm)}</td></tr>
    `).join('');

    return `
      <div class="card">
        <div class="card-head">
          <div class="model-name" style="font-size:14px;"><span class="dot" style="background:${m.color}"></span>${esc(m.label)} — Phân bố CER / WER (${tot} trang)</div>
        </div>
        <div class="sec-title">Phân bố CER chuẩn hoá theo trang</div>
        ${renderDist(cb)}
        <div class="sec-title" style="margin-top:14px;">Phân bố WER chuẩn hoá theo trang</div>
        ${renderDist(wb)}
        <div class="sec-title" style="margin-top:14px;">Theo tập chia (splits.json)</div>
        <table>
          <thead><tr><th>Split</th><th>Số trang</th><th>CER chuẩn hoá</th><th>WER chuẩn hoá</th></tr></thead>
          <tbody>${spRows || '<tr><td colspan="4" class="c-muted">Chưa có dữ liệu</td></tr>'}</tbody>
        </table>
      </div>`;
  }).join('')}</div>`;

  document.getElementById('tab-quality').innerHTML = h2hCard + distCards;

  // Tab 2: Recent live tail WITH CER & WER per page
  document.getElementById('tab-recent').innerHTML = data.models.map(m => {
    const ds = m.datasets[m.active_dataset] || m.datasets.run1453;
    const rows = (ds.recent || []).map(r => `
      <tr>
        <td class="mono">${esc(r.sample_id)} <span class="c-muted" style="font-size:10px;">${esc(r.split)}</span></td>
        <td>${r.ok ? '<span class="badge live">OK</span>' : `<span class="badge err">${esc(r.error)}</span>`}</td>
        <td class="mono ${cerColor(r.cer)}">${r.ok ? fmtPct(r.cer) : '—'}</td>
        <td class="mono">${r.ok ? fmtPct(r.wer) : '—'}</td>
        <td class="mono ${r.s3_s >= 355 ? 'c-err' : (r.s3_s > 60 ? 'c-warn' : 'c-ok')}">${r.s3_s}s</td>
      </tr>
    `).join('');
    return `
      <div class="card">
        <div class="card-head">
          <div class="model-name" style="font-size:14px;"><span class="dot" style="background:${m.color}"></span>${esc(m.label)} — 25 trang mới nhất</div>
          <span class="c-muted mono">${ds.total_stage_entries} dòng log</span>
        </div>
        <div style="max-height:440px;overflow:auto;">
          <table>
            <thead><tr><th>Sample ID</th><th>Trạng thái</th><th>CER</th><th>WER</th><th>Stage 3</th></tr></thead>
            <tbody>${rows || '<tr><td colspan="5" class="c-muted">Chưa có dữ liệu</td></tr>'}</tbody>
          </table>
        </div>
      </div>`;
  }).join('');

  // Tab 3: 22 API Keys matrix
  document.getElementById('tab-keys').innerHTML = data.models.map(m => {
    const ds = m.datasets[m.active_dataset] || m.datasets.run1453;
    const cells = (ds.keys || []).map(k => {
      const okW = k.total ? (100 * k.ok / k.total) : 0;
      const r429W = k.total ? (100 * k.r429 / k.total) : 0;
      const netW = Math.max(0, 100 - okW - r429W);
      return `
        <div class="key-cell">
          <div class="kn">
            <span class="mono">${esc(k.key)}</span>
            <span class="${k.ok > 0 ? 'c-ok' : 'c-err'}">${k.ok_rate}%</span>
          </div>
          <div class="key-mini">
            <div style="width:${okW}%;background:var(--ok)"></div>
            <div style="width:${r429W}%;background:var(--err)"></div>
            <div style="width:${netW}%;background:var(--warn)"></div>
          </div>
          <div class="c-muted" style="font-size:10.5px;">
            <span class="c-ok">${k.ok}</span> ok · <span class="c-err">${k.r429}</span> 429 · <span class="c-warn">${k.net_err}</span> net
          </div>
        </div>`;
    }).join('');
    return `
      <div class="card">
        <div class="card-head">
          <div class="model-name" style="font-size:14px;"><span class="dot" style="background:${m.color}"></span>${esc(m.label)} — ${ds.keys.length} API Keys</div>
          <span class="c-muted mono">200: ${ds.status_counts['200']||0} | 429: ${ds.status_counts['429']||0} | Net: ${ds.status_counts['None']||0}</span>
        </div>
        <div class="key-grid">${cells || '<span class="c-muted">Chưa có dữ liệu</span>'}</div>
      </div>`;
  }).join('');

  // Tab 4: Errors & Timings
  document.getElementById('tab-errors').innerHTML = data.models.map(m => {
    const ds = m.datasets[m.active_dataset] || m.datasets.run1453;
    const errRows = Object.entries(ds.error_types || {}).sort((a,b)=>b[1]-a[1]).map(([k,v]) => `
      <tr><td class="mono c-err">${esc(k)}</td><td class="mono">${v}</td><td class="mono">${ds.fail_entries ? (100*v/ds.fail_entries).toFixed(1) : 0}%</td></tr>
    `).join('');
    const t = ds.timings || {};
    return `
      <div class="card">
        <div class="card-head">
          <div class="model-name" style="font-size:14px;"><span class="dot" style="background:${m.color}"></span>${esc(m.label)} — Lỗi &amp; Timing</div>
        </div>
        <div class="kpi-row" style="grid-template-columns:repeat(5,minmax(0,1fr));">
          <div class="kpi"><div class="lbl">Stage 1</div><div class="val" style="font-size:14px;">${t.s1_avg_ms ?? '—'}ms</div></div>
          <div class="kpi"><div class="lbl">Stage 2</div><div class="val" style="font-size:14px;">${t.s2_avg_ms ?? '—'}ms</div></div>
          <div class="kpi"><div class="lbl">Stage 2b</div><div class="val" style="font-size:14px;">${t.s2b_avg_ms ?? '—'}ms</div></div>
          <div class="kpi"><div class="lbl">S3 (OK)</div><div class="val c-ok" style="font-size:14px;">${t.s3_ok_avg_s ?? '—'}s</div></div>
          <div class="kpi"><div class="lbl">S3 (Fail)</div><div class="val c-err" style="font-size:14px;">${t.s3_fail_avg_s ?? '—'}s</div></div>
        </div>
        <div class="sec-title">Phân loại lỗi (gồm cả lịch sử trước fix)</div>
        <table><thead><tr><th>Loại lỗi</th><th>Số lần</th><th>Tỉ trọng</th></tr></thead><tbody>${errRows || '<tr><td colspan="3" class="c-muted">Không có lỗi</td></tr>'}</tbody></table>
        <div class="sec-title">driver.log</div>
        <pre class="mono" style="background:var(--bg);padding:8px 10px;border-radius:8px;border:1px solid var(--border);margin:0;overflow:auto;font-size:11.5px;color:var(--muted);">${esc((m.driver_log || []).join('\n') || '(trống)')}</pre>
      </div>`;
  }).join('');
}

async function refresh() {
  try {
    const res = await fetch('/api/status', { cache: 'no-store' });
    const data = await res.json();
    render(data);
  } catch (e) {
    console.error(e);
  }
}

function resetTimer() {
  if (timer) clearInterval(timer);
  if (document.getElementById('autoChk').checked) {
    timer = setInterval(refresh, Number(document.getElementById('intervalSel').value));
  }
}
document.getElementById('autoChk').addEventListener('change', resetTimer);
document.getElementById('intervalSel').addEventListener('change', resetTimer);
document.getElementById('refreshBtn').addEventListener('click', refresh);

refresh();
resetTimer();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/status":
            snap = collect_snapshot()
            payload = json.dumps(snap, ensure_ascii=False).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    threading.Thread(target=_load_gt_background, daemon=True, name="gt-load").start()
    threading.Thread(target=_scan_processes_loop, daemon=True, name="proc-scan").start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[v11 Dashboard] Listening at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
