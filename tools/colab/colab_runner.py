"""Tiện ích cho notebooks/01_zero_shot_baseline/gemma31b_zeroshot_vllm.ipynb: log từng bước, khôi phục checkpoint, đẩy lên Drive định kỳ.

- stage(name): ghi [START]/[OK]/[FAIL] kèm thời gian và traceback vào pipeline.log, để biết pipeline hỏng ở bước nào.
- copy_tree(src, dst): chép file mới/đổi (theo kích thước + mtime), bỏ qua tiles/ và blocks/ (ảnh cắt, sinh lại được).
- Syncer: luồng nền, cứ `interval` giây chép thư mục kết quả local lên Drive và ghi status.json.
- status(run_dir): số trang OK/lỗi, lỗi theo loại, vài trang lỗi (đọc predictions.jsonl như runner:
  bản OK cuối cùng của mỗi trang thắng).
"""
from __future__ import annotations

import collections
import contextlib
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
from pathlib import Path

SKIP_DIRS = {"tiles", "blocks", "pages", "blocks_prep", "__pycache__"}   # pages/, blocks_prep/: trang làm thẳng (đợt 1)
_LOG: Path | None = None


def setup(log_dir) -> Path:
    global _LOG
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    _LOG = Path(log_dir) / "pipeline.log"
    return _LOG


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if _LOG:
        with _LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


@contextlib.contextmanager
def stage(name: str):
    log(f"[START] {name}")
    t = time.time()
    try:
        yield
    except BaseException as exc:
        log(f"[FAIL] {name} sau {time.time() - t:.0f}s: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise
    log(f"[OK] {name} ({time.time() - t:.0f}s)")


def copy_tree(src, dst) -> int:
    """Chép src → dst, chỉ file chưa có hoặc khác kích thước/mtime. Trả số file đã chép."""
    src, dst, n, bad = Path(src), Path(dst), 0, 0
    if not src.exists():
        return 0
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if not p.is_file() or SKIP_DIRS & set(rel.parts):
            continue
        q = dst / rel
        try:
            st = p.stat()
            if q.exists() and q.stat().st_size == st.st_size and int(q.stat().st_mtime) >= int(st.st_mtime):
                continue
            q.parent.mkdir(parents=True, exist_ok=True)
            # copyfile, KHÔNG copy2: đặt lại mtime (utime) trên FUSE của Drive cho file vừa ghi hay báo FileNotFoundError.
            # mtime đích = lúc chép (>= nguồn) nên lần sau vẫn bỏ qua đúng.
            shutil.copyfile(p, q)
            n += 1
        except OSError:                      # Drive chậm / chưa thấy file: lần đồng bộ sau thử lại, không hỏng cả lượt
            bad += 1
    if bad:
        log(f"[SYNC] {bad} file chưa chép được (Drive chậm), lần sau thử lại")
    return n


def restore(remote, local) -> int:
    """Khôi phục lượt chạy dở: chép thư mục kết quả trên Drive, rồi lấy thêm từ bản dự phòng <cha>/<tên>.sync.zip
    (Syncer ghi khi Drive không hiện thư mục đích). File trong zip chỉ được lấy khi bản local chưa có hoặc NHỎ HƠN:
    các jsonl kết quả chỉ ghi nối thêm, nên bản lớn hơn là bản mới hơn. Trả số file đã khôi phục."""
    import zipfile
    remote, local = Path(remote), Path(local)
    n = copy_tree(remote, local)
    # bản mới nhất trước, rồi bản trước đó (giữ lại phòng khi bản mới bị ngắt lúc đang ghi lên Drive)
    for z in (remote.parent / f"{remote.name}.sync.zip", remote.parent / f"{remote.name}.sync.prev.zip"):
        if not z.is_file():
            continue
        m = 0
        try:
            with zipfile.ZipFile(z) as f:
                for info in f.infolist():
                    rel = Path(info.filename)
                    if info.is_dir() or rel.is_absolute() or ".." in rel.parts:
                        continue
                    q = local / rel
                    if q.exists() and q.stat().st_size >= info.file_size:
                        continue
                    q.parent.mkdir(parents=True, exist_ok=True)
                    with f.open(info) as a, open(q, "wb") as b:
                        shutil.copyfileobj(a, b)
                    m += 1
        except (zipfile.BadZipFile, OSError) as exc:
            log(f"[RESTORE] bỏ qua {z.name} (hỏng: {type(exc).__name__}), thử bản khác")
            continue
        log(f"[RESTORE] {m} file từ bản dự phòng {z.name}")
        n += m
    log(f"[RESTORE] tổng {n} file → {local}")
    return n


def status(run_dir) -> dict:
    run_dir = Path(run_dir)
    latest = {}
    pred = run_dir / "predictions.jsonl"
    if pred.exists():
        for line in pred.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:  # dòng đang ghi dở
                continue
            if not r.get("error") or r["sample_id"] not in latest:
                latest[r["sample_id"]] = r
    failed = {s: r for s, r in latest.items() if r.get("error")}
    return {"run": run_dir.name, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "pages": len(latest),
            "ok": len(latest) - len(failed), "failed": len(failed),
            "errors": dict(collections.Counter(str(r["error"]) for r in failed.values()).most_common()),
            "failed_examples": sorted(failed)[:10]}


class Syncer(threading.Thread):
    """Đẩy `local` lên `remote` mỗi `interval` giây; ghi status.json cho từng run có predictions.jsonl."""

    def __init__(self, local, remote, interval: float = 600):
        super().__init__(daemon=True)
        self.local, self.remote, self.interval = Path(local), Path(remote), interval
        self._stop, self._lock = threading.Event(), threading.Lock()
        self.remote.mkdir(parents=True, exist_ok=True)  # tạo thư mục gốc trên Drive MỘT lần

    def sync_now(self) -> int:
        if not self.remote.is_dir():
            with contextlib.suppress(OSError):
                os.listdir(self.remote.parent)          # liệt kê thư mục cha: buộc FUSE của Drive làm mới cache
        if not self.remote.is_dir():
            # Drive (qua shortcut-targets-by-id) có lúc KHÔNG BAO GIỜ hiện thư mục vừa tạo trong phiên (dù trên web đã có);
            # mkdir lại thì Drive tạo thêm thư mục TRÙNG TÊN (lượt 14/11 đẻ ~45 bản r16a32_v8tag). Thư mục cha thì luôn
            # thấy: ghi đè một file zip các file kết quả nhỏ (bỏ ảnh) vào đó để không mất kết quả nếu runtime bị ngắt.
            log(f"[SYNC-SKIP] Drive chưa thấy {self.remote}; không tạo lại để tránh thư mục trùng tên")
            return self._zip_to_parent()
        with self._lock:
            for pred in self.local.rglob("predictions.jsonl"):
                if not SKIP_DIRS & set(pred.relative_to(self.local).parts):
                    st = status(pred.parent)
                    (pred.parent / "status.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
            n = copy_tree(self.local, self.remote)
        log(f"[SYNC] {n} file → {self.remote}")
        return n

    def _zip_to_parent(self) -> int:
        """Dự phòng: <thư mục cha>/<tên>.sync.zip chứa mọi file trừ SKIP_DIRS và inputs/ (ảnh, sinh lại/lưu cục bộ)."""
        import zipfile
        if not self.remote.parent.is_dir():
            return 0
        dst = self.remote.parent / f"{self.remote.name}.sync.zip"
        tmp = Path("/tmp") / dst.name
        n = 0
        with self._lock, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in self.local.rglob("*"):
                rel = p.relative_to(self.local)
                if p.is_file() and not (SKIP_DIRS | {"inputs"}) & set(rel.parts):
                    z.write(p, rel.as_posix()); n += 1
        # Ghi ra .part rồi mới đổi tên: bị ngắt giữa chừng thì chỉ hỏng file .part; bản cũ được giữ thành .sync.prev.zip
        part, prev = dst.with_name(dst.name + ".part"), dst.with_name(f"{self.remote.name}.sync.prev.zip")
        shutil.copyfile(tmp, part)
        try:
            if dst.exists():
                os.replace(dst, prev)
            os.replace(part, dst)
        except OSError:                                   # FUSE không đổi tên được: ghi thẳng (bản .prev vẫn còn)
            shutil.copyfile(tmp, dst)
        log(f"[SYNC-ZIP] {n} file → {dst} (thư mục đích chưa hiện trên Drive)")
        return n

    def run(self):
        while not self._stop.wait(self.interval):
            try:
                self.sync_now()
            except Exception as exc:  # mất kết nối Drive: ghi lại, lần sau thử tiếp
                log(f"[SYNC-FAIL] {type(exc).__name__}: {exc}")

    def stop(self):
        self._stop.set()


class VllmMonitor(threading.Thread):
    """Mỗi `interval` giây đọc /metrics của vLLM + nvidia-smi → một dòng vào log_dir/vllm_metrics.csv
    (t, % KV cache, request đang chạy, đang chờ, % GPU). summary(since) cho biết nghẽn ở đâu: KV cache còn trống và không
    request nào chờ = phía gửi chưa đủ song song (tăng NUM_WORKERS / MAX_NUM_BAT_TOKENS); KV gần đầy hoặc có request
    chờ = vLLM đã kín."""
    METRICS = {"kv": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
               "running": ("vllm:num_requests_running",), "waiting": ("vllm:num_requests_waiting",)}

    def __init__(self, log_dir, url: str = "http://localhost:8000/metrics", interval: int = 60):
        super().__init__(daemon=True)
        self.csv, self.url, self.interval = Path(log_dir) / "vllm_metrics.csv", url, interval
        self.rows: list[dict] = []
        self._stop = threading.Event()
        if not self.csv.exists():
            self.csv.parent.mkdir(parents=True, exist_ok=True)
            self.csv.write_text("t,kv_pct,running,waiting,gpu_pct\n", encoding="utf-8")

    def sample(self) -> dict:
        import re
        import urllib.request
        txt = urllib.request.urlopen(self.url, timeout=5).read().decode("utf-8", "replace")
        row = {"t": time.time()}
        for key, names in self.METRICS.items():
            row[key] = None
            for name in names:
                vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:{{[^}}]*}})?\s+([0-9.eE+-]+)$", txt, re.M)]
                if vals:
                    row[key] = sum(vals)
                    break
        if row["kv"] is not None and row["kv"] <= 1.0:
            row["kv"] *= 100.0                       # vLLM báo 0..1
        try:
            row["gpu"] = float(subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True).split()[0])
        except Exception:
            row["gpu"] = None
        self.rows.append(row)
        with self.csv.open("a", encoding="utf-8") as f:
            f.write(",".join("" if row[k] is None else f"{row[k]:.1f}" for k in ("t", "kv", "running", "waiting", "gpu")) + "\n")
        return row

    def run(self):
        while not self._stop.wait(self.interval):
            try:
                self.sample()
            except Exception as exc:                 # vLLM đang khởi động lại / mất kết nối: bỏ mẫu này
                log(f"[VLLM-METRICS-FAIL] {type(exc).__name__}: {exc}")

    def stop(self):
        self._stop.set()

    def summary(self, since: float = 0.0) -> dict:
        rs = [r for r in self.rows if r["t"] >= since]
        mean = lambda k: (sum(r[k] for r in rs if r[k] is not None) / max(1, sum(r[k] is not None for r in rs)))  # noqa: E731
        peak = lambda k: max((r[k] for r in rs if r[k] is not None), default=0.0)  # noqa: E731
        s = {"mau": len(rs), "kv_tb": round(mean("kv"), 1), "kv_max": round(peak("kv"), 1),
             "dang_chay_tb": round(mean("running"), 1), "dang_cho_tb": round(mean("waiting"), 1), "gpu_tb": round(mean("gpu"), 1)}
        if not rs:
            s["goi_y"] = "chưa có mẫu (lượt quá ngắn hoặc chưa start)"
        elif s["dang_cho_tb"] < 0.5 and s["kv_max"] < 60:
            s["goi_y"] = "vLLM còn dư: tăng NUM_WORKERS (vd 48) và MAX_NUM_BAT_TOKENS (vd 32768) để chạy nhanh hơn"
        elif s["dang_cho_tb"] >= 1 or s["kv_max"] >= 90:
            s["goi_y"] = "vLLM đã kín (KV gần đầy / có request chờ): giữ nguyên, tăng song song không nhanh hơn"
        else:
            s["goi_y"] = "tải vừa: có thể tăng nhẹ NUM_WORKERS"
        log(f"[VLLM] {s}")
        return s


def run_logged(cmd: list[str], log_file, cwd=None, tail: int = 25) -> int:
    """Chạy lệnh, ghi toàn bộ stdout/stderr vào log_file (nối thêm), in `tail` dòng cuối. Trả mã thoát."""
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} $ {' '.join(cmd)}\n")
        f.flush()
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}  # log tiếng Việt, ghi ngay không đệm
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(lines[-tail:]))
    log(f"lệnh thoát mã {code}: {' '.join(cmd[:4])} … (log: {log_file})")
    return code
