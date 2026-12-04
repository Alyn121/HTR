"""Chạy 4 model v6 song song trên bộ 1453 trang, tự chạy lại các trang lỗi cho tới khi đủ.

python -X utf8 scripts/run_1026_all.py [--only <model> ...] [--max-passes 40]
Mỗi model ghi vào results_1026_run1453/<model>/ (resume được: trang OK được bỏ qua) và log <model>.log cạnh đó.
Lượt không thêm được trang nào thì nghỉ STALL_SLEEP giây (thường do 429/500 từ server) rồi thử lại.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "baigiai_2026_10_26_run1453"
OUT_ROOT = ROOT / "results_1026_run1453"
CFG = "results_v6_dev/_configs/"
RUNS = [  # (tên, config, workers) — cùng config với results_v6_full; Gemma hay lỗi 500 nên ít worker hơn
    ("gemini-3.1-flash-lite", CFG + "t-minimal_temp-0.0_res-medium.yaml", 8),
    ("gemini-3.5-flash-lite", CFG + "full-gemini-3.5-flash-lite.yaml", 8),
    ("gemma-4-31b-it", CFG + "full-gemma-4-31b-it-t300.yaml", 2),
    ("gemma-4-26b-a4b-it", CFG + "full-gemma-4-26b-a4b-it.yaml", 3),
]
STALL_SLEEP, PAUSE = 600, 20


def expected_pages() -> int:
    with open(DATA / "metadata.csv", encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def success(out: Path) -> int:
    try:
        return json.loads((out / "completion.json").read_text(encoding="utf-8"))["success"]
    except (OSError, ValueError, KeyError):
        return -1


def drive(name, cfg, workers, expected, max_passes, out_root=None, extra=()):
    out_root = out_root or OUT_ROOT
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    log = out_root / f"{name}.log"
    prev = -1
    for n in range(1, max_passes + 1):
        with open(log, "a", encoding="utf-8") as stream:
            stream.write(f"== lượt {n} bắt đầu {time.strftime('%H:%M:%S')}\n")
            stream.flush()
            subprocess.run([sys.executable, "-X", "utf8", "scripts/run_pipeline_1026.py", "--config", cfg,
                            "--out", str(out.relative_to(ROOT)), "--workers", str(workers), *extra],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        got = success(out)
        with open(log, "a", encoding="utf-8") as stream:
            stream.write(f"== lượt {n} xong {time.strftime('%H:%M:%S')}: {got}/{expected}\n")
        if got >= expected:
            return
        time.sleep(STALL_SLEEP if got <= prev else PAUSE)
        prev = got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", help="chỉ chạy các model này")
    ap.add_argument("--max-passes", type=int, default=40)
    ap.add_argument("--workers", type=int, help="ghi đè số luồng của mọi model được chọn")
    ap.add_argument("--variant", help="vd v7: dùng configs_1026/<model>-<variant>.yaml, ghi results_1026_<variant>/, "
                                      "bật --output-fixes của wrapper")
    a = ap.parse_args()
    if not (DATA / "metadata.csv").exists():
        subprocess.run([sys.executable, "-X", "utf8", "scripts/build_run1453_dataset.py"], cwd=ROOT, check=True)
    runs = [(n, c, a.workers or w) for n, c, w in RUNS if not a.only or n in a.only]
    if not runs:
        raise SystemExit(f"Không có model nào khớp: {a.only}")
    out_root, extra = OUT_ROOT, ()
    if a.variant:
        runs = [(n, f"configs_1026/{n}-{a.variant}.yaml", w) for n, _c, w in runs]
        missing = [c for _n, c, _w in runs if not (ROOT / c).exists()]
        if missing:
            raise SystemExit(f"Thiếu config: {missing}")
        out_root, extra = ROOT / f"results_1026_{a.variant}", ("--output-fixes",)
    expected = expected_pages()
    out_root.mkdir(exist_ok=True)
    threads = [threading.Thread(target=drive, args=(*r, expected, a.max_passes, out_root, extra), name=r[0]) for r in runs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
