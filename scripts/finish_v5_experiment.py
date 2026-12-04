"""Observe an existing full v5 run, retry failures, then evaluate/report.

Only use --wait-initial when a run is already writing this output directory.
Retries retain the original manifest and operate on unsuccessful IDs only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def status(folder):
    path = folder / "predictions.jsonl"
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # writer may be in the middle of its final append
            if not row.get("error") or row["sample_id"] not in latest:
                latest[row["sample_id"]] = row
    return {"recorded": len(latest), "success": sum(not r.get("error") for r in latest.values()),
            "failed": sum(bool(r.get("error")) for r in latest.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results_baigiai_v5_full")
    ap.add_argument("--config", default="config_baigiai_v5.yaml")
    ap.add_argument("--wait-initial", action="store_true")
    ap.add_argument("--retry-rounds", type=int, default=2)
    ap.add_argument("--max-wait-minutes", type=int, default=180)
    ap.add_argument("--first-workers", type=int, default=8)
    ap.add_argument("--retry-workers", type=int, default=4)
    args = ap.parse_args()
    if min(args.first_workers, args.retry_workers) < 1:
        raise ValueError("Worker counts must be positive")
    folder = ROOT / args.run
    # Refuse to operate without the frozen input manifest.
    if not (folder / "manifest.json").exists():
        raise ValueError("No existing run manifest")
    lock = folder / "finalizer.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "started": time.time(), "args": vars(args)}, stream)
    summary = {"stages": [], "initial": status(folder), "finalizer_pid": os.getpid()}
    try:
        deadline = time.monotonic() + args.max_wait_minutes * 60
        if args.wait_initial:
            next_note = 0
            while not (folder / "completion.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Initial run did not write completion.json before deadline")
                if time.monotonic() >= next_note:
                    print("Initial pass:", status(folder), flush=True)
                    next_note = time.monotonic() + 60
                time.sleep(10)
        for round_index in range(args.retry_rounds):
            current = status(folder)
            if current["success"] == 721:
                break
            workers = args.first_workers if round_index == 0 else args.retry_workers
            print(f"Retry round {round_index + 1}, workers={workers}, status={current}", flush=True)
            # Allow the service's prior burst to subside, without unbounded loops.
            time.sleep(60)
            log_path = folder / f"retry_round_{round_index + 1}.log"
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/run_pipeline_v5.py"),
                                         "--config", args.config, "--out", args.run, "--workers", str(workers)],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                next_note = 0
                while proc.poll() is None:
                    if time.monotonic() >= next_note:
                        print(f"Retry {round_index + 1}:", status(folder), flush=True)
                        next_note = time.monotonic() + 60
                    time.sleep(10)
            summary["stages"].append({"round": round_index + 1, "workers": workers,
                                       "exit_code": proc.returncode, "status": status(folder)})
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
        for script, extra in [("evaluate_pipeline_v5.py", ["--run", args.run]),
                              ("check_metric_lexing.py", []), ("write_execution_report.py", [])]:
            result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *extra], cwd=ROOT, env=env)
            summary["stages"].append({"script": script, "exit_code": result.returncode})
            if result.returncode:
                raise RuntimeError(f"Evaluation step failed: {script}")
        summary["final"] = status(folder)
        summary["fully_successful"] = summary["final"]["success"] == 721
    except Exception as exc:
        summary["finalizer_error_type"] = type(exc).__name__
        summary["final"] = status(folder)
        raise
    finally:
        (folder / "finalization.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        lock.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["fully_successful"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
