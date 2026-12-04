"""Snapshot a 3.1 -> 3.5 availability fallback, without reference selection.

Original model runs remain unchanged. A complete mixed run is not reported as
a complete single-model run. All incurred source attempts are accounted for.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_runs


def select_available(primary, fallback):
    if primary is not None and not primary.get("error"):
        return primary, "primary_31"
    if fallback is not None and not fallback.get("error"):
        return fallback, "fallback_35"
    return None, "no_successful_source"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_baigiai_v5_cascade"
    out.mkdir(exist_ok=True)
    folders = {"primary": ROOT / "results_baigiai_v5_full", "fallback": ROOT / "results_baigiai_v5_fallback_35"}
    manifests = {name: json.loads((folder / "manifest.json").read_text(encoding="utf-8")) for name, folder in folders.items()}
    for field in ["sources", "images_sha256", "labels_sha256", "metadata_sha256"]:
        if manifests["primary"][field] != manifests["fallback"][field]:
            raise ValueError(f"Incompatible run manifests: {field}")
    provenance, history = {}, []
    for name, folder in folders.items():
        payload = (folder / "predictions.jsonl").read_bytes()
        if payload and not payload.endswith(b"\n"):
            payload = payload[:payload.rfind(b"\n") + 1]
        snapshot = out / f"input_{name}.jsonl"
        snapshot.write_bytes(payload)
        provenance[name] = {"source": str(folder.relative_to(ROOT)), "sha256": hashlib.sha256(payload).hexdigest(),
                            "manifest_sha256": hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()}
        history.extend(json.loads(line) for line in payload.decode("utf-8").splitlines())
    runs = load_runs([f"{name}={out / f'input_{name}.jsonl'}" for name in folders])
    records = []
    for sid in sorted(manifests["primary"]["images_sha256"]):
        record, strategy = select_available(runs["primary"].get(sid), runs["fallback"].get(sid))
        if record is None:
            records.append({"sample_id": sid, "prediction": "", "error": "no_successful_source", "selection": strategy})
        else:
            records.append({**record, "selection": strategy, "variant": "v5_availability_cascade"})
    (out / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    receipts = [a for r in history for a in r.get("attempt_receipts", [])]
    summary = {"expected": len(records), "success": sum(not r.get("error") for r in records),
               "failed": sum(bool(r.get("error")) for r in records),
               "selection_counts": dict(Counter(r["selection"] for r in records)),
               "model_counts": dict(Counter(r["model_name"] for r in records if not r.get("error"))),
               "source_provenance": provenance,
               "selection_policy": "Prefer successful 3.1; use successful 3.5 only when 3.1 is unavailable. Never use reference text or evaluation scores to select.",
               "accounting": {"source_page_attempt_records": len(history), "source_request_attempts": len(receipts),
                              "known_prompt_tokens": sum(a.get("prompt_tokens", 0) for a in receipts),
                              "known_output_tokens": sum(a.get("output_tokens", 0) for a in receipts),
                              "attempts_without_usage": sum("prompt_tokens" not in a for a in receipts),
                              "note": "Includes duplicate image calls across models and failed calls in both source snapshots. Cascade evaluator receipts alone cover selected records only; use these source totals for known incurred usage. Not a bill."},
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "completion.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ["source_provenance", "accounting"]}, ensure_ascii=False, indent=2))
    return 0 if summary["success"] == len(records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
