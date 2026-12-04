"""Offline audit of saved OCR runs. Does not call APIs or change predictions."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_preds import load_gt, load_runs, score_records, split_cells, summarize
from src.metrics import equivalence_key
from src.postprocess import postprocess


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "docs/analysis/2026-10-15"
    out.mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    labels = {sid: (ROOT / "data/baigiai/labels/test" / (sid + ".txt")).read_text(encoding="utf-8") for sid in gt}
    pricing = yaml.safe_load((ROOT / "config_baigiai_v4.yaml").read_text(encoding="utf-8"))["pricing"]
    specs = {}
    for version, folder in [("v1", "results_baigiai"), ("v2", "results_baigiai_v2"), ("v4", "results_baigiai_v4")]:
        for p in sorted((ROOT / folder / "raw").glob("*+tiling_predictions.jsonl")):
            specs[version + "/" + p.name.split("+", 1)[0]] = p
    for p in sorted((ROOT / "results_exp").glob("*/predictions.jsonl")):
        specs["exp/" + p.parent.name] = p
    for p in sorted((ROOT / "results_exp").glob("ens_*.jsonl")):
        specs["exp/" + p.stem] = p
    runs = load_runs([f"{k}={v}" for k, v in specs.items()])
    inventory = []
    for k, rs in runs.items():
        raw = [json.loads(s) for s in specs[k].read_text(encoding="utf-8").splitlines() if s.strip()]
        inventory.append({"run": k, "records": len(raw), "unique": len(rs),
                          "success": sum(not r.get("error") for r in rs.values()),
                          "errors": dict(collections.Counter(str(r.get("error"))[:180] for r in rs.values() if r.get("error"))),
                          "unknown_ids": len(set(rs) - set(gt))})
    outputs = []
    def evaluate(group, names, ids=None, pp=True):
        common = set.intersection(*[{s for s, r in runs[n].items() if not r.get("error") and s in gt} for n in names])
        if ids is not None:
            common &= ids
        for name in names:
            rs = [dict(runs[name][s]) for s in sorted(common)]
            if not rs:
                continue
            label_changes = sum(r["ground_truth"] != labels[r["sample_id"]] for r in rs)
            eq_label_changes = sum(equivalence_key(r["ground_truth"]) != equivalence_key(labels[r["sample_id"]]) for r in rs)
            for r in rs:
                r["ground_truth"] = labels[r["sample_id"]]
                if pp:
                    r["prediction"] = postprocess(r.get("prediction") or "", "phieu_" + gt[r["sample_id"]]["loai_phieu"])
            rows = pd.DataFrame(score_records(rs, gt))
            model = rs[0].get("model_name", "").split("+")[0]
            stats = summarize(rows, rs, pricing, model)
            stats.update(group=group, run=name, postprocess=pp)
            stats["labels_updated_to_current"] = label_changes
            stats["labels_changed_after_equivalence"] = eq_label_changes
            outputs.append(stats)
            if group == "v4_common":
                clean = rows[(rows.kind == "matched") & ~rows.unsure.astype(bool)]
                ranked = clean.groupby("sample_id").agg(dist=("dist", "sum"), ref_len=("len", "sum")).sort_values("dist", ascending=False)
                ranked.to_csv(out / (name.replace("/", "_") + "_error_pages.csv"), encoding="utf-8-sig")
                print("TOP_ERRORS", name, ranked.head(8).to_dict(orient="index"))
        print("GROUP", group, "pages", len(common), "pp", pp)

    models = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemma-4-31b-it"]
    evaluate("v4_common", ["v4/" + m for m in models])
    for model in models[:2]:
        evaluate("versions_" + model, [v + "/" + model for v in ["v1", "v2", "v4"]])
    dev = set((ROOT / "data/baigiai/dev_ids.txt").read_text(encoding="utf-8").split())
    experiment_names = [n for n in runs if n.startswith("exp/") and not n.startswith("exp/ens_") and n != "exp/gemma31_retry_v1"]
    # Compare 3.5 ablations on one fixed set; other experiments separately to avoid shrinking it.
    evaluate("dev_35_ablation", [n for n in experiment_names if n.startswith("exp/35_")], dev)
    evaluate("dev_35_budget_vs_high_60", ["exp/35_crops_budget", "exp/35_crops_high"], dev)
    for n in runs:
        evaluate("available", [n], pp=True)
    for n in ["v4/" + m for m in models]:
        evaluate("v4_raw", [n], pp=False)
    # A conservative, offline-only counterfactual. Crop counts come from image
    # artifacts, never from labels. Exact repeated blocks only; raw stays intact.
    for n in ["v4/" + m for m in models]:
        patched = {}
        changes = []
        for sid, original in runs[n].items():
            r = dict(original)
            count = len(list((ROOT / "results_baigiai_v4/tiling/blocks" / sid).glob("b*.png")))
            cells, preamble = split_cells(r.get("prediction") or "")
            if count and not preamble and len(cells) == count * 2 and cells[:count] == cells[count:]:
                r["prediction"] = "\n".join(f"Câu {h}: {t}".rstrip() for h, t in cells[:count])
                changes.append(sid)
            patched[sid] = r
        synthetic = n + "_exact_repeat_removed"
        runs[synthetic] = patched
        evaluate("offline_repeat_ablation", [n, synthetic])
        print("EXACT_REPEATS", n, len(changes), changes)
    frame = pd.DataFrame(outputs)
    frame.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    (out / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    selected = ["group", "run", "ảnh", "CER-eq tổng (theo ô) %", "CER-eq nội dung sạch %", "ô thiếu", "ô thừa", "sai số câu (ô ghép được)", "độ trễ p50 s"]
    print(frame[selected].round(3).to_string(index=False))
    print("INVENTORY", json.dumps(inventory, ensure_ascii=False))


if __name__ == "__main__":
    main()
