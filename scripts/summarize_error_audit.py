"""Turn exhaustive audit tables into slices, a review queue and a readable report."""
from __future__ import annotations

import difflib
import html
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_audit_20261015"
    cells = pd.read_csv(out / "cells.csv", keep_default_na=False)
    for c in [x for x in cells if x.startswith("edit_")] + ["dist", "len"]:
        cells[c] = pd.to_numeric(cells[c], errors="coerce").fillna(0)
    cells["table_serialization_review"] = cells["gt"].str.contains(r"\\begin\{(?:array|[bp]?matrix)\}", regex=True) & cells.pred.str.contains(r"\||\n", regex=True) & (cells.dist > 0)
    cells["w_omega_review"] = cells["gt"].str.contains("w", regex=False) & cells.pred.str.contains(r"\omega", regex=False) & (cells.dist > 0)
    cells["math_context"] = cells["flags"].str.contains("contains_math")
    cells["crossout_context"] = cells["flags"].str.contains("crossout_present_in_label")
    cells["label_uncertain"] = cells["flags"].str.contains("uncertain_label")
    cells.to_csv(out / "cells_classified.csv", index=False, encoding="utf-8-sig")
    # Slices describe correlations, never inferred causal explanations.
    slices = []
    for name, run in cells.groupby("run"):
        matched = run[run.kind == "matched"]
        for dimension in ["phieu", "math_context", "crossout_context", "label_uncertain"]:
            for value, group in matched.groupby(dimension):
                slices.append({"run": name, "dimension": dimension, "value": value,
                               "matched_cells": len(group), "error_cells": int((group.dist > 0).sum()),
                               "edit_chars": int(group.dist.sum()), "ref_chars": int(group.len.sum()),
                               "cer_pct": float(group.dist.sum() / max(group.len.sum(), 1) * 100)})
        clean = matched[~matched.label_uncertain]
        for dimension in ["math_context", "crossout_context"]:
            for value, group in clean.groupby(dimension):
                slices.append({"run": name, "dimension": "clean_" + dimension, "value": value,
                               "matched_cells": len(group), "error_cells": int((group.dist > 0).sum()),
                               "edit_chars": int(group.dist.sum()), "ref_chars": int(group.len.sum()),
                               "cer_pct": float(group.dist.sum() / max(group.len.sum(), 1) * 100)})
    pd.DataFrame(slices).to_csv(out / "slices.csv", index=False, encoding="utf-8-sig")
    primary = cells[(cells.run == "results_baigiai/raw/gemini-3.1-flash-lite+tiling_predictions.jsonl")]
    # Review every erroneous baseline cell, ranked by edit contribution. Ambiguous
    # labels remain visible so review does not cherry-pick clean annotations.
    queue = primary[(primary.dist > 0) | (~primary.kind.isin(["matched"]))].copy()
    queue = queue.sort_values(["label_uncertain", "dist"], ascending=[True, False])
    queue["visual_review_status"] = "pending"
    queue.to_csv(out / "review_queue.csv", index=False, encoding="utf-8-sig")
    classified = []
    for name, run in cells.groupby("run"):
        for field in ["table_serialization_review", "w_omega_review"]:
            classified.append({"run": name, "category": field, "cells": int(run[field].sum())})
        clean = run[(run.kind == "matched") & (~run.label_uncertain)]
        for field in [x for x in clean if x.startswith("edit_")]:
            classified.append({"run": name, "category": field + "_clean_characters", "cells": int(clean[field].sum())})
    pd.DataFrame(classified).to_csv(out / "extended_categories.csv", index=False, encoding="utf-8-sig")
    # Add exact error details to each image's existing comparison page.
    by_sid = {s: d for s, d in cells.groupby("sample_id")}
    for sid, group in by_sid.items():
        p = out / "pages" / f"{sid}.html"
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        text = text.split('<!-- CELL AUDIT -->')[0]
        additions = ['<!-- CELL AUDIT --><h2>Chi tiết từng ô theo run</h2><p>Gạch xóa và công thức là thuộc tính nhãn. Các cờ review là tín hiệu cần xem ảnh.</p>']
        for name, run in group.groupby("run"):
            bad = run[(run.dist > 0) | (run.kind != "matched") | run["flags"].str.contains("wrong_question_number")]
            if bad.empty:
                continue
            additions.append(f'<details><summary>{html.escape(name)}: {len(bad)} ô cần xem</summary><table><tr><th>Ô</th><th>Nhãn</th><th>Dự đoán</th><th>Phân loại</th><th>Edit</th></tr>')
            for r in bad.to_dict("records"):
                additions.append(f'<tr><td>{html.escape(str(r["gt_head"] or r["pred_head"]))}</td><td><pre>{html.escape(r["gt"])}</pre></td><td><pre>{html.escape(r["pred"])}</pre></td><td>{html.escape(r["flags"])}</td><td>{int(r["dist"])}</td></tr>')
            additions.append('</table></details>')
        p.write_text(text + ''.join(additions), encoding="utf-8")
    report = {"image_pages": len(by_sid), "all_cell_run_rows": len(cells), "baseline_review_cells": len(queue),
              "baseline_certain_review_cells": int((~queue.label_uncertain).sum()),
              "baseline_clean_edit_categories": {k: int(v) for k, v in primary[(primary.kind == "matched") & (~primary.label_uncertain)][[c for c in primary if c.startswith("edit_")]].sum().items()},
              "baseline_table_serialization_review": int(primary.table_serialization_review.sum()),
              "baseline_w_omega_review": int(primary.w_omega_review.sum())}
    (out / "classification_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
