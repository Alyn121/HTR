"""Score all audited cell runs with a versioned TeX-boundary diagnostic."""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metric_checks import equivalence_key_tex_boundary


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "results_audit_20261015"
    frames = [pd.read_csv(out / "cells.csv", keep_default_na=False)]
    fresh = ROOT / "results_baigiai_v5_full/cells.csv"
    if fresh.exists():
        d = pd.read_csv(fresh, keep_default_na=False)
        d["run"] = "fresh_v5_31_partial_or_full"
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["tex_boundary_dist"] = [Levenshtein.distance(equivalence_key_tex_boundary(a), equivalence_key_tex_boundary(b)) for a, b in zip(df["gt"], df.pred)]
    df["len"] = pd.to_numeric(df["len"], errors="coerce").fillna(0)
    df["dist"] = pd.to_numeric(df["dist"], errors="coerce").fillna(0)
    changed = df[df.tex_boundary_dist != df.dist]
    changed.to_csv(out / "metric_tex_boundary_cases.csv", index=False, encoding="utf-8-sig")
    summary = []
    for name, group in df.groupby("run"):
        clean = group[(group.kind == "matched") & ~group.unsure.astype(bool)]
        summary.append({"run": name, "clean_ref_chars": int(clean.len.sum()),
                        "legacy_clean_cer_pct": clean.dist.sum() / max(clean.len.sum(), 1) * 100,
                        "tex_boundary_clean_cer_pct": clean.tex_boundary_dist.sum() / max(clean.len.sum(), 1) * 100,
                        "changed_cells": int((group.dist != group.tex_boundary_dist).sum()),
                        "fully_explained_cells": int(((group.dist > 0) & (group.tex_boundary_dist == 0)).sum())})
    pd.DataFrame(summary).to_csv(out / "metric_tex_boundary_comparison.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
