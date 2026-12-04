import csv
import json
from pathlib import Path

import pytest
import yaml

from scripts import run_v6_grid as g
from scripts.evaluate_gt_v2 import load_frozen_gt
from scripts.revise_baigiai_gt import render

ROOT = Path(__file__).resolve().parents[1]
DEV_IDS = (ROOT / "data/baigiai/dev_ids.txt").read_text(encoding="utf-8").split()


@pytest.fixture(scope="module")
def gt():
    return load_frozen_gt(ROOT / "data/baigiai_gt_v2")


def test_grid_expansion_8_plus_control():
    rows = g.grid_configs()
    assert len(rows) == 9 and len({r[0] for r in rows}) == 9
    assert rows[-1][0] == "v5-control"
    grid = rows[:-1]
    assert {(t, tp, r) for _, t, tp, r in grid} == {
        (t, tp, r) for t in ("minimal", "high") for tp in (None, 0.0) for r in ("medium", "high")}
    assert "t-minimal_temp-def_res-high" in {r[0] for r in rows}
    assert "t-high_temp-0.0_res-medium" in {r[0] for r in rows}


def test_derived_yaml_overrides_and_keeps_v6_keys(tmp_path):
    base = yaml.safe_load(g.BASE_CONFIG.read_text(encoding="utf-8"))
    path = g.write_config("t-minimal_temp-def_res-high", "minimal", None, "high", tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert (cfg["model"], cfg["thinking_level"], cfg["temperature"], cfg["media_resolution"]) == (
        "gemini-3.1-flash-lite", "minimal", None, "high")
    assert cfg["use_task_context"] is True
    assert {k: v for k, v in cfg.items() if k not in ("thinking_level", "temperature", "media_resolution")} == \
           {k: v for k, v in base.items() if k not in ("thinking_level", "temperature", "media_resolution")}
    zero = yaml.safe_load(g.write_config("t-high_temp-0.0_res-medium", "high", 0.0, "medium", tmp_path).read_text(encoding="utf-8"))
    assert zero["temperature"] == 0.0
    control = g.write_config("v5-control", None, None, None, tmp_path)
    assert control.read_bytes() == g.CONTROL_CONFIG.read_bytes()


def _write_preds(path, pages, ids, edit=None):
    with path.open("w", encoding="utf-8") as f:
        for sid in ids:
            text = render(pages[sid])
            if edit and sid in edit:
                text = edit[sid](text, pages[sid])
            f.write(json.dumps({"sample_id": sid, "prediction": text, "prompt_tokens": 10, "output_tokens": 5}) + "\n")


def test_scoring_perfect_and_crossout_leak(gt, tmp_path):
    pages, manifest = gt
    # a page with a usable gach_xoa word that is absent from its own noi_dung
    def struck(page):
        for i, c in enumerate(page["cau"]):
            for w in c.get("gach_xoa") or []:
                nw = g.normalize_text(w)
                if nw and nw not in g.normalize_text(c["noi_dung"]):
                    return i, w
    pick = next((sid for sid in DEV_IDS if struck(pages[sid])), None)
    if pick is None:  # pick from the full set; scoring ignores which pages are "dev"
        pick = next(sid for sid in pages if struck(pages[sid]))
    other = next(s for s in DEV_IDS if s != pick)
    ids = [pick, other]
    pred = tmp_path / "predictions.jsonl"
    _write_preds(pred, pages, ids)
    row = g.score_run(pages, manifest, pred, ids)
    assert row["whole_page_cer"] == 0 and row["crossout_leak"] == 0
    assert row["failures"] == 0 and row["tokens"] == 30

    def insert(text, page):
        i, w = struck(page)
        head = f"Câu {page['cau'][i]['so_cau']}:"
        return text.replace(head, f"{head} {w}", 1)
    _write_preds(pred, pages, ids, edit={pick: insert})
    row = g.score_run(pages, manifest, pred, ids)
    assert row["crossout_leak"] == 1 and row["whole_page_cer"] > 0


def test_scoring_missing_and_error_are_failures(gt, tmp_path):
    pages, manifest = gt
    ids = DEV_IDS[:2]
    pred = tmp_path / "predictions.jsonl"
    pred.write_text(json.dumps({"sample_id": ids[0], "prediction": "", "error": "timeout"}) + "\n", encoding="utf-8")
    row = g.score_run(pages, manifest, pred, ids)
    assert row["failures"] == 2 and row["whole_page_cer"] == 100
    assert g.score_run(pages, manifest, tmp_path / "none.jsonl", ids)["failures"] == 2


def test_dry_run_writes_nine_configs_no_subprocess(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("subprocess launched")
    monkeypatch.setattr(g.subprocess, "run", boom)
    assert g.main(["--dry-run", "--out-root", str(tmp_path)]) == 0
    assert len(list((tmp_path / "_configs").glob("*.yaml"))) == 9
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 9 and all("run_pipeline_v5.py" in line and "--ids" in line for line in out)


def test_only_flag_and_csv(gt, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(g.subprocess, "run", lambda cmd, **k: calls.append(cmd) or type("R", (), {"returncode": 0})())
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(DEV_IDS[:1]), encoding="utf-8")
    pages, _ = gt
    out_root = tmp_path / "out"
    (out_root / "v5-control").mkdir(parents=True)
    _write_preds(out_root / "v5-control" / "predictions.jsonl", pages, DEV_IDS[:1])
    assert g.main(["--only", "v5-control", "--out-root", str(out_root), "--ids", str(ids_file)]) == 0
    assert len(calls) == 1 and "v5-control" in " ".join(calls[0])
    rows = list(csv.DictReader((out_root / "grid.csv").open(encoding="utf-8")))
    assert list(rows[0]) == g.COLUMNS and rows[0]["tag"] == "v5-control" and float(rows[0]["whole_page_cer"]) == 0
