"""Kiểm thử danh mục train/infer mới nhất của tất cả 14 mô hình và tính năng erase_grow."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from src.pipeline import MODEL_REGISTRY, cli, extract_region_signals, get_model_spec, list_models
from src.pipeline.registry import resolve_command

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_KEYS = {
    "cell_flags_v2",
    "dl_suite_v8",
    "strike_seg_v1",
    "strike_seg_v2",
    "gemma4_31b_qlora",
    "gemini_31_flash_lite",
    "gemini_35_flash_lite",
    "ocria_1",
    "qwen3_vl_8b",
    "lightonocr_3_1b",
    "lightonocr_3_1b_hr",
    "qwen35_0.8b",
    "minicpm_ocr_1.0",
    "oxr_1.0",
}


def test_registry_contains_all_14_models_and_valid_paths():
    assert set(MODEL_REGISTRY) == EXPECTED_KEYS
    for key, spec in MODEL_REGISTRY.items():
        assert spec.status in {"completed", "zeroshot_only", "experimental"}, f"{key}: invalid status {spec.status}"
        for nb in spec.notebooks:
            assert (ROOT / nb).is_file(), f"{key}: thiếu notebook {nb}"
        for cmd in (spec.prep_cmd, spec.train_cmd, spec.infer_cmd, spec.alt_infer_cmd, spec.eval_cmd):
            for arg in cmd:
                if arg.endswith(".py") or arg.endswith(".yaml"):
                    assert (ROOT / arg).is_file(), f"{key}: thiếu tệp {arg}"


def test_resolve_command_and_list_models():
    spec = get_model_spec("strike_seg_v2")
    resolved = resolve_command(spec.train_cmd, extra_args=["--epochs", "6"])
    assert resolved[0] == sys.executable
    assert resolved[-2:] == ["--epochs", "6"]
    assert len(list_models(family="vlm_cell_bench", root=ROOT)) == 7


def test_extract_region_signals_erase_grow_no_mutation():
    im = Image.new("RGB", (800, 180), (250, 250, 250))
    d = ImageDraw.Draw(im)
    for x in range(100, 500, 25):
        d.line((x, 55, x + 6, 115), fill=(25, 25, 95), width=3)
    d.line((90, 85, 510, 87), fill=(25, 25, 95), width=5)

    out, sig = extract_region_signals(im, strike_mode="erase", erase_grow=True)
    assert out.size == im.size and out is not im
    assert "strike_boxes" in sig


def test_cli_models_train_and_infer_model_dry_runs(capsys):
    assert cli.main(["models"]) == 0
    all_models = json.loads(capsys.readouterr().out)
    assert len(all_models) == 14

    assert cli.main(["models", "--family", "strike_unet"]) == 0
    unets = json.loads(capsys.readouterr().out)
    assert {m["key"] for m in unets} == {"strike_seg_v1", "strike_seg_v2"}

    assert cli.main(["train", "strike_seg_v2", "--dry-run"]) == 0
    tr_v2 = json.loads(capsys.readouterr().out)
    assert "models/strike_seg_unet_r18_v2.pt" in tr_v2["train_cmd"]

    assert cli.main(["train", "gemma4_31b_qlora", "--dry-run"]) == 0
    tr_gemma = json.loads(capsys.readouterr().out)
    assert "notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb" in tr_gemma["notebooks"]

    assert cli.main(["infer-model", "lightonocr_3_1b_hr", "--dry-run"]) == 0
    inf_hr = json.loads(capsys.readouterr().out)
    assert "lightonocr_3_1b_hr" in inf_hr["resolved_cmd"]

    assert cli.main(["infer-model", "ocria_1", "--dry-run"]) == 0
    inf_ocria = json.loads(capsys.readouterr().out)
    assert "ocria_1" in inf_ocria["resolved_cmd"]

    assert cli.main(["infer-model", "ocria_1", "--alt", "--dry-run"]) == 0
    inf_ocria_alt = json.loads(capsys.readouterr().out)
    assert inf_ocria_alt["mode"] == "alt" and "scripts/run_pipeline_v8.py" in inf_ocria_alt["resolved_cmd"]

    assert cli.main(["infer-model", "gemma4_31b_qlora", "--dry-run"]) == 0
    inf_gemma = json.loads(capsys.readouterr().out)
    assert "configs_1026/gemma-4-31b-it-v9-ctx.yaml" in inf_gemma["resolved_cmd"]
