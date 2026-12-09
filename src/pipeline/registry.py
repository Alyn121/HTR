"""Danh mục tập trung các bước Train, Eval và Infer mới nhất của từng mô hình trong Khóa luận."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelSpec:
    """Thông số huấn luyện, đánh giá và suy luận mới nhất của một mô hình."""

    key: str
    display_name: str
    family: str  # cpu_specialist | strike_unet | vlm_page | vlm_cell_bench | api_vlm
    base_id: str
    hardware: str
    status: str = "completed"  # completed | zeroshot_only | experimental
    prep_cmd: list[str] = field(default_factory=list)
    train_cmd: list[str] = field(default_factory=list)
    infer_cmd: list[str] = field(default_factory=list)
    alt_infer_cmd: list[str] = field(default_factory=list)
    eval_cmd: list[str] = field(default_factory=list)
    notebooks: list[str] = field(default_factory=list)
    checkpoint_paths: list[str] = field(default_factory=list)
    hyperparams: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self, root: Path = ROOT) -> dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "family": self.family,
            "base_id": self.base_id,
            "hardware": self.hardware,
            "status": self.status,
            "prep_cmd": list(self.prep_cmd),
            "train_cmd": list(self.train_cmd),
            "infer_cmd": list(self.infer_cmd),
            "alt_infer_cmd": list(self.alt_infer_cmd),
            "eval_cmd": list(self.eval_cmd),
            "notebooks": list(self.notebooks),
            "checkpoints_present": {p: (root / p).exists() for p in self.checkpoint_paths},
            "hyperparams": dict(self.hyperparams),
            "notes": self.notes,
        }


def _bench_cell_spec(
    key: str,
    display_name: str,
    base_id: str,
    hardware: str,
    lr: float,
    train_bs: int,
    notebooks: list[str],
    *,
    status: str = "completed",
    max_edge: int | None = None,
    eval_src: str = "v8_final_inputs",
    prep_out: str | None = None,
    prep_unet: str | None = None,
    prep_grow: bool = False,
    prep_splits: str = "dev,test",
    context_mode: str | None = None,
    engine: str = "hf",
    phase: str = "lora",
    alt_infer_cmd: list[str] | None = None,
    notes: str = "",
) -> ModelSpec:
    prep = ["python", "-X", "utf8", "scripts/export_v8_final_inputs.py", "--splits", prep_splits]
    if prep_out:
        prep.extend(["--out", prep_out])
    if prep_unet:
        prep.extend(["--unet", prep_unet])
    if prep_grow:
        prep.append("--grow")

    out_sub = f"{eval_src}_{context_mode}" if context_mode else phase
    infer = [
        "python", "-m", "tools.kaggle.bench_worker", "infer",
        "--model", key, "--phase", phase, "--eval-src", eval_src, "--engine", engine,
        "--splits", "dev,test", "--out", f"results_ocr_bench/{key}/{out_sub}",
    ]
    if phase == "lora":
        infer.extend(["--adapter", f"results_ocr_bench/{key}/ft/adapter"])
    if context_mode:
        infer.extend(["--context", "data/task_context_v1.yaml", "--context-mode", context_mode])

    hp: dict[str, Any] = {"lora_r": 16, "lora_alpha": 32, "lr": lr, "epochs": 2, "train_bs": train_bs}
    if max_edge is not None:
        hp["max_edge"] = max_edge

    return ModelSpec(
        key=key,
        display_name=display_name,
        family="vlm_cell_bench",
        base_id=base_id,
        hardware=hardware,
        status=status,
        prep_cmd=prep,
        train_cmd=[
            "python", "-m", "tools.kaggle.bench_worker", "train",
            "--model", key, "--out", f"results_ocr_bench/{key}/ft", "--epochs", "2", "--r", "16", "--alpha", "32",
        ],
        infer_cmd=infer,
        alt_infer_cmd=alt_infer_cmd or [],
        eval_cmd=["python", "-X", "utf8", "scripts/report_ocr_bench.py"],
        notebooks=notebooks,
        checkpoint_paths=[f"results_ocr_bench/{key}/ft/adapter"],
        hyperparams=hp,
        notes=notes,
    )


def _full_page_pipe_cmd(key: str) -> list[str]:
    return [
        "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
        "--config", "configs_1026/gemma-4-31b-it-v8.yaml",
        "--openai-base", "http://localhost:8000/v1",
        "--dataset", "run1453",
        "--strike-mode", "erase",
        "--out", f"results_1026_v8/v12_{key}_lora_pipeline",
    ]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "cell_flags_v2": ModelSpec(
        key="cell_flags_v2",
        display_name="Cell Flags v2 (LogReg 29 morph+CC + Length Linear)",
        family="cpu_specialist",
        base_id="numpy-logreg-29d",
        hardware="CPU",
        status="completed",
        train_cmd=["python", "-X", "utf8", "scripts/train_cell_flags_v2.py", "--model-out", "src/cell_flags_v2_model.json"],
        infer_cmd=["python", "-m", "src.pipeline.cli", "layout", "PATH_TO_IMAGE", "--strategy", "grid", "--signals"],
        checkpoint_paths=["src/cell_flags_v2_model.json"],
        hyperparams={"features": 29, "epochs": 3000, "lr": 0.1, "l2": 1e-3},
        notes="29 đặc trưng hình thái học + thành phần liên thông bị gạch cắt ngang.",
    ),
    "dl_suite_v8": ModelSpec(
        key="dl_suite_v8",
        display_name="v8 CPU DL Suite (4 mô hình: Strike/Blank/QBox ConvMLP + Length Ridge)",
        family="cpu_specialist",
        base_id="numpy-convmlp-suite",
        hardware="CPU",
        status="completed",
        train_cmd=["python", "-X", "utf8", "scripts/train_dl_models_v8.py", "--out-npz", "src/v8_dl_suite.npz"],
        infer_cmd=[
            "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
            "--config", "configs_1026/gemma-4-31b-it-v8.yaml", "--dataset", "run1453", "--out", "results_1026_v8/v8_run",
        ],
        eval_cmd=["python", "-X", "utf8", "scripts/build_v8_steps.py", "--sid", "lop14_bai01_0014"],
        checkpoint_paths=["src/v8_dl_suite.npz"],
        hyperparams={"cell_features": 65, "qbox_features": 88, "architectures": ["65->96->48->1", "65->48->24->1", "88->64->32->1", "ridge"]},
        notes="Chạy < 8ms/trang trên CPU; không phụ thuộc PyTorch.",
    ),
    "strike_seg_v1": ModelSpec(
        key="strike_seg_v1",
        display_name="U-Net ResNet18 Strike Segmenter v1",
        family="strike_unet",
        base_id="resnet18-unet",
        hardware="GPU (1x CUDA / CPU)",
        status="completed",
        prep_cmd=["python", "-X", "utf8", "scripts/strike_seg_prep.py"],
        train_cmd=[
            "python", "-X", "utf8", "scripts/strike_seg_train.py", "train",
            "--epochs", "12", "--ckpt", "models/strike_seg_unet_r18.pt",
        ],
        infer_cmd=[
            "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
            "--config", "configs_1026/gemma-4-31b-it-v8.yaml", "--openai-base", "http://localhost:8000/v1",
            "--dataset", "run1453", "--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18.pt",
            "--out", "results_1026_v8/v9_full_erase",
        ],
        eval_cmd=[
            "python", "-X", "utf8", "scripts/strike_seg_train.py", "eval",
            "--split", "test", "--ckpt", "models/strike_seg_unet_r18.pt",
        ],
        checkpoint_paths=["models/strike_seg_unet_r18.pt", "models/strike_seg_unet_r18.json"],
        hyperparams={"scale": 0.4, "input_hw": [352, 928], "epochs": 12, "steps_per_epoch": 800, "lr": 3e-4},
        notes="Bản U-Net đầu tiên dùng trong cấu hình cuối v9_full_erase_20261119.",
    ),
    "strike_seg_v2": ModelSpec(
        key="strike_seg_v2",
        display_name="U-Net ResNet18 Strike Segmenter v2 (nét mảnh 2px + mẫu âm gạch chân)",
        family="strike_unet",
        base_id="resnet18-unet",
        hardware="GPU (1x CUDA / CPU)",
        status="completed",
        prep_cmd=["python", "-X", "utf8", "scripts/strike_seg_prep.py"],
        train_cmd=[
            "python", "-X", "utf8", "scripts/strike_seg_train.py", "train",
            "--init", "models/strike_seg_unet_r18.pt", "--ckpt", "models/strike_seg_unet_r18_v2.pt",
        ],
        infer_cmd=[
            "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
            "--config", "configs_1026/gemma-4-31b-it-v9-ctx.yaml", "--openai-base", "http://localhost:8000/v1",
            "--dataset", "run1453", "--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18_v2.pt",
            "--erase-grow", "--out", "results_1026_v8/a100_all_v1",
        ],
        eval_cmd=["python", "-X", "utf8", "scripts/strike_policy_eval.py", "--ckpt", "models/strike_seg_unet_r18_v2.pt"],
        notebooks=["notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb"],
        checkpoint_paths=["models/strike_seg_unet_r18_v2.pt", "models/strike_seg_unet_r18_v2.json"],
        hyperparams={"init_from": "models/strike_seg_unet_r18.pt", "thin_stroke_px": "2..6", "lr": 3e-4},
        notes="Fine-tune tiếp từ v1, bổ sung nét gạch mảnh 2px và hỗ trợ --erase-grow.",
    ),
    "gemma4_31b_qlora": ModelSpec(
        key="gemma4_31b_qlora",
        display_name="Gemma-4-31B-IT (QLoRA + Pipeline v9-ctx U-Net v2)",
        family="vlm_page",
        base_id="google/gemma-4-31B-it",
        hardware="Colab A100 80GB (vLLM fp8)",
        status="completed",
        prep_cmd=["python", "-X", "utf8", "scripts/build_ft_dataset.py", "--out", "data/ft_v8"],
        infer_cmd=[
            "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
            "--config", "configs_1026/gemma-4-31b-it-v9-ctx.yaml", "--openai-base", "http://localhost:8000/v1",
            "--dataset", "run1453", "--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18_v2.pt",
            "--erase-grow", "--out", "results_1026_v8/a100_all_v1", "--workers", "64",
        ],
        alt_infer_cmd=[
            "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
            "--config", "configs_1026/gemma-4-31b-it-v8.yaml", "--openai-base", "http://localhost:8000/v1",
            "--dataset", "run1453", "--strike-mode", "erase", "--strike-ckpt", "models/strike_seg_unet_r18.pt",
            "--out", "results_1026_v8/v9_full_erase", "--workers", "64",
        ],
        eval_cmd=["python", "-X", "utf8", "scripts/thesis_final_numbers.py"],
        notebooks=[
            "notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb",
            "notebooks/03_pipeline_inference/pipeline_v8_full_20261114.ipynb",
            "notebooks/02_gemma_finetune/gemma31b_qlora_v8b_cells.ipynb",
            "notebooks/02_gemma_finetune/gemma31b_qlora_v8_cells.ipynb",
            "notebooks/02_gemma_finetune/gemma31b_lora_vision_only.ipynb",
            "notebooks/02_gemma_finetune/gemma31b_qlora_lang_r16a32.ipynb",
        ],
        hyperparams={"lora_r": 16, "lora_alpha": 32, "lr": 1e-4, "epochs": 2, "adapter_tag": "r16a32_lr1e-4_e2_lang"},
        notes="Drive 30/11 (unet2_grow + ctx_v2): dev 5,631%, test 8,971%. --alt: cấu hình chuẩn v9_full_erase (dev 7,23%, test 9,40%).",
    ),
    "gemini_31_flash_lite": ModelSpec(
        key="gemini_31_flash_lite",
        display_name="Gemini 3.1 Flash-Lite (Pipeline v8/v9 Zero-Shot API)",
        family="api_vlm",
        base_id="gemini-3.1-flash-lite",
        hardware="Gemini REST API",
        status="completed",
        infer_cmd=[
            "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
            "--config", "configs_1026/gemini-3.1-flash-lite-v8.yaml", "--dataset", "run1453",
            "--strike-mode", "erase", "--out", "results_1026_v8/gemini-3.1-flash-lite",
        ],
        eval_cmd=["python", "-X", "utf8", "scripts/gemini_final_numbers.py"],
        hyperparams={"temperature": 0.0, "thinking_level": "high"},
        notes="Chạy qua cùng Pipeline v8 với Gemini API key pool (test CER 10,76%).",
    ),
    "gemini_35_flash_lite": ModelSpec(
        key="gemini_35_flash_lite",
        display_name="Gemini 3.5 Flash-Lite (Pipeline v8/v9 Zero-Shot API)",
        family="api_vlm",
        base_id="gemini-3.5-flash-lite",
        hardware="Gemini REST API",
        status="completed",
        infer_cmd=[
            "python", "-X", "utf8", "scripts/run_pipeline_v8.py",
            "--config", "configs_1026/gemini-3.5-flash-lite-v8.yaml", "--dataset", "run1453",
            "--strike-mode", "erase", "--out", "results_1026_v8/gemini-3.5-flash-lite",
        ],
        eval_cmd=["python", "-X", "utf8", "scripts/gemini_final_numbers.py"],
        hyperparams={"temperature": 0.0, "thinking_level": "high"},
        notes="Chạy qua cùng Pipeline v8 với Gemini API key pool (test CER 11,75%).",
    ),
    "ocria_1": _bench_cell_spec(
        "ocria_1",
        "OCRia-1 (Cell-Level LoRA + U-Net v2 Grow + Context)",
        "llamaindex/OCRia-1",
        "Kaggle 2xT4 / Colab A100",
        status="completed",
        lr=1e-4,
        train_bs=16,
        eval_src="pc_unet2_grow",
        prep_out="data/pc_unet2_grow",
        prep_unet="models/strike_seg_unet_r18_v2.pt",
        prep_grow=True,
        context_mode="full",
        engine="hf",
        alt_infer_cmd=_full_page_pipe_cmd("ocria_1"),
        notebooks=[
            "notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb",
            "notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb",
            "notebooks/04_ocr_benchmark/colab_ocr_lora_ocria_qwen3vl.ipynb",
            "notebooks/04_ocr_benchmark/kaggle/ocr_bench_ocria_1.ipynb",
        ],
        notes="Drive 30/11 (unet2_grow + context full, engine=hf): dev CER 6,63% (LoRA cũ test 11,73%). --alt: đọc nguyên trang pipeline_bench_a100.",
    ),
    "qwen3_vl_8b": _bench_cell_spec(
        "qwen3_vl_8b",
        "Qwen3-VL-8B-Instruct (Cell-Level LoRA + U-Net v2 + Context)",
        "Qwen/Qwen3-VL-8B-Instruct",
        "Kaggle 2xT4 / Colab A100",
        status="completed",
        lr=1e-4,
        train_bs=16,
        eval_src="pc_unet2",
        prep_out="data/pc_unet2",
        prep_unet="models/strike_seg_unet_r18_v2.pt",
        context_mode="full",
        engine="hf",
        alt_infer_cmd=_full_page_pipe_cmd("qwen3_vl_8b"),
        notebooks=[
            "notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb",
            "notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb",
            "notebooks/04_ocr_benchmark/colab_ocr_lora_ocria_qwen3vl.ipynb",
            "notebooks/04_ocr_benchmark/kaggle/ocr_bench_qwen3_vl_8b.ipynb",
        ],
        notes="Đã hoàn tất LoRA & ma trận U-Net v2 trên Drive (LoRA cũ test 13,65%). --alt: đọc nguyên trang pipeline_bench_a100.",
    ),
    "lightonocr_3_1b_hr": _bench_cell_spec(
        "lightonocr_3_1b_hr",
        "LightOnOCR-3-1B HR (Native 2352px, Cell-Level LoRA + Grow + Context)",
        "lightonai/LightOnOCR-3-1B",
        "Colab A100 40/80GB",
        status="completed",
        lr=2e-4,
        train_bs=32,
        max_edge=2352,
        eval_src="pc_grow",
        prep_out="data/pc_grow",
        prep_unet="models/strike_seg_unet_r18.pt",
        prep_grow=True,
        prep_splits="train,dev,test",
        context_mode="full",
        engine="hf",
        alt_infer_cmd=_full_page_pipe_cmd("lightonocr_3_1b_hr"),
        notebooks=[
            "notebooks/06_post_defense/a100_rerun_ablation_percell.ipynb",
            "notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb",
            "notebooks/04_ocr_benchmark/kaggle/ocr_bench_lightonocr_3_1b_hr.ipynb",
        ],
        notes="Drive 30/11 (grow + context full, engine=hf): dev CER 7,66% ở độ phân giải gốc <= 2352px.",
    ),
    "lightonocr_3_1b": _bench_cell_spec(
        "lightonocr_3_1b",
        "LightOnOCR-3-1B (1540px, Zero-Shot Baseline)",
        "lightonai/LightOnOCR-3-1B",
        "Kaggle T4 / Colab A100",
        status="zeroshot_only",
        lr=2e-4,
        train_bs=32,
        max_edge=1540,
        phase="zeroshot",
        alt_infer_cmd=_full_page_pipe_cmd("lightonocr_3_1b"),
        notebooks=[
            "notebooks/04_ocr_benchmark/kaggle/ocr_bench_lightonocr_3_1b.ipynb",
            "notebooks/04_ocr_benchmark/colab_percell_bench_lora.ipynb",
            "notebooks/04_ocr_benchmark/colab_ocr_lora_ocria_qwen3vl.ipynb",
        ],
        notes="Trên Drive xong zero-shot (test CER 50,22%); phần LoRA thay bằng bản _hr 2352px.",
    ),
    "qwen35_0.8b": _bench_cell_spec(
        "qwen35_0.8b",
        "Qwen3.5-0.8B (Zero-Shot Baseline)",
        "Qwen/Qwen3.5-0.8B",
        "Kaggle T4 / Colab A100",
        status="zeroshot_only",
        lr=2e-4,
        train_bs=32,
        phase="zeroshot",
        notebooks=["notebooks/04_ocr_benchmark/kaggle/ocr_bench_qwen35_0.8b.ipynb"],
        notes="Trên Drive xong zero-shot (lỗi vòng lặp > 440%); LoRA gặp lỗi train_fail rc=1 trên Kaggle.",
    ),
    "minicpm_ocr_1.0": _bench_cell_spec(
        "minicpm_ocr_1.0",
        "MiniCPM-OCR-1.0 (Experimental Template)",
        "openbmb/MiniCPM-OCR-1.0",
        "Kaggle T4 / Colab A100",
        status="experimental",
        lr=2e-4,
        train_bs=32,
        notebooks=["notebooks/04_ocr_benchmark/kaggle/ocr_bench_minicpm_ocr_1.0.ipynb"],
        notes="Cấu hình sẵn trong ocr_bench.py & notebook Kaggle; chưa chạy trên Drive.",
    ),
    "oxr_1.0": _bench_cell_spec(
        "oxr_1.0",
        "OXR-1.0 (Experimental Template)",
        "SoMarkAI/OXR-1.0",
        "Kaggle T4 / Colab A100",
        status="experimental",
        lr=1e-4,
        train_bs=16,
        notebooks=["notebooks/04_ocr_benchmark/kaggle/ocr_bench_oxr_1.0.ipynb"],
        notes="Cấu hình sẵn trong ocr_bench.py & notebook Kaggle; chưa chạy trên Drive.",
    ),
}


def get_model_spec(key: str) -> ModelSpec:
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Không tìm thấy model {key!r}. Hợp lệ: {valid}")
    return MODEL_REGISTRY[key]


def list_models(family: str | None = None, root: Path = ROOT) -> list[dict[str, Any]]:
    specs = MODEL_REGISTRY.values()
    if family:
        specs = [s for s in specs if s.family == family]
    return [s.to_dict(root) for s in specs]


def resolve_command(
    cmd: list[str],
    *,
    python_exe: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    if not cmd:
        return []
    out = list(cmd)
    if out[0] == "python":
        out[0] = python_exe or sys.executable
    if extra_args:
        out.extend(extra_args)
    return out
