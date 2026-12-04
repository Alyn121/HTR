"""Giao diện dòng lệnh thống nhất `vn-htr` (`python -m src.pipeline.cli`)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from src.pipeline.backends import GeminiRestBackend, OpenAICompatBackend
from src.pipeline.layout import create_layout_strategy
from src.pipeline.orchestrator import HybridOCRPipeline
from src.pipeline.postprocess import create_exporter
from src.pipeline.registry import MODEL_REGISTRY, get_model_spec, list_models, resolve_command
from src.pipeline.signals import render_som_2d

ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _collect_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Không tìm thấy tệp hoặc thư mục: {target}")


def _load_optional_models(
    enable_signals: bool,
    strike_mode: str,
    strike_ckpt: str | None = None,
) -> tuple[tuple[Any, Any, Any, Any] | None, Any | None]:
    dl_suite = None
    strike_seg = None
    if enable_signals:
        npz = ROOT / "src" / "v8_dl_suite.npz"
        if npz.exists():
            from src.dl_models_v8 import load_v8_dl_suite

            dl_suite = load_v8_dl_suite(npz)
    if strike_mode != "off":
        from src.strike_seg import StrikeSeg

        if strike_ckpt:
            strike_seg = StrikeSeg.load(ckpt=Path(strike_ckpt))
        else:
            v2_ckpt = ROOT / "models" / "strike_seg_unet_r18_v2.pt"
            strike_seg = StrikeSeg.load(ckpt=v2_ckpt) if v2_ckpt.exists() else StrikeSeg.load()
    return dl_suite, strike_seg


def _cmd_info() -> int:
    weights = {
        "dl_suite_npz": (ROOT / "src" / "v8_dl_suite.npz").exists(),
        "cell_flags_v2_json": (ROOT / "src" / "cell_flags_v2_model.json").exists(),
        "strike_seg_unet_pt": (ROOT / "models" / "strike_seg_unet_r18.pt").exists(),
        "strike_seg_unet_v2_pt": (ROOT / "models" / "strike_seg_unet_r18_v2.pt").exists(),
    }
    payload = {
        "pipeline": "HybridOCRPipeline (5-stage modular architecture)",
        "layout_strategies": ["full", "tile", "grid", "auto"],
        "backends": ["gemini", "openai"],
        "exporters": ["markdown", "json", "text", "exam"],
        "registered_models": sorted(MODEL_REGISTRY),
        "optional_weights_present": weights,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    print(json.dumps(list_models(family=args.family, root=ROOT), ensure_ascii=False, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace, extra: list[str]) -> int:
    spec = get_model_spec(args.model_key)
    payload: dict[str, Any] = {
        "model": spec.key,
        "display_name": spec.display_name,
        "hardware": spec.hardware,
        "hyperparams": spec.hyperparams,
        "prep_cmd": spec.prep_cmd,
        "train_cmd": spec.train_cmd,
        "eval_cmd": spec.eval_cmd,
        "notebooks": spec.notebooks,
        "notes": spec.notes,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if not args.execute or args.dry_run:
        return 0

    if args.prep and spec.prep_cmd:
        prep = resolve_command(spec.prep_cmd)
        rc = subprocess.run(prep, cwd=ROOT).returncode
        if rc != 0:
            return rc

    if not spec.train_cmd:
        print(
            f"Model {spec.key!r} không có lệnh train local trực tiếp (chạy trên Colab/API). "
            f"Xem notebooks: {spec.notebooks}",
            flush=True,
        )
        return 0

    cmd = resolve_command(spec.train_cmd, extra_args=extra)
    return subprocess.run(cmd, cwd=ROOT).returncode


def _cmd_infer_model(args: argparse.Namespace, extra: list[str]) -> int:
    spec = get_model_spec(args.model_key)
    raw_cmd = spec.alt_infer_cmd if (args.alt and spec.alt_infer_cmd) else spec.infer_cmd
    cmd = resolve_command(raw_cmd, extra_args=extra)
    payload: dict[str, Any] = {
        "model": spec.key,
        "display_name": spec.display_name,
        "status": spec.status,
        "hardware": spec.hardware,
        "mode": "alt" if (args.alt and spec.alt_infer_cmd) else "primary",
        "infer_cmd": raw_cmd,
        "alt_infer_cmd": spec.alt_infer_cmd,
        "resolved_cmd": cmd,
        "eval_cmd": spec.eval_cmd,
        "notebooks": spec.notebooks,
        "notes": spec.notes,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if not args.execute or args.dry_run or not cmd:
        return 0
    return subprocess.run(cmd, cwd=ROOT).returncode


def _cmd_layout(args: argparse.Namespace) -> int:
    img_path = Path(args.image)
    if not img_path.is_file():
        print(f"Lỗi: không tìm thấy ảnh {img_path}", file=sys.stderr)
        return 1

    dl_suite, strike_seg = _load_optional_models(args.signals, args.strike_mode, args.strike_ckpt)
    strategy = create_layout_strategy(
        args.strategy,
        kind=args.kind,
        n_tiles=args.tiles,
        fallback_to_tile=True,
    )
    pipeline = HybridOCRPipeline(
        layout=strategy,
        backend=None,
        exporter=create_exporter("json"),
        read_mode="layout_only",
        enable_signals=args.signals,
        strike_mode=args.strike_mode,
        erase_grow=args.erase_grow,
        dl_suite=dl_suite,
        strike_seg=strike_seg,
    )
    page = pipeline.process_page(img_path, work_dir=args.work_dir)

    if args.save_vis:
        vis_src = page.prepared_image_path or page.image_path
        with Image.open(vis_src) as im:
            vis = render_som_2d(im, page.regions, draw_boxes=True)
        out_vis = Path(args.save_vis)
        out_vis.parent.mkdir(parents=True, exist_ok=True)
        vis.save(out_vis)

    out_json = json.dumps(page.to_dict(), ensure_ascii=False, indent=2)
    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(out_json, encoding="utf-8")
    else:
        print(out_json)
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    images = _collect_images(Path(args.input))
    if not images:
        print(f"Lỗi: không có ảnh nào trong {args.input}", file=sys.stderr)
        return 1

    if args.backend == "openai":
        if not args.openai_base:
            print("Lỗi: --backend openai yêu cầu --openai-base URL", file=sys.stderr)
            return 1
        backend = OpenAICompatBackend(base_url=args.openai_base, model=args.model)
    else:
        backend = GeminiRestBackend(model=args.model)

    dl_suite, strike_seg = _load_optional_models(args.signals, args.strike_mode, args.strike_ckpt)
    strategy = create_layout_strategy(
        args.strategy,
        backend=backend,
        kind=args.kind,
        n_tiles=args.tiles,
        fallback_to_tile=True,
    )
    post_mode = "exam" if (args.format == "exam" or args.strategy == "grid") else "general"
    pipeline = HybridOCRPipeline(
        layout=strategy,
        backend=backend,
        exporter=create_exporter(args.format),
        read_mode=args.read_mode,
        enable_signals=args.signals,
        strike_mode=args.strike_mode,
        erase_grow=args.erase_grow,
        postprocess_mode=post_mode,
        dl_suite=dl_suite,
        strike_seg=strike_seg,
    )
    doc = pipeline.process_document(images, doc_id=Path(args.input).stem, work_dir=args.work_dir)
    rendered = pipeline.exporter.export(doc)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vn-htr", description="Unified Vietnamese HTR & Document OCR Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Hiển thị các chiến lược layout, backend, exporter và trọng số hiện có")

    p_mod = sub.add_parser("models", help="Liệt kê toàn bộ 14 model và lệnh train/infer mới nhất")
    p_mod.add_argument(
        "--family",
        default=None,
        choices=["cpu_specialist", "strike_unet", "vlm_page", "vlm_cell_bench", "api_vlm"],
    )

    p_tr = sub.add_parser("train", help="Xem hoặc chạy lệnh train mới nhất của một model theo registry")
    p_tr.add_argument("model_key", choices=sorted(MODEL_REGISTRY))
    p_tr.add_argument("--prep", action="store_true", help="Chạy bước chuẩn bị dữ liệu trước khi train")
    p_tr.add_argument("--execute", action="store_true", help="Thực thi lệnh thay vì chỉ in kế hoạch")
    p_tr.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch/lệnh (không thực thi)")

    p_im = sub.add_parser("infer-model", help="Xem hoặc chạy lệnh infer mới nhất của một model theo registry")
    p_im.add_argument("model_key", choices=sorted(MODEL_REGISTRY))
    p_im.add_argument("--alt", action="store_true", help="Dùng lệnh suy luận thay thế (vd đọc nguyên trang pipeline_bench)")
    p_im.add_argument("--execute", action="store_true", help="Thực thi lệnh thay vì chỉ in kế hoạch")
    p_im.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch/lệnh (không thực thi)")

    p_lay = sub.add_parser("layout", help="Chạy phân vùng bố cục & trích đặc trưng offline (không gọi API)")
    p_lay.add_argument("image", help="Đường dẫn ảnh đầu vào")
    p_lay.add_argument("--strategy", default="grid", choices=["full", "tile", "grid"])
    p_lay.add_argument("--kind", default="A", choices=["A", "B"])
    p_lay.add_argument("--tiles", type=int, default=2)
    p_lay.add_argument("--signals", action="store_true")
    p_lay.add_argument("--strike-mode", default="off", choices=["off", "mark", "erase", "del"])
    p_lay.add_argument("--strike-ckpt", default=None, help="Đường dẫn checkpoint U-Net (v1 hoặc v2)")
    p_lay.add_argument("--erase-grow", action="store_true", help="Nới khung gạch dài trước khi che")
    p_lay.add_argument("--work-dir", default=None)
    p_lay.add_argument("--save-vis", default=None, help="Lưu ảnh trực quan hóa vùng cắt + 2D SoM")
    p_lay.add_argument("--save-json", default=None, help="Lưu kết quả PageIR ra file JSON")

    p_inf = sub.add_parser("infer", help="Chạy pipeline OCR đầy đủ trên 1 ảnh hoặc thư mục ảnh")
    p_inf.add_argument("input", help="Ảnh hoặc thư mục ảnh đầu vào")
    p_inf.add_argument("--strategy", default="auto", choices=["auto", "full", "tile", "grid"])
    p_inf.add_argument("--kind", default="A", choices=["A", "B"])
    p_inf.add_argument("--tiles", type=int, default=2)
    p_inf.add_argument("--backend", default="gemini", choices=["gemini", "openai"])
    p_inf.add_argument("--model", default="gemini-3.1-flash-lite")
    p_inf.add_argument("--openai-base", default=None)
    p_inf.add_argument("--read-mode", default="hybrid", choices=["hybrid", "per_region"])
    p_inf.add_argument("--format", default="markdown", choices=["markdown", "json", "text", "exam"])
    p_inf.add_argument("--signals", action="store_true")
    p_inf.add_argument("--strike-mode", default="off", choices=["off", "mark", "erase", "del"])
    p_inf.add_argument("--strike-ckpt", default=None, help="Đường dẫn checkpoint U-Net (v1 hoặc v2)")
    p_inf.add_argument("--erase-grow", action="store_true", help="Nới khung gạch dài trước khi che")
    p_inf.add_argument("--work-dir", default=None)
    p_inf.add_argument("--out", default=None, help="Lưu kết quả ra tệp (mặc định in ra stdout)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "models":
        return _cmd_models(args)
    if args.command == "train":
        return _cmd_train(args, extra)
    if args.command == "infer-model":
        return _cmd_infer_model(args, extra)
    if args.command == "layout":
        return _cmd_layout(args)
    if args.command == "infer":
        return _cmd_infer(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
