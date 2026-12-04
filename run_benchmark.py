#!/usr/bin/env python
"""
Entry point benchmark OCR chữ viết tay trên các model Gemini.

Ví dụ:
    python run_benchmark.py                              # theo config.yaml
    python run_benchmark.py --limit 5                     # chạy thử 5 ảnh
    python run_benchmark.py --models gemini-2.5-flash      # 1 model
    python run_benchmark.py --robustness                   # + ảnh mờ/nghiêng/tối/lowres
    python run_benchmark.py --robustness blur lowlight     # chỉ 2 loại degradation
    python run_benchmark.py --fresh                        # xoá checkpoint, chạy lại từ đầu
    python run_benchmark.py --report-only                  # dựng report từ checkpoint, không gọi API
    python run_benchmark.py --catch-up --models M          # cho M bám lại tập ảnh của model khác
    python run_benchmark.py --workers 6                    # chỉ 6 key chạy song song
    python run_benchmark.py --sequential                   # 1 key tại một thời điểm (chậm)

Resume là mặc định: checkpoint ghi sau mỗi sample, chạy lại sẽ bỏ qua phần đã xong.

Lập lịch: cấp phát theo quota từng cặp (key, model) — 12 key × 4 model = 48 cặp × 5 RPM
= 240 request/phút. Cả 4 model chạy đồng thời; cặp nào hết quota thì đơn giản là không
được cấp phát, không chiếm luồng nào. Xem docstring `src/inference.py`.

Lấy mẫu: ảnh đã eval xong (thành công ở MỌI model đang chạy) bị loại trước khi random,
nên mỗi lần chạy mới lấy N ảnh chưa từng chạy. Ảnh mới xong một phần vẫn được giữ để
resume. Muốn chấm lại từ đầu thì dùng --fresh.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from rich.console import Console

from src.api_router import APIKeyRouter
from src.chunking import (
    LINECHUNK_SUFFIX, Manifest, expand_to_line_samples, merge_chunk_results,
)
from src.tiling import TILING_SUFFIX, generate_multiscale_tiles
from src.blocks import crop_blocks
from src.dataset import DEGRADATIONS, load_dataset, make_degraded_variants, \
    classify_content_type, load_train_metadata
from src.inference import (
    PredictionResult, RawStore, evaluated_any_ids, evaluated_sample_ids, load_predictions, run_models,
)
from src.metrics import (
    base_model_name, calculate_aggregate_metrics, calculate_sample_metrics, estimate_cost,
)
from src.postprocess import postprocess
from src.structure import validate_structure
from src.report import generate_reports

console = Console()

ROOT = Path(__file__).parent


def _safe_filename(name: str) -> str:
    """
    Làm sạch tên model thành tên file — PHẢI khớp đúng quy tắc `_safe()` trong
    src/inference.py, vì RawStore dùng chính quy tắc đó để đặt tên file thật trên
    đĩa. Tách thành hàm dùng chung (thay vì lặp lại inline như trước) để --fresh
    tính đúng đường dẫn cho cả raw toàn trang lẫn raw dòng/model ảo +linechunk.
    """
    return name.replace("/", "_").replace(" ", "_").replace(":", "_")


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark OCR chữ viết tay - Gemini models")
    p.add_argument("--config", default="config.yaml", help="Đường dẫn config YAML")
    p.add_argument("--limit", type=int, help="Chỉ chạy N ảnh (override sample_size)")
    p.add_argument("--models", nargs="+", help="Chỉ chạy các model này")
    p.add_argument(
        "--robustness", nargs="*", metavar="VARIANT",
        help=f"Thêm ảnh biến thể để đo robustness. Không truyền tên = tất cả: "
             f"{', '.join(DEGRADATIONS)}. Lưu ý: mỗi variant nhân số API call lên.",
    )
    p.add_argument("--no-quality", action="store_true",
                   help="Bỏ đo chất lượng ảnh (nhanh hơn nhưng mất phần slice robustness)")
    p.add_argument("--fresh", action="store_true", help="Xoá checkpoint rồi chạy lại từ đầu")
    p.add_argument("--catch-up", action="store_true",
                   help="Chỉ chấm những ảnh mà CÁC MODEL KHÁC đã chấm xong, thay vì lấy "
                        "ảnh mới. Dùng để model bị tụt (vì hết quota) bám lại cùng tập "
                        "ảnh với model khác — điều kiện để so sánh công bằng")
    p.add_argument("--report-only", action="store_true",
                   help="Chỉ dựng lại report từ checkpoint đã có, KHÔNG gọi API")
    p.add_argument("--common-only", action="store_true",
                   help="Chỉ báo cáo trên tập ảnh mà TẤT CẢ model đều đã chấm (giao). "
                        "Bắt buộc khi so sánh model với nhau: nếu mỗi model chạy trên "
                        "tập ảnh khác nhau thì CER/WER không so được")
    p.add_argument("--workers", type=int, metavar="N",
                   help="Số API key chạy song song (mặc định: 2 × số model). Mỗi key là "
                        "1 worker có con trỏ model riêng: hết quota model hiện tại thì "
                        "tự đẩy xuống model kế, hết vòng quay lại đầu")
    p.add_argument("--sequential", action="store_true",
                   help="Tương đương --workers 1: chỉ 1 key chạy tại một thời điểm. "
                        "Số đo throughput/model sạch hơn nhưng RẤT chậm")
    p.add_argument("--chunk-lines", action="store_true",
                   help="Chạy pipeline CHUNK THEO DÒNG: đọc manifest do detect_lines.py "
                        "tạo, OCR từng dòng rồi ghép lại, báo cáo dưới tên "
                        "'{model}+linechunk' bên cạnh kết quả toàn trang. "
                        "⚠ --limit ở chế độ này đếm theo ẢNH, không phải theo dòng")
    p.add_argument("--tiling", action="store_true",
                   help="Chạy pipeline MULTI-SCALE TILING: cắt ảnh thành các tiles phóng to "
                        "và gửi kèm ảnh toàn trang trong 1 request, báo cáo dưới tên '{model}+tiling'.")
    p.add_argument("--curated", nargs="?", const="3000", default=None,
                   help="Chạy trên tập ảnh văn bản thuần chọn lọc chất lượng cao: "
                        "'--curated' hoặc '--curated 3000' (3000 ảnh) hoặc '--curated 100' (100 ảnh) hoặc đường dẫn file .json/.txt.")
    return p.parse_args()


def _resolve_curated_ids(curated_arg: str | bool | None) -> list[str] | None:
    """Xác định danh sách sample_id từ tham số --curated."""
    if not curated_arg:
        return None
    import json
    if isinstance(curated_arg, str) and curated_arg.strip() == "100":
        target_path = ROOT / "data/curated_100_clean.json"
    elif isinstance(curated_arg, str) and (curated_arg.endswith(".json") or curated_arg.endswith(".txt")):
        target_path = Path(curated_arg)
    else:
        target_path = ROOT / "data/curated_3000_clean.json"
        if not target_path.exists():
            target_path = ROOT / "data/curated_100_clean.json"

    if not target_path.exists():
        console.print(f"[red]✗[/red] Không tìm thấy file curated tại {target_path}")
        return None

    if target_path.suffix == ".json":
        data = json.loads(target_path.read_text(encoding="utf-8"))
        ids = [str(item["sample_id"]) for item in data]
    else:
        ids = [line.strip() for line in target_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ids


def _run_chunked(cfg, args, models, router, raw_dir, rl):
    """
    Giai đoạn 2: OCR từng dòng đã cắt sẵn rồi ghép lại thành một kết quả/ảnh.

    Trả (runs, samples): `runs` đúng định dạng của run_models() để dùng lại nguyên phần
    tính metric và dựng report ở main(); `samples` là các ảnh GỐC (cần label + content_type).

    Báo cáo kèm luôn kết quả TOÀN TRANG đã có sẵn của cùng tập ảnh (đọc từ đĩa, không tốn
    API call nào) để bảng so sánh đặt hai pipeline cạnh nhau trên đúng những ảnh đó.
    """
    ds, ck = cfg["dataset"], cfg["chunking"]
    cache = ROOT / ck["cache_dir"]

    # CRITICAL 1: cache OCR-dòng khoá theo "{id}@L{idx}" — KHÔNG có tên detector trong khoá.
    # Nếu detect chạy lại bằng detector khác, crop_lines(force=True) ghi đè file .jpg tại
    # ĐÚNG đường dẫn cũ, nhưng nếu raw_lines vẫn dùng chung một thư mục cho mọi detector thì
    # run_models() thấy "{id}@L003" đã có prediction (của detector CŨ, trên crop CŨ) nên
    # không OCR lại — prediction cũ bị gán nhầm cho crop mới, sai âm thầm không cảnh báo.
    # Đưa tên detector vào đường dẫn cache để đổi detector = tự động cache-miss.
    detector_dir = _safe_filename(ck["detector_model"])
    line_raw_dir = cache / "raw_lines" / detector_dir

    manifest_all = Manifest(cache / "manifest.jsonl").load()
    if not manifest_all:
        console.print(f"[red]✗[/red] Chưa có manifest tại {cache / 'manifest.jsonl'} — "
                      f"chạy [bold]python detect_lines.py[/bold] trước.")
        return None, None

    ids = sorted(manifest_all)
    # --limit đếm theo ẢNH và cắt TRƯỚC khi mở rộng thành dòng. Cắt sau sẽ để lại những ảnh
    # chỉ chạy được vài dòng đầu, mà ảnh thiếu dòng thì không sinh row nào — tức đốt hết
    # quota xong không thu được kết quả nào.
    if args.limit and args.limit < len(ids):
        ids = sorted(random.Random(ds.get("random_seed", 42)).sample(ids, args.limit))
    manifest = {i: manifest_all[i] for i in ids}
    console.print(f"[blue]✂[/blue] Chunk mode: [bold]{len(manifest)}[/bold] ảnh · "
                  f"[bold]{sum(e.n_lines for e in manifest.values())}[/bold] dòng/model")

    samples = load_dataset(
        images_dir=str(ROOT / ds["images_dir"]),
        labels_dir=str(ROOT / ds["labels_dir"]),
        split=ds.get("split", "val"),
        sample_size=None,
        include_ids=set(ids),
        analyze_quality=not args.no_quality,
    )
    originals = {s.sample_id: s for s in samples}

    line_samples = [
        sub for sid, entry in manifest.items() if sid in originals
        for sub in expand_to_line_samples(entry)
    ]

    # IMPORTANT 3: ảnh fallback (detect thất bại) được expand_to_line_samples() gán
    # content_type="fullpage" vì "crop" duy nhất của nó là CẢ TRANG, không phải một dòng.
    # _build_payload_for (src/inference.py) tra `prompts.get(content_type) or
    # prompts.get("default")`, nên phải có khoá "fullpage" trỏ đúng prompt toàn trang mặc
    # định của config — nếu không nó lại rơi về "default" (=LINE_PROMPT) và chạy sai hẳn
    # prompt trên một trang 10-40 dòng. Spec mục 6: ảnh fallback phải chạy Y HỆT pipeline
    # toàn trang, nên dùng đúng cfg["prompts"]["default"], không phải prompt riêng gì khác.
    line_runs = run_models(
        samples=line_samples,
        models=models,
        router=router,
        prompts={"default": ck["line_prompt"], "fullpage": cfg["prompts"]["default"]},
        raw_dir=str(line_raw_dir),
        max_retries=rl.get("max_retries", 5),
        thinking_level=cfg.get("thinking_level"),
        system_instruction=cfg.get("system_instruction"),
        concurrency=1 if args.sequential else (args.workers or rl.get("concurrency")),
        timeouts=cfg.get("timeouts"),
    )

    store = RawStore(str(raw_dir))
    runs = {}
    for model, (chunk_preds, wall) in line_runs.items():
        merged, incomplete = merge_chunk_results(chunk_preds, manifest, originals, model)
        for m in merged:
            store.append(m)
        runs[f"{model}{LINECHUNK_SUFFIX}"] = (merged, wall)

        console.print(
            f"[green]✓[/green] {model}: ghép được [bold]{len(merged)}[/bold]/"
            f"{len(manifest)} ảnh"
            + (f" · [yellow]{len(incomplete)} ảnh còn thiếu dòng — chạy lại lệnh này để "
               f"hoàn tất[/yellow]" if incomplete else "")
        )

        # Kết quả toàn trang đã có sẵn của đúng những ảnh này — đọc từ đĩa, không gọi API.
        done_ids = {m.sample_id for m in merged}
        whole = [p for p in load_predictions(model, str(raw_dir))
                 if p.sample_id in done_ids and not p.error]
        if whole:
            runs[model] = (whole, 0.0)

        # IMPORTANT 6: `whole` được lọc theo done_ids của `merged`, tức PHẢI là tập con của
        # merged — nhưng nếu một ảnh đã ghép đủ dòng lại THIẾU kết quả toàn trang (chưa từng
        # chạy, hoặc chạy lỗi) trên đĩa, hai dòng báo cáo phủ hai tập ảnh khác nhau mà không
        # có gì cảnh báo cho người đọc report. So thẳng số lượng để bắt lệch này.
        if len(whole) != len(merged):
            console.print(
                f"[yellow]⚠[/yellow] {model}: toàn trang có [bold]{len(whole)}[/bold] kết "
                f"quả nhưng chunk ghép được [bold]{len(merged)}[/bold] ảnh (lệch "
                f"{len(merged) - len(whole)}) — hai dòng CER của {model} và "
                f"{model}{LINECHUNK_SUFFIX} trong report KHÔNG so trực tiếp được vì không "
                f"cùng tập ảnh."
            )

    # IMPORTANT 5: --common-only vô hiệu ở chế độ chunk nếu không xử lý riêng, vì mỗi model
    # ghép được một tập ảnh khác nhau (số dòng thiếu khác nhau theo model) — so CER chéo
    # giữa các model +linechunk là không công bằng. Ép mọi entry trong `runs` (cả dòng
    # {model}+linechunk lẫn dòng {model} toàn trang đi kèm) về đúng GIAO của các sample_id
    # mà TẤT CẢ model đã ghép được.
    if args.common_only:
        linechunk_keys = [f"{m}{LINECHUNK_SUFFIX}" for m in models if f"{m}{LINECHUNK_SUFFIX}" in runs]
        if linechunk_keys:
            common_ids = set.intersection(
                *(set(p.sample_id for p in runs[k][0]) for k in linechunk_keys)
            )
            for key, (preds, wall) in list(runs.items()):
                runs[key] = ([p for p in preds if p.sample_id in common_ids], wall)
            console.print(
                f"[blue]∩[/blue] --common-only (chunk mode): còn [bold]{len(common_ids)}[/bold] "
                f"ảnh mà mọi model đều ghép được đủ dòng"
            )

    return runs, samples


def _clean_tiling_prediction(text: str, expected_cells: int | None = None) -> str:
    """Keep valid repeated lines/blank cells; repair only exact page-group repeats."""
    return validate_structure(text, expected_cells).text


def _model_overrides(cfg, tiling: bool) -> dict:
    """model_overrides.<model> trong config → prompt/thinking/system riêng từng model.
    `tiling_prompts` dùng khi --tiling, `prompts` dùng khi chạy cả trang."""
    return {m: {**o, "prompts": o.get("tiling_prompts" if tiling else "prompts") or {}}
            for m, o in (cfg.get("model_overrides") or {}).items()}


def _run_tiling(cfg, args, models, router, raw_dir, rl):
    """
    Multi-Scale Tiling: Cắt ảnh thành các mảnh phóng to và gửi kèm ảnh toàn trang
    trong 1 request API duy nhất, báo cáo dưới tên '{model}+tiling'.
    """
    ds = cfg["dataset"]
    tk = cfg.get("tiling", {})
    cache_dir = ROOT / tk.get("cache_dir", "results/tiling")
    n_tiles = tk.get("n_tiles", 2)
    overlap_ratio = tk.get("overlap_ratio", 0.15)
    tiling_prompt = tk.get("prompt", cfg.get("prompts", {}).get("default", ""))

    tiling_raw_dir = cache_dir / "raw"

    target_ids = None
    if getattr(args, "curated", None):
        target_ids = _resolve_curated_ids(args.curated)
        if target_ids:
            console.print(
                f"[green]★[/green] Đang sử dụng tập [bold]{len(target_ids)}[/bold] ảnh văn bản thuần "
                f"đã chọn lọc chất lượng cao (Curated Clean Dataset)"
            )
    else:
        manifest_file = ROOT / cfg.get("chunking", {}).get("cache_dir", "results/chunking") / "manifest.jsonl"
        if manifest_file.exists():
            manifest_all = Manifest(manifest_file).load()
            if manifest_all:
                target_ids = sorted(manifest_all.keys())

    if args.limit and target_ids and args.limit < len(target_ids):
        target_ids = target_ids[:args.limit]

    samples = load_dataset(
        images_dir=str(ROOT / ds["images_dir"]),
        labels_dir=str(ROOT / ds["labels_dir"]),
        split=ds.get("split", "val"),
        sample_size=args.limit if not target_ids else None,
        include_ids=set(target_ids) if target_ids else None,
        analyze_quality=not args.no_quality,
    )
    if not samples:
        console.print("[red]✗[/red] Không tìm thấy ảnh nào để chạy tiling.")
        return None, None

    if args.limit and len(samples) > args.limit:
        samples = samples[:args.limit]

    console.print(
        f"[blue]🖼[/blue] Multi-Scale Tiling: [bold]{len(samples)}[/bold] ảnh · "
        f"[bold]{n_tiles}[/bold] tiles/ảnh (overlap {int(overlap_ratio * 100)}%)"
    )

    # Sinh ảnh phụ cho mỗi sample và gán vào extra_images:
    #   mode "tiles" (mặc định): 2 nửa trang phóng to;
    #   mode "crops": TỪNG ô/khối cắt theo đường kẻ bảng (src/blocks.py) → model không phải tự đếm ô.
    #   Ảnh không cắt được chắc chắn (~3%) tự quay về tiles và dùng prompt "<loại>__tiles".
    mode = tk.get("mode", "tiles")
    fallback_ids = set()
    expected_cells = {}
    for s in samples:
        crops = crop_blocks(s.image_path, cache_dir / "blocks") if mode == "crops" else []
        if crops:
            s.extra_images = [str(c) for c in crops]
            expected_cells[s.sample_id] = len(crops)
            continue
        if mode == "crops":
            fallback_ids.add(s.sample_id)
        s.extra_images = generate_multiscale_tiles(
            sample_id=s.sample_id,
            image_path=s.image_path,
            cache_dir=cache_dir,
            n_tiles=n_tiles,
            overlap_ratio=overlap_ratio,
        )
    if mode == "crops":
        console.print(f"[blue]✂[/blue] Cắt ô: {len(samples) - len(fallback_ids)} ảnh, "
                      f"{len(fallback_ids)} ảnh quay về tiles")

    # Gán content_type cho mỗi sample TRƯỚC khi gọi API để chọn prompt chính xác
    metadata_csv = ROOT / ds.get("metadata_csv", "data/train_metadata.csv")
    if metadata_csv.exists():
        ct_map = load_train_metadata(str(metadata_csv))
        for s in samples:
            if not s.content_type:
                s.content_type = ct_map.get(s.sample_id, "")
    for s in samples:
        if not s.content_type:
            s.content_type = classify_content_type(s.label_text)

    # Ưu tiên tiling.prompts -> cfg.prompts -> tiling.prompt đơn
    tiling_prompts = dict(tk.get("prompts") or cfg.get("prompts") or {})
    if "default" not in tiling_prompts:
        tiling_prompts["default"] = tiling_prompt

    # Ảnh quay về tiles dùng prompt riêng "<loại>__tiles" (prompt crops nói về ảnh từng ô) —
    # đổi tạm content_type chỉ trong lúc gọi API, trả lại ngay sau đó để báo cáo vẫn nhóm đúng.
    for s in samples:
        if s.sample_id in fallback_ids and f"{s.content_type}__tiles" in tiling_prompts:
            s.content_type = f"{s.content_type}__tiles"

    # Gọi API một lần duy nhất cho mỗi sample (gửi multi-image trong cùng 1 request)
    tiling_runs = run_models(
        samples=samples,
        models=models,
        router=router,
        prompts=tiling_prompts,
        raw_dir=str(tiling_raw_dir),
        max_retries=rl.get("max_retries", 5),
        thinking_level=cfg.get("thinking_level"),
        system_instruction=cfg.get("system_instruction"),
        concurrency=1 if args.sequential else (args.workers or rl.get("concurrency")),
        timeouts=cfg.get("timeouts"),
        overrides=_model_overrides(cfg, tiling=True),
    )
    for s in samples:
        s.content_type = s.content_type.removesuffix("__tiles")

    store = RawStore(str(raw_dir))
    runs = {}

    for model, (preds, wall) in tiling_runs.items():
        tiling_model_name = f"{model}{TILING_SUFFIX}"
        tiling_preds = []
        done_ids = set()

        for p in preds:
            cleaned_pred = _clean_tiling_prediction(p.prediction, expected_cells.get(p.sample_id))
            p_tiling = PredictionResult(
                sample_id=p.sample_id,
                model_name=tiling_model_name,
                prediction=cleaned_pred,
                ground_truth=p.ground_truth,
                latency_ms=p.latency_ms,
                prompt_tokens=p.prompt_tokens,
                output_tokens=p.output_tokens,
                thought_tokens=p.thought_tokens,
                total_tokens=p.total_tokens,
                finish_reason=p.finish_reason,
                variant="tiling",
                attempts=p.attempts,
                error=p.error,
            )
            store.append(p_tiling)
            tiling_preds.append(p_tiling)
            if not p.error:
                done_ids.add(p.sample_id)

        runs[tiling_model_name] = (tiling_preds, wall)
        console.print(f"[green]✓[/green] {tiling_model_name}: hoàn thành [bold]{len(tiling_preds)}[/bold] ảnh")

        # Nạp kết quả toàn trang (Baseline) đã có để so sánh
        whole = [p for p in load_predictions(model, str(raw_dir))
                 if p.sample_id in done_ids and not p.error]
        if whole:
            runs[model] = (whole, 0.0)

        # Nạp cả kết quả linechunk nếu có trên đĩa để so sánh tam mã
        linechunk_name = f"{model}{LINECHUNK_SUFFIX}"
        chunked = [p for p in load_predictions(linechunk_name, str(raw_dir))
                   if p.sample_id in done_ids and not p.error]
        if chunked:
            runs[linechunk_name] = (chunked, 0.0)

    # Nếu có --common-only: ép về tập giao
    if args.common_only:
        tiling_keys = [f"{m}{TILING_SUFFIX}" for m in models if f"{m}{TILING_SUFFIX}" in runs]
        if tiling_keys:
            common_ids = set.intersection(
                *(set(p.sample_id for p in runs[k][0]) for k in tiling_keys)
            )
            for key, (preds, wall) in list(runs.items()):
                runs[key] = ([p for p in preds if p.sample_id in common_ids], wall)

    return runs, samples


def main():
    args = parse_args()
    load_dotenv(ROOT / ".env")

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.exists():
        console.print(f"[red]✗[/red] Không tìm thấy config: {cfg_path}")
        return 1
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    models = args.models or cfg["models"]
    ds = cfg["dataset"]
    out = cfg.get("output", {})
    rl = cfg.get("rate_limit", {})
    pricing = cfg.get("pricing", {})

    out_dir = ROOT / out.get("dir", "results")
    raw_dir = out_dir / out.get("raw_subdir", "raw")

    # --- Xác thực tổ hợp cờ TRƯỚC mọi thao tác có tác dụng phụ (xoá file, gọi API) ---
    # Nguyên tắc chung: xác thực đối số xong hết rồi mới được chạm vào đĩa. Fix round 1 đặt
    # guard này bên trong khối `if args.chunk_lines:` ở phía dưới, tức SAU khối `if
    # args.fresh:` — nên "--fresh --chunk-lines --report-only" xoá cache dòng + kết quả đã
    # ghép XONG rồi mới phát hiện tổ hợp cờ không hợp lệ và thoát mã 1: dữ liệu mất vì một
    # lệnh rốt cuộc bị từ chối. Đưa guard lên ngay đây — chỗ sớm nhất `models` đã sẵn sàng
    # (cần tên model để in lệnh thay thế) và còn TRƯỚC khối `if args.fresh:` — để không có
    # thao tác xoá/gọi API nào chạy trước khi tổ hợp cờ được xác nhận hợp lệ.
    if (args.chunk_lines or args.tiling) and args.report_only:
        mode_name = "chunk" if args.chunk_lines else "tiling"
        flag_suffix = LINECHUNK_SUFFIX if args.chunk_lines else TILING_SUFFIX
        suggested = " ".join(f"{m} {m}{flag_suffix}" for m in models)
        console.print(
            f"[red]✗[/red] --report-only không dùng kèm --{mode_name}. Kết quả "
            f"đã nằm trong results/raw dưới tên model ảo, hãy dựng lại báo cáo bằng:\n"
            f"  py -3 run_benchmark.py --report-only --common-only --models {suggested}"
        )
        return 1

    missing_price = [m for m in models if base_model_name(m) not in pricing]
    pricing_note = (
        "Chi phí là ƯỚC LƯỢNG theo bảng giá trong config.yaml (mục `pricing`, "
        "USD/1M token) — kiểm tra lại giá hiện hành trước khi trích dẫn."
        + (f" Chưa có giá riêng cho: {', '.join(missing_price)} → dùng `default`."
           if missing_price else "")
    )
    if args.chunk_lines:
        # IMPORTANT 7: pricing_note trước đây chỉ nói về GIÁ, nhưng người đọc report còn dễ
        # hiểu sai hai thứ khác ở hàng "{model}+linechunk" nếu không được nhắc riêng — cả hai
        # đều đã ghi trong spec (mục 7) nhưng không tự lộ ra khi chỉ nhìn con số trong bảng:
        pricing_note += (
            " [Chunk] latency_ms của dòng '+linechunk' là TỔNG latency mọi dòng cộng lại, "
            "KHÔNG PHẢI wall-clock thực tế (các dòng chạy song song) — đừng kết luận "
            "chunking chậm hơn gấp N lần chỉ từ con số này."
            " [Chunk] Chi phí của dòng '+linechunk' CHỈ tính OCR từng dòng, KHÔNG bao gồm "
            "chi phí bước detect (dùng chung cho mọi model, xem "
            "results/chunking/detect_summary.json để cộng thêm khi trích dẫn tổng chi phí)."
        )

    # --- Xoá raw trước khi tra ảnh đã eval, nếu không thì tra ra dữ liệu sắp bị xoá ---
    # --fresh phải tác động lên ĐÚNG pipeline đang chạy. Trước fix round 1, khối này chạy
    # vô điều kiện và luôn xoá results/raw/{model}_predictions.* — tức kết quả OCR TOÀN
    # TRANG. Ở chế độ --chunk-lines, _run_chunked() sau đó ĐỌC LẠI đúng file này (không
    # gọi API) để dựng bảng so sánh, nên "--fresh --chunk-lines" từng xoá mất dữ liệu tốn
    # hàng giờ quota để có lại, trong khi cache của CHÍNH pipeline chunk lại không hề bị
    # đụng tới — tức "fresh" không hề fresh với chunk mode. Giờ tách hẳn hai nhánh: chunk
    # mode chỉ xoá cache DÒNG + kết quả đã ghép của model ảo, TUYỆT ĐỐI không đụng raw
    # toàn trang; mode thường giữ nguyên hành vi cũ.
    if args.fresh:
        if args.chunk_lines:
            # Cache dòng (kết quả OCR từng dòng, đọc bởi run_models trong _run_chunked)
            # nằm ở results/chunking/raw_lines/{detector}/, đặt tên theo model GỐC (không có
            # hậu tố) — thư mục con {detector} khớp với CRITICAL 1 trong _run_chunked(): nếu
            # không thêm detector vào đây, --fresh sẽ tính SAI đường dẫn (thư mục cũ không
            # có subfolder detector) và xoá hụt, để lại cache dòng của detector hiện tại.
            line_raw_dir = (
                ROOT / cfg["chunking"]["cache_dir"] / "raw_lines"
                / _safe_filename(cfg["chunking"]["detector_model"])
            )
            # Kết quả đã ghép theo ảnh nằm ở results/raw/, đặt tên theo model ẢO
            # "{model}+linechunk" — đúng tên mà _run_chunked() ghi ra qua RawStore(raw_dir).
            for m in models:
                safe_line = _safe_filename(m)
                safe_merged = _safe_filename(f"{m}{LINECHUNK_SUFFIX}")
                for f in (
                    line_raw_dir / f"{safe_line}_predictions.jsonl",
                    line_raw_dir / f"{safe_line}_predictions.csv",
                    line_raw_dir / f"{safe_line}_checkpoint.json",
                    raw_dir / f"{safe_merged}_predictions.jsonl",
                    raw_dir / f"{safe_merged}_predictions.csv",
                    raw_dir / f"{safe_merged}_checkpoint.json",
                ):
                    if f.exists():
                        f.unlink()
                        console.print(f"[dim]  🗑 Xoá {f.name}[/dim]")
        elif args.tiling:
            tiling_raw_dir = ROOT / cfg.get("tiling", {}).get("cache_dir", "results/tiling") / "raw"
            for m in models:
                safe_m = _safe_filename(m)
                safe_tiling = _safe_filename(f"{m}{TILING_SUFFIX}")
                for f in (
                    tiling_raw_dir / f"{safe_m}_predictions.jsonl",
                    tiling_raw_dir / f"{safe_m}_predictions.csv",
                    tiling_raw_dir / f"{safe_m}_checkpoint.json",
                    raw_dir / f"{safe_tiling}_predictions.jsonl",
                    raw_dir / f"{safe_tiling}_predictions.csv",
                    raw_dir / f"{safe_tiling}_checkpoint.json",
                ):
                    if f.exists():
                        f.unlink()
                        console.print(f"[dim]  🗑 Xoá {f.name}[/dim]")
        else:
            # Chỉ xoá raw của model đang chạy, không đụng model khác.
            for m in models:
                safe = _safe_filename(m)
                for f in (raw_dir / f"{safe}_predictions.jsonl",
                          raw_dir / f"{safe}_predictions.csv",
                          raw_dir / f"{safe}_checkpoint.json"):
                    if f.exists():
                        f.unlink()
                        console.print(f"[dim]  🗑 Xoá {f.name}[/dim]")

    # --- Dataset ---
    # Bỏ ảnh đã eval XONG (thành công ở mọi model đang chạy) trước khi lấy mẫu → mỗi lần
    # chạy mới lấy N ảnh chưa từng chạy. Ảnh mới xong một phần vẫn được giữ lại để resume.
    # --report-only thì ngược lại: lấy đúng tập ảnh đã có kết quả để dựng lại báo cáo.
    if args.chunk_lines:
        router = APIKeyRouter(
            rpm_limit=rl.get("rpm_limit", 15),
            cooldown_seconds=rl.get("cooldown_seconds", 65),
            max_retries=rl.get("max_retries", 5),
        )
        runs, samples = _run_chunked(cfg, args, models, router, raw_dir, rl)
        if runs is None:
            return 1

        metadata_csv = ROOT / ds.get("metadata_csv", "data/train_metadata.csv")
        if metadata_csv.exists():
            ct_map = load_train_metadata(str(metadata_csv))
            for s in samples:
                if not s.content_type:
                    s.content_type = ct_map.get(s.sample_id, "")
        for s in samples:
            if not s.content_type:
                s.content_type = classify_content_type(s.label_text)
        quality_by_id = {s.sample_id: (s.variant, s.quality, s.content_type)
                         for s in samples}
    elif args.tiling:
        router = APIKeyRouter(
            rpm_limit=rl.get("rpm_limit", 15),
            cooldown_seconds=rl.get("cooldown_seconds", 65),
            max_retries=rl.get("max_retries", 5),
        )
        runs, samples = _run_tiling(cfg, args, models, router, raw_dir, rl)
        if runs is None:
            return 1

        metadata_csv = ROOT / ds.get("metadata_csv", "data/train_metadata.csv")
        if metadata_csv.exists():
            ct_map = load_train_metadata(str(metadata_csv))
            for s in samples:
                if not s.content_type:
                    s.content_type = ct_map.get(s.sample_id, "")
        for s in samples:
            if not s.content_type:
                s.content_type = classify_content_type(s.label_text)
        quality_by_id = {s.sample_id: (s.variant, s.quality, s.content_type)
                         for s in samples}
    else:
        exclude_ids = include_ids = None
        sample_size = args.limit or ds.get("sample_size")

        if getattr(args, "curated", None):
            curated_ids = _resolve_curated_ids(args.curated)
            if curated_ids:
                target_ids = curated_ids
                if args.limit and args.limit < len(target_ids):
                    target_ids = target_ids[:args.limit]
                include_ids = set(target_ids)
                sample_size = None
                console.print(
                    f"[green]★[/green] Đang sử dụng tập [bold]{len(include_ids)}[/bold] ảnh văn bản thuần "
                    f"đã chọn lọc chất lượng cao (Curated Clean Dataset)"
                )
        elif args.report_only:
            include_ids = (
                evaluated_sample_ids(models, str(raw_dir)) if args.common_only
                else evaluated_any_ids(cfg["models"], str(raw_dir))
            )
            sample_size = None          # báo cáo trên đúng tập đã có kết quả, không lấy mẫu
            if args.common_only:
                console.print(
                    f"[blue]∩[/blue] Chỉ báo cáo trên {len(include_ids)} ảnh mà cả "
                    f"{len(models)} model đều đã chấm"
                )
        elif args.catch_up:
            # Bám theo tập ảnh mà các model KHÁC đã chấm xong (giao), để 4 model cùng phủ
            # một tập ảnh. Không có model nào khác thì lấy toàn bộ ảnh đã từng chấm.
            others = [m for m in cfg["models"] if m not in models]
            include_ids = (evaluated_sample_ids(others, str(raw_dir)) if others
                           else evaluated_any_ids(cfg["models"], str(raw_dir)))
            console.print(
                f"[blue]🤝[/blue] Catch-up: bám theo {len(include_ids)} ảnh đã có kết quả "
                f"ở {', '.join(others) or 'các model khác'}"
            )
        else:
            exclude_ids = evaluated_sample_ids(models, str(raw_dir))

        samples = load_dataset(
            images_dir=str(ROOT / ds["images_dir"]),
            labels_dir=str(ROOT / ds["labels_dir"]),
            split=ds.get("split", "val"),
            sample_size=sample_size,
            random_seed=ds.get("random_seed", 42),
            analyze_quality=not args.no_quality,
            exclude_ids=exclude_ids,
            include_ids=include_ids,
        )
        if not samples:
            console.print("[red]✗[/red] Không còn ảnh nào để chạy, dừng.")
            return 1

        if args.robustness is not None:
            samples += make_degraded_variants(
                samples, str(out_dir / "degraded"), variants=args.robustness or None
            )

        # --- Gán content_type cho mỗi sample ─────────────────────────────────────
        metadata_csv = ROOT / ds.get("metadata_csv", "data/train_metadata.csv")
        if metadata_csv.exists():
            ct_map = load_train_metadata(str(metadata_csv))
            for s in samples:
                if not s.content_type:
                    s.content_type = ct_map.get(s.sample_id, "")
        for s in samples:
            if not s.content_type:
                s.content_type = classify_content_type(s.label_text)

        quality_by_id = {s.sample_id: (s.variant, s.quality, s.content_type) for s in samples}

        # --- Router (không cần khi --report-only) ---
        router = None if args.report_only else APIKeyRouter(
            rpm_limit=rl.get("rpm_limit", 15),
            cooldown_seconds=rl.get("cooldown_seconds", 65),
            max_retries=rl.get("max_retries", 5),
        )

        # --- Prompts (hỗ trợ cả format cũ `prompt:` và mới `prompts:`) ───────────
        prompts_cfg = cfg.get("prompts")
        if prompts_cfg is None:
            prompts_cfg = {"default": cfg.get("prompt", "")}

        if args.report_only:
            runs = {}
            for m in models:
                preds = [p for p in load_predictions(m, str(raw_dir))
                         if p.sample_id in quality_by_id]
                console.print(f"[blue]📂[/blue] {m}: {len(preds)} kết quả từ checkpoint")
                if preds:
                    runs[m] = (preds, 0.0)
        else:
            runs = run_models(
                samples=samples,
                models=models,
                router=router,
                prompts=prompts_cfg,
                raw_dir=str(raw_dir),
                max_retries=rl.get("max_retries", 5),
                thinking_level=cfg.get("thinking_level"),
                system_instruction=cfg.get("system_instruction"),
                concurrency=1 if args.sequential else (
                    args.workers or rl.get("concurrency")
                ),
                timeouts=cfg.get("timeouts"),
                overrides=_model_overrides(cfg, tiling=False),
            )

    all_predictions, all_sample_metrics, all_aggregate = {}, {}, {}

    for model_name, (predictions, wall_seconds) in runs.items():
        sample_metrics = []
        for p in predictions:
            # Lỗi API (hết quota/timeout) là lỗi BÊN NGOÀI, không phải model đọc sai → không chấm
            # (chỉ đếm ở num_errors). Chạy lại lệnh cũ sẽ tự chạy lại các ảnh này (done_ids bỏ dòng lỗi).
            if p.error:
                continue
            variant, quality, content_type = quality_by_id.get(
                p.sample_id, (p.variant, {}, "")
            )
            # MINOR 11: quality_by_id được dựng từ ẢNH GỐC (variant mặc định "original"),
            # nhưng sample_id của row đã ghép trùng với id ảnh gốc (merge_chunk_results
            # không thêm hậu tố @L vào sample_id kết quả) — nên tra theo p.sample_id ở trên
            # luôn trả về variant="original" cho row {model}+linechunk, khiến report slice
            # theo variant xếp nhầm các row chunk vào nhóm "original" thay vì "linechunk".
            if model_name.endswith(LINECHUNK_SUFFIX):
                variant = "linechunk"
            elif model_name.endswith(TILING_SUFFIX):
                variant = "tiling"
            sample_metrics.append(calculate_sample_metrics(
                sample_id=p.sample_id,
                model_name=model_name,
                prediction=(postprocess(p.prediction, content_type)
                            if cfg.get("postprocess") and not p.error else p.prediction),
                ground_truth=p.ground_truth,
                latency_ms=p.latency_ms,
                prompt_tokens=p.prompt_tokens,
                output_tokens=p.output_tokens,
                thought_tokens=p.thought_tokens,
                cost_usd=estimate_cost(
                    base_model_name(model_name), p.prompt_tokens, p.output_tokens, pricing
                ),
                error=p.error,
                variant=variant,
                quality=quality,
                content_type=content_type,
            ))

        all_predictions[model_name] = predictions
        all_sample_metrics[model_name] = sample_metrics
        all_aggregate[model_name] = calculate_aggregate_metrics(
            sample_metrics,
            model_name=model_name,
            num_errors=sum(1 for p in predictions if p.error),
            wall_seconds=wall_seconds,
        )

    generate_reports(
        all_sample_metrics=all_sample_metrics,
        all_aggregate_metrics=all_aggregate,
        all_predictions=all_predictions,
        output_dir=str(out_dir),
        raw_subdir=out.get("raw_subdir", "raw"),
        reports_subdir=out.get("reports_subdir", "reports"),
        pricing_note=pricing_note,
    )

    # Bộ ảnh bài làm: thêm bảng chấm THEO Ô (scripts/eval_preds.py) — tách lỗi API / cấu trúc /
    # ô nhãn không chắc khỏi "CER-eq nội dung sạch" (đo đúng khả năng đọc của model).
    if (ROOT / "data/baigiai/ground_truth.jsonl").exists() and "baigiai" in ds.get("images_dir", ""):
        import pandas as pd
        from dataclasses import asdict
        from scripts.eval_preds import load_gt, score_records, summarize
        gt_pages = load_gt()
        table = {}
        for model_name, (predictions, _) in runs.items():
            recs = []
            for p in predictions:
                if p.sample_id not in gt_pages:
                    continue
                r = asdict(p)
                ct = quality_by_id.get(p.sample_id, (None, None, ""))[2]
                if cfg.get("postprocess") and not p.error:
                    r["prediction"] = postprocess(p.prediction, ct)
                recs.append(r)
            if recs:
                table[model_name] = summarize(pd.DataFrame(score_records(recs, gt_pages)), recs, pricing,
                                              base_model_name(model_name))
        if table:
            cells = pd.DataFrame(table)
            cells.to_csv(out_dir / out.get("reports_subdir", "reports") / "cells_summary.csv", encoding="utf-8-sig")
            console.print("\n[bold]Chấm theo ô[/bold] (reports/cells_summary.csv):")
            console.print(cells.map(lambda v: round(v, 2) if isinstance(v, float) else v).to_string())

    if router is not None:
        stats = router.get_stats()
        console.print(
            f"[dim]API keys: {stats['total_keys']} · "
            f"tổng request {sum(k['total_requests'] for k in stats['keys'])} · "
            f"lần bị chặn/rate-limit {sum(k['total_errors'] for k in stats['keys'])}[/dim]"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
