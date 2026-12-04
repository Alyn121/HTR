#!/usr/bin/env python
"""
GIAI ĐOẠN 1 của pipeline chunking theo dòng: hỏi model vị trí từng dòng, cắt ra, cache lại.

    python detect_lines.py                    # toàn bộ tập so sánh (giao các model)
    python detect_lines.py --limit 20         # thử 20 ảnh trước khi chạy thật
    python detect_lines.py --preview 20       # + vẽ box lên ảnh để kiểm tra bằng mắt
    python detect_lines.py --recrop           # chỉ cắt lại từ box đã có, KHÔNG gọi API

VÌ SAO TÁCH KHỎI run_benchmark.py: giai đoạn 2 tốn gấp ~20 lần quota (mỗi dòng một request).
Phải xem preview để chắc model cắt dòng đúng TRƯỚC khi tiêu từng đó quota.

VÌ SAO KHÔNG CẦN DISPATCHER RIÊNG: Gemini trả box_2d dưới dạng TEXT JSON nên bước detect
chính là một lần chạy run_models() với prompt khác — thừa hưởng nguyên si cấp phát quota
theo cặp (key, model), retry, xử lý 429 PerDay, resume và ghi JSONL append-only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from PIL import Image
from rich.console import Console

from src.api_router import APIKeyRouter
from src.chunking import (
    Manifest, ManifestEntry, crop_lines, draw_preview, normalize_boxes, parse_boxes,
)
from src.dataset import load_dataset
from src.inference import evaluated_sample_ids, load_predictions, run_models
from src.metrics import estimate_cost

console = Console()
ROOT = Path(__file__).parent


def parse_args():
    p = argparse.ArgumentParser(description="Detect vị trí từng dòng chữ trong ảnh")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--limit", type=int, help="Chỉ xử lý N ảnh (lấy mẫu theo random_seed)")
    p.add_argument("--preview", type=int, metavar="N", default=0,
                   help="Vẽ box lên N ảnh đầu để kiểm tra bằng mắt")
    p.add_argument("--recrop", action="store_true",
                   help="Chỉ cắt lại từ box đã detect, không gọi API")
    p.add_argument("--curated", nargs="?", const="3000", default=None,
                   help="Chạy detect trên tập ảnh văn bản thuần chọn lọc: "
                        "'--curated' (mặc định 3000 ảnh) hoặc '--curated 100' hoặc file path.")
    return p.parse_args()


def _resolve_curated_ids(curated_arg: str | bool | None) -> list[str] | None:
    """Xác định danh sách sample_id từ tham số --curated."""
    if not curated_arg:
        return None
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


def main():
    args = parse_args()
    load_dotenv(ROOT / ".env")

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    ds, out, rl = cfg["dataset"], cfg.get("output", {}), cfg.get("rate_limit", {})
    ck = cfg["chunking"]

    raw_dir = ROOT / out.get("dir", "results") / out.get("raw_subdir", "raw")
    cache = ROOT / ck["cache_dir"]
    detector = ck["detector_model"]

    if getattr(args, "curated", None):
        curated_ids = _resolve_curated_ids(args.curated)
        if not curated_ids:
            return 1
        ids = set(curated_ids)
        console.print(f"[green]★[/green] Đang detect trên tập curated: [bold]{len(ids)}[/bold] ảnh")
    else:
        # Tập ảnh = giao kết quả THÀNH CÔNG của mọi model trong config: đúng tập đang dùng để
        # so sánh công bằng (--common-only), nên số liệu toàn trang đã có sẵn cho chính tập này.
        ids = evaluated_sample_ids(cfg["models"], str(raw_dir))
        if not ids:
            console.print("[red]✗[/red] Chưa có ảnh nào được chấm xong ở mọi model — "
                          "chạy run_benchmark.py trước.")
            return 1
        console.print(f"[blue]∩[/blue] Tập so sánh: [bold]{len(ids)}[/bold] ảnh")

    seed = ds.get("random_seed", 42)
    if args.limit and args.limit < len(ids):
        ids = set(random.Random(seed).sample(sorted(ids), args.limit))
        console.print(f"[blue]🎲[/blue] Giới hạn [bold]{len(ids)}[/bold] ảnh (seed={seed})")

    samples = load_dataset(
        images_dir=str(ROOT / ds["images_dir"]),
        labels_dir=str(ROOT / ds["labels_dir"]),
        split=ds.get("split", "val"),
        sample_size=None,
        include_ids=ids,
        analyze_quality=False,      # không cần đo chất lượng ảnh ở bước detect
    )
    if not samples:
        console.print("[red]✗[/red] Không nạp được ảnh nào.")
        return 1

    multi_pass = ck.get("multi_pass", True)
    boxes_dir = cache / "raw_boxes"
    pass1_dir = boxes_dir / "pass1" if multi_pass else boxes_dir
    pass2_dir = boxes_dir / "pass2"

    if not args.recrop:
        router = APIKeyRouter(
            rpm_limit=rl.get("rpm_limit", 5),
            cooldown_seconds=rl.get("cooldown_seconds", 65),
            max_retries=rl.get("max_retries", 5),
        )
        console.print(f"\n[bold cyan]▶ PASS 1: Detect dòng ban đầu ({detector})[/bold cyan]")
        run_models(
            samples=samples,
            models=[detector],
            router=router,
            prompts={"default": ck["detect_prompt"]},
            raw_dir=str(pass1_dir),
            max_retries=rl.get("max_retries", 5),
            thinking_level=ck.get("detect_thinking_level", cfg.get("thinking_level")),
            system_instruction=ck["detect_system_instruction"],
            concurrency=rl.get("concurrency"),
            timeouts=cfg.get("timeouts"),
        )

        if multi_pass:
            # Lấy số dòng từ pass 1 cho từng sample để đưa vào detect_verify_prompt
            preds_p1 = {p.sample_id: p for p in load_predictions(detector, str(pass1_dir))
                        if not p.error}
            verify_template = ck.get("detect_verify_prompt", ck["detect_prompt"])
            verify_prompts: dict[str, str] = {}
            for s in samples:
                p1 = preds_p1.get(s.sample_id)
                n_l = 0
                if p1:
                    raw_b = parse_boxes(p1.prediction, 1000, 1000)
                    n_l = len(raw_b)
                s.content_type = s.sample_id
                verify_prompts[s.sample_id] = verify_template.replace("{n_lines}", str(n_l))

            console.print(f"\n[bold cyan]▶ PASS 2: Verification & chống sót dòng ({detector})[/bold cyan]")
            run_models(
                samples=samples,
                models=[detector],
                router=router,
                prompts=verify_prompts,
                raw_dir=str(pass2_dir),
                max_retries=rl.get("max_retries", 5),
                thinking_level=ck.get("detect_thinking_level", cfg.get("thinking_level")),
                system_instruction=ck["detect_system_instruction"],
                concurrency=rl.get("concurrency"),
                timeouts=cfg.get("timeouts"),
            )
            # Khôi phục content_type về rỗng sau pass 2
            for s in samples:
                s.content_type = ""

    # ── Parse + crop + manifest (thuần local, không gọi API) ────────────────
    # Xác định thư mục raw predictions: ưu tiên pass1/pass2 nếu tồn tại
    read_p1_dir = pass1_dir if pass1_dir.exists() else boxes_dir
    preds1 = {p.sample_id: p for p in load_predictions(detector, str(read_p1_dir))
              if not p.error}
    preds2 = {p.sample_id: p for p in load_predictions(detector, str(pass2_dir))
              if not p.error} if (multi_pass and pass2_dir.exists()) else {}

    manifest = Manifest(cache / "manifest.jsonl")
    known = manifest.load()

    n_fallback = 0
    line_counts: list[int] = []
    p_tok = o_tok = 0
    previewed = 0

    for s in samples:
        pred1 = preds1.get(s.sample_id)
        if pred1 is None:
            continue
        pred2 = preds2.get(s.sample_id)
        text_verify = pred2.prediction if pred2 else None

        # PHẢI SỬA 10: token của pred này CHƯA được cộng vào p_tok/o_tok ở đây (khác bản
        # trước) — cố tình dời xuống dưới, tới đúng chỗ ảnh đã crop THÀNH CÔNG (chỗ
        # line_counts.append chạy). Trước đây token bị cộng NGAY TẠI ĐÂY, trước khi biết ảnh
        # có mở/cắt được hay không, nên "images" trong detect_summary.json (đếm bằng
        # len(line_counts), chỉ tính ảnh xử lý xong) có thể NHỎ HƠN số ảnh đã cộng token —
        # hai con số nằm cùng một file JSON nhưng không khớp nhau, không ai đối chiếu ra
        # được lý do lệch. Cộng token cùng lúc với đếm ảnh xong thì "images" và số token
        # trong "prompt_tokens"/"output_tokens" luôn mô tả ĐÚNG CÙNG một tập ảnh.
        try:
            with Image.open(s.image_path) as im:
                w, h = im.size
        except Exception as e:
            console.print(f"[yellow]⚠[/yellow] Bỏ {s.sample_id}, không đọc được ảnh: {e}")
            continue

        boxes, fallback = normalize_boxes(
            pred1.prediction, w, h,
            pad_ratio=ck.get("pad_ratio", 0.15),
            min_ratio=ck.get("min_line_height_ratio", 0.01),
            max_ratio=ck.get("max_line_height_ratio", 0.90),
            overlap_ratio=ck.get("merge_overlap_ratio", 0.5),
            max_lines=ck.get("max_lines", 80),
            min_crop_height=ck.get("min_crop_height", 0),
            single_box_area_threshold=ck.get("single_box_area_threshold", 0.85),
            text_verify=text_verify,
        )

        # Dữ liệu cũ (nếu có) coi là "stale" — không còn dùng được — khi: ảnh chưa từng có
        # trong manifest, HOẶC entry cũ detect bằng detector KHÁC (box của detector cũ
        # không còn giá trị tham chiếu — model khác cho toạ độ khác hẳn), HOẶC người dùng
        # chủ động yêu cầu --recrop. Dùng ĐÚNG MỘT cờ này cho cả quyết định crop (force=)
        # lẫn quyết định ghi manifest, để hai bên KHÔNG BAO GIỜ lệch nhau — lệch nhau là
        # đúng lỗi đã xảy ra: manifest nói box mới nhưng file .jpg trên đĩa vẫn là crop cũ.
        prev = known.get(s.sample_id)
        stale = prev is None or prev.detector != detector or args.recrop

        try:
            crops = crop_lines(s.image_path, boxes, cache / "crops" / s.sample_id,
                                force=stale)
        except Exception as e:
            console.print(f"[yellow]⚠[/yellow] Bỏ {s.sample_id}, cắt ảnh lỗi: {e}")
            continue

        n_fallback += int(fallback)
        line_counts.append(len(boxes))
        # Chỉ cộng token cho ảnh đã đi trọn vẹn tới đây (mở ảnh + cắt đều thành công)
        p_tok += pred1.prompt_tokens + (pred2.prompt_tokens if pred2 else 0)
        o_tok += pred1.output_tokens + (pred2.output_tokens if pred2 else 0)

        if stale:
            manifest.append(ManifestEntry(
                sample_id=s.sample_id, width=w, height=h, n_lines=len(boxes),
                boxes=[list(b.as_tuple()) for b in boxes], crops=crops,
                fallback=fallback, detector=detector,
            ))

        if previewed < args.preview:
            draw_preview(s.image_path, boxes, cache / "preview" / f"{s.sample_id}.jpg")
            previewed += 1

    # ── Tóm tắt ────────────────────────────────────────────────────────────
    # PHẢI SỬA 8: config.yaml hiện KHÔNG có giá riêng cho detector_model
    # (gemini-3.6-flash không nằm trong mục `pricing:`), nên estimate_cost() âm thầm rơi về
    # `default` (0.30/2.50) — một mức giá KHÔNG PHẢI giá thật của model này. TUYỆT ĐỐI không
    # tự bịa giá vào config (không ai biết giá thật ở đây, và một con số bịa nằm trong bảng
    # chi phí luận văn còn tệ hơn một con số hiển nhiên sai) — thay vào đó bắt code NÓI THẬT:
    # ghi rõ trong chính detect_summary.json rằng cost_usd đang dùng giá `default`, và cảnh
    # báo ngay trên console để người dùng biết cần điền giá thật trước khi trích dẫn.
    pricing_cfg = cfg.get("pricing", {})
    using_default_price = detector not in pricing_cfg
    cost = estimate_cost(detector, p_tok, o_tok, pricing_cfg)
    done = len(line_counts)
    summary = {
        "detector": detector,
        "images": done,
        "fallback": n_fallback,
        "lines_total": sum(line_counts),
        "lines_avg": round(sum(line_counts) / done, 2) if done else 0,
        "lines_max": max(line_counts) if line_counts else 0,
        "prompt_tokens": p_tok,
        "output_tokens": o_tok,
        "cost_usd": round(cost, 4),
        "pricing_source": (
            f"default (KHÔNG PHẢI giá thật — thiếu bảng giá cho '{detector}' trong "
            f"config.yaml mục `pricing`, điền giá thật rồi chạy lại trước khi trích dẫn "
            f"cost_usd)" if using_default_price else detector
        ),
    }
    (cache / "detect_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if using_default_price:
        console.print(
            f"[yellow]⚠[/yellow] Chưa có giá cho detector '[bold]{detector}[/bold]' trong "
            f"config.yaml (mục `pricing`) — cost_usd=${cost:.4f} đang dùng giá `default` "
            f"(SAI). Điền giá thật vào config.yaml rồi chạy lại TRƯỚC KHI trích dẫn con số "
            f"chi phí detect trong luận văn."
        )

    console.print(
        f"\n[green]✓[/green] Detect xong [bold]{done}[/bold] ảnh · "
        f"trung bình [bold]{summary['lines_avg']}[/bold] dòng/ảnh · "
        f"nhiều nhất {summary['lines_max']} dòng · "
        f"[yellow]{n_fallback}[/yellow] ảnh fallback (không cắt được, dùng cả trang)"
    )
    console.print(f"[dim]Chi phí detect: ${cost:.4f} · manifest: {manifest.path}[/dim]")
    if args.preview:
        console.print(f"[blue]👁[/blue] Xem {previewed} ảnh preview tại {cache / 'preview'} "
                      f"TRƯỚC khi chạy giai đoạn 2")
    if done:
        console.print(f"[dim]Giai đoạn 2 sẽ tốn ~{summary['lines_total']} request/model "
                      f"nếu chạy hết {done} ảnh này.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
