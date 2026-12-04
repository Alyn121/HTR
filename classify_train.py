#!/usr/bin/env python
"""
Phân loại 100K ảnh train theo thể loại nội dung.

Chỉ đọc label .txt + ảnh .jpg để đo chất lượng. KHÔNG gọi API, KHÔNG tốn tiền,
KHÔNG sửa file gốc. Kết quả ghi ra:
  - data/train_metadata.csv      (1 row / ảnh, dùng để tích hợp vào pipeline)
  - data/train_distribution.json  (thống kê phân bố)

    python classify_train.py                        # mặc định: split=train
    python classify_train.py --no-quality            # bỏ đo ảnh, chạy nhanh hơn nhiều
    python classify_train.py --limit 500             # thử trên 500 ảnh
    python classify_train.py --workers 4             # giới hạn CPU cores
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from src.dataset import analyze_image, classify_content_type

console = Console()
ROOT = Path(__file__).parent


# ─── Worker cho multiprocessing (cần ở top-level để pickle được) ────────────

def _analyze_one(img_path: str) -> dict:
    """Đo chất lượng 1 ảnh — chạy trong process riêng."""
    try:
        return analyze_image(img_path)
    except Exception:
        return {}


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--images-dir",
        default="data/_output_/Viet-OCR-images",
        help="Thư mục gốc chứa ảnh (default: %(default)s)",
    )
    ap.add_argument(
        "--labels-dir",
        default="data/_output_/Viet-OCR-labels",
        help="Thư mục gốc chứa labels (default: %(default)s)",
    )
    ap.add_argument(
        "--split",
        default="train",
        help="Split cần phân loại (default: %(default)s)",
    )
    ap.add_argument(
        "--out-csv",
        default="data/train_metadata.csv",
        help="Đường dẫn file output CSV (default: %(default)s)",
    )
    ap.add_argument(
        "--out-json",
        default="data/train_distribution.json",
        help="Đường dẫn file output JSON thống kê (default: %(default)s)",
    )
    ap.add_argument(
        "--no-quality",
        action="store_true",
        help="Bỏ đo chất lượng ảnh (sharpness/brightness/...) — chạy nhanh hơn rất nhiều",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Chỉ xử lý N ảnh đầu (để thử nhanh)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Số CPU cores cho analyze_image (default: os.cpu_count())",
    )
    args = ap.parse_args()

    img_dir = ROOT / args.images_dir / args.split
    lbl_dir = ROOT / args.labels_dir / args.split
    out_csv = ROOT / args.out_csv
    out_json = ROOT / args.out_json

    if not img_dir.exists():
        console.print(f"[red]✗[/red] Thư mục ảnh không tồn tại: {img_dir}")
        return 1
    if not lbl_dir.exists():
        console.print(f"[red]✗[/red] Thư mục labels không tồn tại: {lbl_dir}")
        return 1

    # ── 1. Quét tất cả label files ──────────────────────────────────────────
    label_files = sorted(lbl_dir.glob("*.txt"), key=lambda f: f.stem)
    if args.limit:
        label_files = label_files[: args.limit]

    console.print(
        f"[blue]📁[/blue] Tìm thấy [bold]{len(label_files)}[/bold] labels "
        f"trong {lbl_dir}"
    )

    # ── 2. Đọc labels + phân loại text ──────────────────────────────────────
    console.print("[blue]📝[/blue] Đọc labels và phân loại nội dung...")
    t0 = time.perf_counter()

    rows: list[dict] = []
    skipped = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Phân loại text", total=len(label_files))

        for lbl_path in label_files:
            sample_id = lbl_path.stem
            img_path = img_dir / f"{sample_id}.jpg"

            # Đọc label
            try:
                label_text = lbl_path.read_text(encoding="utf-8").strip()
            except UnicodeDecodeError:
                try:
                    label_text = lbl_path.read_text(encoding="utf-8-sig").strip()
                except Exception:
                    skipped += 1
                    progress.advance(task)
                    continue

            if not label_text:
                skipped += 1
                progress.advance(task)
                continue

            # Phân loại
            content_type = classify_content_type(label_text)

            # Metadata cơ bản
            lines = [ln.strip() for ln in label_text.split("\n") if ln.strip()]
            num_lines = len(lines)
            avg_line_len = (
                round(sum(len(ln) for ln in lines) / num_lines, 1)
                if num_lines
                else 0.0
            )

            rows.append({
                "sample_id": sample_id,
                "content_type": content_type,
                "text_length": len(label_text),
                "num_lines": num_lines,
                "avg_line_len": avg_line_len,
                "has_image": img_path.exists(),
            })
            progress.advance(task)

    t_text = time.perf_counter() - t0
    console.print(
        f"[green]✓[/green] Phân loại xong {len(rows)} samples "
        f"trong {t_text:.1f}s"
        + (f" ({skipped} bị bỏ)" if skipped else "")
    )

    # ── 3. Đo chất lượng ảnh (nếu cần) ─────────────────────────────────────
    if not args.no_quality:
        # Lọc những sample có ảnh
        to_analyze = [(i, r) for i, r in enumerate(rows) if r["has_image"]]
        console.print(
            f"[blue]🖼[/blue] Đo chất lượng {len(to_analyze)} ảnh "
            f"(multiprocessing, workers={args.workers or 'auto'})..."
        )
        t1 = time.perf_counter()

        img_paths = [
            str(img_dir / f"{rows[i]['sample_id']}.jpg")
            for i, _ in to_analyze
        ]

        quality_results: dict[int, dict] = {}

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Analyze ảnh", total=len(img_paths))

            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {
                    pool.submit(_analyze_one, p): idx
                    for idx, p in zip([i for i, _ in to_analyze], img_paths)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        quality_results[idx] = future.result()
                    except Exception:
                        quality_results[idx] = {}
                    progress.advance(task)

        # Merge quality vào rows
        for idx, q in quality_results.items():
            rows[idx].update({
                "sharpness": q.get("sharpness", ""),
                "brightness": q.get("brightness", ""),
                "contrast": q.get("contrast", ""),
                "pixels": q.get("pixels", ""),
                "width": q.get("width", ""),
                "height": q.get("height", ""),
            })

        t_img = time.perf_counter() - t1
        console.print(
            f"[green]✓[/green] Đo xong {len(quality_results)} ảnh "
            f"trong {t_img:.1f}s"
        )
    else:
        console.print("[yellow]⏭[/yellow] Bỏ qua đo chất lượng ảnh (--no-quality)")

    # ── 4. Ghi CSV ──────────────────────────────────────────────────────────
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id", "content_type", "text_length", "num_lines",
        "avg_line_len", "has_image",
    ]
    if not args.no_quality:
        fieldnames += ["sharpness", "brightness", "contrast", "pixels", "width", "height"]

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    console.print(f"[green]✓[/green] Đã ghi [bold]{out_csv}[/bold] ({len(rows)} rows)")

    # ── 5. Thống kê phân bố ─────────────────────────────────────────────────
    dist: dict[str, int] = {}
    for r in rows:
        ct = r["content_type"]
        dist[ct] = dist.get(ct, 0) + 1

    # Sort theo số lượng giảm dần
    dist_sorted = dict(sorted(dist.items(), key=lambda kv: -kv[1]))

    total = len(rows)
    distribution = {
        "split": args.split,
        "total_samples": total,
        "skipped": skipped,
        "categories": {
            k: {
                "count": v,
                "percent": round(v / total * 100, 2),
            }
            for k, v in dist_sorted.items()
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(distribution, f, ensure_ascii=False, indent=2)

    console.print(f"[green]✓[/green] Đã ghi [bold]{out_json}[/bold]")

    # ── 6. In bảng đẹp ──────────────────────────────────────────────────────
    table = Table(
        title=f"📊 Phân bố thể loại nội dung — split={args.split}",
        show_lines=True,
    )
    table.add_column("Thể loại", style="bold cyan")
    table.add_column("Số lượng", justify="right", style="bold")
    table.add_column("Tỉ lệ", justify="right")
    table.add_column("▌", justify="left", no_wrap=True)

    max_count = max(dist_sorted.values()) if dist_sorted else 1
    BAR_WIDTH = 30

    for ct, count in dist_sorted.items():
        pct = count / total * 100
        bar_len = int(count / max_count * BAR_WIDTH)
        bar = "█" * bar_len + "░" * (BAR_WIDTH - bar_len)
        table.add_row(ct, f"{count:,}", f"{pct:.1f}%", bar)

    table.add_row("[bold]TỔNG[/bold]", f"[bold]{total:,}[/bold]", "100.0%", "")
    console.print(table)

    # ── 7. Thống kê text length theo loại ────────────────────────────────────
    table2 = Table(
        title="📏 Thống kê độ dài text theo thể loại",
        show_lines=True,
    )
    table2.add_column("Thể loại", style="bold cyan")
    table2.add_column("Min", justify="right")
    table2.add_column("Median", justify="right")
    table2.add_column("Mean", justify="right")
    table2.add_column("Max", justify="right")

    for ct in dist_sorted:
        lengths = sorted(r["text_length"] for r in rows if r["content_type"] == ct)
        if not lengths:
            continue
        mid = lengths[len(lengths) // 2]
        avg = sum(lengths) / len(lengths)
        table2.add_row(
            ct,
            str(min(lengths)),
            str(mid),
            f"{avg:.0f}",
            str(max(lengths)),
        )
    console.print(table2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
