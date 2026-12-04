"""
Report Generator - CSV + bảng console + HTML report.

Nội dung report:
  1. Bảng accuracy (CER / CER-không-dấu / %lỗi-dấu / WER âm tiết / NED / Exact Match)
  2. Bảng tốc độ & chi phí (latency p50/p95/p99, throughput, token, USD)
  3. Error profile (sub/ins/del + failure mode: empty / refusal / hallucination / truncation)
  4. "Mạnh / yếu ở đâu": CER theo độ dài text, độ nét, độ sáng, tương phản,
     độ phân giải, và theo variant ảnh (blur/skew/lowlight/lowres/jpeg)
  5. Gallery best/worst 5 để soi bằng mắt
"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from .metrics import AggregateMetrics, SampleMetrics, build_analysis

console = Console()

CHART_COLORS = ["#38bdf8", "#a78bfa", "#fb923c", "#34d399", "#f472b6", "#facc15"]


def generate_reports(
    all_sample_metrics: dict[str, list[SampleMetrics]],
    all_aggregate_metrics: dict[str, AggregateMetrics],
    all_predictions: dict[str, list],
    output_dir: str,
    raw_subdir: str = "raw",
    reports_subdir: str = "reports",
    pricing_note: str = "",
):
    output_path = Path(output_dir)
    raw_path = output_path / raw_subdir
    reports_path = output_path / reports_subdir
    raw_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    analysis = {m: build_analysis(sm) for m, sm in all_sample_metrics.items()}

    # KHÔNG ghi raw ở đây: src/inference.py (RawStore) đã append từng dòng vào
    # results/raw/{model}_predictions.csv ngay khi mỗi ảnh xong. Ghi lại ở đây sẽ xoá
    # lịch sử các lần chạy trước. Các file dưới đây đều là DẪN XUẤT nên ghi lại được.
    console.print(f"[dim]  📄 Raw (append-only, do inference ghi): {raw_path}[/dim]")

    _save_summary_csv(all_aggregate_metrics, reports_path / "summary.csv")
    _save_detailed_csv(all_sample_metrics, all_predictions,
                       reports_path / "detailed_results.csv")
    _save_analysis_csv(analysis, reports_path / "strength_weakness.csv")

    _print_accuracy_table(all_aggregate_metrics)
    _print_cost_speed_table(all_aggregate_metrics, pricing_note)
    _print_error_profile(all_aggregate_metrics)
    _print_analysis(analysis)

    _generate_html_report(
        all_sample_metrics, all_aggregate_metrics, all_predictions,
        analysis, reports_path / "report.html", pricing_note,
    )

    console.print(f"\n[green]✓[/green] Reports saved to [bold]{reports_path}[/bold]")


# ============================================================================
# CSV
# ============================================================================

def _save_summary_csv(all_aggregate: dict[str, AggregateMetrics], path: Path):
    rows = []
    for agg in all_aggregate.values():
        rows.append({
            "model": agg.model_name,
            "num_samples": agg.num_samples,
            "num_errors": agg.num_errors,
            "cer_corpus": round(agg.cer_corpus, 4),
            "cer_eq_corpus": round(agg.cer_eq_corpus, 4),
            "cer_eq_median": round(agg.cer_eq_median, 4),
            "cer_mean": round(agg.cer_mean, 4),
            "cer_median": round(agg.cer_median, 4),
            "cer_std": round(agg.cer_std, 4),
            "cer_p90": round(agg.cer_p90, 4),
            "cer_no_diacritics_corpus": round(agg.cer_no_diacritics_corpus, 4),
            "diacritic_error_share": round(agg.diacritic_error_share, 4),
            "wer_corpus_syllable": round(agg.wer_corpus, 4),
            "wer_mean_syllable": round(agg.wer_mean, 4),
            "ned_mean": round(agg.ned_mean, 4),
            "accuracy_1_ned": round(agg.accuracy_1_ned, 4),
            "exact_match_rate": round(agg.exact_match_rate, 4),
            "char_sub": agg.char_sub,
            "char_ins": agg.char_ins,
            "char_del": agg.char_del,
            "latency_p50_ms": round(agg.latency_p50_ms, 1),
            "latency_p95_ms": round(agg.latency_p95_ms, 1),
            "latency_p99_ms": round(agg.latency_p99_ms, 1),
            "throughput_rpm": round(agg.throughput_rpm, 2),
            "chars_per_second": round(agg.chars_per_second, 1),
            "prompt_tokens": agg.prompt_tokens,
            "output_tokens": agg.output_tokens,
            "thought_tokens": agg.thought_tokens,
            "thinking_share": round(agg.thinking_share, 4),
            "tokens_per_sample": round(agg.tokens_per_sample, 1),
            "cost_usd": round(agg.cost_usd, 6),
            "cost_per_1k_samples_usd": round(agg.cost_per_1k_samples, 4),
            **{f"fail_{k}": v for k, v in agg.failure_modes.items()},
        })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    console.print(f"[dim]  📊 Summary: {path}[/dim]")


def _save_detailed_csv(
    all_sample_metrics: dict[str, list[SampleMetrics]],
    all_predictions: dict[str, list],
    path: Path,
):
    """
    Mỗi row = 1 sample × 1 model, kèm luôn ground_truth và prediction ở 2 cột cuối để
    sort theo CER rồi đối chiếu trực tiếp câu nào với câu nào trong Excel.
    """
    text_by = {
        (m, p.sample_id): (p.ground_truth, p.prediction)
        for m, preds in all_predictions.items() for p in preds
    }
    rows = []
    for metrics_list in all_sample_metrics.values():
        for m in metrics_list:
            gt, pred = text_by.get((m.model_name, m.sample_id), ("", ""))
            rows.append({
                "sample_id": m.sample_id,
                "model": m.model_name,
                "variant": m.variant,
                "cer": round(m.cer, 4),
                "cer_eq": round(m.cer_eq, 4),
                "cer_no_diacritics": round(m.cer_no_diacritics, 4),
                "diacritic_error_share": round(m.diacritic_error_share, 4),
                "wer_syllable": round(m.wer, 4),
                "ned": round(m.ned, 4),
                "exact_match": m.exact_match,
                "char_sub": m.char_sub, "char_ins": m.char_ins, "char_del": m.char_del,
                "word_sub": m.word_sub, "word_ins": m.word_ins, "word_del": m.word_del,
                "gt_len": m.char_ref_len, "pred_len": m.char_hyp_len,
                "failure_mode": m.failure_mode,
                "latency_ms": round(m.latency_ms, 1),
                "prompt_tokens": m.prompt_tokens,
                "output_tokens": m.output_tokens,
                "cost_usd": round(m.cost_usd, 8),
                "sharpness": m.quality.get("sharpness"),
                "brightness": m.quality.get("brightness"),
                "contrast": m.quality.get("contrast"),
                "pixels": m.quality.get("pixels"),
                "ground_truth": gt,
                "prediction": pred,
            })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    console.print(f"[dim]  📋 Detailed: {path}[/dim]")


def _save_analysis_csv(analysis: dict[str, dict[str, dict]], path: Path):
    rows = []
    for model, dims in analysis.items():
        for dim, buckets in dims.items():
            for bucket, v in buckets.items():
                rows.append({
                    "model": model, "dimension": dim, "bucket": bucket,
                    "n": v["n"], "cer": round(v["cer"], 4), "cer_eq": round(v["cer_eq"], 4),
                    "wer": round(v["wer"], 4),
                    "exact_match": round(v["exact_match"], 4),
                    "latency_ms": round(v["latency_ms"], 1),
                })
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    console.print(f"[dim]  🔍 Strength/Weakness: {path}[/dim]")


# ============================================================================
# Console
# ============================================================================

def _cer_color(v: float) -> str:
    s = f"{v:.2%}"
    if v < 0.10:
        return f"[green]{s}[/green]"
    if v < 0.30:
        return f"[yellow]{s}[/yellow]"
    return f"[red]{s}[/red]"


def _print_accuracy_table(all_aggregate: dict[str, AggregateMetrics]):
    t = Table(title="📊 Accuracy — OCR chữ viết tay tiếng Việt", header_style="bold cyan")
    for col in ("Model", "N", "CER ↓", "CER-eq ↓", "CER no-dấu ↓", "% lỗi do dấu",
                "WER (âm tiết) ↓", "NED ↓", "1-NED ↑", "Exact ↑"):
        t.add_column(col, justify="center" if col != "Model" else "left",
                     style="bold" if col == "Model" else None)

    for agg in all_aggregate.values():
        t.add_row(
            agg.model_name,
            str(agg.num_samples),
            _cer_color(agg.cer_corpus),
            _cer_color(agg.cer_eq_corpus),
            f"{agg.cer_no_diacritics_corpus:.2%}",
            f"{agg.diacritic_error_share:.0%}",
            f"{agg.wer_corpus:.2%}",
            f"{agg.ned_mean:.4f}",
            f"{agg.accuracy_1_ned:.2%}",
            f"{agg.exact_match_rate:.1%}",
        )
    console.print()
    console.print(t)
    console.print(
        "[dim]CER/WER là số corpus-level (tổng edit distance / tổng độ dài ref). "
        "WER tokenize mức âm tiết.[/dim]"
    )


def _print_cost_speed_table(all_aggregate: dict[str, AggregateMetrics], pricing_note: str):
    t = Table(title="⚡ Tốc độ & Chi phí", header_style="bold cyan")
    for col in ("Model", "p50 (ms)", "p95 (ms)", "p99 (ms)", "req/ph", "ký tự/s",
                "tok/ảnh", "% thinking", "$/1k ảnh"):
        t.add_column(col, justify="center" if col != "Model" else "left",
                     style="bold" if col == "Model" else None)

    for agg in all_aggregate.values():
        t.add_row(
            agg.model_name,
            f"{agg.latency_p50_ms:.0f}", f"{agg.latency_p95_ms:.0f}", f"{agg.latency_p99_ms:.0f}",
            f"{agg.throughput_rpm:.1f}",
            f"{agg.chars_per_second:.0f}",
            f"{agg.tokens_per_sample:.0f}",
            f"{agg.thinking_share:.0%}",
            f"${agg.cost_per_1k_samples:.2f}",
        )
    console.print()
    console.print(t)
    console.print(
        "[dim]req/ph là throughput thực tế, bị chặn bởi RPM free tier + cooldown, KHÔNG "
        "phải giới hạn của model → so tốc độ model thì dùng p50/p95.\n"
        "% thinking = phần token thinking trong tổng token output (đều bị tính giá output). "
        'Cao → đặt `thinking_level: "low"` trong config để giảm cả tiền và latency.[/dim]'
    )
    if pricing_note:
        console.print(f"[dim]{pricing_note}[/dim]")


def _print_error_profile(all_aggregate: dict[str, AggregateMetrics]):
    modes = sorted({k for a in all_aggregate.values() for k in a.failure_modes})
    t = Table(title="🩺 Error profile", header_style="bold cyan")
    t.add_column("Model", style="bold")
    for col in ("sub", "ins", "del"):
        t.add_column(col, justify="center")
    for m in modes:
        t.add_column(m, justify="center")

    for agg in all_aggregate.values():
        t.add_row(
            agg.model_name,
            str(agg.char_sub), str(agg.char_ins), str(agg.char_del),
            *[str(agg.failure_modes.get(m, 0)) for m in modes],
        )
    console.print()
    console.print(t)
    console.print(
        "[dim]ins >> del → model bịa thêm chữ. del >> ins → model bỏ sót / đọc thiếu.[/dim]"
    )


def _print_analysis(analysis: dict[str, dict[str, dict]]):
    """In case mạnh nhất / yếu nhất theo từng chiều."""
    t = Table(title="🎯 Mạnh ở đâu, yếu ở đâu (CER corpus theo từng nhóm)",
              header_style="bold cyan")
    t.add_column("Model", style="bold")
    t.add_column("Chiều phân tích")
    t.add_column("Mạnh nhất", style="green")
    t.add_column("Yếu nhất", style="red")
    t.add_column("Chênh lệch", justify="center")

    for model, dims in analysis.items():
        first = True
        for dim, buckets in dims.items():
            usable = {k: v for k, v in buckets.items() if v["n"] > 0}
            if len(usable) < 2:
                continue
            best = min(usable.items(), key=lambda kv: kv[1]["cer"])
            worst = max(usable.items(), key=lambda kv: kv[1]["cer"])
            t.add_row(
                model if first else "",
                dim,
                f"{best[0]} — {best[1]['cer']:.2%} (n={best[1]['n']})",
                f"{worst[0]} — {worst[1]['cer']:.2%} (n={worst[1]['n']})",
                f"{worst[1]['cer'] - best[1]['cer']:+.2%}",
            )
            first = False
    console.print()
    console.print(t)
    console.print()


# ============================================================================
# HTML
# ============================================================================

def _bar_chart(canvas_id: str, title: str, labels, datasets) -> str:
    return f"""
    new Chart(document.getElementById('{canvas_id}'), {{
        type: 'bar',
        data: {{ labels: {json.dumps(labels, ensure_ascii=False)},
                 datasets: {json.dumps(datasets, ensure_ascii=False)} }},
        options: {{
            responsive: true,
            plugins: {{
                title: {{ display: true, text: {json.dumps(title, ensure_ascii=False)},
                          color: '#e2e8f0' }},
                legend: {{ labels: {{ color: '#e2e8f0' }} }}
            }},
            scales: {{
                y: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }},
                      beginAtZero: true }},
                x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ display: false }} }}
            }}
        }}
    }});"""


def _generate_html_report(
    all_sample_metrics: dict[str, list[SampleMetrics]],
    all_aggregate: dict[str, AggregateMetrics],
    all_predictions: dict[str, list],
    analysis: dict[str, dict[str, dict]],
    output_path: Path,
    pricing_note: str,
):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    models = list(all_aggregate.keys())

    def col(fn):
        return [round(fn(all_aggregate[m]), 6) for m in models]

    # --- Bảng accuracy ---
    acc_rows = "".join(f"""
        <tr>
            <td><strong>{html.escape(a.model_name)}</strong></td>
            <td>{a.num_samples}</td>
            <td class="num">{a.cer_corpus:.4f}</td>
            <td class="num">{a.cer_eq_corpus:.4f}</td>
            <td class="num">{a.cer_mean:.4f} <span class="dim">±{a.cer_std:.3f}</span></td>
            <td class="num">{a.cer_p90:.4f}</td>
            <td class="num">{a.cer_no_diacritics_corpus:.4f}</td>
            <td class="num">{a.diacritic_error_share:.0%}</td>
            <td class="num">{a.wer_corpus:.4f}</td>
            <td class="num">{a.ned_mean:.4f}</td>
            <td class="num">{a.accuracy_1_ned:.2%}</td>
            <td class="num">{a.exact_match_rate:.2%}</td>
        </tr>""" for a in all_aggregate.values())

    # --- Bảng cost/speed ---
    cost_rows = "".join(f"""
        <tr>
            <td><strong>{html.escape(a.model_name)}</strong></td>
            <td class="num">{a.latency_p50_ms:.0f}</td>
            <td class="num">{a.latency_p95_ms:.0f}</td>
            <td class="num">{a.latency_p99_ms:.0f}</td>
            <td class="num">{a.throughput_rpm:.1f}</td>
            <td class="num">{a.chars_per_second:.0f}</td>
            <td class="num">{a.prompt_tokens:,}</td>
            <td class="num">{a.output_tokens:,}</td>
            <td class="num">{a.thought_tokens:,} <span class="dim">({a.thinking_share:.0%})</span></td>
            <td class="num">{a.tokens_per_sample:.0f}</td>
            <td class="num">${a.cost_usd:.4f}</td>
            <td class="num"><strong>${a.cost_per_1k_samples:.2f}</strong></td>
        </tr>""" for a in all_aggregate.values())

    # --- Error profile ---
    modes = sorted({k for a in all_aggregate.values() for k in a.failure_modes})
    err_head = "".join(f"<th>{html.escape(m)}</th>" for m in modes)
    err_rows = "".join(
        f"<tr><td><strong>{html.escape(a.model_name)}</strong></td>"
        f"<td class='num'>{a.char_sub}</td><td class='num'>{a.char_ins}</td>"
        f"<td class='num'>{a.char_del}</td>"
        + "".join(f"<td class='num'>{a.failure_modes.get(m, 0)}</td>" for m in modes)
        + "</tr>"
        for a in all_aggregate.values()
    )

    # --- Strength / weakness: 1 chart + 1 bảng mỗi chiều ---
    dims = sorted({d for m in analysis.values() for d in m})
    slice_html, slice_js = "", ""
    for i, dim in enumerate(dims):
        buckets = sorted({b for m in analysis.values() for b in m.get(dim, {})})
        if len(buckets) < 2:
            continue
        datasets = [{
            "label": mn,
            "data": [round(analysis[mn].get(dim, {}).get(b, {}).get("cer", 0), 4)
                     for b in buckets],
            "backgroundColor": CHART_COLORS[j % len(CHART_COLORS)],
            "borderRadius": 6,
        } for j, mn in enumerate(models)]

        rows = "".join(
            f"<tr><td><strong>{html.escape(mn)}</strong></td>" + "".join(
                (lambda v: f"<td class='num'>{v['cer']:.4f} <span class='dim'>"
                           f"(n={v['n']})</span></td>" if v else "<td class='dim'>—</td>")(
                    analysis[mn].get(dim, {}).get(b)
                ) for b in buckets
            ) + "</tr>" for mn in models
        )
        slice_html += f"""
        <h3>{html.escape(dim)}</h3>
        <div class="chart-container"><canvas id="slice{i}"></canvas></div>
        <table>
            <thead><tr><th>Model</th>
            {"".join(f"<th>{html.escape(b)}</th>" for b in buckets)}</tr></thead>
            <tbody>{rows}</tbody>
        </table>"""
        slice_js += _bar_chart(f"slice{i}", f"CER theo {dim} (thấp = tốt)",
                               buckets, datasets)

    # --- Gallery ---
    gallery_html = ""
    for model_name, predictions in all_predictions.items():
        mmap = {m.sample_id: m for m in all_sample_metrics.get(model_name, [])}
        ok = [p for p in predictions if p.error is None and p.sample_id in mmap]
        ok.sort(key=lambda p: mmap[p.sample_id].cer, reverse=True)
        if not ok:
            continue
        for title, css, group in (
            ("🔴 Worst 5", "", ok[:5]),
            ("🟢 Best 5", "best", ok[-5:][::-1]),
        ):
            gallery_html += f"<h3>{title} — {html.escape(model_name)}</h3><div class='gallery'>"
            for p in group:
                m = mmap[p.sample_id]
                gallery_html += f"""
                <div class="sample-card {css}">
                    <div class="sample-header">
                        {html.escape(p.sample_id)} · CER {m.cer:.3f} · WER {m.wer:.3f}
                        · {html.escape(m.failure_mode)}
                    </div>
                    <div class="sample-content">
                        <div><strong>Ground truth:</strong>
                            <pre>{html.escape(p.ground_truth[:400])}</pre></div>
                        <div><strong>Prediction:</strong>
                            <pre>{html.escape(p.prediction[:400])}</pre></div>
                    </div>
                </div>"""
            gallery_html += "</div>"

    main_js = (
        _bar_chart("cerChart", "CER / WER / NED (thấp = tốt)", models, [
            {"label": "CER", "data": col(lambda a: a.cer_corpus),
             "backgroundColor": CHART_COLORS[0], "borderRadius": 6},
            {"label": "CER-eq", "data": col(lambda a: a.cer_eq_corpus),
             "backgroundColor": CHART_COLORS[4 % len(CHART_COLORS)], "borderRadius": 6},
            {"label": "CER không dấu", "data": col(lambda a: a.cer_no_diacritics_corpus),
             "backgroundColor": CHART_COLORS[1], "borderRadius": 6},
            {"label": "WER (âm tiết)", "data": col(lambda a: a.wer_corpus),
             "backgroundColor": CHART_COLORS[2], "borderRadius": 6},
            {"label": "NED", "data": col(lambda a: a.ned_mean),
             "backgroundColor": CHART_COLORS[3], "borderRadius": 6},
        ])
        + _bar_chart("emChart", "Exact Match & 1-NED (cao = tốt)", models, [
            {"label": "Exact Match", "data": col(lambda a: a.exact_match_rate),
             "backgroundColor": CHART_COLORS[3], "borderRadius": 6},
            {"label": "1-NED", "data": col(lambda a: a.accuracy_1_ned),
             "backgroundColor": CHART_COLORS[0], "borderRadius": 6},
        ])
        + _bar_chart("latChart", "Latency (ms)", models, [
            {"label": "p50", "data": col(lambda a: a.latency_p50_ms),
             "backgroundColor": CHART_COLORS[0], "borderRadius": 6},
            {"label": "p95", "data": col(lambda a: a.latency_p95_ms),
             "backgroundColor": CHART_COLORS[2], "borderRadius": 6},
            {"label": "p99", "data": col(lambda a: a.latency_p99_ms),
             "backgroundColor": CHART_COLORS[4], "borderRadius": 6},
        ])
        + _bar_chart("costChart", "Chi phí USD / 1000 ảnh", models, [
            {"label": "USD / 1k ảnh", "data": col(lambda a: a.cost_per_1k_samples),
             "backgroundColor": CHART_COLORS[5], "borderRadius": 6},
        ])
        + slice_js
    )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OCR Benchmark Report — Gemini</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a;
            color: #e2e8f0; padding: 2rem; }}
    h1 {{ color: #38bdf8; margin-bottom: .5rem; }}
    h2 {{ color: #94a3b8; margin: 2.5rem 0 1rem; border-bottom: 1px solid #334155;
          padding-bottom: .5rem; }}
    h3 {{ color: #cbd5e1; margin: 1.5rem 0 .5rem; }}
    .timestamp {{ color: #64748b; margin-bottom: 1rem; }}
    .note {{ background: #1e293b; border-left: 3px solid #38bdf8; padding: .75rem 1rem;
             border-radius: 6px; margin: 1rem 0; font-size: .9rem; color: #94a3b8; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: .9rem; }}
    th {{ background: #1e293b; color: #38bdf8; padding: 10px; text-align: left;
          font-weight: 600; }}
    td {{ padding: 8px 10px; border-bottom: 1px solid #1e293b; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .dim {{ color: #64748b; font-size: .85em; }}
    tr:hover {{ background: #1e293b; }}
    .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin: 1.5rem 0; }}
    .chart-container {{ background: #1e293b; border-radius: 12px; padding: 1.25rem; }}
    .gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(400px, 1fr));
                gap: 1rem; }}
    .sample-card {{ background: #1e293b; border-radius: 8px; padding: 1rem;
                    border-left: 4px solid #ef4444; }}
    .sample-card.best {{ border-left-color: #22c55e; }}
    .sample-header {{ font-weight: 600; color: #94a3b8; margin-bottom: .5rem;
                      font-size: .85rem; }}
    .sample-content pre {{ white-space: pre-wrap; word-break: break-word; font-size: .85rem;
        background: #0f172a; padding: 8px; border-radius: 4px; margin-top: 4px;
        max-height: 150px; overflow-y: auto; }}
    @media (max-width: 900px) {{ .charts {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<h1>📊 OCR Benchmark — chữ viết tay tiếng Việt</h1>
<p class="timestamp">Generated: {timestamp}</p>

<h2>1. Accuracy</h2>
<div class="note">
    <b>CER</b> = corpus-level (tổng edit distance ký tự / tổng ký tự ground truth).
    <b>CER-eq</b> = CER sau khi quy đổi các cách viết tương đương ở cả nhãn lẫn dự đoán
    (<code>2.15</code> ≡ <code>2 &#92;cdot 15</code>, <code>&#92;rightarrow</code> ≡ <code>-&gt;</code>,
    bỏ dấu <code>$</code> và các lệnh <code>&#92;text</code>/<code>&#92;left</code>/<code>&#92;right</code>, "hoá" ≡ "hóa"); không che lỗi đọc thật —
    xem <code>equivalence_key</code> trong src/metrics.py.
    <b>CER không dấu</b> = CER sau khi bỏ toàn bộ dấu thanh/dấu phụ; chênh lệch giữa
    hai cột cho biết <b>% lỗi do dấu</b> — chỉ số quan trọng nhất với tiếng Việt.
    <b>WER</b> tokenize ở mức <b>âm tiết</b> (split theo khoảng trắng, bỏ dấu câu) —
    khi trích dẫn phải ghi rõ là syllable-level WER.
    <b>NED</b> = edit distance / max(len(ref), len(pred)) nên luôn ≤ 1 (ICDAR-style);
    <b>1-NED</b> là dạng "accuracy" tương ứng.
</div>
<table>
<thead><tr>
    <th>Model</th><th>N</th><th>CER ↓</th><th>CER-eq ↓</th><th>CER mean ±std</th><th>CER p90</th>
    <th>CER no-dấu ↓</th><th>% lỗi do dấu</th><th>WER âm tiết ↓</th><th>NED ↓</th>
    <th>1-NED ↑</th><th>Exact ↑</th>
</tr></thead>
<tbody>{acc_rows}</tbody>
</table>
<div class="charts">
    <div class="chart-container"><canvas id="cerChart"></canvas></div>
    <div class="chart-container"><canvas id="emChart"></canvas></div>
</div>

<h2>2. Tốc độ &amp; Chi phí</h2>
<div class="note">
    <b>p50/p95/p99</b> là latency 1 request → dùng để so sánh tốc độ model.
    <b>req/phút thực tế</b> tính theo wall-clock của cả lần chạy nên bị chặn bởi RPM
    free tier + thời gian cooldown khi rotate key, KHÔNG phải giới hạn của model.
    <b>Thinking tokens</b> bị tính theo giá output; nếu tỷ lệ cao thì đặt
    <code>thinking_level: "low"</code> trong config để giảm cả chi phí và latency.
    {html.escape(pricing_note)}
</div>
<table>
<thead><tr>
    <th>Model</th><th>p50 (ms)</th><th>p95 (ms)</th><th>p99 (ms)</th>
    <th>req/phút thực tế</th><th>ký tự/s</th><th>Input tokens</th><th>Output tokens</th>
    <th>Thinking tokens</th><th>token/ảnh</th><th>Tổng $</th><th>$ / 1k ảnh</th>
</tr></thead>
<tbody>{cost_rows}</tbody>
</table>
<div class="charts">
    <div class="chart-container"><canvas id="latChart"></canvas></div>
    <div class="chart-container"><canvas id="costChart"></canvas></div>
</div>

<h2>3. Error profile</h2>
<div class="note">
    ins &gt;&gt; del → model bịa thêm chữ. del &gt;&gt; ins → model đọc thiếu / bỏ sót.
    <b>hallucination</b> = pred dài hơn ref &gt;50% kèm CER cao; <b>truncation</b> =
    pred ngắn hơn ref &gt;40%; <b>refusal</b> = model từ chối đọc.
</div>
<table>
<thead><tr><th>Model</th><th>sub</th><th>ins</th><th>del</th>{err_head}</tr></thead>
<tbody>{err_rows}</tbody>
</table>

<h2>4. Mạnh ở đâu, yếu ở đâu</h2>
<div class="note">
    Mỗi chiều được chia nhóm theo <b>phân vị của chính dataset</b> (low/mid/high) nên
    ngưỡng không bị hardcode. Nhóm nào CER cao hơn = model yếu ở case đó.
    Nếu chạy với <code>--robustness</code> sẽ có thêm chiều "variant ảnh"
    (blur / skew / lowlight / lowres / jpeg_artifact) so với ảnh gốc.
</div>
{slice_html or '<p class="dim">Không đủ dữ liệu để phân tích slice.</p>'}

<h2>5. Sample gallery</h2>
{gallery_html or '<p class="dim">Không có sample.</p>'}

<script>{main_js}</script>
</body>
</html>"""

    output_path.write_text(html_content, encoding="utf-8")
    console.print(f"[dim]  🌐 HTML: {output_path}[/dim]")
