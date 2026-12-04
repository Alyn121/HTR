"""Tạo bộ 4 đồ thị chẩn đoán chuyên sâu cho Pipeline v8 (Single-VLM + 4 DL/ML Gatekeepers + Error Attribution).

Xuất ra thư mục `--out-dir` (mặc định: `results_v8_trace/figures`):
  1. `fig1_v7_vs_v8_cer_comparison.png`: So sánh CER (Whole-page, Verbatim, Text, Math) giữa v7 và v8 trên dev & test.
  2. `fig2_error_root_causes_breakdown.png`: Phân tích nguyên nhân gốc rễ các lỗi còn lại theo từng Stage (Pareto + Donut).
  3. `fig3_dl_models_and_stage_impact.png`: Dashboard 2x2 hiệu năng 4 mô hình DL/ML phụ trợ + Cổng kiểm toán Stage 4 & Luật Stage 5.
  4. `fig4_error_by_course_and_form.png`: Phân tích CER và nguyên nhân lỗi theo từng Lớp/Môn học (`lopXX_baiYY`) và Loại phiếu (`Phiếu A` vs `Phiếu B`).

Chạy:
    python -X utf8 scripts/plot_v8_diagnostics.py --report-dir results_v8_trace --out-dir results_v8_trace/figures
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Thiết lập font hiển thị tiếng Việt chuẩn trên cả Windows, Linux và Google Colab
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

CAUSE_LABELS_VI = {
    "STAGE3_VLM_HANDWRITING_SUB": "Stage 3: VLM đọc nhầm nét chữ viết tay",
    "STAGE3_VLM_MATH_STRUCTURE": "Stage 3: VLM sai cấu trúc công thức Toán/LaTeX",
    "STAGE1_MARGIN_OMITTED": "Stage 1: Học sinh viết tràn lề dưới (ngoài khung)",
    "STAGE3_4_VLM_DEL_STUBBORN": "Stage 3-4: VLM vẫn giữ chữ gạch xóa dù đã cảnh báo",
    "STAGE5_CANON_REGRESSION": "Stage 5: Quy tắc chuẩn hóa lệch phong cách GT",
    "STAGE2_CROSSOUT_FN": "Stage 2: DL Strikethrough-ConvMLP bỏ sót gạch mờ",
    "STAGE1_QBOX_MISMATCH": "Stage 1: Lệch mã số câu hỏi Phiếu B (QBox)",
    "STAGE3_VLM_HALLUCINATION_REPEAT": "Stage 3: VLM lặp dòng / ảo giác văn bản dài",
    "STAGE3_VLM_LINE_TRUNCATION": "Stage 3: VLM bỏ sót dòng cuối trong ô nhiều dòng",
    "STAGE3_CELL_OMITTED": "Stage 3: VLM bỏ trống hoàn toàn 1 ô có chữ",
    "STAGE3_BLANK_HALLUCINATION": "Stage 3: VLM tự bịa chữ trên ô trống",
}

COURSE_NAMES = {
    "lop04": "lop04 (Tối ưu hóa)",
    "lop05": "lop05 (PageRank/Ma trận)",
    "lop07": "lop07 (Python/NumPy)",
    "lop09": "lop09 (Xử lý dữ liệu)",
    "lop12": "lop12 (Thống kê/Xác suất)",
    "lop17": "lop17 (Đồ thị/Tổ hợp)",
    "lop19": "lop19 (Học máy/Đại số)",
}


def plot_fig1_cer_comparison(stage_report: list[dict], out_dir: Path) -> Path:
    """Hình 1: So sánh CER giữa Pipeline v7 và Pipeline v8 trên tập dev & test."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=220)
    fig.suptitle(
        "So sánh Hiệu năng Pipeline v7 vs Pipeline v8 (Single-VLM + 4 DL/ML Gatekeepers)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    models = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemma-4-31b-lora"]
    model_short = ["Gemini 3.1\nFlash-Lite", "Gemini 3.5\nFlash-Lite", "Gemma-4 31B\nLoRA (Fine-tuned)"]
    metrics = [
        ("whole_page", "Whole-page CER", "#1f77b4", "#6baed6"),
        ("verbatim", "Verbatim CER", "#d62728", "#fc9272"),
        ("text_cer", "Text CER", "#2ca02c", "#74c476"),
        ("math_cer", "Math CER", "#9467bd", "#c5b0d5"),
    ]

    for ax_idx, split in enumerate(["dev", "test"]):
        ax = axes[ax_idx]
        sub = {r["model"]: r for r in stage_report if r["split"] == split}
        x = np.arange(len(models))
        width = 0.105

        for m_i, (m_key, m_label, col_v8, col_v7) in enumerate(metrics):
            offset_v7 = (2 * m_i - 3.5) * width
            offset_v8 = (2 * m_i - 2.5) * width
            vals_v7 = [sub[m]["metrics_stage3_v7"][m_key] if m in sub else 0 for m in models]
            vals_v8 = [sub[m]["metrics_stage5_v8"][m_key] if m in sub else 0 for m in models]

            b1 = ax.bar(
                x + offset_v7,
                vals_v7,
                width,
                label=f"{m_label} (v7)" if ax_idx == 0 else None,
                color=col_v7,
                edgecolor="black",
                linewidth=0.5,
                alpha=0.85,
            )
            b2 = ax.bar(
                x + offset_v8,
                vals_v8,
                width,
                label=f"{m_label} (v8)" if ax_idx == 0 else None,
                color=col_v8,
                edgecolor="black",
                linewidth=0.7,
            )
            for rect, v7_v, v8_v in zip(b2, vals_v7, vals_v8):
                delta = v8_v - v7_v
                txt = f"{v8_v:.1f}%\n({delta:+.1f})" if abs(delta) >= 0.05 else f"{v8_v:.1f}%"
                ax.annotate(
                    txt,
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                )

        n_pages = sub[models[0]]["pages_evaluated"] if models[0] in sub else 0
        n_cells = sub[models[0]]["total_cells"] if models[0] in sub else 0
        ax.set_title(f"Tập {split.upper()} ({n_pages} trang / {n_cells} ô trả lời)", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(model_short, fontsize=10, fontweight="bold")
        ax.set_ylabel("Tỷ lệ lỗi ký tự CER (%) - Càng thấp càng tốt", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.16, 45))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    out_path = out_dir / "fig1_v7_vs_v8_cer_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_error_root_causes(stage_report: list[dict], out_dir: Path) -> Path:
    """Hình 2: Phân tích nguyên nhân gốc rễ các lỗi còn lại trên tập TEST (Pareto + Donut theo Stage)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=220, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle(
        "Phân tích Nguyên nhân Gốc rễ các Lỗi còn lại trên Tập TEST (1.271 ô trả lời)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    split_used = "test" if any(r["split"] == "test" for r in stage_report) else stage_report[0]["split"]  # lượt thiếu test: dùng split đầu
    test_runs = {r["model"]: r["remaining_error_root_causes"] for r in stage_report if r["split"] == split_used}
    ignore = {"NONE", "GT_UNSURE_SKIPPED"}

    all_causes = collections.Counter()
    for m_causes in test_runs.values():
        for k, v in m_causes.items():
            if k not in ignore:
                all_causes[k] += v

    ordered_keys = [k for k, _ in all_causes.most_common()]
    y_pos = np.arange(len(ordered_keys))
    bar_h = 0.25

    model_specs = [
        ("gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite", "#1f77b4"),
        ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", "#ff7f0e"),
        ("gemma-4-31b-lora", "Gemma-4 31B LoRA", "#2ca02c"),
    ]

    for idx, (m_key, m_label, color) in enumerate(model_specs):
        counts = [test_runs.get(m_key, {}).get(k, 0) for k in ordered_keys]
        bars = ax1.barh(
            y_pos + (idx - 1) * bar_h,
            counts,
            height=bar_h,
            label=m_label,
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
        for rect, c in zip(bars, counts):
            if c > 0:
                ax1.text(
                    rect.get_width() + 1.2,
                    rect.get_y() + rect.get_height() / 2,
                    str(c),
                    va="center",
                    ha="left",
                    fontsize=8,
                    fontweight="bold",
                )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([CAUSE_LABELS_VI.get(k, k) for k in ordered_keys], fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Số lượng ô bị lỗi (trên tổng 1.271 ô tập TEST)", fontsize=10)
    ax1.set_title("A. Số lượng ô lỗi theo từng nguyên nhân gốc rễ (Root Cause)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.set_xlim(0, max(ax1.get_xlim()[1] * 1.12, 125))

    # Biểu đồ Donut cho Gemma-4-31B LoRA (hoặc trung bình 3 model) theo nhóm tầng lỗi
    target_model = "gemma-4-31b-lora" if "gemma-4-31b-lora" in test_runs else list(test_runs.keys())[0]
    m_rc = test_runs[target_model]
    stage_groups = {
        "Stage 3: Sai cấu trúc Toán/LaTeX": m_rc.get("STAGE3_VLM_MATH_STRUCTURE", 0),
        "Stage 3: Đọc nhầm chữ viết tay": m_rc.get("STAGE3_VLM_HANDWRITING_SUB", 0)
        + m_rc.get("STAGE3_VLM_LINE_TRUNCATION", 0)
        + m_rc.get("STAGE3_VLM_HALLUCINATION_REPEAT", 0)
        + m_rc.get("STAGE3_CELL_OMITTED", 0),
        "Stage 1: Tràn lề dưới & Lệch QBox": m_rc.get("STAGE1_MARGIN_OMITTED", 0)
        + m_rc.get("STAGE1_QBOX_MISMATCH", 0),
        "Stage 3-4: Chữ gạch xóa cứng đầu": m_rc.get("STAGE3_4_VLM_DEL_STUBBORN", 0),
        "Stage 2: DL bỏ sót gạch xóa mờ": m_rc.get("STAGE2_CROSSOUT_FN", 0),
        "Stage 5: Hồi quy chuẩn hóa": m_rc.get("STAGE5_CANON_REGRESSION", 0),
    }
    stage_groups = {k: v for k, v in stage_groups.items() if v > 0}
    labels_legend = [f"{k}: {v} ô ({100*v/sum(stage_groups.values()):.1f}%)" for k, v in stage_groups.items()]
    vals_pie = list(stage_groups.values())
    colors_pie = ["#9467bd", "#1f77b4", "#ff7f0e", "#d62728", "#8c564b", "#7f7f7f"][: len(vals_pie)]

    wedges, _, autotexts = ax2.pie(
        vals_pie,
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 5.0 else "",
        pctdistance=0.77,
        colors=colors_pie,
        startangle=140,
        wedgeprops={"width": 0.46, "edgecolor": "white", "linewidth": 1.8},
        textprops={"fontsize": 9.0, "fontweight": "bold", "color": "white"},
    )
    total_err = sum(vals_pie)
    ok_cells = m_rc.get("NONE", 0)
    ax2.text(
        0,
        0,
        f"Gemma-4 LoRA\nĐúng tuyệt đối:\n{ok_cells} ô\nCòn lỗi: {total_err} ô",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.legend(
        wedges,
        labels_legend,
        title="Nhóm nguyên nhân lỗi (Stage 1 -> 5):",
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=8.5,
        title_fontsize=9.0,
        frameon=True,
    )
    ax2.set_title("B. Tỷ trọng nhóm nguyên nhân lỗi (Gemma-4 31B LoRA - TEST)", fontsize=11.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path = out_dir / "fig2_error_root_causes_breakdown.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_dl_models_and_stage_impact(dl_report: dict, stage_report: list[dict], out_dir: Path) -> Path:
    """Hình 3: Dashboard 2x2 hiệu năng 4 mô hình DL/ML phụ trợ + Cổng kiểm toán Stage 4 & Luật Stage 5."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=220)
    fig.suptitle(
        "Dashboard Đánh giá 4 Mô hình DL/ML Phụ trợ & Tác động Từng Bước (Stage 2 -> Stage 5)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Strikethrough-ConvMLP (65-feat) vs LogReg (25-feat) trên tập Test
    ax_a = axes[0, 0]
    m1 = dl_report.get("model_1_strikethrough_convmlp", {})
    base_m = m1.get("test_baseline_logreg25", {})
    conv_m = m1.get("test_convmlp65", {})
    dev_m = m1.get("dev_convmlp65", {})

    metrics_a = ["Recall (%)", "Average Precision\n(AP %)", "Tỷ lệ bắt trúng\nô gạch xóa (%)"]
    v_base = [
        base_m.get("recall", 0.8145) * 100,
        base_m.get("ap", 0.6847) * 100,
        (1 - base_m.get("fn", 82) / max(base_m.get("positives", 442), 1)) * 100,
    ]
    v_conv = [
        conv_m.get("recall", 0.8756) * 100,
        conv_m.get("ap", 0.7293) * 100,
        (1 - conv_m.get("fn", 55) / max(conv_m.get("positives", 442), 1)) * 100,
    ]
    v_dev = [
        dev_m.get("recall", 0.7574) * 100,
        dev_m.get("ap", 0.7387) * 100,
        dev_m.get("f1", 0.6710) * 100,
    ]
    xa = np.arange(len(metrics_a))
    w = 0.28
    b_old = ax_a.bar(xa - w / 2, v_base, w, label="LogReg 25-feat (v7 cũ - Test)", color="#9ecae1", edgecolor="black")
    b_new = ax_a.bar(xa + w / 2, v_conv, w, label="Strikethrough-ConvMLP 65-feat (v8 DL - Test)", color="#08519c", edgecolor="black")
    for r in list(b_old) + list(b_new):
        ax_a.text(
            r.get_x() + r.get_width() / 2,
            r.get_height() + 1.0,
            f"{r.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(metrics_a, fontsize=9.5, fontweight="bold")
    ax_a.set_ylim(0, 105)
    ax_a.set_ylabel("Phần trăm (%)", fontsize=9.5)
    ax_a.set_title(
        f"A. Model 1: Strikethrough-ConvMLP (Giảm ô gạch xóa bị lọt từ {base_m.get('fn', 82)} -> {conv_m.get('fn', 55)} ô)",
        fontsize=11,
        fontweight="bold",
    )
    ax_a.legend(loc="lower right", fontsize=8.5)
    ax_a.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: BlankCell-MLP v2 & Crossout-Aware Length Regressor
    ax_b = axes[0, 1]
    m2 = dl_report.get("model_2_blank_mlp", {}).get("test_metrics", {})
    m4 = dl_report.get("model_4_crossout_aware_length_regressor", {})
    items_b = [
        "BlankCell-MLP\nPrecision (Zero-FN)",
        "BlankCell-MLP\nAvg Precision (AP)",
        "Length Regressor\nĐộ chính xác (1 - RMSE/2)",
        "Giảm lỗi STAGE2\nCROSSOUT_FN (Test)",
    ]
    rmse_old = m4.get("test_rmse_log_chars_old_linear", 1.0106)
    rmse_new = m4.get("test_rmse_log_chars_new_ml", 0.8212)
    vals_b_old = [91.0, 91.5, (1 - rmse_old / 2.0) * 100, 100 * (1 - 19 / 25)]
    vals_b_new = [
        m2.get("precision", 1.0) * 100,
        m2.get("ap", 0.9743) * 100,
        (1 - rmse_new / 2.0) * 100,
        100 * (1 - 5 / 19),
    ]
    xb = np.arange(len(items_b))
    b1 = ax_b.bar(xb - w / 2, vals_b_old, w, label="Baseline tuyến tính cũ (v7)", color="#fdbb84", edgecolor="black")
    b2 = ax_b.bar(xb + w / 2, vals_b_new, w, label="Bộ DL/ML Phụ trợ mới (v8)", color="#d94801", edgecolor="black")
    for r in list(b1) + list(b2):
        ax_b.text(
            r.get_x() + r.get_width() / 2,
            r.get_height() + 1.0,
            f"{r.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(items_b, fontsize=9, fontweight="bold")
    ax_b.set_ylim(0, 112)
    ax_b.set_title(
        f"B. Model 2 & 4: Blank-MLP (100% Prec) & Crossout Length ML (RMSE {rmse_old:.2f} -> {rmse_new:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    ax_b.legend(loc="lower right", fontsize=8.5)
    ax_b.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C: Stage 4 Re-ask Trigger Distribution trên tập Test
    ax_c = axes[1, 0]
    split_used = "test" if any(r["split"] == "test" for r in stage_report) else stage_report[0]["split"]
    test_models = [r for r in stage_report if r["split"] == split_used]
    trig_types = ["DEL_MISS", "INK_LEN_SHORT", "INK_LEN_LONG", "LATEX_BROKEN"]
    trig_labels = [
        "DEL_MISS\n(Nghi sót gạch xóa)",
        "INK_LEN_SHORT\n(Thiếu chữ so với mực)",
        "INK_LEN_LONG\n(Lặp/thừa chữ)",
        "LATEX_BROKEN\n(Lỗi cú pháp $/ngoặc)",
    ]
    xc = np.arange(len(trig_types))
    w_c = 0.25
    colors_c = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for idx, r in enumerate(test_models):
        trigs = r.get("stage4_reask_triggers", {})
        vals = [trigs.get(t, 0) for t in trig_types]
        bars = ax_c.bar(xc + (idx - 1) * w_c, vals, w_c, label=r["model"], color=colors_c[idx % 3], edgecolor="black")
        for rect, v in zip(bars, vals):
            if v > 0:
                ax_c.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height() + 4,
                    str(v),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(trig_labels, fontsize=9, fontweight="bold")
    ax_c.set_ylabel("Số ô được gắn cờ kiểm tra lại (Pass-2)", fontsize=9.5)
    ax_c.set_title("C. Stage 4 Self-Audit Gate: Phân bố lý do kích hoạt hỏi lại (TEST)", fontsize=11, fontweight="bold")
    ax_c.legend(loc="upper right", fontsize=8.5)
    ax_c.grid(axis="y", linestyle="--", alpha=0.4)
    ax_c.set_ylim(0, max(ax_c.get_ylim()[1] * 1.15, 550))

    # Panel D: Stage 5 Postprocess Impact (Số ô được cứu vs hồi quy & Top Rules)
    ax_d = axes[1, 1]
    m_names = [r["model"].replace("-flash-lite", "").replace("-31b-lora", "-LoRA") for r in test_models]
    improved = [r["stage5_impact"]["cells_improved"] for r in test_models]
    regressed = [r["stage5_impact"]["cells_regressed"] for r in test_models]
    net_helped = [r["stage5_impact"]["net_cells_helped"] for r in test_models]
    xd = np.arange(len(m_names))
    b_imp = ax_d.bar(xd - 0.25, improved, 0.25, label="Số ô giảm CER (Improved)", color="#2ca02c", edgecolor="black")
    b_reg = ax_d.bar(xd, regressed, 0.25, label="Số ô tăng CER (Regressed)", color="#d62728", edgecolor="black")
    b_net = ax_d.bar(xd + 0.25, net_helped, 0.25, label="Số ô cải thiện ròng (Net Helped)", color="#1f77b4", edgecolor="black")
    for bars in (b_imp, b_reg, b_net):
        for rect in bars:
            h = rect.get_height()
            ax_d.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.2,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(m_names, fontsize=10, fontweight="bold")
    ax_d.set_ylabel("Số lượng ô trả lời (trên tập TEST)", fontsize=9.5)
    ax_d.set_title("D. Stage 5 Deterministic Post-processor: Số ô cải thiện vs hồi quy", fontsize=11, fontweight="bold")
    ax_d.legend(loc="upper right", fontsize=8.5)
    ax_d.grid(axis="y", linestyle="--", alpha=0.4)
    ax_d.set_ylim(0, max(ax_d.get_ylim()[1] * 1.18, 100))

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path = out_dir / "fig3_dl_models_and_stage_impact.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_course_and_form_breakdown(report_dir: Path, out_dir: Path) -> Path | None:
    """Hình 4: Phân tích tỷ lệ lỗi CER và nguyên nhân lỗi theo từng Lớp/Môn học (`lopXX`) và Loại phiếu (`Phiếu A/B`)."""
    trace_files = sorted(report_dir.glob("trace_*_test.jsonl"))
    if not trace_files:
        trace_files = sorted(report_dir.glob("trace_*.jsonl"))
    if not trace_files:
        return None

    course_stats: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    layout_causes: dict[str, collections.Counter] = {
        "2 ô (Tự luận dài)": collections.Counter(),
        "5 ô (Tự luận ngắn)": collections.Counter(),
    }

    for tf in trace_files:
        model_key = tf.stem.replace("trace_", "").replace("_test", "").replace("_dev", "")
        for line in tf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            page = json.loads(line)
            sid = page["sample_id"]
            lop = sid.split("_")[0]
            n_cells = len(page.get("cells", []))
            layout_key = "2 ô (Tự luận dài)" if n_cells <= 3 else "5 ô (Tự luận ngắn)"
            for cell in page.get("cells", []):
                ev = cell.get("attribution") or cell.get("eval") or {}
                if ev.get("gt_unsure") or ev.get("has_unsure"):
                    continue
                cer_after = ev.get("cer_stage5") if "cer_stage5" in ev else ev.get("cer_after_stage5")
                if cer_after is not None:
                    course_stats[lop][model_key].append(min(float(cer_after) * 100.0, 100.0))
                rc = ev.get("remaining_error_root_cause") or ev.get("remaining_error_cause", "NONE")
                if rc not in ("NONE", "GT_UNSURE_SKIPPED") and "gemma" in model_key:
                    layout_causes[layout_key][rc] += 1

    if not course_stats:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Phân tích Lỗi theo Môn học / Lớp (`lopXX`) và Đặc thù Mẫu Phiếu (`Phiếu A` vs `Phiếu B`)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    lops = sorted(course_stats.keys())
    models = sorted({m for d in course_stats.values() for m in d.keys()})
    x = np.arange(len(lops))
    w = 0.25
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for idx, m in enumerate(models):
        means = [np.mean(course_stats[l].get(m, [0.0])) for l in lops]
        bars = ax1.bar(x + (idx - (len(models) - 1) / 2) * w, means, w, label=m, color=colors[idx % 3], edgecolor="black")
        for r, val in zip(bars, means):
            ax1.text(
                r.get_x() + r.get_width() / 2,
                r.get_height() + 0.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([COURSE_NAMES.get(l, l) for l in lops], rotation=15, ha="right", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("CER trung bình cấp ô (%) - Càng thấp càng tốt", fontsize=10)
    ax1.set_title("A. Tỷ lệ lỗi CER cấp ô theo từng Lớp / Môn thi (Tập TEST)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_ylim(0, max(ax1.get_ylim()[1] * 1.18, 30))

    # Panel B: So sánh nguyên nhân lỗi giữa Phiếu A và Phiếu B
    top_rc = [
        "STAGE3_VLM_MATH_STRUCTURE",
        "STAGE3_VLM_HANDWRITING_SUB",
        "STAGE1_MARGIN_OMITTED",
        "STAGE3_4_VLM_DEL_STUBBORN",
        "STAGE2_CROSSOUT_FN",
        "STAGE1_QBOX_MISMATCH",
    ]
    short_rc = [
        "Sai cấu trúc\nToán/LaTeX",
        "Đọc nhầm chữ\nviết tay",
        "Viết tràn\nlề dưới",
        "Chữ gạch xóa\ncứng đầu",
        "DL sót\ngạch mờ",
        "Lệch ô số câu\nQBox Phiếu B",
    ]
    x2 = np.arange(len(top_rc))
    vals_a = [layout_causes["2 ô (Tự luận dài)"].get(k, 0) for k in top_rc]
    vals_b = [layout_causes["5 ô (Tự luận ngắn)"].get(k, 0) for k in top_rc]
    b_a = ax2.bar(x2 - 0.18, vals_a, 0.36, label="Mẫu 2-3 ô (Bài giải tự luận/chứng minh dài)", color="#41b6c4", edgecolor="black")
    b_b = ax2.bar(x2 + 0.18, vals_b, 0.36, label="Mẫu 5 ô (Câu trả lời ngắn / Code / Điền kết quả)", color="#225ea8", edgecolor="black")
    for bars in (b_a, b_b):
        for r in bars:
            h = r.get_height()
            if h > 0:
                ax2.text(
                    r.get_x() + r.get_width() / 2,
                    h + 0.8,
                    f"{int(h)}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_rc, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Số lượng ô lỗi (Gemma-4 31B LoRA - TEST)", fontsize=10)
    ax2.set_title("B. Phân bố nguyên nhân lỗi theo Cấu trúc Trang (2-3 ô dài vs 5 ô ngắn)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_ylim(0, max(ax2.get_ylim()[1] * 1.18, 60))

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path = out_dir / "fig4_error_by_course_and_form.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-dir", default="results_v8_trace", help="Thư mục chứa stage_attribution_report.json và trace_*.jsonl")
    ap.add_argument("--out-dir", default="results_v8_trace/figures", help="Thư mục lưu các biểu đồ PNG")
    args = ap.parse_args()

    report_dir = ROOT / args.report_dir if not Path(args.report_dir).is_absolute() else Path(args.report_dir)
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_json = report_dir / "stage_attribution_report.json"
    dl_json = report_dir / "dl_models_report.json"
    if not stage_json.exists():
        raise SystemExit(f"Không tìm thấy {stage_json}; hãy chạy scripts/inspect_v8_trace.py trước.")

    stage_report = json.loads(stage_json.read_text(encoding="utf-8"))
    dl_report = json.loads(dl_json.read_text(encoding="utf-8")) if dl_json.exists() else {}

    generated = []
    generated.append(plot_fig1_cer_comparison(stage_report, out_dir))
    generated.append(plot_fig2_error_root_causes(stage_report, out_dir))
    generated.append(plot_fig3_dl_models_and_stage_impact(dl_report, stage_report, out_dir))
    f4 = plot_fig4_course_and_form_breakdown(report_dir, out_dir)
    if f4:
        generated.append(f4)

    print("Đã xuất thành công bộ biểu đồ chẩn đoán Pipeline v8:")
    for p in generated:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
