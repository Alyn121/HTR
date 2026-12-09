"""Tạo bộ biểu đồ so sánh toàn diện TẤT CẢ các mô hình đã thử nghiệm trong khóa luận.

Nguồn số liệu đã đối chiếu và xác minh:
  - GĐ1 (Viet-Handwriting): E1 (143 val), E2 (3.048 ảnh chung), E3 (91 ảnh), E4 (551/3.000 ảnh).
  - GĐ2 (Phiếu bài giải, 2.174 trang; test = 518 trang, dev = 132 trang, train = 1.524 trang):
      * Drive KLTN/results_1026_v8/a100_all_v1/decisions.json & gemma_full/predictions.jsonl
      * e24_exact_metrics.json (tính chính xác CER/WER/DES/KTC95%/theo lớp/phân bố trang từ dự đoán E24)
      * E15–E24 (Gemma 4 31B, Gemini 3.1/3.5 Flash-Lite, OCRia-1, Qwen3-VL-8B, LightOnOCR-3-1B, Qwen3.5-0.8B)
      * Mô hình phụ trợ phát hiện nét gạch xóa (Heil DenseNet121, Logistic E10, ConvMLP, U-Net v1, U-Net v2)

Chạy:
    python -X utf8 scripts/thesis_all_models_charts.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIRS = [
    ROOT / "docs/thesis/charts_all_models",
    ROOT / "docs/thesis/latex_moi/figures",
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

# Bảng màu học thuật độ tương phản cao, thân thiện mù màu (light mode)
NAVY = "#1b4965"
BLUE = "#2a78d6"
TEAL = "#179e72"
ORANGE = "#e66b2d"
PURPLE = "#6f5cc3"
CRIMSON = "#c94242"
SLATE = "#7a8694"
LIGHT_GRAY = "#cbd2d9"
INK = "#111827"
INK2 = "#4b5563"
GRID = "#e5e7eb"
SURF = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.edgecolor": "#9ca3af",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.facecolor": SURF,
    "axes.facecolor": SURF,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
})


def vn(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def save_all(fig, name: str):
    for d in OUT_DIRS:
        fig.savefig(d / f"{name}.pdf")
        fig.savefig(d / f"{name}.png", dpi=260)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


# =====================================================================
# 1. BIỂU ĐỒ TỔNG HỢP TOÀN BỘ MÔ HÌNH ĐÃ THỬ NGHIỆM (GĐ1 + GĐ2)
# =====================================================================
def plot_master_all_models():
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.2, 8.6),
        gridspec_kw={"height_ratios": [1.0, 2.25], "hspace": 0.34},
    )

    # --- Panel (a): Giai đoạn 1 — Viet-Handwriting ---
    s1_models = [
        "Gemini 3.1 Flash-Lite",
        "Gemini 3.5 Flash-Lite",
        "Gemma 4 31B",
        "Gemini 3.6 Flash",
        "Gemini 3.5 Flash",
    ]
    e1_val = [37.25, 33.54, np.nan, 36.25, 36.62]       # E1: 143 val, 1 câu lệnh chung
    e2_full = [19.93, 21.18, 23.78, np.nan, np.nan]     # E2: 3.048 ảnh chung, câu lệnh thể loại
    e4_tile = [14.64, 16.99, 15.21, np.nan, np.nan]     # E4: ghép đa tỉ lệ (551 ảnh chung)

    y = np.arange(len(s1_models))
    h = 0.25
    series_s1 = [
        ("E1: 1 câu lệnh chung (143 ảnh val)", e1_val, LIGHT_GRAY, -h),
        ("E2: Câu lệnh theo thể loại, nguyên trang (3.048 ảnh chung)", e2_full, BLUE, 0.0),
        ("E4: Ghép đa tỉ lệ + suy luận high (551 ảnh chung)", e4_tile, TEAL, h),
    ]
    for label, vals, col, offset in series_s1:
        for i, v in enumerate(vals):
            if np.isnan(v):
                continue
            ax1.barh(
                y[i] + offset, v, height=h * 0.92, color=col,
                edgecolor=SURF, linewidth=0.7,
                label=label if (i == 0 or (label.startswith("E4") and i == 0)) else None,
            )
            ax1.text(
                v + 0.55, y[i] + offset, f"{vn(v, 2)}%",
                va="center", ha="left", fontsize=7.8,
                fontweight="bold" if col == TEAL else "normal", color=INK,
            )
    # Fix clean legend handles — đặt phía trên Panel (a) để không đè cột Gemini 3.5/3.6 Flash
    handles_s1 = [
        mpatches.Patch(color=LIGHT_GRAY, label="E1: 1 câu lệnh chung (143 ảnh val)"),
        mpatches.Patch(color=BLUE, label="E2: Câu lệnh theo thể loại, nguyên trang (3.048 ảnh chung)"),
        mpatches.Patch(color=TEAL, label="E4: Ghép đa tỉ lệ + suy luận high (551 ảnh chung)"),
    ]
    ax1.set_yticks(y, s1_models)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 44.5)
    ax1.set_xlabel("CER mức kho (%) — thấp hơn là tốt hơn")
    ax1.set_title("(a) Giai đoạn 1 — Văn bản viết tay tự do (Viet-Handwriting, zero-shot): toàn bộ 5 mô hình", pad=38)
    ax1.grid(axis="y", visible=False)
    ax1.legend(handles=handles_s1, loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=7.6, ncol=2, columnspacing=1.2)

    # --- Panel (b): Giai đoạn 2 — Phiếu bài giải (518 trang test) ---
    s2_rows = [
        ("Gemma 4 31B — Cấu hình cuối (E24: U-Net v2 + nới + bối cảnh đề)", 8.97, NAVY, True),
        ("Gemma 4 31B — Che vùng gạch toàn trang (E20, âm tính toàn tập)", 9.34, "#4b7b99", False),
        ("Gemma 4 31B — Đề xuất không bối cảnh đề (E19: U-Net v1)", 9.40, BLUE, True),
        ("Gemma 4 31B — Đề xuất cơ sở (E16: LoRA + 4 mô hình nhỏ + chuẩn hóa)", 9.48, "#5c9be0", False),
        ("Gemma 4 31B — E16 + thêm LoRA phần thị giác (E17)", 9.60, "#84b4e8", False),
        ("Gemma 4 31B — E16 + khung đỏ & <del> (E18)", 9.66, "#9cc2eb", False),
        ("Gemma 4 31B — Tinh chỉnh QLoRA + pipeline v7", 9.92, "#b5d1f0", False),
        ("Gemini 3.1 Flash-Lite — API qua phương pháp đề xuất (E19)", 10.76, ORANGE, False),
        ("OCRia-1 (4B) — LoRA + E24 (U-Net v2 + nới + bối cảnh đề)", 11.20, TEAL, False),
        ("OCRia-1 (4B) — LoRA đọc từng ô (E21)", 11.73, "#54c29a", False),
        ("Gemini 3.5 Flash-Lite — API qua phương pháp đề xuất (E19)", 11.75, "#f29b68", False),
        ("Qwen3-VL-8B — LoRA + E24 (U-Net v2 + bối cảnh đề)", 12.07, PURPLE, False),
        ("Qwen3-VL-8B — LoRA đọc từng ô (E21)", 13.65, "#9c8ed9", False),
        ("LightOnOCR-3-1B — LoRA độ phân giải gốc 2352px (E24 mốc)", 14.19, "#2d9cdb", False),
        ("Gemma 4 31B — Baseline (gốc, 1 ảnh nguyên trang, không xử lý)", 14.63, SLATE, False),
        ("LightOnOCR-3-1B — LoRA-HR + E24 (U-Net cũ + nới + bối cảnh đề)", 14.86, "#7ac0e8", False),
        ("Qwen3-VL-8B — Chưa tinh chỉnh (zero-shot, 516/518 trang)", 19.81, LIGHT_GRAY, False),
        ("OCRia-1 (4B) — Chưa tinh chỉnh (zero-shot)", 24.25, LIGHT_GRAY, False),
        ("LightOnOCR-3-1B — Chưa tinh chỉnh (zero-shot, 1540px)", 50.22, LIGHT_GRAY, False),
    ]
    labels_s2 = [r[0] for r in s2_rows]
    vals_s2 = [r[1] for r in s2_rows]
    cols_s2 = [r[2] for r in s2_rows]
    bold_s2 = [r[3] for r in s2_rows]

    y2 = np.arange(len(s2_rows))
    ax2.barh(y2, vals_s2, height=0.68, color=cols_s2, edgecolor=SURF, linewidth=0.6)
    ax2.axvline(14.63, color=SLATE, linestyle="--", linewidth=0.95, alpha=0.85)
    ax2.text(
        15.15, 2.3, "Mốc baseline gốc\n(14,63%)",
        fontsize=7.6, fontweight="bold", color=INK2, va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.6),
    )

    for i, (v, is_b) in enumerate(zip(vals_s2, bold_s2)):
        suffix = " (tốt nhất)" if i == 0 else ""
        ax2.text(
            v + 0.55, i, f"{vn(v, 2)}%{suffix}",
            va="center", ha="left", fontsize=7.6,
            fontweight="bold" if is_b else "normal",
            color=NAVY if i == 0 else INK,
        )

    ax2.set_yticks(y2, labels_s2, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 58.5)
    ax2.set_xlabel("CER chuẩn hóa trên 518 trang test độc lập (%) — thấp hơn là tốt hơn")
    ax2.set_title("(b) Giai đoạn 2 — Phiếu bài giải viết tay (518 trang test, 7 lớp người viết mới): toàn bộ cấu hình")
    ax2.grid(axis="y", visible=False)

    # Callout box cho 2 mô hình thăm dò ngoài thang chính
    note = (
        "Hai mô hình thăm dò ngoài thang chính:\n"
        "• Qwen3.5-0.8B (zero-shot, 518 trang test): CER 440,68% (sụp đổ lặp nặng; dev 625,62%)\n"
        "• Gemma 4 26B-A4B-it (v3 thăm dò, n = 6 trang): CER 15,04% (dừng sớm để chọn bản 31B)"
    )
    ax2.text(
        0.985, 0.25, note, transform=ax2.transAxes,
        ha="right", va="bottom", fontsize=7.5, color=INK,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.8),
    )

    handles_s2 = [
        mpatches.Patch(color=NAVY, label="Gemma 4 31B (PP đề xuất / E16–E24)"),
        mpatches.Patch(color=ORANGE, label="Gemini 3.1 / 3.5 Flash-Lite (API)"),
        mpatches.Patch(color=TEAL, label="OCRia-1 4B (LoRA / E24)"),
        mpatches.Patch(color=PURPLE, label="Qwen3-VL-8B (LoRA / E24)"),
        mpatches.Patch(color="#2d9cdb", label="LightOnOCR-3-1B HR (LoRA / E24)"),
        mpatches.Patch(color=LIGHT_GRAY, label="Chưa tinh chỉnh (zero-shot / baseline)"),
    ]
    ax2.legend(handles=handles_s2, loc="lower right", bbox_to_anchor=(0.99, 0.42), fontsize=7.5, ncol=1)

    save_all(fig, "chart_all_models_master")


# =====================================================================
# 2. TIẾN TRIỂN CER & WER TRÊN TẬP TEST QUA 3 MỐC (ZERO-SHOT -> LORA/E19 -> E24)
# =====================================================================
def plot_s2_progression():
    models = [
        "Gemma 4 31B\n(31B, trang+ô)",
        "Gemini 3.1\nFlash-Lite (API)",
        "OCRia-1\n(4B, từng ô)",
        "Gemini 3.5\nFlash-Lite (API)",
        "Qwen3-VL-8B\n(8B, từng ô)",
        "LightOnOCR-3-1B\n(1B, từng ô)",
    ]
    # CER chuẩn hóa test (518 trang)
    cer_zs   = [14.63, np.nan, 24.25, np.nan, 19.81, 50.22]
    cer_mid  = [9.40,  10.76,  11.73, 11.75,  13.65, 14.19]  # E19 / E21 LoRA (LightOnOCR = LoRA-HR 2352px)
    cer_e24  = [8.97,  np.nan, 11.20, np.nan, 12.07, 14.86]

    # WER chuẩn hóa test (518 trang)
    wer_zs   = [29.62, np.nan, 45.45, np.nan, 37.09, 74.53]
    wer_mid  = [21.22, 21.88,  23.94, 23.72,  23.25, 26.31]
    wer_e24  = [18.99, np.nan, 21.56, np.nan, 22.18, 24.19]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    y = np.arange(len(models))
    h = 0.25

    for ax, zs, mid, e24, xlabel, title, xlim in [
        (ax1, cer_zs, cer_mid, cer_e24, "CER chuẩn hóa trên 518 trang test (%)",
         "(a) CER chuẩn hóa: Chưa tinh chỉnh → E19/LoRA → E24", (0, 58)),
        (ax2, wer_zs, wer_mid, wer_e24, "WER chuẩn hóa trên 518 trang test (%)",
         "(b) WER chuẩn hóa: Chưa tinh chỉnh → E19/LoRA → E24", (0, 84)),
    ]:
        for i in range(len(models)):
            if not np.isnan(zs[i]):
                ax.barh(y[i] - h, zs[i], height=h * 0.9, color=LIGHT_GRAY, edgecolor=SURF)
                ax.text(zs[i] + 0.6, y[i] - h, vn(zs[i], 2), va="center", ha="left", fontsize=7.6, color=INK2)
            if not np.isnan(mid[i]):
                ax.barh(y[i], mid[i], height=h * 0.9, color=BLUE, edgecolor=SURF)
                ax.text(mid[i] + 0.6, y[i], vn(mid[i], 2), va="center", ha="left", fontsize=7.6, color=INK)
            if not np.isnan(e24[i]):
                col_e = CRIMSON if (ax is ax1 and e24[i] > mid[i]) else TEAL
                ax.barh(y[i] + h, e24[i], height=h * 0.9, color=col_e, edgecolor=SURF)
                ax.text(
                    e24[i] + 0.6, y[i] + h, vn(e24[i], 2),
                    va="center", ha="left", fontsize=7.8, fontweight="bold", color=col_e,
                )
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)

    ax1.set_yticks(y, models, fontsize=8.3)
    ax1.invert_yaxis()

    handles = [
        mpatches.Patch(color=LIGHT_GRAY, label="Chưa tinh chỉnh / Baseline gốc"),
        mpatches.Patch(color=BLUE, label="E19 (PP đề xuất) / LoRA cơ sở (LightOnOCR: LoRA-HR 2352px)"),
        mpatches.Patch(color=TEAL, label="Cập nhật E24 (+ U-Net v2 / nới / bối cảnh đề) — giảm lỗi"),
        mpatches.Patch(color=CRIMSON, label="Cập nhật E24 — tăng CER nhẹ (LightOnOCR test)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8.0)
    fig.tight_layout()
    save_all(fig, "chart_s2_progression_cer_wer")

    # Cũng cập nhật luôn r_bench (biểu đồ nâng cấp thay thế bản cũ có chữ "chưa đánh giá" đè trục)
    fig2, ax = plt.subplots(figsize=(8.6, 4.1))
    m_short = ["Gemma 4 31B", "Gemini 3.1\nFlash-Lite", "OCRia-1\n(4B)", "Gemini 3.5\nFlash-Lite", "Qwen3-VL-8B", "LightOnOCR\n3-1B"]
    x = np.arange(len(m_short))
    w = 0.26
    for i in range(len(m_short)):
        if not np.isnan(cer_zs[i]):
            ax.bar(x[i] - w, cer_zs[i], width=w * 0.92, color=LIGHT_GRAY, edgecolor=SURF)
            ax.text(x[i] - w, cer_zs[i] + 0.7, vn(cer_zs[i], 2), ha="center", va="bottom", fontsize=7.4, color=INK2)
        ax.bar(x[i], cer_mid[i], width=w * 0.92, color=BLUE, edgecolor=SURF)
        ax.text(x[i], cer_mid[i] + 0.7, vn(cer_mid[i], 2), ha="center", va="bottom", fontsize=7.5, color=INK, fontweight="bold" if i in (1, 3) else "normal")
        if not np.isnan(cer_e24[i]):
            col_e = CRIMSON if cer_e24[i] > cer_mid[i] else TEAL
            ax.bar(x[i] + w, cer_e24[i], width=w * 0.92, color=col_e, edgecolor=SURF)
            ax.text(x[i] + w, cer_e24[i] + 0.7, vn(cer_e24[i], 2), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col_e)
    ax.set_xticks(x, m_short, fontsize=8.4)
    ax.set_ylabel("CER chuẩn hóa trên 518 trang test (%)")
    ax.set_ylim(0, 56.5)
    ax.grid(axis="x", visible=False)
    ax.set_title("So sánh CER chuẩn hóa trên 518 trang test: chưa tinh chỉnh, LoRA/E19 và cập nhật E24")
    ax.legend(handles=handles, loc="upper left", fontsize=7.6)
    fig2.tight_layout()
    save_all(fig2, "r_bench")


# =====================================================================
# 3. BÓC TÁCH E24 TRÊN DEV & CHUYỂN HÓA SANG TEST/TRAIN CHO 4 MÔ HÌNH MỞ
# =====================================================================
def plot_e24_ablation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): 6 bước bóc tách trên 132 trang dev (từ Drive decisions.json)
    stages = ["Mốc E19\n(U-Net v1)", "U-Net v2", "Nới che\n(U-Net v1)", "U-Net v2\n+ nới che", "+ Bảng\nký hiệu", "+ Bối cảnh\nđầy đủ"]
    x = np.arange(len(stages))
    trajs = {
        "Gemma 4 31B (đọc trang)":   ([7.23, 7.58, 7.31, 6.95, 6.07, 5.65], NAVY, "o"),
        "Qwen3-VL-8B (LoRA, ô)":     ([7.25, 6.93, 7.51, 7.36, 6.56, 6.39], PURPLE, "s"),
        "OCRia-1 4B (LoRA, ô)":      ([8.40, 8.16, 7.75, 7.68, 6.72, 6.63], TEAL, "^"),
        "LightOnOCR-HR (LoRA, ô)":   ([8.77, 8.90, 8.01, 8.02, 7.83, 7.66], ORANGE, "D"),
    }
    ax1.axvspan(3.5, 5.5, color="#f0fdf4", alpha=0.75, zorder=0)
    ax1.axvline(3.5, color="#86efac", linestyle="--", linewidth=1.0, zorder=1)
    ax1.text(1.5, 9.25, "Giai đoạn A: cách che nét gạch", ha="center", fontsize=8.0, color=INK2, style="italic")
    ax1.text(4.5, 9.25, "Giai đoạn B:\nbối cảnh đề", ha="center", fontsize=8.0, color="#166534", style="italic")

    offsets = {
        "Gemma 4 31B (đọc trang)": [(-0.08, -0.32), (0, 0.22),  (0, -0.30), (0, -0.30), (0, -0.30), (0, -0.30)],
        "Qwen3-VL-8B (LoRA, ô)":   [(0.12, 0.24),   (0, -0.30), (-0.18, 0.22), (0, -0.25), (0, -0.26), (0, -0.26)],
        "OCRia-1 4B (LoRA, ô)":    [(0, -0.30),     (0, 0.22),  (0.30, 0.14), (0, 0.20),  (0, 0.21),  (0, 0.21)],
        "LightOnOCR-HR (LoRA, ô)": [(0, 0.22),      (0, 0.22),  (0, 0.22),  (0, 0.22),  (0, 0.22),  (0, 0.22)],
    }
    for name, (vals, col, mk) in trajs.items():
        ax1.plot(x, vals, color=col, marker=mk, markersize=6, linewidth=2.0, label=name, zorder=3)
        for xi, vi, (dx, dy) in zip(x, vals, offsets[name]):
            ax1.text(xi + dx, vi + dy, vn(vi, 2), ha="center", va="center", fontsize=7.0, color=col, fontweight="bold" if xi in (0, 5) else "normal")

    ax1.set_xticks(x, stages, fontsize=7.8)
    ax1.set_ylim(5.0, 9.65)
    ax1.set_ylabel("CER chuẩn hóa trên 132 trang dev (%)")
    ax1.set_title("(a) Chọn cấu hình hai giai đoạn trên dev (E24)")
    ax1.legend(loc="lower left", fontsize=7.5, ncol=1)

    # Panel (b): Chênh lệch (E24 - Mốc E19) trên Dev, Test, Train
    m_names = ["Gemma 4\n31B", "OCRia-1\n(4B)", "Qwen3-VL\n8B", "LightOnOCR\n3-1B HR"]
    d_dev   = [-1.60, -1.77, -0.86, -1.11]
    d_test  = [-0.43, -0.73, -1.45, +0.67]
    d_train = [+0.01, -0.33, np.nan, -0.36]

    xm = np.arange(len(m_names))
    w = 0.25
    ax2.axhline(0, color=INK, linewidth=0.9)
    for idx, (label, vals, col, off) in enumerate([
        ("Dev (132 trang, có đề)", d_dev, BLUE, -w),
        ("Test (518 trang, có đề)", d_test, TEAL, 0.0),
        ("Train (1.524 trang, không đề)", d_train, SLATE, w),
    ]):
        for i, v in enumerate(vals):
            if np.isnan(v):
                ax2.text(xm[i] + off, 0.08, "—", ha="center", va="bottom", fontsize=8, color=INK2)
                continue
            bar_col = CRIMSON if (label.startswith("Test") and v > 0) else col
            ax2.bar(xm[i] + off, v, width=w * 0.9, color=bar_col, edgecolor=SURF, label=label if i == 0 else None)
            va = "top" if v < 0 else "bottom"
            pad = -0.05 if v < 0 else 0.05
            sign = "+" if v > 0 else "−"
            ax2.text(
                xm[i] + off, v + pad, f"{sign}{vn(abs(v), 2)}",
                ha="center", va=va, fontsize=7.1,
                fontweight="bold" if label.startswith("Test") else "normal",
                color=bar_col if label.startswith("Test") else INK,
            )

    ax2.set_xticks(xm, m_names, fontsize=8.0)
    ax2.set_ylim(-2.15, 1.1)
    ax2.set_ylabel("Thay đổi CER chuẩn hóa: E24 − Mốc (điểm %)")
    ax2.set_title("(b) Chênh lệch E24 so với mốc trên 3 tập")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="lower right", fontsize=7.4)

    fig.tight_layout()
    save_all(fig, "chart_e24_ablation_all")


# =====================================================================
# 4. PHÂN TÁCH PHẦN CHỮ VS CÔNG THỨC & BIÊN PARETO QUY MÔ / TÀI NGUYÊN
# =====================================================================
def plot_text_math_and_tradeoff():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): CER phần chữ vs CER phần công thức trên 518 trang test
    sys_names = [
        "Gemma 4 31B\n(E24 cuối)",
        "Gemma 4 31B\n(E19)",
        "OCRia-1 4B\n(LoRA + E24)",
        "Qwen3-VL-8B\n(LoRA E21)",
        "Gemini 3.1\nFlash-Lite",
        "Gemini 3.5\nFlash-Lite",
        "LightOnOCR\n(zero-shot)",
    ]
    cer_txt  = [7.33, 8.04, 9.81, 7.68, 12.20, 14.56, 65.44]
    cer_math = [29.67, 29.35, 30.16, 35.14, 39.73, 45.97, 71.32]

    y = np.arange(len(sys_names))
    h = 0.34
    ax1.barh(y - h / 2, cer_txt, height=h, color=BLUE, edgecolor=SURF, label="CER phần chữ (%)")
    ax1.barh(y + h / 2, cer_math, height=h, color=ORANGE, edgecolor=SURF, label="CER phần công thức (%)")
    for i, (vt, vm) in enumerate(zip(cer_txt, cer_math)):
        ax1.text(vt + 0.8, y[i] - h / 2, vn(vt, 2), va="center", ha="left", fontsize=7.4, fontweight="bold" if i == 0 else "normal", color=NAVY)
        ax1.text(vm + 0.8, y[i] + h / 2, vn(vm, 2), va="center", ha="left", fontsize=7.4, fontweight="bold" if i == 1 else "normal", color="#9a3412")

    ax1.set_yticks(y, sys_names, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 81)
    ax1.set_xlabel("CER trên 518 trang test (%)")
    ax1.set_title("(a) Tách CER phần chữ và CER phần công thức")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel (b): Pareto Quy mô tham số (tỉ, log) vs CER test (%) + đường tham chiếu Gemini API
    pts_open = [
        ("LightOnOCR-HR\n(1B, GPU 16GB)", 1.0, 14.19, "#2d9cdb", (8, 7), "left", False),
        ("OCRia-1 LoRA\n(4B, GPU 16GB)", 4.0, 11.73, "#54c29a", (6, 20), "left", True),
        ("OCRia-1 E24\n(4B, có đề)", 4.0, 11.20, TEAL, (-9, -2), "right", False),
        ("Qwen3-VL LoRA\n(8B, GPU 24GB)", 8.0, 13.65, "#9c8ed9", (8, 4), "left", False),
        ("Qwen3-VL E24\n(8B, có đề)", 8.0, 12.07, PURPLE, (8, -2), "left", False),
        ("Gemma 4 E19\n(31B, A100 80GB)", 31.0, 9.40, BLUE, (4, 15), "center", True),
        ("Gemma 4 E24\n(31B, có đề)", 31.0, 8.97, NAVY, (-10, -15), "right", False),
    ]
    ax2.plot([1.0, 4.0, 31.0], [14.19, 11.73, 9.40], color=BLUE, linestyle="-", linewidth=1.3, alpha=0.55, label="Biên Pareto (không bối cảnh đề)")
    ax2.plot([4.0, 31.0], [11.20, 8.97], color=NAVY, linestyle="--", linewidth=1.3, alpha=0.75, label="Biên Pareto (có bối cảnh đề, E24)")

    # Đường tham chiếu Gemini API (nhãn đặt hoàn toàn bên trái vùng trống x=0.84..2.3)
    ax2.axhline(10.76, color=ORANGE, linestyle=":", linewidth=1.5)
    ax2.text(0.84, 10.58, "Gemini 3.1 API: 10,76%\n(p50 10,35 s)", fontsize=7.0, color="#b45309", va="top", ha="left")
    ax2.axhline(11.75, color="#f29b68", linestyle=":", linewidth=1.2)
    ax2.text(0.84, 11.88, "Gemini 3.5 API: 11,75%\n(p50 11,45 s)", fontsize=7.0, color="#c2410c", va="bottom", ha="left")

    for name, params, cer_v, col, (ox, oy), align, use_arrow in pts_open:
        is_best = "E24" in name and "Gemma" in name
        ax2.scatter(params, cer_v, s=110 if is_best else 75, color=col, edgecolor=SURF, linewidth=1.5, zorder=4)
        kw = dict(arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8)) if use_arrow else {}
        ax2.annotate(
            f"{name.splitlines()[0]}: {vn(cer_v, 2)}%",
            (params, cer_v), xytext=(ox, oy), textcoords="offset points",
            ha=align, va="center",
            fontsize=7.1, fontweight="bold" if is_best else "normal", color=INK, **kw
        )

    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 4, 8, 16, 31], ["1B", "2B", "4B", "8B", "16B", "31B"])
    ax2.set_xlim(0.78, 52)
    ax2.set_ylim(8.1, 15.6)
    ax2.set_xlabel("Quy mô tham số mô hình tự lưu trữ (thang log)")
    ax2.set_ylabel("CER chuẩn hóa trên 518 trang test (%)")
    ax2.set_title("(b) Đánh đổi quy mô – độ chính xác và biên Pareto")
    ax2.legend(loc="upper right", fontsize=7.3)

    fig.tight_layout()
    save_all(fig, "chart_text_math_and_tradeoff")


# =====================================================================
# 5. TIẾN HÓA GEMMA 4 31B THEO 7 LỚP TEST & PHÂN BỐ CER TOÀN TẬP
# =====================================================================
def plot_gemma_evolution_and_dist():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel (a): 7 lớp test từ e24_exact_metrics.json
    lops = ["lop05\n(100p)", "lop04\n(124p)", "lop14\n(88p)", "lop11\n(54p)", "lop23\n(39p)", "lop22\n(60p)", "lop19\n(53p)"]
    b0  = [20.42, 15.95, 12.45, 9.73, 9.16, 6.43, 9.23]
    e16 = [13.87, 11.47, 6.63,  6.40, 4.10, 3.00, 1.79]
    e19 = [13.69, 11.30, 6.60,  6.07, 4.23, 3.33, 2.04]
    e24 = [13.78, 11.03, 6.23,  3.30, 3.93, 2.43, 1.58]

    x = np.arange(len(lops))
    w = 0.20
    ax1.bar(x - 1.5 * w, b0,  width=w, color=LIGHT_GRAY, edgecolor=SURF, label="Baseline (14,63%)")
    ax1.bar(x - 0.5 * w, e16, width=w, color="#84b4e8",  edgecolor=SURF, label="E16 cơ sở (9,48%)")
    ax1.bar(x + 0.5 * w, e19, width=w, color=BLUE,       edgecolor=SURF, label="E19 U-Net v1 (9,40%)")
    ax1.bar(x + 1.5 * w, e24, width=w, color=NAVY,       edgecolor=SURF, label="E24 cuối (8,97%)")

    for i in range(len(lops)):
        ax1.text(x[i] - 1.5 * w, b0[i] + 0.35, vn(b0[i] + 1e-9, 1), ha="center", va="bottom", fontsize=6.7, color=INK2)
        ax1.text(x[i] + 1.5 * w, e24[i] + 0.35, vn(e24[i] + 1e-9, 1), ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)

    ax1.annotate(
        "lop11: giảm mạnh\n6,07% → 3,30%",
        xy=(3 + 1.5 * w, 5.2), xytext=(3.65, 11.5),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=7.4, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fdf4", edgecolor="#86efac"),
    )
    ax1.set_xticks(x, lops, fontsize=7.9)
    ax1.set_ylim(0, 23.2)
    ax1.set_ylabel("CER chuẩn hóa (%)")
    ax1.set_title("(a) Tiến hóa Gemma 4 31B trên 7 lớp test chưa thấy")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel (b): Phân bố CER theo trang (toàn bộ 2.174 trang)
    buckets = ["< 5%\n(Rất tốt)", "5 – 10%\n(Khá)", "10 – 20%\n(Trung bình)", "≥ 20%\n(Lỗi nặng)"]
    dist_base = [33.0, 21.8, 25.4, 19.8]
    dist_e19  = [64.4, 18.0, 12.4, 5.2]
    dist_e24  = [66.65, 17.39, 11.22, 4.74]  # 1449, 378, 244, 103 / 2174

    xb = np.arange(len(buckets))
    wb = 0.27
    ax2.bar(xb - wb, dist_base, width=wb * 0.92, color=LIGHT_GRAY, edgecolor=SURF, label="Baseline (CER 14,12%)")
    ax2.bar(xb,      dist_e19,  width=wb * 0.92, color=BLUE,       edgecolor=SURF, label="PP-U1 / E19 (CER 7,32%)")
    ax2.bar(xb + wb, dist_e24,  width=wb * 0.92, color=TEAL,       edgecolor=SURF, label="PP-Hoàn chỉnh / E24 (CER 7,16%)")
    for i in range(len(buckets)):
        ax2.text(xb[i] - wb, dist_base[i] + 1.0, f"{vn(dist_base[i], 1)}", ha="center", va="bottom", fontsize=6.8, color=INK2)
        ax2.text(xb[i],      dist_e19[i] + 1.0,  f"{vn(dist_e19[i], 1)}",  ha="center", va="bottom", fontsize=6.8, color=BLUE)
        ax2.text(xb[i] + wb, dist_e24[i] + 1.0,  f"{vn(dist_e24[i], 1)}",  ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=TEAL)

    ax2.set_xticks(xb, buckets, fontsize=8.0)
    ax2.set_ylim(0, 76)
    ax2.set_ylabel("Tỉ lệ số trang (%)")
    ax2.set_title("(b) Phân bố chất lượng theo trang (2.174 trang)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    save_all(fig, "chart_gemma_evolution_classes")


# =====================================================================
# 6. SO SÁNH CÁC MÔ HÌNH PHỤ TRỢ PHÁT HIỆN NÉT GẠCH XÓA
# =====================================================================
def plot_aux_strike_models():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Panel (a): AP / F1 / AUC trên tập test & dev
    m_labels = [
        "Heil DenseNet121\n(zero-shot, 0,5)",
        "Hồi quy logistic\n(E10 cũ)",
        "ConvMLP bước 2\n(CPU, 65 đặc trưng)",
        "U-Net ResNet18 v1\n(E18/E19)",
        "U-Net ResNet18 v2\n(E23/E24)",
    ]
    # Test AP (Heil không có AP ô chuẩn -> hiển thị AUC/F1 riêng hoặc ghi chú), so sánh AP/F1 rõ ràng:
    # Panel a: Test F1 & AP mức ô (các mô hình có đo cùng thang)
    y = np.arange(len(m_labels))
    ap_vals = [np.nan, 0.685, 0.705, 0.869, np.nan]  # test AP (U-Net v2: dev AP 0,926 vs v1 0,914)
    f1_test = [0.452, np.nan, 0.524, 0.780, np.nan]
    auc_or_devap = [0.815, np.nan, 0.861, 0.914, 0.926]  # Heil/ConvMLP: Test AUC; U-Net v1/v2: Dev AP

    # Làm Panel (a) sạch tuyệt đối: so sánh theo nhóm độ đo rõ ràng trên tập test/dev
    comp_names = [
        "Heil DenseNet121\n(ngưỡng 0,5)",
        "Heil DenseNet121\n(ngưỡng 0,99)",
        "ConvMLP bước 2\n(ngưỡng 0,5)",
        "U-Net v1\n(ngưỡng 0,67)",
    ]
    f1_vals = [0.452, 0.516, 0.524, 0.780]
    cols_a = [LIGHT_GRAY, SLATE, BLUE, NAVY]
    ya = np.arange(len(comp_names))
    ax1.barh(ya, f1_vals, height=0.55, color=cols_a, edgecolor=SURF)
    for i, v in enumerate(f1_vals):
        extra = ""
        if i == 0:
            extra = "  (AUC 0,815)"
        elif i == 2:
            # Trên tập 2.179 ô đối chiếu Heil (AUC 0,861); trên 2.245 ô bước 1 là AP 0,705.
            extra = "  (AUC 0,861; AP 0,677)"
        elif i == 3:
            extra = "  (AP test 0,869)"
        ax1.text(v + 0.015, i, f"F1 = {vn(v, 3)}{extra}", va="center", ha="left", fontsize=7.6, fontweight="bold" if i == 3 else "normal", color=INK)
    ax1.set_yticks(ya, comp_names, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.34)
    ax1.set_xlabel("Điểm F1 phát hiện ô có gạch xóa (tập test)")
    ax1.set_title("(a) Đối chiếu bộ phát hiện gạch xóa (tập test)")
    ax1.grid(axis="y", visible=False)

    # Panel (b): So sánh U-Net v1 (E18/E19) vs U-Net v2 (E23/E24) tại ngưỡng che tin cậy cao
    cats = ["Dev AP\n(×100)", "Dev: bắt đúng\nô có gạch (%)", "Test: bắt đúng\nô có gạch (%)", "Test: ô sạch bị\nche nhầm (%) ↓"]
    v1_vals = [91.4, 77.9, 78.2, 4.7]
    v2_vals = [92.6, 81.6, 77.6, 3.4]
    xb = np.arange(len(cats))
    wb = 0.34
    ax2.bar(xb - wb / 2, v1_vals, width=wb, color=BLUE, edgecolor=SURF, label="U-Net v1 (E18/E19, ngưỡng 0,885)")
    ax2.bar(xb + wb / 2, v2_vals, width=wb, color=TEAL, edgecolor=SURF, label="U-Net v2 (E23/E24, ngưỡng 0,925)")
    for i, (a, b) in enumerate(zip(v1_vals, v2_vals)):
        ax2.text(xb[i] - wb / 2, a + 1.4, vn(a, 1), ha="center", va="bottom", fontsize=7.4, color=INK2)
        ax2.text(xb[i] + wb / 2, b + 1.4, vn(b, 1), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL if i != 2 else INK)
    ax2.annotate(
        "Giảm 28% báo nhầm\n(85 → 61 / 1.799 ô)",
        xy=(3 + wb / 2, 10.5), xytext=(2.12, 34),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=7.3, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fdf4", edgecolor="#86efac"),
    )
    ax2.set_xticks(xb, cats, fontsize=7.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Giá trị (%)")
    ax2.set_title("(b) Cải tiến U-Net v1 → U-Net v2 (ngưỡng che)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", fontsize=7.3)

    fig.tight_layout()
    save_all(fig, "chart_aux_strike_models")


# =====================================================================
# 7. CẬP NHẬT r_errtype (PHÂN LOẠI 8 NHÓM LỖI E22 — NHÃN CHÍNH XÁC PP-U1/E21)
# =====================================================================
def plot_errtype_e22():
    cats = [
        "Khác cách viết ký hiệu",
        "Đọc nhầm chữ tiếng Việt",
        "Bỏ sót đoạn",
        "Thêm đoạn không có",
        "Đọc nhầm ký hiệu",
        "Chép chữ đã gạch",
        "Đặt vào sai câu",
        "Lỗi lặt vặt khác",
    ]
    series = [
        ("Gemma 4 31B (PP-U1, E19)",    [16.9, 17.5, 12.0, 11.1, 11.3, 5.6, 4.8, 20.7], TEAL),
        ("Gemini 3.1 Flash-Lite (PP-U1)", [21.1, 13.1, 11.3, 11.3, 8.5, 6.4, 8.5, 19.8], "#d97706"),
        ("Gemini 3.5 Flash-Lite (PP-U1)", [18.1, 12.4, 15.0, 10.4, 9.3, 4.3, 10.9, 19.7], "#ec4899"),
        ("Qwen3-VL-8B + LoRA (E21)",    [20.7, 13.7, 12.8, 12.2, 11.2, 1.3, 0.6, 27.4], BLUE),
        ("OCRia-1 + LoRA (E21)",        [8.4,  19.1, 12.0, 18.2, 11.6, 1.1, 0.8, 28.8], ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    y = np.arange(len(cats))
    h = 0.155
    offsets = [-2*h, -h, 0, h, 2*h]
    for (label, vals, col), off in zip(series, offsets):
        ax.barh(y + off, vals, height=h * 0.92, color=col, edgecolor=SURF, label=label)
        for yi, v in zip(y, vals):
            ax.text(v + 0.35, yi + off, vn(v, 1), va="center", ha="left", fontsize=6.8, color=INK)
    ax.set_yticks(y, cats, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 33.0)
    ax.set_xlabel("Tỉ trọng trong tổng số ký tự lỗi (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=7.8, frameon=True, facecolor=SURF, edgecolor=GRID)
    fig.tight_layout()
    save_all(fig, "r_errtype")


def main():
    plot_master_all_models()
    plot_s2_progression()
    plot_e24_ablation()
    plot_text_math_and_tradeoff()
    plot_gemma_evolution_and_dist()
    plot_aux_strike_models()
    plot_errtype_e22()
    print("All comparison charts generated successfully.")


if __name__ == "__main__":
    main()
