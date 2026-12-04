"""Vẽ biểu đồ kết quả cho Chương 4 khóa luận (docs/thesis/latex/figures/r_*.pdf).

Số liệu lấy đúng từ các bảng của chapters/chuong4.tex (nguồn gốc: results/reports/latex_v3, results_gt_v2_*,
docs/analysis/2026-11-*/). Sửa số ở đây thì sửa cả bảng tương ứng.
    python -X utf8 scripts/thesis_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs/thesis/latex/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Bảng màu tham chiếu (dataviz palette.md, light) — 3 slot đầu đạt mọi kiểm tra all-pairs.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
MODEL = {"3.1-flash-lite": BLUE, "3.5-flash-lite": ORANGE, "gemma-4-31b": AQUA}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def vn(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def bars(ax, labels, values, color=BLUE, horizontal=False, fmt=2, suffix=""):
    """Một chuỗi số liệu: cột mảnh, nhãn giá trị ở đầu cột (không cần chú giải)."""
    idx = np.arange(len(labels))
    if horizontal:
        ax.barh(idx, values, height=0.55, color=color, edgecolor=SURF, linewidth=1)
        ax.set_yticks(idx, labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for i, v in enumerate(values):
            ax.text(v, i, " " + vn(v, fmt) + suffix, va="center", ha="left", color=INK, fontsize=8)
    else:
        ax.bar(idx, values, width=0.55, color=color, edgecolor=SURF, linewidth=1)
        ax.set_xticks(idx, labels)
        ax.grid(axis="x", visible=False)
        for i, v in enumerate(values):
            ax.text(i, v, vn(v, fmt) + suffix, va="bottom", ha="center", color=INK, fontsize=8)


def grouped(ax, groups, series: dict, colors, horizontal=False, fmt=2):
    """Nhiều chuỗi theo nhóm, khe trắng giữa các cột cạnh nhau, chú giải luôn có."""
    n = len(series)
    w = 0.78 / n
    idx = np.arange(len(groups))
    for k, ((name, vals), c) in enumerate(zip(series.items(), colors)):
        pos = idx - 0.39 + w * (k + 0.5)
        if horizontal:
            ax.barh(pos, vals, height=w, color=c, edgecolor=SURF, linewidth=1, label=name)
            for p, v in zip(pos, vals):
                ax.text(v, p, " " + vn(v, fmt), va="center", ha="left", fontsize=7, color=INK)
        else:
            ax.bar(pos, vals, width=w, color=c, edgecolor=SURF, linewidth=1, label=name)
            for p, v in zip(pos, vals):
                ax.text(p, v, vn(v, fmt), va="bottom", ha="center", fontsize=7, color=INK)
    if horizontal:
        ax.set_yticks(idx, groups)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    else:
        ax.set_xticks(idx, groups)
        ax.grid(axis="x", visible=False)


def dumbbell(ax, labels, before, after, lb, la):
    for i, (a, b) in enumerate(zip(before, after)):
        ax.plot([a, b], [i, i], color=GRID, linewidth=2.5, zorder=1)
    ax.scatter(before, range(len(labels)), s=60, color=BLUE, edgecolor=SURF, linewidth=2, zorder=3, label=lb)
    ax.scatter(after, range(len(labels)), s=60, color=ORANGE, edgecolor=SURF, linewidth=2, zorder=3, label=la)
    for i, (a, b) in enumerate(zip(before, after)):
        ax.text(a, i + 0.42, vn(a, 1), ha="center", fontsize=7.5, color=INK2)  # trước: dưới điểm
        ax.text(b, i - 0.22, vn(b, 1), ha="center", fontsize=7.5, color=INK)   # sau: trên điểm
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.2, -0.7)
    ax.grid(axis="y", visible=False)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)
    print("wrote", name)


models = ["3.1-flash-lite", "3.5-flash-lite", "gemma-4-31b"]

# ---------------------------------------------------------------- GĐ1 — RQ1: E2 3.048 ảnh
cer, cost, p50 = [19.93, 21.18, 23.78], [0.25, 0.21, 2.93], [4.53, 2.60, 96.68]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
bars(axs[0], models, cer)
axs[0].set_title("(a) CER mức kho (%)")
axs[0].set_ylim(0, 27)
for ax, xs, xl, t in ((axs[1], cost, "Chi phí (USD / 1.000 ảnh, thang log)", "(b) CER và chi phí"),
                      (axs[2], p50, "Độ trễ p50 (giây, thang log)", "(c) CER và độ trễ")):
    for m, x, y in zip(models, xs, cer):
        ax.scatter(x, y, s=70, color=MODEL[m], edgecolor=SURF, linewidth=2, zorder=3)
        ax.annotate(m, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel(xl)
    ax.set_ylabel("CER (%)")
    ax.set_title(t)
    ax.set_ylim(19, 25)
    ax.set_xlim(min(xs) / 1.6, max(xs) * 4)
fig.tight_layout()
save(fig, "r_e2_overview")

# ---------------------------------------------------------------- dạng thất bại E2
fig, ax = plt.subplots(figsize=(6.2, 2.5))
grouped(ax, models, {"Ảo giác": [44, 76, 88], "Cắt cụt": [51, 124, 64], "Rỗng": [27, 19, 13]},
        [BLUE, ORANGE, AQUA], horizontal=True, fmt=0)
ax.set_xlabel("Số ảnh (trên 3.048)")
ax.set_xlim(0, 140)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
save(fig, "r_e2_failures")

# ---------------------------------------------------------------- RQ4: chất lượng ảnh
q = {
    "Độ nét": (["Cao", "Vừa", "Mờ"], [[17.55, 20.33, 23.24], [17.60, 21.75, 26.20], [20.27, 24.30, 28.74]]),
    "Độ sáng": (["Cao", "Vừa", "Thấp"], [[18.47, 19.73, 21.87], [19.69, 20.70, 23.51], [22.36, 22.34, 27.13]]),
    "Độ tương phản": (["Thấp", "Vừa", "Cao"], [[19.08, 19.15, 21.61], [21.31, 19.95, 22.38], [23.46, 22.84, 25.12]]),
}
fig, axs = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
for ax, (title, (xs, ys)) in zip(axs, q.items()):
    for m, y in zip(models, ys):
        ax.plot(xs, y, color=MODEL[m], linewidth=2, marker="o", markersize=5, markeredgecolor=SURF)
        ax.annotate(m, (2, y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.set_title(title)
    ax.set_xlim(-0.2, 3.2)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("CER (%)")
fig.tight_layout()
fig.text(0.01, -0.04, "Mỗi nhóm là 1/3 số ảnh theo phân vị của chính tập dữ liệu (≈ 1.016 ảnh).", fontsize=7.5, color=INK2)
save(fig, "r_quality")

# ---------------------------------------------------------------- thể loại nội dung (4 nhóm n >= 395)
types = ["Thơ – văn vần\n(n=983)", "Toán – khoa học\n(n=847)", "Bài văn\n(n=715)", "Hành chính\n(n=395)"]
fig, ax = plt.subplots(figsize=(7, 2.9))
grouped(ax, types, {"3.1-flash-lite": [18.20, 23.09, 17.63, 21.84], "3.5-flash-lite": [17.38, 27.84, 17.75, 23.12],
                    "gemma-4-31b": [19.98, 29.67, 20.07, 27.19]}, [BLUE, ORANGE, AQUA], fmt=1)
ax.set_ylabel("CER (%)")
ax.set_ylim(0, 38)
ax.legend(ncol=3, loc="upper left", fontsize=8)
save(fig, "r_content")

# ---------------------------------------------------------------- RQ2: tỉ trọng lỗi dấu
fig, ax = plt.subplots(figsize=(6, 2.6))
grouped(ax, models, {"Nguyên trang (3.048 ảnh)": [7.17, 6.87, 7.84], "Ghép đa tỉ lệ (tập chọn lọc)": [11.9, 10.2, 15.0]},
        [BLUE, ORANGE], fmt=1)
ax.set_ylabel("DES: % lỗi do dấu")
ax.set_ylim(0, 19)
ax.legend(loc="upper left", fontsize=8)
save(fig, "r_des")

# ---------------------------------------------------------------- RQ3: chiến lược đầu vào
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw={"width_ratios": [1.5, 0.7, 1.5]})
grouped(axs[0], ["3.1-flash-lite\n(n=90)", "3.5-flash-lite\n(n=103)", "gemma-4-31b\n(n=170)"],
        {"Nguyên trang": [17.07, 10.16, 15.41], "Ghép đa tỉ lệ": [14.20, 11.00, 14.83]}, [BLUE, ORANGE])
axs[0].set_title("(a) So cặp trên cùng ảnh: CER (%)")
axs[0].legend(loc="upper right", fontsize=8)
axs[0].set_ylim(0, 21)
grouped(axs[1], ["3.5-flash-lite\n(n=91)"], {"Nguyên trang": [21.90], "Cắt dòng": [22.57]}, [BLUE, ORANGE])
axs[1].set_title("(b) Cắt dòng: CER (%)")
axs[1].legend(loc="upper center", fontsize=8, ncol=1)
axs[1].set_ylim(0, 33)
grouped(axs[2], models, {"Nguyên trang (3.048 ảnh)": [95 / 3048 * 100, 200 / 3048 * 100, 152 / 3048 * 100],
                         "Ghép đa tỉ lệ (tập chọn lọc)": [18 / 1356 * 100, 33 / 1526 * 100, 33 / 2428 * 100]},
        [BLUE, ORANGE], fmt=1)
axs[2].set_title("(c) Ảo giác + cắt cụt (% số ảnh)")
axs[2].legend(loc="upper left", fontsize=8)
axs[2].set_ylim(0, 9)
fig.tight_layout()
save(fig, "r_strategies")

# ---------------------------------------------------------------- GĐ2: tiến trình phiên bản trên GT v2
vers = ["v1 (chưa hậu xử lý)", "v1 + hậu xử lý", "v5 chuỗi dự phòng", "v5 + guard + consensus*", "v6 · 3.1-flash-lite",
        "v6 · 3.5-flash-lite"]
fig, axs = plt.subplots(1, 2, figsize=(10, 2.9))
bars(axs[0], vers, [9.01, 8.15, 8.42, 7.80, 7.75, 9.98], horizontal=True)
axs[0].set_title("(a) CER toàn trang (%)")
axs[0].set_xlim(0, 11.5)
bars(axs[1], vers, [4.87, 4.86, 5.06, 4.27, 4.53, 6.47], horizontal=True)
axs[1].set_title("(b) CER theo nghĩa (%)")
axs[1].set_yticklabels([])
axs[1].set_xlim(0, 7.6)
fig.tight_layout()
fig.text(0.01, -0.04, "* phát lại offline trên dự đoán đã lưu. 721 trang, 164.120 ký tự tham chiếu, nhãn GT v2.",
         fontsize=7.5, color=INK2)
save(fig, "r_gd2_versions")

# ---------------------------------------------------------------- RQ5: tách lỗi hạ tầng (v4)
fig, ax = plt.subplots(figsize=(6.4, 2.4))
dumbbell(ax, ["3.1-flash-lite", "gemma-4-31b", "3.5-flash-lite"], [9.68, 12.76, 14.40], [26.40, 16.06, 34.68],
         "Trên 435 trang thành công chung", "Đủ 721 trang, lỗi API tính là rỗng")
ax.set_xlabel("CER toàn trang (%), v4, nhãn GT v2")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5)
save(fig, "r_infra")

# ---------------------------------------------------------------- phân loại lỗi 3 tầng
fig, axs = plt.subplots(1, 2, figsize=(10, 2.5), gridspec_kw={"width_ratios": [1, 1.3]})
bars(axs[0], ["A. Khác cách viết", "B. Trong đoạn nhãn bất định", "C. Lỗi đọc thật"], [43, 22, 35], horizontal=True,
     fmt=0, suffix="%")
axs[0].set_title("(a) Ba tầng lỗi (% ký tự sửa)")
axs[0].set_xlim(0, 52)
bars(axs[1], ["Công thức đọc sai", "Đọc sai từ / tự sửa", "Thêm chữ", "Thiếu chữ", "Chép phần gạch xóa",
              "Dấu tiếng Việt"], [1636, 1089, 835, 359, 232, 113], horizontal=True, fmt=0)
axs[1].set_title("(b) Tầng C theo loại (số ký tự sửa)")
axs[1].set_xlim(0, 1950)
fig.tight_layout()
save(fig, "r_triage")

# ---------------------------------------------------------------- bộ 1453 trang: v6 → v7
fig, ax = plt.subplots(figsize=(6.0, 2.6))
grouped(ax, ["3.5-flash-lite", "3.1-flash-lite"], {"v6": [19.42, 15.71], "v7": [14.73, 15.26]}, [BLUE, ORANGE])
ax.set_ylabel("CER theo nghĩa (%)")
ax.set_ylim(0, 23)
ax.legend(loc="upper right", fontsize=8)
save(fig, "r_v6_v7")

# ---------------------------------------------------------------- E15: LoRA
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.1), gridspec_kw={"width_ratios": [1.4, 1]})
grouped(axs[0], ["CER\nchuẩn hóa", "CER\ntheo nghĩa", "CER\nphần chữ", "CER phần\ncông thức", "CER\ntoàn trang"],
        {"Zero-shot": [12.50, 14.76, 14.33, 43.26, 23.73], "LoRA": [10.53, 12.91, 8.73, 29.57, 17.94]}, [BLUE, ORANGE], fmt=1)
axs[0].set_title("(a) Tập test: 404 trang, 7 lớp chưa thấy (%)")
axs[0].set_ylim(0, 49)
axs[0].legend(loc="upper left", fontsize=8)
dumbbell(axs[1], ["lop04", "lop05", "lop11", "lop14", "lop19", "lop22", "lop23"],
         [14.9, 19.5, 7.9, 9.6, 2.9, 5.0, 6.5], [13.1, 17.6, 6.2, 6.9, 1.8, 3.2, 4.3], "Zero-shot", "LoRA")
axs[1].set_xlabel("CER chuẩn hóa (%)")
axs[1].set_title("(b) Theo lớp trên tập test")
axs[1].legend(loc="lower right", fontsize=8)
axs[1].set_xlim(0, 22)
fig.tight_layout()
save(fig, "r_lora")

# Loss dev theo lần đánh giá (đánh giá mỗi 48 bước; lần thứ 6 = bước 288, tốt nhất; dừng sớm ở bước 320).
fig, ax = plt.subplots(figsize=(5.4, 2.5))
loss = [0.211, 0.196, 0.176, 0.175, 0.172, 0.168, 0.170, 0.169]
x = np.arange(1, len(loss) + 1)
ax.plot(x, loss, color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor=SURF)
ax.scatter([6], [0.168], s=110, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4)
ax.annotate("bước 288: tốt nhất, được chọn", (6, 0.168), xytext=(-40, 26), textcoords="offset points", fontsize=7.5,
            color=INK, va="center", arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8})
ax.set_xticks(x)
ax.set_xlabel("Lần đánh giá trên dev")
ax.set_ylabel("Loss dev")
save(fig, "r_lora_loss")

# ---------------------------------------------------------------- Chi phí và thời gian GĐ2 (mỗi 1.000 trang)
# Chỉ tính theo token: token vào/ra thực đo × giá config.yaml (USD mỗi 1M token vào/ra).
#   Gemini Flash-Lite 0,10/0,40; Gemma 4 31B 0,20/0,80 (Gemma LoRA tính cùng giá Gemma gốc). Không tính giờ GPU.
PRICE = {"gemini": (0.10, 0.40), "gemma": (0.20, 0.80)}
runs = [("Gemini 3.1 · v6", "gemini", 3206, 113), ("Gemini 3.5 · v6", "gemini", 3206, 116),
        ("Gemini 3.1 · v7", "gemini", 2070, 185), ("Gemini 3.5 · v7", "gemini", 2084, 191),
        ("Gemma 4 zero-shot", "gemma", 3756, 203), ("Gemma 4 LoRA", "gemma", 3749, 181),
        ("Phương pháp đề xuất", "gemma", 6156, 165)]
names = [r[0] for r in runs]
usd = [1000 * (i * PRICE[f][0] + o * PRICE[f][1]) / 1e6 for _, f, i, o in runs]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
bars(axs[0], names, usd, horizontal=True)
axs[0].set_title("(a) USD / 1.000 trang (theo token)")
axs[0].set_xlim(0, 1.6)
bars(axs[1], names, [r[2] for r in runs], horizontal=True, fmt=0)
axs[1].set_title("(b) Token vào / trang (TB)")
axs[1].set_xlim(0, 7300)
bars(axs[2], names, [r[3] for r in runs], horizontal=True, fmt=0)
axs[2].set_title("(c) Token ra / trang (TB)")
axs[2].set_xlim(0, 250)
for ax in axs[1:]:
    ax.invert_yaxis()  # sharey: bars() đã đảo một lần ở trục chung, đảo lại để giữ thứ tự
fig.tight_layout()
save(fig, "r_cost")
print("usd/1000:", [round(u, 3) for u in usd])

# ---------------------------------------------------------------- E16: phương pháp đề xuất v8 so với baseline
# Đủ 518 trang test; baseline = gọi trực tiếp Gemma 4 gốc, 1 ảnh trang + câu lệnh ngắn (scripts/run_baseline_raw.py).
cfgs = ["Baseline (gọi trực tiếp)", "Tinh chỉnh + pipeline v7", "Đề xuất, có bước đọc lại", "Phương pháp đề xuất"]
cer_norm = [14.63, 9.92, 9.74, 9.48]
lops = ["lop04", "lop05", "lop11", "lop14", "lop19", "lop22", "lop23"]
base_lop = [15.9, 20.4, 9.7, 12.5, 9.2, 6.4, 9.2]
v8_lop = [11.5, 13.9, 6.4, 6.6, 1.8, 3.0, 4.1]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.15, 1]})
bars(axs[0], cfgs, cer_norm, horizontal=True)
axs[0].barh(3, cer_norm[3], height=0.55, color=ORANGE, edgecolor=SURF, linewidth=1)
axs[0].set_title("(a) CER chuẩn hóa (%) trên 518 trang test")
axs[0].set_xlim(0, 17.5)
dumbbell(axs[1], lops, base_lop, v8_lop, "Baseline", "Đề xuất")
axs[1].set_title("(b) CER chuẩn hóa (%) theo lớp")
axs[1].legend(loc="lower right", fontsize=8)
fig.tight_layout()
save(fig, "r_v8")

# ---------------------------------------------------------------- E16: bóc tách đóng góp trên 404 trang test chung
# scripts/score_v8_lenient.py (CER chuẩn hóa, cột thứ nhất): đầu ra thô của Gemma gốc → + hậu xử lý v7 → + LoRA → + bước mới v8.
steps = ["Mô hình gốc,\nđầu ra thô", "+ chuẩn hóa và\nkiểm tra cấu trúc", "+ tinh chỉnh\nLoRA", "+ mô hình nhỏ,\nlời nhắc theo trang"]
vals = [14.59, 12.50, 10.53, 10.10]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
bars(ax, steps, vals, color=[BLUE, BLUE, BLUE, ORANGE])
for i in range(1, len(vals)):
    ax.annotate(f"−{vn(vals[i - 1] - vals[i])}", (i, vals[i] + 1.6), ha="center", fontsize=8, color=INK2)
ax.set_ylabel("CER chuẩn hóa (%)")
ax.set_ylim(0, 17.5)
save(fig, "r_ablation")

# ---------------------------------------------------------------- E17: tinh chỉnh thêm phần thị giác (checkpoint-96)
# Loss train từng bước đọc từ trainer_state.json của checkpoint-96; loss dev ở bước 48 và 96.
tl = [0.1557, 0.1253, 0.1262, 0.1365, 0.1340, 0.1809, 0.2194, 0.1462, 0.1316, 0.1683, 0.1902, 0.1494, 0.1461, 0.1100,
      0.1350, 0.2621, 0.0914, 0.1057, 0.1232, 0.2528, 0.1476, 0.1440, 0.1336, 0.2288, 0.1064, 0.1529, 0.0842, 0.1449,
      0.1187, 0.1774, 0.1411, 0.2317, 0.1131, 0.1737, 0.0859, 0.0858, 0.0952, 0.1292, 0.2673, 0.1349, 0.1104, 0.2753,
      0.1329, 0.1148, 0.1204, 0.0956, 0.1280, 0.1342, 0.1814, 0.0990, 0.1702, 0.1256, 0.1261, 0.1206, 0.1756, 0.1662,
      0.1842, 0.0985, 0.1087, 0.1483, 0.1543, 0.1193, 0.1686, 0.2037, 0.0900, 0.2087, 0.1149, 0.1622, 0.1216, 0.1484,
      0.1475, 0.1425, 0.1322, 0.0990, 0.0869, 0.1696, 0.1526, 0.1978, 0.1317, 0.1919, 0.0918, 0.1026, 0.1316, 0.1350,
      0.0778, 0.0878, 0.1793, 0.1427, 0.1987, 0.0862, 0.1498, 0.1640, 0.1249, 0.1630, 0.1050, 0.1498]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
st = np.arange(1, len(tl) + 1)
axs[0].plot(st, tl, color=GRID, linewidth=1, label="loss train từng bước")
roll = np.convolve(tl, np.ones(16) / 16, mode="valid")
axs[0].plot(st[15:], roll, color=BLUE, linewidth=2, label="trung bình trượt 16 bước")
axs[0].plot([48, 96], [0.16331, 0.16317], color=ORANGE, marker="o", linewidth=2, label="loss dev")
axs[0].set_xlabel("Bước huấn luyện")
axs[0].set_title("(a) Loss trong 96 bước đầu")
axs[0].legend(loc="upper right", fontsize=7.5)
grouped(axs[1], ["Dev\n(132 trang)", "Test\n(518 trang)", "Train\n(1.523 trang)"],
        {"Phương pháp đề xuất": [7.31, 9.48, 6.83], "+ LoRA thị giác": [7.33, 9.60, 6.74]}, [ORANGE, AQUA], fmt=2)
axs[1].set_title("(b) CER chuẩn hóa (%)")
axs[1].set_ylim(0, 12)
axs[1].legend(loc="upper right", fontsize=7.5)
fig.tight_layout()
save(fig, "r_vis")

# ---------------------------------------------------------------- E21: so sánh với các mô hình OCR mã nguồn mở (test 518 trang)
# results_ocr_bench/_report_merge_margin/summary.csv (CER chuẩn hóa sau Bước 5); Gemini qua cấu hình cuối:
# results_1026_v8/final_thesis/gemini_final_numbers.json; Gemma: baseline gọi trực tiếp (14,63) và cấu hình cuối (9,40).
# Ba chuỗi: chưa tinh chỉnh / tinh chỉnh LoRA / qua phương pháp đề xuất (cấu hình cuối). None = không có cột.
names = ["Qwen3-VL-8B", "OCRia-1\n(4B)", "LightOnOCR-3-1B", "Gemini 3.5\nFlash-Lite", "Gemini 3.1\nFlash-Lite", "Gemma 4 31B"]
series = {"Chưa tinh chỉnh (Gemma: gọi trực tiếp mô hình gốc)": ([19.81, 24.25, 50.22, None, None, 14.63], BLUE),
          "Tinh chỉnh LoRA, đọc từng ô": ([13.65, 11.73, None, None, None, None], ORANGE),
          "Qua phương pháp đề xuất (cấu hình cuối)": ([None, None, None, 11.75, 10.76, 9.40], AQUA)}
fig, ax = plt.subplots(figsize=(7.6, 3.2))
idx = np.arange(len(names))
w = 0.34
for i in idx:
    present = [(lab, vals[i], c) for lab, (vals, c) in series.items() if vals[i] is not None]
    for k, (lab, v, c) in enumerate(present):
        x = i + (k - (len(present) - 1) / 2) * w
        if isinstance(v, str):
            ax.text(x, 1, v, ha="center", va="bottom", fontsize=7, color=INK2)
            continue
        ax.bar(x, v, width=w, color=c, edgecolor=SURF, linewidth=1)
        ax.text(x, v, vn(v), ha="center", va="bottom", fontsize=7.5, color=INK)
for lab, (_, c) in series.items():
    ax.bar([0], [0], color=c, label=lab)
ax.set_xticks(idx, names, fontsize=8)
ax.grid(axis="x", visible=False)
ax.set_ylabel("CER chuẩn hóa trên test (%)")
ax.set_ylim(0, 56)
ax.legend(loc="upper right", fontsize=7.2)
save(fig, "r_bench")

# ---------------------------------------------------------------- E22: tỉ trọng các nhóm lỗi trên test (% ký tự lỗi)
# results_ocr_bench/_error_report/stats.json (khóa "pct" của <mô hình>|test; scripts/bench_error_report.py).
groups = ["Khác cách viết ký hiệu", "Đọc nhầm chữ tiếng Việt", "Bỏ sót đoạn", "Thêm đoạn không có", "Đọc nhầm ký hiệu",
          "Chép chữ đã gạch", "Đặt vào sai câu", "Lỗi lặt vặt khác"]
fig, ax = plt.subplots(figsize=(7.4, 6.2))
grouped(ax, groups, {"Gemma 4 31B (cấu hình cuối)": [16.9, 17.5, 12.0, 11.1, 11.3, 5.6, 4.8, 20.7],
                     "Gemini 3.1 Flash-Lite (cấu hình cuối)": [21.1, 13.1, 11.3, 11.3, 8.5, 6.4, 8.5, 19.8],
                     "Gemini 3.5 Flash-Lite (cấu hình cuối)": [18.1, 12.4, 15.0, 10.4, 9.3, 4.3, 10.9, 19.7],
                     "Qwen3-VL-8B + LoRA": [20.7, 13.7, 12.8, 12.2, 11.2, 1.3, 0.6, 27.4],
                     "OCRia-1 + LoRA": [8.4, 19.1, 12.0, 18.2, 11.6, 1.1, 0.8, 28.8]},
        [AQUA, "#eda100", "#e87ba4", BLUE, ORANGE], horizontal=True, fmt=1)
ax.set_xlabel("Tỉ trọng trong tổng số ký tự lỗi (%)")
ax.set_xlim(0, 33)
ax.legend(loc="center right", fontsize=7.2)
save(fig, "r_errtype")
