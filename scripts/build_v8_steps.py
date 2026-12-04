"""Minh họa TỪNG BƯỚC TRUNG GIAN của phương pháp đề xuất trên một trang thật (cho khóa luận và báo cáo).

Khác build_v8_walkthrough.py (chỉ có đầu vào/đầu ra mỗi bước): ở đây vẽ cả kết quả trung gian bên trong bước 1
(xử lý ảnh) và bước 2 (mô hình nhỏ): ảnh nhị phân, hồ sơ phủ mực theo hàng, dải đường kẻ, vạch cột nhãn, ô cắt,
vùng lề dưới; mặt nạ mực của ô, nét gạch ứng viên/nét gạch thật, bản đồ đáp ứng bộ lọc tích chập định hướng,
xác suất của các mô hình. Chữ của bước 3–5 lấy từ trace thật của lượt chạy.
    python -X utf8 scripts/build_v8_steps.py --sid lop14_bai01_0014
Ghi docs/v8_walkthrough/<sid>/steps/*.png và docs/v8_walkthrough/<sid>/steps.html
"""
import argparse
import base64
import html
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.revise_baigiai_gt import render  # noqa: E402
from scripts.score_run1453 import norm_key  # noqa: E402
from src.blocks import DARK_BELOW_BG, LEFT_COVER, RIGHT_COVER  # noqa: E402
from src.blocks_flex import _label_rule_column, _line_bands, detect_blocks_flex  # noqa: E402
from src.blocks_v8 import crop_blocks_flex, detect_bottom_margin_overflow, inspect_phieu_b_qbox  # noqa: E402
from src.cell_flags import _line_open, _shift, ink  # noqa: E402
from src.dl_models_v8 import extract_dl_cell_features, extract_qbox_dl_features, load_v8_dl_suite  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sid", default="lop14_bai01_0014")
ap.add_argument("--run", default="results_1026_v8/v8_full_20261114")
ap.add_argument("--baseline", default="results_baseline_raw_drive/predictions.jsonl",
                help="dự đoán của baseline (1 ảnh trang + câu lệnh ngắn) để so cạnh phương pháp đề xuất; thiếu file thì bỏ qua")
ap.add_argument("--final", default="results_1026_v8/thesis_runs/v8/predictions.jsonl",
                help="đầu ra cuối của phương pháp đề xuất (tắt bước 4)")
args = ap.parse_args()
sid = args.sid
trace = img_path = None
for ds, droot in (("run1453", "data/baigiai_2026_10_26_run1453"), ("baigiai", "data/baigiai")):
    p = ROOT / args.run / ds / "trace_v8.jsonl"
    for l in open(p, encoding="utf-8") if p.exists() else []:
        r = json.loads(l)
        if r["sample_id"] == sid:
            trace, img_path = r, ROOT / droot / "images/test" / f"{sid}.png"
            break
    if trace:
        break
assert trace, f"không thấy {sid} trong trace"
gt = json.loads((ROOT / "data/gt_v3/final" / f"{sid}.json").read_text(encoding="utf-8"))
OUT = ROOT / "docs/v8_walkthrough" / sid / "steps"
OUT.mkdir(parents=True, exist_ok=True)
FIG = []   # (tên file, tiêu đề, giải thích)


def savefig(fig, name, title, note):
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)
    FIG.append((name, title, note))


page = Image.open(img_path)
gray = page.convert("L")

# ---------- Bước 1a: ảnh xám thu 1/2 → mặt nạ mực thích nghi theo nền (median − DARK_BELOW_BG)
g = np.asarray(gray.reduce(2))
m = g < float(np.median(g)) - DARK_BELOW_BG
fig, ax = plt.subplots(1, 3, figsize=(15, 7))
ax[0].imshow(page.convert("RGB")); ax[0].set_title(f"Ảnh vào {page.width}×{page.height}")
ax[1].imshow(g, cmap="gray"); ax[1].set_title("Ảnh xám, thu nhỏ 1/2")
ax[2].imshow(m, cmap="gray_r"); ax[2].set_title(f"Mặt nạ mực: pixel < median({np.median(g):.0f}) − {DARK_BELOW_BG}")
for a in ax: a.axis("off")
savefig(fig, "1a_binarize.png", "Bước 1a · Nhị phân hóa thích nghi",
        "Chuyển ảnh xám, thu nhỏ 1/2 để nhanh. Ngưỡng mực lấy theo độ sáng trung vị của chính trang (thích nghi với ảnh chụp tối/sáng khác nhau), không dùng ngưỡng cố định.")

# ---------- Bước 1b: hồ sơ phủ mực theo hàng → dải đường kẻ ngang
bands, h, acc = _line_bands(gray)
w = acc.shape[1]
left = acc[:, int(0.01 * w): int(0.08 * w)].mean(axis=1)
right = acc[:, int(0.12 * w): int(0.98 * w)].mean(axis=1)
fig, ax = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1, 1.2]})
ax[0].imshow(acc, cmap="gray_r")
for a0, a1 in bands:
    ax[0].axhspan(a0, a1, color="red", alpha=.5)
ax[0].set_title(f"Mặt nạ đã làm dày ±2 hàng; {len(bands)} dải đường kẻ (đỏ)"); ax[0].axis("off")
ys = np.arange(h)
ax[1].plot(left, ys, label="phủ mực cột nhãn (1–8% bề rộng)", lw=1)
ax[1].plot(right, ys, label="phủ mực vùng nội dung (12–98%)", lw=1)
ax[1].axvline(LEFT_COVER, color="C0", ls="--", lw=.8); ax[1].axvline(RIGHT_COVER, color="C1", ls="--", lw=.8)
for a0, a1 in bands:
    ax[1].axhspan(a0, a1, color="red", alpha=.25)
ax[1].invert_yaxis(); ax[1].set_xlabel("tỉ lệ pixel mực trên hàng"); ax[1].set_ylabel("hàng (ảnh 1/2)")
ax[1].legend(loc="lower right", fontsize=8); ax[1].set_title(f"Hàng là đường kẻ khi trái ≥ {LEFT_COVER} và phải ≥ {RIGHT_COVER}")
savefig(fig, "1b_line_profile.png", "Bước 1b · Dò đường kẻ ngang bằng hồ sơ chiếu theo hàng",
        "Đếm tỉ lệ mực trên từng hàng ở hai vùng: cột nhãn bên trái (đường kẻ phải gần kín) và vùng nội dung (chỉ cần phủ một phần, vì chữ có thể đè lên). Hàng thỏa cả hai là đường kẻ; các hàng liền nhau gộp thành một dải.")

# ---------- Bước 1c: vạch cột nhãn, ô cắt, vùng lề dưới
boxes = detect_blocks_flex(img_path)
rule_x = _label_rule_column(acc, bands[0][0], bands[-1][1] + 1) if bands else None
crops = crop_blocks_flex(img_path, OUT / "_blocks")
margin = detect_bottom_margin_overflow(img_path, boxes)
fig, ax = plt.subplots(1, 2, figsize=(14, 8))
ax[0].imshow(page.convert("RGB"))
if rule_x is not None:
    ax[0].axvline(2 * rule_x, color="magenta", lw=2, label="vạch dọc cột nhãn")
for i, (y0, y1) in enumerate(boxes):
    ax[0].add_patch(plt.Rectangle((4, y0), page.width - 8, y1 - y0, fill=False, ec="tab:blue", lw=2.5))
    ax[0].text(20, y0 + 60, f"#{i + 1}", color="white", fontsize=12, bbox=dict(fc="tab:blue", ec="none"))
y_start = min(boxes[-1][1] + 12, page.height) if boxes else 0
ax[0].add_patch(plt.Rectangle((0.05 * page.width, y_start), 0.9 * page.width, max(0, page.height - 20 - y_start),
                              fill=False, ec="orange", lw=2, ls="--"))
if margin.get("margin_bbox"):   # có chữ tràn lề → vùng này được cắt thành ô "ngoài khung"
    x0, y0, x1, y1 = margin["margin_bbox"]
    ax[0].add_patch(plt.Rectangle((x0 + 4, y0), x1 - x0 - 8, y1 - y0, fill=False, ec="red", lw=3))
    ax[0].text(20, y0 + 60, "ngoài khung", color="white", fontsize=11, bbox=dict(fc="red", ec="none"))
ax[0].set_title(f"{len(boxes)} ô (xanh) · vùng dò chữ tràn lề dưới (cam)"); ax[0].axis("off")
if rule_x is not None:
    ax[0].legend(loc="upper right", fontsize=8)
hs = [y1 - y0 for y0, y1 in boxes]
ax[1].axis("off")
ax[1].text(0, 1, "\n".join([
    "Quy tắc kiểm tra bố cục:",
    "• ô = vùng giữa hai dải đường kẻ, cao ≥ 6% trang",
    "• vùng mép chỉ là ô khi vạch cột nhãn kéo dài tới đó",
    f"• cao nhất / thấp nhất ≤ 1,6 (đo được {max(hs) / min(hs):.2f})" if hs else "",
    f"• số ô phải thuộc mẫu phiếu {trace['loai_phieu']}: {'(2, 5)' if trace['loai_phieu'] == 'A' else '(2, 3)'} → {len(boxes)} ô: tin cậy",
    "",
    "Chữ tràn lề dưới:",
    f"• mật độ mực ngoài khung = {margin['ink_outside_bottom']}",
    f"• số hàng có mực = {margin.get('active_rows', 0)}",
    f"• kết luận: {'CÓ, cắt thêm vùng lề' if margin['has_margin_bottom_crop'] else 'không có (ngưỡng 0,008 và 8 hàng)'}",
]), va="top", fontsize=11, family="DejaVu Sans")
savefig(fig, "1c_cells.png", "Bước 1c · Cắt ô và kiểm tra bố cục",
        "Các ô được cắt theo dải đường kẻ, rồi kiểm tra bằng luật hình học. Bố cục không qua kiểm tra thì trang chuyển sang chế độ đọc nguyên trang thay vì cắt sai.")

# ---------- Bước 2: mô hình nhỏ trên từng ô
dl = load_v8_dl_suite(str(ROOT / "src/v8_dl_suite.npz"))
strike_mlp, blank_mlp, qbox_mlp, len_reg = dl
cells = trace["cells"]
pils = [Image.open(c).convert("RGB") for c in crops]

# ---------- Bước 1d (chỉ phiếu B): vùng 2 ô vuông ghi số câu ở góc trên-trái mỗi khối
if trace["loai_phieu"] == "B" and pils:
    fig, ax = plt.subplots(1, len(pils), figsize=(3.2 * len(pils), 3.4), squeeze=False)
    for i, im in enumerate(pils):
        q = inspect_phieu_b_qbox(im)
        x0, y0, x1, y1 = q["qbox_bbox"]
        qp = float(qbox_mlp.predict_proba(extract_qbox_dl_features(im))[0])
        a_ = ax[0][i]
        a_.imshow(im.crop((0, 0, min(im.width, x1 * 3), min(im.height, y1 * 2))))
        a_.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=2))
        has = q["has_handwritten_qnum"] or qp >= qbox_mlp.threshold
        a_.set_title(f"Khối #{i + 1}: mực {q['qbox_ink_ratio']:.3f}, P={qp:.2f}\n→ {'có số câu viết tay' if has else 'để trống (Câu ?)'}", fontsize=9)
        a_.axis("off")
    savefig(fig, "1d_qbox.png", "Bước 1d · Vùng số câu viết tay của phiếu B",
            "Cắt hai ô vuông ghi số câu ở góc trên-trái mỗi khối (khung đỏ), bỏ viền in sẵn, đo mật độ mực và chạy mô hình ConvMLP. Khối có số câu viết tay thì mô hình đọc được báo trước; khối để trống được ghi `Câu ?:` thay vì đoán số.")
rows = []
for i, im in enumerate(pils):
    f65, info = extract_dl_cell_features(im)
    p = float(strike_mlp.predict_proba(f65)[0]); b = float(blank_mlp.predict_proba(f65)[0])
    L = float(len_reg.predict(info["ink_pixels"], info["ink_ratio"], p, info["strike_span_width_ratio"])[0]) if info["ink_pixels"] else 0.0
    rows.append(dict(i=i, p=p, b=b, L=L, info=info))
k = max(range(len(rows)), key=lambda i: rows[i]["p"])   # ô có xác suất gạch xóa cao nhất để soi chi tiết
cell = pils[k]
mk = ink(cell)
t = mk | _shift(mk, 1, 0) | _shift(mk, -1, 0) | _shift(mk, 0, 1) | _shift(mk, 0, -1)
cand = (_line_open(t, 0, 1, 32) | _line_open(t, 1, 1, 16) | _line_open(t, 1, -1, 16)) & mk
above, below = np.zeros_like(mk), np.zeros_like(mk)
for s in range(2, 7):
    above |= _shift(mk, s, 0); below |= _shift(mk, -s, 0)
true = cand & above & below
ov = np.dstack([~mk] * 3).astype(float)
ov[cand & ~true] = (1.0, .65, 0); ov[true] = (.85, 0, 0)
fig, ax = plt.subplots(3, 1, figsize=(13, 5.4), constrained_layout=True)
ax[0].imshow(cell); ax[0].set_title(f"Ô #{k + 1} (input của bước 2)")
ax[1].imshow(mk, cmap="gray_r"); ax[1].set_title("Mặt nạ mực của ô (thu 1/2, bỏ viền bảng và dòng kẻ in sẵn)")
ax[2].imshow(ov); ax[2].set_title("Mở hình thái theo đoạn thẳng: cam = nét dài ngang ≥32 / chéo ≥16 px; ĐỎ = nét có mực chữ cả trên lẫn dưới → nét gạch qua chữ")
for a in ax: a.axis("off")
savefig(fig, "2a_strike_mask.png", f"Bước 2a · Tìm nét gạch trên ô #{k + 1} bằng hình thái học",
        f"Nét gạch xóa là đoạn thẳng dài cắt ngang qua chữ. Phép mở theo đoạn thẳng giữ lại các nét dài; chỉ nét có mực chữ ở cả phía trên và phía dưới mới được tính là gạch qua chữ (loại gạch chân). Đếm được {rows[k]['info']['cc_strike_count']} thành phần chữ bị nét gạch cắt qua; bề rộng vết gạch = {rows[k]['info']['strike_span_width_ratio']:.0%} bề rộng chữ.")

# bản đồ đáp ứng 4 bộ lọc tích chập 3×3 định hướng (cùng kernel với _conv2d_3x3_bank)
a = np.asarray(cell.convert("L"), dtype=np.float32)
mm = min(12, a.shape[0] // 10); a = a[mm:a.shape[0] - mm, 12:a.shape[1] - 12]
im_ = (a < min(235.0, float(np.percentile(a, 85)) - 28.0)).astype(np.float32)
im_[im_.mean(axis=1) > .6] = 0
h4, w4 = im_.shape[0] // 4 * 4, im_.shape[1] // 4 * 4
sm = im_[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4).mean(axis=(1, 3))
P = np.pad(sm, 1)
n9 = {(dy, dx): P[1 + dy: P.shape[0] - 1 + dy, 1 + dx: P.shape[1] - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
allsum = sum(n9.values())
lin = lambda keys: np.maximum(3 * sum(n9[q] for q in keys) - allsum, 0) / 6   # 2·(3 ô trên đường) − (6 ô còn lại)
maps = {"ngang [-1;2;-1]": lin([(0, -1), (0, 0), (0, 1)]), "chéo xuống ↘": lin([(-1, -1), (0, 0), (1, 1)]),
        "chéo lên ↗": lin([(-1, 1), (0, 0), (1, -1)]), "khối mực (trung bình 3×3)": allsum / 9}
fig, ax = plt.subplots(4, 1, figsize=(13, 6.2), constrained_layout=True)
for a_, (name, mp) in zip(ax, maps.items()):
    a_.imshow(mp, cmap="magma"); a_.set_title(f"Đáp ứng bộ lọc {name} · trung bình {mp.mean():.3f}, phân vị 98 = {np.percentile(mp, 98):.2f}"); a_.axis("off")
savefig(fig, "2b_conv_maps.png", "Bước 2b · Bản đồ đáp ứng của bộ lọc tích chập định hướng",
        "Mặt nạ mực thu 1/4 (mỗi điểm nhìn vùng 12×12 px gốc) được cho qua 4 bộ lọc 3×3: ngang, hai hướng chéo và khối mực. Thống kê (trung bình, phân vị 98, tỉ lệ vượt 0,45) cùng lưới 3×6 mật độ mực tạo 36 đặc trưng; ghép với 29 đặc trưng hình thái ở bước 2a thành vector 65 chiều đưa vào mạng MLP.")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
idx = [f"#{r['i'] + 1}" for r in rows]
ax[0].bar(idx, [r["p"] for r in rows], color=["tab:red" if r["p"] >= strike_mlp.threshold else "tab:gray" for r in rows])
ax[0].axhline(strike_mlp.threshold, ls="--", c="k", lw=.8); ax[0].set_ylim(0, 1); ax[0].set_title("ConvMLP: P(có gạch xóa)")
ax[1].bar(idx, [r["b"] for r in rows], color=["tab:blue" if r["b"] >= blank_mlp.threshold else "tab:gray" for r in rows])
ax[1].axhline(blank_mlp.threshold, ls="--", c="k", lw=.8); ax[1].set_ylim(0, 1); ax[1].set_title(f"Blank-MLP: P(ô trống), ngưỡng {blank_mlp.threshold:.2f}")
gl = [len(norm_key((gt['cau'][r['i']].get('noi_dung') or ''))) if r['i'] < len(gt['cau']) else 0 for r in rows]
x = np.arange(len(rows))
ax[2].bar(x - .2, [np.expm1(r["L"]) for r in rows], .4, label="dự báo"); ax[2].bar(x + .2, gl, .4, label="nhãn (ký tự)")
ax[2].set_xticks(x, idx); ax[2].set_title("Hồi quy độ dài: số ký tự kỳ vọng"); ax[2].legend(fontsize=8)
savefig(fig, "2c_dl_outputs.png", "Bước 2c · Đầu ra của các mô hình nhỏ cho từng ô",
        "Ba mô hình chạy trên CPU, dưới 1 giây mỗi trang. Ô vượt ngưỡng gạch xóa và ô trống được ghi vào lời nhắc của bước 3; độ dài kỳ vọng dùng để phát hiện ô đọc thiếu hoặc thừa.")

# ---------- Bước 2b: định vị đoạn bị gạch (src/strike_localize) trên các ô ConvMLP báo có gạch
import src.strike_localize as SL  # noqa: E402
from src.blocks_v8 import bottom_handwriting_extent  # noqa: E402
from src.cell_flags import _line_open as _lo, _shift as _sh  # noqa: E402

flag_cells = [i for i, r in enumerate(rows) if r["p"] >= strike_mlp.threshold]
for i in flag_cells[:3]:
    cim = pils[i]
    M2, lines2, oy2, ox2 = SL.prepare(cim)
    raw, _, _ = SL.ink_mask(cim)
    t2 = M2 | _sh(M2, 1, 0) | _sh(M2, -1, 0) | _sh(M2, 0, 1) | _sh(M2, 0, -1)
    H2 = _lo(t2, 0, 1, 16) & M2
    vis = np.dstack([~raw] * 3).astype(float)
    vis[raw & ~M2] = (0.55, 0.75, 1.0)                   # đã loại: dòng kẻ in, cột nhãn (xanh nhạt)
    mid_all = np.zeros_like(H2)
    for a2, b2 in lines2:
        h2 = b2 - a2
        lo2, hi2 = a2 + int(SL.MID * h2), b2 - int(SL.MID * h2)
        mid_all[lo2:hi2] |= H2[lo2:hi2]
        vis[a2, :] = vis[b2 - 1, :] = (0.2, 0.7, 0.2)     # biên dòng chữ (xanh lá)
        Hmid = np.zeros_like(H2); Hmid[lo2:hi2] = H2[lo2:hi2]
        for x0_, x1_ in SL._runs(Hmid.any(axis=0)):
            if x1_ - x0_ + 1 >= SL.MIN_WIDTH * h2:
                for xx in np.where(SL._crossing_cols(M2, Hmid, x0_, x1_))[0]:
                    vis[a2:a2 + 3, x0_ + xx] = (0.85, 0, 0)  # cột có nét chữ đi xuyên (vạch đỏ trên đỉnh dòng)
    vis[mid_all] = (1.0, 0.55, 0.0)                      # nét ngang dài ở vùng giữa dòng (cam)
    bxs = SL.localize_strikes(cim)
    fig, ax = plt.subplots(4, 1, figsize=(13, 8.8), constrained_layout=True)
    ax[0].imshow(cim); ax[0].set_title(f"Ô #{i + 1}: ConvMLP P(gạch) = {rows[i]['p']:.2f} ≥ ngưỡng → chạy bộ định vị")
    ax[1].imshow(vis); ax[1].set_title("Xanh nhạt: dòng kẻ in và cột nhãn đã loại · xanh lá: biên dòng chữ · cam: nét ngang dài "
                                       "giữa dòng · vạch đỏ: cột có nét chữ đi xuyên")
    ax[2].imshow(SL.draw_strike_marks(cim, bxs))
    ax[2].set_title((f"Kết quả: {len(bxs)} đoạn bị gạch (khung đỏ) — "
                     + ", ".join(b["kind"] for b in bxs)) if bxs else "Kết quả: không có nét gạch dài")
    ax[3].imshow(SL.erase_strikes(cim, bxs))
    ax[3].set_title("Chế độ che (--strike-mode erase): ảnh ô gửi cho mô hình, đoạn bị gạch đã tô màu nền")
    for a_ in ax: a_.axis("off")
    savefig(fig, f"2d_strike_cell{i + 1}.png", f"Bước 2b · Định vị đoạn bị gạch trên ô #{i + 1}",
            f"Chỉ bắt NÉT GẠCH DÀI: nét ngang ở vùng giữa dòng, dài ≥ {SL.MIN_WIDTH} lần chiều cao dòng và có ≥ {SL.MIN_CROSS} "
            "chỗ nét chữ đi xuyên qua (mực sát ngay trên và ngay dưới nét). Ký hiệu toán có gạch ngắn bên trong (θ, ∅, ≠), "
            "gạch phân số, dấu = không đủ dài hoặc không bị nét chữ xuyên qua nên không bị khoanh. Khung đỏ được vẽ lên ảnh "
            "ô gửi cho mô hình, kèm lời nhắc chép chữ trong khung vào <del>…</del>.")

ext = bottom_handwriting_extent(img_path, boxes)
if boxes:
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.25]})
    y0l = boxes[-1][0]
    ax[0].imshow(page.convert("RGB")); ax[0].axis("off")
    ax[0].add_patch(plt.Rectangle((4, y0l), page.width - 8, boxes[-1][1] - y0l, fill=False, ec="tab:blue", lw=2.5))
    if ext["has_ink"]:
        ax[0].add_patch(plt.Rectangle((4, y0l), page.width - 8, ext["y_end"] - y0l, fill=False, ec="red", lw=2.5, ls="--"))
    ax[0].set_title("Khung câu cuối: xanh = theo đường kẻ bảng · đỏ đứt = kéo dài phủ chữ viết dưới bảng")
    last_img = page.convert("RGB").crop((0, y0l, page.width, ext["y_end"] if ext["has_ink"] else boxes[-1][1]))
    ax[1].imshow(last_img); ax[1].axis("off")
    ax[1].set_title("Ảnh câu cuối gửi cho mô hình (" + (f"đã kéo dài {ext['y_end'] - boxes[-1][1]} px" if ext["has_ink"]
                                                      else "không có chữ dưới bảng") + ")")
    savefig(fig, "1e_last_cell_extend.png", "Bước 1e · Kéo dài khung câu cuối phủ chữ viết tràn dưới bảng",
            "Vùng dưới đáy bảng được nhị phân hóa; loại ô vuông đen in sẵn (khối mực đặc), vết gấp/vết quét dọc và dòng kẻ in; "
            "mọi dải mực còn lại (≥ 3 hàng) được coi là chữ viết tràn. Khung câu cuối kéo xuống tới dòng mực thấp nhất, "
            "nên phần viết tràn nằm liền trong ảnh của câu gần nhất và được chép nối vào câu đó, không bị mất.")

# ---------- Bước 3–5 từ trace
E = html.escape


def cer(ref, hyp):
    r = norm_key(ref)
    return 100 * Levenshtein.distance(r, norm_key(hyp)) / max(1, len(r))


rows35 = ""
for i, c in enumerate(cells):
    g_ = gt["cau"][i] if i < len(gt["cau"]) else {}
    ref = g_.get("noi_dung") or ""
    fin = c["stage5"]["after_canon"] or c["stage3"]["clean_body"]
    rows35 += (f"<tr><td>Câu {E(c['so_cau_final'])}</td><td><pre>{E(ref)}</pre>"
               + (f"<div class=muted>gạch xóa: {E(' | '.join(g_.get('gach_xoa') or []))}</div>" if g_.get("gach_xoa") else "")
               + f"</td><td><pre>{E(c['stage3']['raw_body'])}</pre></td><td><pre>{E(fin)}</pre>"
               f"<div class=muted>{E(', '.join(c['stage5']['applied_rules']) or 'chuẩn hóa: không đổi')}</div></td>"
               f"<td class=num>{cer(ref, fin):.1f}%</td></tr>")
tot = cer(render(gt), "\n".join(f"Câu {c['so_cau_final']}: {c['stage5']['after_canon'] or c['stage3']['clean_body']}" for c in cells))


def pred_of(path):
    p = ROOT / path
    for l in open(p, encoding="utf-8") if p.exists() else []:
        r = json.loads(l)
        if r["sample_id"] == sid and r.get("error") in (None, "None", ""):
            return r["prediction"]
    return None


base_pred, final_pred = pred_of(args.baseline), pred_of(args.final)
cmp_html = ""
if base_pred is not None and final_pred is not None:
    ref = render(gt)
    cmp_html = (f"<h2>So sánh với baseline trên trang này</h2><p class=muted>Baseline: Gemma 4 gốc, một ảnh nguyên trang + câu lệnh ngắn, "
                f"không xử lý gì. CER chuẩn hóa cả trang: <b>baseline {cer(ref, base_pred):.2f}%</b> · "
                f"<b>phương pháp đề xuất {cer(ref, final_pred):.2f}%</b>.</p><div class=tw><table><tr><th>Nhãn đúng</th>"
                f"<th>Baseline</th><th>Phương pháp đề xuất</th></tr><tr><td><pre>{E(ref)}</pre></td><td><pre>{E(base_pred)}</pre></td>"
                f"<td><pre>{E(final_pred)}</pre></td></tr></table></div>")
tm = trace["timing_ms"]
# nhúng base64 để một file HTML tự đủ hình (trình xem trong app không nạp ảnh cục bộ theo đường dẫn tương đối)
b64 = lambda n: "data:image/png;base64," + base64.b64encode((OUT / n).read_bytes()).decode()
figs = "".join(f"<h2>{E(tt)}</h2><p class=muted>{E(nt)}</p><img src='{b64(n)}'>" for n, tt, nt in FIG)
DARK = "--bg:#15171b;--ink:#eceef1;--muted:#a3a9b3;--line:#2d3036;--card:#1d2025;color-scheme:dark"
doc = f"""<!doctype html><meta charset=utf-8><title>Các bước xử lý</title>
<style>:root{{--bg:#fff;--ink:#16181d;--muted:#5d6470;--line:#e3e5e8;--card:#f6f7f9}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{{DARK}}}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,'Segoe UI',sans-serif;padding:0 16px}}
main{{max-width:1100px;margin:0 auto;padding:24px 0 60px}} h2{{font-size:18px;margin-top:34px;border-top:1px solid var(--line);padding-top:12px}}
img{{max-width:100%;background:#fff;border:1px solid var(--line);border-radius:6px}} .muted{{color:var(--muted);font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}}
th{{background:var(--card)}} pre{{white-space:pre-wrap;margin:0;font:13px/1.45 ui-monospace,Consolas,monospace}} .num{{text-align:center}}
.box{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}} .tw{{overflow-x:auto}}</style><main>
<h1>Phương pháp đề xuất: kết quả từng bước trên trang {E(sid)}</h1>
<p class=muted>Phiếu {E(trace['loai_phieu'])}, tập test. Thời gian: bước 1 {tm.get('stage1_layout_ms', 0) / 1000:.2f} s · bước 2 {tm.get('stage2_dl_ms', 0) / 1000:.2f} s · bước 3 {tm.get('stage3_pass1_ms', 0) / 1000:.1f} s · bước 5 {tm.get('stage5_post_ms', 0):.1f} ms.</p>
{figs}
<h2>Bước 3 · Lời nhắc sinh riêng cho trang này (từ kết quả bước 1–2)</h2>
<div class=box><pre>{E(trace.get('dynamic_hint_injected') or '(không có)')}</pre></div>
<h2>Bước 3 → 5 · Mô hình đọc và chuẩn hóa, so với nhãn</h2>
<div class=tw><table><tr><th>Ô</th><th>Nhãn đúng</th><th>Gemma đọc (bước 3)</th><th>Sau chuẩn hóa (bước 5)</th><th>CER</th></tr>{rows35}</table></div>
<p><b>CER chuẩn hóa cả trang: {tot:.2f}%</b></p>{cmp_html}</main>"""
(OUT.parent / "steps.html").write_text(doc, encoding="utf-8")
print("wrote", OUT.parent / "steps.html", "| figs", [f[0] for f in FIG], "| soi ô", k + 1,
      "| P trace vs tính lại", [(round(c["stage2"]["crossout_prob"], 3), round(r["p"], 3)) for c, r in zip(cells, rows)])
