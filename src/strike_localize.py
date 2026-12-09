"""Định vị VÙNG chữ bị gạch xóa bên trong một ô (bước 2b của phương pháp đề xuất).

Bước 2 cũ chỉ trả lời "ô này có gạch xóa không" (ConvMLP, precision test 39%). Mô-đun này trả về KHUNG từng đoạn bị gạch
để vẽ đánh dấu lên ảnh ô và nhắc mô hình đọc bỏ qua. Chỉ dùng xử lý ảnh NumPy, theo ý tưởng của Chaudhuri & Adak (2017):
nét gạch là một nét gần thẳng, dài so với chiều cao dòng và CẮT XUYÊN qua nhiều nét chữ; thêm luật mật độ mực cho vùng tô đen.

Ba loại nét được dò trên từng dòng chữ (tách bằng hồ sơ chiếu ngang), ở nửa độ phân giải:
  1. ngang  : nét ngang dài nằm ở vùng giữa dòng, có >= MIN_CROSS chỗ nét chữ đi xuyên qua (chữ chạm cả trên lẫn dưới).
              Gạch chân / dòng kẻ nằm ở đáy dòng; gạch phân số không chạm tử và mẫu → bị loại.
  2. chéo   : nét chéo dài (dấu X, gạch chéo) phủ theo chiều cao >= 1,1 lần chiều cao dòng.
  3. tô đen : vùng có mật độ mực trong cửa sổ h×h >= BLOB_DENSITY (chữ bị tô kín / gạch rối).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.cell_flags import _line_open, _shift

MID = 0.22          # nét ngang phải nằm trong [22%, 78%] chiều cao dòng (loại gạch chân, dòng kẻ ở đáy dòng)
# MIN_CROSS, MIN_WIDTH: chọn bằng scripts/eval_strike_localize.py --grid trên ảnh gạch tổng hợp từ trang TRAIN (F1 mức
# từ), ô thật dev và ô ký hiệu toán sạch của train (báo nhầm); tập test chỉ dùng để báo kết quả cuối.
MIN_CROSS = 6       # số đoạn cột mà nét chữ chạm sát ngay trên/dưới nét ngang
MIN_WIDTH = 1.6     # bề rộng nét ngang >= 1,6 × chiều cao dòng
# Tiêu chí "tỉ lệ cột chạm chữ >= TOUCH_FRAC": TẮT (1.1). Đo --grid: bật ở 0,3–0,6 thì precision mức từ tụt 94% -> 53%
# vì nét ngang của chính con chữ (t, đ, dấu) cũng chạm chữ liên tục.
TOUCH_FRAC = 1.1
DIAG_SPAN = 1.1     # nét chéo phủ >= 1,1 × chiều cao dòng
BLOB_DENSITY = 0.75
BLOB_WIN = 0.5      # cửa sổ tính mật độ = BLOB_WIN × chiều cao dòng
GAP = 3             # nối các đoạn cách nhau <= GAP cột
LABEL_COL = 0.09    # bỏ 9% bề rộng bên trái ô: cột nhãn in sẵn và cột ô tròn tô (phiếu B)
LINE_PITCH = 50     # khoảng cách dòng kẻ in của phiếu ở nửa độ phân giải (dùng khi ô chỉ có một dải chữ)
BRIDGE = False      # nối lại nét chữ bị cắt khi xóa dòng kẻ (inpainting trên mặt nạ, đợt 1): TẮT. Đo eval_strike_localize:
                    # F1 mức từ tổng hợp 0,534 -> 0,521, ô có khung đúng trên dev 35 -> 33 (nét nối làm cụm chữ dính nhau)


def ink_mask(image: Image.Image) -> tuple[np.ndarray, int, int]:
    """Mặt nạ mực nửa độ phân giải (giống src.cell_flags.ink) + độ lệch (dy, dx) ở ảnh gốc để đổi toạ độ về ô."""
    a = np.asarray(image.convert("L"), dtype=np.float32)
    m = min(12, a.shape[0] // 10)
    a = a[m:a.shape[0] - m, 12:a.shape[1] - 12]
    k = a < min(235.0, float(np.percentile(a, 85)) - 30)
    k[k.mean(axis=1) > .6] = False
    # vạch dọc in sẵn (cột nhãn, khung): cột gần như kín mực theo chiều cao
    k[:, k.mean(axis=0) > .6] = False
    h, w = k.shape[0] // 2 * 2, k.shape[1] // 2 * 2
    M = k[:h, :w].reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))
    return M, m, 12


def light_mask(image: Image.Image) -> np.ndarray:
    """Mặt nạ mực NHẠT (ngưỡng nền − 12) cùng lưới với ink_mask: chỉ để dò dòng kẻ chấm in mờ."""
    a = np.asarray(image.convert("L"), dtype=np.float32)
    m = min(12, a.shape[0] // 10)
    a = a[m:a.shape[0] - m, 12:a.shape[1] - 12]
    k = a < float(np.percentile(a, 85)) - 12
    k[:, k.mean(axis=0) > .6] = False
    h, w = k.shape[0] // 2 * 2, k.shape[1] // 2 * 2
    return k[:h, :w].reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))


def guide_rows_spread(M: np.ndarray, bins: int = 10, need: int = 8, dens: float = 0.2, thick: int = 5,
                      x_lo: float = 0.09, x_hi: float = 0.97) -> list[tuple[int, int]]:
    """Dòng kẻ in sẵn theo độ TRẢI ĐỀU: trên vùng viết [x_lo, x_hi] bề rộng, dải 3 hàng quanh hàng r có mật độ mực
    >= `dens` ở >= `need`/`bins` đoạn bề rộng (dòng chấm mờ, hơi nghiêng hay bị chữ che một đoạn vẫn đạt); và các hàng
    đạt liền nhau không quá `thick` hàng (dòng chữ dày đặc hoặc nét gạch đè lên chữ tạo dải dày hơn nhiều)."""
    n, W = M.shape
    a, b = int(x_lo * W), int(x_hi * W)
    if b - a < bins:
        return []
    ok = np.zeros(n, bool)
    for r in range(n):
        band = M[max(0, r - 1):r + 2, a:b].any(axis=0)
        ok[r] = sum(seg.mean() >= dens for seg in np.array_split(band, bins)) >= need
    out = []
    for s, e in _runs(ok, gap=0):
        if e - s + 1 <= thick:
            out.append((max(0, s - 1), min(n, e + 2)))
    return out


def guide_rows(M: np.ndarray, cover: float = 0.3, thick: int = 3, peak: float = 1.8) -> list[tuple[int, int]]:
    """Dòng kẻ in sẵn (liền hoặc chấm), dò trên mặt nạ nhạt: dải mảnh <= `thick` hàng phủ > `cover` bề rộng VÀ là đỉnh
    nhọn — phủ >= `peak` lần mức phủ của các hàng cách 4–7 hàng phía trên và dưới. Hàng chữ viết dày đặc có thể phủ
    tới ~0,4 nhưng tăng giảm dần qua nhiều hàng nên không phải đỉnh nhọn; dòng kẻ in thì mảnh và đều."""
    cov = M.mean(axis=1)
    n = len(cov)
    rows = np.zeros(n, bool)
    W = M.shape[1]
    for r in np.where(cov > cover)[0]:
        # dòng kẻ in trải ĐỀU cả bề rộng ô: >= 8/10 đoạn bề rộng có mật độ mực >= 0,25 ở hàng này. Nét gạch tay dài
        # (kể cả gạch hết một dòng chữ) chỉ nằm trên phần có chữ, phần lề phải trống → không bị coi là dòng kẻ.
        band = M[max(0, r - 1):r + 2].any(axis=0)
        if sum(seg.mean() >= 0.25 for seg in np.array_split(band, 10)) < 8 or W < 10:
            continue
        ctx = np.concatenate([cov[max(0, r - 7):max(0, r - 3)], cov[r + 4:r + 8]])
        rows[r] = ctx.size == 0 or cov[r] >= peak * float(np.median(ctx))
    out, y = [], 0
    while y < n:
        if rows[y]:
            e = y
            while e < n and rows[e]:
                e += 1
            if e - y <= thick:
                out.append((max(0, y - 1), min(n, e + 1)))
            y = e
        else:
            y += 1
    return out


def text_lines(M: np.ndarray, guides: list[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    """Dải dòng chữ [(y0, y1)]. Phiếu có dòng kẻ in sẵn → mỗi dòng chữ là vùng giữa hai dòng kẻ liên tiếp (chữ viết tay
    có tử/mẫu, dấu và nét móc nên chiếu ngang thường không có khe trống giữa các dòng). Không có dòng kẻ → chiếu ngang."""
    W = M.shape[1]
    if guides and len(guides) >= 1:
        cuts = [0] + [g for ab in guides for g in ab] + [M.shape[0]]
        bands = [(cuts[i], cuts[i + 1]) for i in range(0, len(cuts), 2)]
        bands = [(a, b) for a, b in bands if b - a >= 6 and M[a:b].sum() > max(20, 0.002 * W * (b - a))]
        if bands:
            return bands
    rows = M.sum(axis=1)
    on = rows > max(2, 0.004 * W)
    spans, s = [], None
    for y, v in enumerate(np.append(on, False)):
        if v and s is None:
            s = y
        elif not v and s is not None:
            spans.append([s, y])
            s = None
    spans = [sp for sp in spans if not (sp[1] - sp[0] <= 3 and rows[sp[0]:sp[1]].max() > 0.3 * W)]
    if not spans:
        return []
    med = float(np.median([b - a for a, b in spans]))
    out = [spans[0]]
    for a, b in spans[1:]:
        if a - out[-1][1] < 0.45 * med:      # nối dấu, chỉ số, tử/mẫu sát nhau vào cùng dòng
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if b - a >= 0.4 * med]


def _runs(cols: np.ndarray, gap: int = GAP) -> list[tuple[int, int]]:
    """Các đoạn cột liên tiếp (cho phép hở <= gap) từ mảng bool 1D."""
    xs = np.where(cols)[0]
    if xs.size == 0:
        return []
    out, s, p = [], xs[0], xs[0]
    for x in xs[1:]:
        if x - p > gap + 1:
            out.append((int(s), int(p)))
            s = x
        p = x
    out.append((int(s), int(p)))
    return out


def _crossing_cols(M: np.ndarray, H: np.ndarray, x0: int, x1: int, both: bool = False) -> np.ndarray:
    """Cột của đoạn [x0, x1] mà nét chữ đi XUYÊN qua nét ngang: có mực sát ngay trên và sát ngay dưới nét.
    Gạch phân số / dấu = không chạm tử, mẫu nên gần như không có cột xuyên; gạch xóa đè lên chữ thì có nhiều."""
    # đường tâm của nét gạch: trung vị hàng của điểm nét ngang trong cửa sổ trượt 9 cột (chịu được nét nghiêng, cong nhẹ)
    cy = np.full(x1 - x0 + 1, -1.0)
    for i, x in enumerate(range(x0, x1 + 1)):
        ys = np.where(H[:, max(x0, x - 4):min(x1, x + 4) + 1])[0]
        if ys.size:
            cy[i] = float(np.median(ys))
    hit = np.zeros(x1 - x0 + 1, bool)
    for i, x in enumerate(range(x0, x1 + 1)):
        if cy[i] < 0:
            continue
        c = int(round(cy[i]))
        ys = np.where(H[max(0, c - 2):c + 3, x])[0]
        if ys.size == 0:
            continue
        top, bot = max(0, c - 2) + int(ys.min()), max(0, c - 2) + int(ys.max())   # bề dày nét gạch tại cột này
        col = M[:, max(0, x - 1):x + 2].any(axis=1)
        # nét chữ CHẠM nét gạch: có mực liền ngay sát trên (2 hàng) hoặc ngay sát dưới (2 hàng) phần nét gạch.
        # (Đã thử đòi nét chữ kéo dài >= 4 hàng để loại chấm dòng kẻ: precision mức từ tụt 95% -> 78%, recall 40% -> 25%
        # vì chữ tay mảnh — bỏ; mẩu dòng kẻ được loại bằng lọc chiều cao cụm chữ trong words().)
        above, below = col[max(0, top - 2):top].any(), col[bot + 1:bot + 3].any()
        # both=True: nét chữ đi XUYÊN qua (mực sát cả trên lẫn dưới) — gạch ngang của chính con chữ (T, t, đ, A, 4, 7)
        # chỉ chạm thân chữ ở một phía nên không tính
        hit[i] = (above and below) if both else (above or below)
    return hit


def prepare(image: Image.Image):
    """(mặt nạ đã bỏ dòng kẻ + cột nhãn, các dải dòng chữ đã thu về phần có mực, oy, ox) — dùng chung cho định vị
    và cho bộ đánh giá (scripts/eval_strike_localize.py)."""
    M, oy, ox = ink_mask(image)
    L = light_mask(image)[:M.shape[0], :M.shape[1]]
    # hợp hai cách dò: dòng kẻ đậm phủ > 45% trên mặt nạ thường, và dòng chấm mờ là đỉnh nhọn trên mặt nạ nhạt
    rows = np.zeros(M.shape[0], bool)
    for a, b in guide_rows(M, cover=0.45, peak=0.0) + guide_rows(L) + guide_rows_spread(L):
        rows[a:b] = True
    guides = _runs(rows, gap=0)
    guides = [(a, b + 1) for a, b in guides]
    # dòng kẻ in cách đều nhau: suy vị trí dòng kẻ bị sót (bị chữ đè dày) từ bước dòng của các dòng kẻ đã dò được,
    # xác nhận bằng một hàng là ĐỈNH NHỌN của độ phủ mặt nạ nhạt trong ±3 hàng quanh vị trí dự đoán
    centers = [(a + b) // 2 for a, b in guides]
    diffs = [d for d in np.diff(centers) if 0.6 * LINE_PITCH <= d <= 1.6 * LINE_PITCH]
    pitch = int(np.median(diffs)) if diffs else 0
    cov = L.mean(axis=1)

    def is_peak(r: int) -> bool:
        """Hàng r là đỉnh nhọn: phủ >= 1,5 lần trung vị các hàng cách 4–8 hàng (dòng kẻ in mảnh; giữa dòng chữ thì không)."""
        ctx = np.concatenate([cov[max(0, r - 8):max(0, r - 3)], cov[r + 4:r + 9]])
        return ctx.size > 0 and cov[r] >= 1.5 * float(np.median(ctx)) and cov[r] >= 0.15

    if pitch:   # chỉ suy khi đo được bước dòng từ >= 2 dòng kẻ thật
        have = set(centers)
        for c in list(centers):
            for k in range(-M.shape[0] // pitch - 1, M.shape[0] // pitch + 2):
                p = c + k * pitch
                if not (2 <= p < M.shape[0] - 2) or any(abs(p - h) <= pitch // 3 for h in have):
                    continue
                lo, hi = max(0, p - 3), min(M.shape[0], p + 4)
                r = lo + int(np.argmax(cov[lo:hi]))
                if is_peak(r):
                    guides.append((max(0, r - 1), r + 2))
                    have.add(r)
        guides.sort()
    for a, b in guides:          # xóa dòng kẻ để nó không thành "nét ngang" giả
        keep = M[max(0, a - 1)] & M[min(M.shape[0] - 1, b)] if BRIDGE else None
        M[a:b] = False
        if BRIDGE:               # inpainting trên mặt nạ: nối lại nét chữ đi XUYÊN dòng kẻ (có mực sát trên và sát dưới)
            M[a:b, keep] = True
    M[:, :int(LABEL_COL * M.shape[1])] = False   # cột nhãn "Câu …" và cột ô tròn tô của phiếu B
    bands = text_lines(M, guides)
    # dải cao bất thường = hai dòng chữ dính nhau vì dòng kẻ giữa chúng bị chữ đè nên không dò được: tách tại hàng có
    # độ phủ mặt nạ nhạt lớn nhất ở khúc giữa dải (chính là dòng kẻ bị sót) và xóa dòng kẻ đó
    if bands:
        # mốc chiều cao dòng: trung vị các dải của ô; ô chỉ có 1 dải thì dùng khoảng cách dòng kẻ chuẩn của phiếu
        # (~50 hàng ở nửa độ phân giải, đo trên các ô có >= 2 dải)
        med_h = float(np.median([b - a for a, b in bands])) if len(bands) >= 2 else LINE_PITCH
        split = []
        for a, b in bands:
            if b - a > 1.6 * med_h:
                lo, hi = a + int(0.3 * (b - a)), a + int(0.7 * (b - a))
                seg = cov[lo:hi]
                r = lo + int(np.argmax(seg)) if seg.size else -1
                if r >= 0 and is_peak(r):
                    M[max(0, r - 2):r + 3] = False
                    split += [(a, max(a + 1, r - 2)), (min(b - 1, r + 3), b)]
                    continue
            split.append((a, b))
        bands = split
    lines = []
    for a, b in bands:
        ys_ink = np.where(M[a:b].any(axis=1))[0]
        if ys_ink.size:
            lines.append((a + int(ys_ink[0]), a + int(ys_ink[-1]) + 1))   # thu dải về đúng phần có mực
    return M, lines, oy, ox


def words(M: np.ndarray, a: int, b: int, gap_frac: float = 0.35, min_tall: float = 0.25) -> list[tuple[int, int]]:
    """Các cụm chữ (từ) trên dòng [a, b): tách theo khe cột trống rộng >= gap_frac × chiều cao dòng. Cụm có mực trải
    < min_tall chiều cao dòng (mẩu dòng kẻ in sót, chấm lẻ) không phải chữ nên bị bỏ."""
    h = max(b - a, 4)
    cols = M[a:b].any(axis=0)
    out = []
    for x0, x1 in _runs(cols, gap=max(2, int(gap_frac * h))):
        if x1 - x0 < 2:
            continue
        ys = np.where(M[a:b, x0:x1 + 1].any(axis=1))[0]
        if ys.size and ys[-1] - ys[0] + 1 >= min_tall * h:
            out.append((x0, x1))
    return out


def components(M: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Gán nhãn khối mực liền nhau (8 láng giềng) bằng đoạn chạy theo hàng + hợp nhất (chỉ NumPy, không cần scipy).
    Trả (ảnh nhãn, [{label, x0, y0, x1, y1, area}])."""
    H, W = M.shape
    parent = [0]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    runs_by_row = []
    prev: list[tuple[int, int, int]] = []
    for y in range(H):
        d = np.diff(np.concatenate(([0], M[y].astype(np.int8), [0])))
        cur = []
        j = 0
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
            lab = 0
            while j < len(prev) and prev[j][1] < s - 1:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] <= e + 1:
                pl = find(prev[k][2])
                if lab == 0:
                    lab = pl
                elif pl != lab:
                    parent[max(pl, lab)] = min(pl, lab)
                    lab = min(pl, lab)
                k += 1
            if lab == 0:
                parent.append(len(parent))
                lab = len(parent) - 1
            cur.append((int(s), int(e), lab))
        runs_by_row.append(cur)
        prev = cur
    labels = np.zeros((H, W), np.int32)
    for y, cur in enumerate(runs_by_row):
        for s, e, lab in cur:
            labels[y, s:e + 1] = find(lab)
    stats = []
    for lab in np.unique(labels[labels > 0]):
        ys, xs = np.where(labels == lab)
        stats.append({"label": int(lab), "x0": int(xs.min()), "y0": int(ys.min()), "x1": int(xs.max()),
                      "y1": int(ys.max()), "area": int(ys.size)})
    return labels, stats


def erosion_depth(M: np.ndarray, max_iter: int = 10) -> np.ndarray:
    """Số lần co ảnh (4 láng giềng) mỗi điểm mực còn sống sót ≈ nửa bề dày nét tại đó (biến đổi khoảng cách thô)."""
    depth = np.zeros(M.shape, np.int16)
    cur = M.copy()
    for i in range(1, max_iter + 1):
        cur = cur & _shift(cur, 1, 0) & _shift(cur, -1, 0) & _shift(cur, 0, 1) & _shift(cur, 0, -1)
        if not cur.any():
            break
        depth[cur] = i
    return depth


# Cục tô đen: khối mực có nét DÀY bất thường so với nét bút của chính người viết và lấp kín khung bao
BLACKOUT = True
# Ngưỡng chọn bằng --grid (ảnh tổng hợp train + dev + ô toán train): so với tắt luật, dev P 69% -> 73%, R 21% -> 26%,
# báo nhầm ô toán không tăng. Ngưỡng lỏng hơn (2,5× / lấp 0,5) bắt thêm nhưng khoanh nhầm thêm ~20 ô có dấu =.
BLK_DEPTH_REL = 3.5   # độ sâu co lớn nhất >= BLK_DEPTH_REL × trung vị độ sâu các khối mực của ô
BLK_DEPTH_ABS = 4     # và >= 4 (≈ nét dày >= 16 px ở ảnh gốc)
BLK_FILL = 0.50       # và mực lấp >= 50% khung bao của khối (chữ thường thưa hơn nhiều)
# Ngưỡng chạm theo mật độ (>= 3 đoạn chạm và >= TOUCH_PER_H đoạn / chiều cao dòng): TẮT (0). --grid: bật thì precision
# mức từ tụt 91% -> 63–72% và báo nhầm ô toán tăng 3–4 lần, recall chỉ thêm ~4 điểm.
TOUCH_PER_H = 0


def blackout_labels(M: np.ndarray, line_h: float) -> tuple[np.ndarray, list[dict]]:
    """Nhãn các khối mực là cục tô đen (độ dày nét và độ lấp vượt hẳn mức của ô)."""
    labels, stats = components(M)
    if not stats:
        return labels, []
    depth = erosion_depth(M)
    for s in stats:
        sub = labels[s["y0"]:s["y1"] + 1, s["x0"]:s["x1"] + 1] == s["label"]
        s["depth"] = int(depth[s["y0"]:s["y1"] + 1, s["x0"]:s["x1"] + 1][sub].max())
        s["fill"] = s["area"] / max(1, (s["x1"] - s["x0"] + 1) * (s["y1"] - s["y0"] + 1))
    big = [s["depth"] for s in stats if s["area"] >= 20]
    pen = float(np.median(big)) if big else 1.0
    out = [s for s in stats if s["depth"] >= max(BLK_DEPTH_ABS, BLK_DEPTH_REL * pen) and s["fill"] >= BLK_FILL
           and (s["y1"] - s["y0"] + 1) >= 0.3 * line_h and s["area"] >= 30]
    return labels, out


# Luật gạch NGẮN (đợt 2): từ hẹp (<= SHORT_MAXW × chiều cao dòng) bị một nét ngang giữa dòng dài >= SHORT_MIN_W × chiều
# cao dòng, chạm chữ >= SHORT_CROSS đoạn và phủ >= SHORT_COVER bề rộng từ. Luật dài cũ (>= 1,6× và >= 6 chỗ chạm) bỏ sót
# hết các đoạn gạch <= 3 ký tự (trung vị đoạn gạch trong nhãn là 4 ký tự).
# Chọn bằng scripts/eval_strike_v9.py trên dev (đúng cách pipeline dùng: khung ở ô ConvMLP >= ngưỡng gợi ý): ô có khung
# đúng 31 -> 53 (sai 3 -> 25); ở mức tin cậy cao (ConvMLP >= 0,8) 24 -> 34 (sai 0 -> 4).
SHORT = True
SHORT_MIN_W = 0.8
SHORT_CROSS = 3
SHORT_COVER = 0.7
SHORT_MAXW = 4.0
SHORT_THROUGH = 0   # >= bao nhiêu chỗ nét chữ đi XUYÊN qua nét ngắn (mực cả trên lẫn dưới); 0 = không xét. Đo dev:
                    # 1–3 gần như không đổi gì (gạch ngang của T, t, đ vẫn có mực sát cả hai phía) → tắt
SHORT_NO_EQ = False  # bỏ nét ngắn gồm HAI vạch ngang song song tách rời (dấu =, ≠). TẮT: trên ô toán sạch của train số ô
                     # có dấu = bị khoanh vẫn 23 → khung sai ở các ô này không đến từ chính hai vạch của dấu =


def _two_bars(band: np.ndarray, cover: float = 0.5, gap: int = 2) -> bool:
    """Dải nét ngang (hàng × cột của đoạn) có >= 2 nhóm hàng tách nhau >= gap hàng, mỗi nhóm phủ >= cover bề rộng."""
    rows = band.mean(axis=1) >= cover
    return len(_runs(rows, gap=gap - 1)) >= 2


def thin(M: np.ndarray) -> np.ndarray:
    """Khung xương 1 điểm ảnh (Zhang & Suen 1984), vector hóa NumPy. Đã thử dùng mật độ điểm giao cắt và độ dài khung
    xương (tương đối theo ô) để bắt gạch rối/zigzag (đợt 2): KHÔNG dùng được — trên ảnh tổng hợp, ngưỡng bắt 89/502 từ
    bị gạch thì báo nhầm 625/9.122 từ sạch, vì chữ viết liền, dấu tiếng Việt và ký hiệu toán vốn nhiều điểm giao."""
    img = np.pad(M.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = sum(x.astype(np.int16) for x in nb[:8])
            A = sum(((nb[i] == 0) & (nb[i + 1] == 1)).astype(np.int16) for i in range(8))
            c = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if step == 0 else ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            kill = (img[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if kill.any():
                img[1:-1, 1:-1][kill] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def junctions(S: np.ndarray) -> np.ndarray:
    """Điểm rẽ nhánh/giao cắt của khung xương: số lần chuyển 0→1 quanh 8 láng giềng >= 3."""
    img = np.pad(S.astype(np.uint8), 1)
    nb = [img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:], img[2:, 2:],
          img[2:, 1:-1], img[2:, :-2], img[1:-1, :-2], img[:-2, :-2]]
    nb.append(nb[0])
    A = sum(((nb[i] == 0) & (nb[i + 1] == 1)).astype(np.int16) for i in range(8))
    return S & (A >= 3)


def word_features(M: np.ndarray, a: int, b: int, x0: int, x1: int) -> tuple[float, float]:
    """(mật độ mực trên các cột có mực, số đoạn nét trung bình mỗi cột) của cụm chữ. Chỗ tô xóa / gạch rối có nhiều nét
    chồng lên nhau nên cả hai đều cao hơn hẳn chữ thường của cùng người viết."""
    sub = M[a:b, x0:x1 + 1]
    cols = sub.any(axis=0)
    if not cols.any():
        return 0.0, 0.0
    runs = (np.diff(sub.astype(np.int8), axis=0) == 1).sum(axis=0) + sub[0]
    return float(sub[:, cols].mean()), float(runs[cols].mean())


# Luật tô rối theo mật độ tương đối: TẮT. Đo trên ảnh tô rối tổng hợp (eval_strike_localize.py --grid): chỉ bắt 0–5/43
# từ bị tô, hạ ngưỡng thì báo nhầm tăng mạnh trên dev và ô toán — mật độ chữ tay giữa các từ dao động quá lớn.
DENSE = False
DENSE_REL = 1.8     # mật độ mực >= DENSE_REL × trung vị các cụm chữ của ô
RUNS_REL = 1.4      # và số đoạn nét mỗi cột >= RUNS_REL × trung vị
DENSE_MIN = 0.30    # và mật độ tuyệt đối >= 0,30 (bỏ cụm quá thưa)


def localize_strikes(image: Image.Image, blobs: bool = False, short: bool | None = None) -> list[dict]:
    """Khung các đoạn bị gạch trong ô: [{bbox: (x0, y0, x1, y1) toạ độ ảnh ô, kind, score}].

    Quyết định theo TỪNG CỤM CHỮ (tách theo khe trống trên dòng): chỉ chữ bị gạch mới bị khoanh, nét gạch thò ra khoảng
    trắng không làm khung to ra. Một cụm chữ bị coi là gạch khi:
      1. ngang: nét ngang dài (>= MIN_WIDTH × chiều cao dòng) ở vùng giữa dòng, chạm sát nét chữ ở >= MIN_CROSS đoạn cột,
         và phủ >= 50% bề rộng cụm chữ;
      2. chéo: nét chéo dài (dấu X, gạch chéo) phủ >= DIAG_SPAN × chiều cao dòng và >= 50% bề rộng cụm chữ;
      3. tô rối: mật độ mực và số đoạn nét mỗi cột cao vượt hẳn trung vị các cụm chữ của chính ô đó (tương đối theo
         người viết, nên chữ viết đậm của người viết đậm không bị coi là tô xóa).
    Ký hiệu có gạch ngắn bên trong (θ, ∅, ≠), gạch phân số, dấu = ngắn hoặc không chạm nét chữ nên không bị khoanh.
    blobs: giữ để tương thích, không còn dùng (đã thay bằng luật tô rối tương đối).
    short: bật/tắt luật gạch ngắn cho riêng lần gọi này (None = theo SHORT). Pipeline chỉ bật ở ô ConvMLP chắc chắn."""
    use_short = SHORT if short is None else short
    M, lines, oy, ox = prepare(image)
    if M.sum() < 30:
        return []
    t = M | _shift(M, 1, 0) | _shift(M, -1, 0) | _shift(M, 0, 1) | _shift(M, 0, -1)
    # mở theo đoạn ngang 16 điểm (32 px gốc): đủ ngắn để nét nghiêng nhẹ vẫn liền; các mảnh nối lại bằng khe GAP
    Hh = _line_open(t, 0, 1, 16) & M
    Dd = (_line_open(t, 1, 1, 16) | _line_open(t, 1, -1, 16)) & M
    per_line = [(a, b, words(M, a, b)) for a, b in lines]
    feats = [word_features(M, a, b, x0, x1) for a, b, ws in per_line for x0, x1 in ws]
    med_d = float(np.median([f[0] for f in feats])) if len(feats) >= 3 else None
    med_r = float(np.median([f[1] for f in feats])) if len(feats) >= 3 else None
    blk = []
    if BLACKOUT and lines:
        _, blk = blackout_labels(M, float(np.median([b - a for a, b in lines])))
    out = []
    for a, b, ws in per_line:
        h = max(b - a, 4)
        cover = np.zeros(M.shape[1], np.int8)       # 1 = nét ngang chạm chữ, 2 = nét chéo dài
        score = {}
        mid = np.zeros_like(Hh)
        lo, hi = a + int(MID * h), b - int(MID * h)
        mid[lo:hi] = Hh[lo:hi]
        for x0, x1 in _runs(mid.any(axis=0)):
            long_run = x1 - x0 + 1 >= MIN_WIDTH * h
            if not long_run and not (use_short and x1 - x0 + 1 >= SHORT_MIN_W * h):
                continue
            hit = _crossing_cols(M, mid, x0, x1)
            nc = len(_runs(hit, gap=1))
            # nét gạch đè lên chữ: chạm ở nhiều đoạn rời nhau, HOẶC (gạch ngắn qua số / từ ngắn) chạm >= 3 đoạn và
            # dày theo chiều dài (>= TOUCH_PER_H đoạn trên mỗi chiều cao dòng)
            dense = TOUCH_PER_H and nc >= 3 and nc / ((x1 - x0 + 1) / h) >= TOUCH_PER_H
            if long_run and (nc >= MIN_CROSS or dense or hit.mean() >= TOUCH_FRAC):
                cover[x0:x1 + 1] = np.maximum(cover[x0:x1 + 1], 1)
            elif use_short and nc >= SHORT_CROSS and not (SHORT_NO_EQ and _two_bars(mid[:, x0:x1 + 1])) and (
                    not SHORT_THROUGH or len(_runs(_crossing_cols(M, mid, x0, x1, both=True), gap=1)) >= SHORT_THROUGH):
                cover[x0:x1 + 1] = np.maximum(cover[x0:x1 + 1], 3)   # 3 = nét ngắn: chỉ tính cho từ hẹp
        D = Dd[a:b]
        for x0, x1 in _runs(D.any(axis=0)):
            ys = np.where(D[:, x0:x1 + 1].any(axis=1))[0]
            if ys.size and ys.max() - ys.min() + 1 >= DIAG_SPAN * h and x1 - x0 + 1 >= MIN_WIDTH * h:
                cover[x0:x1 + 1] = 2
        # tách cụm chữ SAU KHI bỏ điểm ảnh của nét gạch: nét gạch nối liền các từ sẽ làm từ bên cạnh bị khoanh theo
        if cover.any():
            Mw = M.copy()
            strike_px = mid[lo:hi] & (cover > 0)[None, :]
            Mw[lo:hi] &= ~strike_px
            Mw[a:b, cover == 2] &= ~Dd[a:b, cover == 2]
            ws = words(Mw, a, b)
        flags = []
        for x0, x1 in ws:
            w = x1 - x0 + 1
            c = cover[x0:x1 + 1]
            kind = None
            # cục tô đen nằm trong cụm chữ (tâm theo chiều dọc thuộc dòng) và phủ >= 40% bề rộng cụm
            blk_cov = sum(max(0, min(x1, s["x1"]) - max(x0, s["x0"]) + 1) for s in blk
                          if a <= (s["y0"] + s["y1"]) / 2 < b)
            if ((c == 1) | (c == 2)).mean() >= 0.5:
                kind = "chéo" if (c == 2).mean() >= 0.5 else "ngang"
            elif use_short and w <= SHORT_MAXW * h and (c > 0).mean() >= SHORT_COVER:
                kind = "ngắn"
            elif blk_cov >= 0.4 * w:
                kind = "tô đen"
            elif DENSE and med_d and w >= 0.4 * h:
                d, r = word_features(M, a, b, x0, x1)
                if d >= DENSE_MIN and d >= DENSE_REL * med_d and r >= RUNS_REL * med_r:
                    kind = "tô rối"
                    score[(x0, x1)] = round(d / med_d, 2)
            flags.append(kind)
        # gộp các cụm chữ bị gạch liền nhau thành một khung
        i = 0
        while i < len(ws):
            if not flags[i]:
                i += 1
                continue
            j, kinds = i, {flags[i]}
            while j + 1 < len(ws) and flags[j + 1]:
                j += 1
                kinds.add(flags[j])
            x0, x1 = ws[i][0], ws[j][1]
            out.append({"bbox": (ox + 2 * x0, oy + 2 * a, ox + 2 * x1 + 2, oy + 2 * b + 2), "kind": "+".join(sorted(kinds)),
                        "score": score.get(ws[i], j - i + 1)})
            i = j + 1
    return out


GROW_V = 0.6     # nới khung che theo chiều dọc tối đa GROW_V × LINE_PITCH (nửa phân giải) mỗi phía tâm khung
GROW_H = 4       # và theo chiều ngang tối đa GROW_H điểm (nửa phân giải) ra ngoài nét gạch


def grow_boxes(image: Image.Image, boxes: list[dict], min_aspect: float = 3.0) -> list[dict]:
    """Nới khung nét gạch (U-Net khoanh đúng NÉT, cao 14–56 px) thành khung CHỮ bị gạch: hợp khung với các khối mực
    mà nét chạm (nét gạch nối liền các chữ nó đi qua nên khối đó là cụm chữ bị gạch), cắt trong ±GROW_V × khoảng dòng
    quanh tâm khung và GROW_H ra hai bên. Che khung mỏng để lộ phần trên/dưới chữ và VLM đọc lại được (74/188 ô
    dev+test có gạch đọc được vẫn lọt chữ gạch dù đã có khung, results_ocr_bench/_error_report/strike_audit.csv)."""
    if not boxes:
        return boxes
    M, oy, ox = ink_mask(image)
    labels, stats = components(M)
    by = {s["label"]: s for s in stats}
    H, W = M.shape
    out = []
    for b in boxes:
        x0, y0, x1, y1 = b["bbox"]
        if (x1 - x0) < min_aspect * (y1 - y0):   # chỉ nới NÉT DÀI; khung ngắn hay là khung nhầm (dấu |, gạch phân số)
            out.append(b)
            continue
        hx0, hx1 = max(0, (x0 - ox) // 2), min(W, (x1 - ox) // 2 + 1)
        hy0, hy1 = max(0, (y0 - oy) // 2), min(H, (y1 - oy) // 2 + 1)
        if hx1 <= hx0 or hy1 <= hy0:
            out.append(b)
            continue
        cy, lim = (hy0 + hy1) / 2, GROW_V * LINE_PITCH
        nx0, ny0, nx1, ny1 = hx0, hy0, hx1, hy1
        for lab in np.unique(labels[hy0:hy1, hx0:hx1]):
            if lab == 0:
                continue
            s = by[int(lab)]
            nx0, nx1 = min(nx0, max(s["x0"], hx0 - GROW_H)), max(nx1, min(s["x1"] + 1, hx1 + GROW_H))
            ny0, ny1 = min(ny0, max(s["y0"], int(cy - lim))), max(ny1, min(s["y1"] + 1, int(cy + lim)))
        out.append({**b, "bbox": (min(x0, ox + 2 * nx0), min(y0, oy + 2 * ny0),
                                  max(x1, ox + 2 * nx1), max(y1, oy + 2 * ny1)), "grown": True})
    return out


def erase_strikes(image: Image.Image, boxes: list[dict]) -> Image.Image:
    """Ảnh ô đã tô màu nền lên từng đoạn bị gạch: mô hình không còn thấy chữ đã hủy. Chỉ dùng khi định vị đủ tin cậy,
    vì khung sai sẽ xóa luôn chữ đúng."""
    from PIL import ImageDraw
    out = image.convert("RGB").copy()
    bg = tuple(int(v) for v in np.percentile(np.asarray(out).reshape(-1, 3), 90, axis=0))
    d = ImageDraw.Draw(out)
    for b in boxes:
        d.rectangle(b["bbox"], fill=bg)
    return out


def erase_strikes_soft(
    image: Image.Image,
    prob_map: np.ndarray,
    scale: float,
    th: float = 0.55,
    dilate_px: int = 4,
    feather_px: int = 2,
) -> Image.Image:
    """Pixel-level soft masking of U-Net strike probabilities onto paper background."""
    from PIL import ImageFilter

    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    bg = np.percentile(arr.reshape(-1, 3), 90, axis=0).astype(np.float32)

    vh = max(1, min(prob_map.shape[0], round(rgb.height * scale)))
    vw = max(1, min(prob_map.shape[1], round(rgb.width * scale)))
    valid_pm = np.clip(prob_map[:vh, :vw], 0.0, 1.0)

    bin_mask = Image.fromarray(((valid_pm >= th) * 255).astype(np.uint8), mode="L")
    up_mask = bin_mask.resize((rgb.width, rgb.height), Image.BILINEAR)
    if dilate_px > 0:
        up_mask = up_mask.filter(ImageFilter.MaxFilter(2 * dilate_px + 1))
    if feather_px > 0:
        up_mask = up_mask.filter(ImageFilter.GaussianBlur(radius=feather_px))

    alpha = (np.asarray(up_mask, dtype=np.float32) / 255.0)[..., None]
    blended = np.clip(arr * (1.0 - alpha) + bg[None, None, :] * alpha, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def erase_strikes_on_page(page: Image.Image, cell_rows: list[tuple[int, int]], cell_boxes: list[list[dict]]) -> Image.Image:
    """Ảnh trang đã tô nền lên các đoạn bị gạch của mọi ô. Ô i được cắt bằng crop((0, y0, W, y1)) (src/blocks*,
    page_prep) nên khung trong toạ độ ô chỉ cần cộng y0. Không che trang thì mô hình vẫn đọc lại chữ gạch từ ảnh trang."""
    shifted = [{**b, "bbox": (b["bbox"][0], b["bbox"][1] + y0, b["bbox"][2], b["bbox"][3] + y0)}
               for (y0, _), bs in zip(cell_rows, cell_boxes) for b in bs]
    return erase_strikes(page, shifted) if shifted else page


def draw_strike_marks(image: Image.Image, boxes: list[dict], color=(220, 30, 30), width: int = 3) -> Image.Image:
    """Ảnh ô có khung đỏ quanh từng đoạn bị gạch (đánh dấu kiểu Set-of-Mark, không che chữ)."""
    from PIL import ImageDraw
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for b in boxes:
        x0, y0, x1, y1 = b["bbox"]
        d.rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), outline=color, width=width)
    return out
