"""E22 của khóa luận (Bảng tab:r-errtype). Trang báo cáo phân loại lỗi Gemma / Qwen LoRA / OCRia LoRA: biểu đồ % theo nhóm lỗi, ví dụ ảnh thật, nguyên nhân."""
import base64, collections, csv, difflib, html, io, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from bench_lenient_rules import RULES, apply
from PIL import Image
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein as L
from scripts.score_run1453 import norm_key as nk, STRUCK

OUT = ROOT / "results_ocr_bench/_error_report"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {  # màu theo mô hình, cố định (bảng màu danh mục đã kiểm)
    "gemma": ("Gemma (pipeline cuối)", "#1baf7a", "results_ocr_bench/_gemma_errors/errors_{}.csv"),
    "qwen": ("Qwen3-VL-8B LoRA", "#2a78d6", "results_ocr_bench/_report_merge_margin/errors/qwen3_vl_8b_lora_{}.csv"),
    "ocria": ("OCRia-1 LoRA", "#eb6834", "results_ocr_bench/_report_merge_margin/errors/ocria_1_lora_{}.csv"),
    # Gemini qua cấu hình cuối (không tinh chỉnh; scripts/page_cell_errors.py, scripts/gemini_final_numbers.py)
    "gemini31": ("Gemini 3.1 Flash-Lite (pipeline cuối)", "#eda100", "results_ocr_bench/_gemini_3.1_errors/errors_{}.csv"),
    "gemini35": ("Gemini 3.5 Flash-Lite (pipeline cuối)", "#e87ba4", "results_ocr_bench/_gemini_3.5_errors/errors_{}.csv"),
}
CER = {"gemma": (7.23, 9.40), "qwen": (10.66, 13.65), "ocria": (8.40, 11.73), "gemini31": (9.02, 10.76),
       "gemini35": (9.29, 11.75)}
GROUPS = [  # (khoá, tên, nguyên nhân, hướng xử lý)
    ("notation", "Khác cách viết ký hiệu (KHÔNG phải đọc sai)",
     "Nhãn chép đúng như sinh viên viết (a/b, [ hệ ], x', 2.3); mô hình đổi sang dạng LaTeX quen thuộc (\\frac, \\begin{cases}, ^{\\prime}, \\cdot). Nội dung đúng nhưng bộ chấm tính là sai.",
     "Thêm luật tương đương vào bộ chấm (báo cáo thêm 'CER bỏ khác biệt ký hiệu'); hoặc chuẩn hoá về quy ước nhãn ở Bước 5."),
    ("symbol", "Đọc nhầm ký hiệu / tên biến",
     "Chữ Hy Lạp và chữ Latin viết tay giống nhau (λ↔R/v/l, η↔μ/n, ρ↔p, β↔B, r↔v, P↔p). Mô hình nhầm một lần rồi lặp lại suốt ô nên một chỗ nhầm thành hàng chục lỗi.",
     "Đưa bảng ký hiệu của đề vào câu nhắc (đề PageRank: r, β, M, v; đề KKT: λ, η); luật 'một biến một cách đọc' trong một ô; phân xử lại nhãn n/η, P/p."),
    ("vietnamese", "Đọc nhầm chữ tiếng Việt",
     "Nét chữ xấu/viết tắt → mô hình đoán từ 'nghe hợp lý' thay vì chép (dừng→đui, nứt→mẫu); tự thêm dấu vào tên biến trong code (a_o→á-ố ở đề lập trình).",
     "Quy tắc câu nhắc 'giữ nguyên tên biến/code, không thêm dấu'; đọc lại ô có độ tin cậy thấp ở độ phân giải cao."),
    ("drop", "Bỏ sót đoạn",
     "Ô công thức dài nhiều dòng: mô hình bỏ dòng, đọc sai thứ tự khi bài trình bày 2 cột; Qwen còn lặp vô hạn thẻ <del> nên mất trắng cả ô.",
     "Cắt ô dài theo dải dòng/cột rồi đọc lại; so độ dài đầu ra với độ dài kỳ vọng để kích hoạt đọc lại; chặn vòng lặp khi sinh."),
    ("add", "Thêm đoạn không có trên giấy",
     "Mô hình 'giải bài' thay vì chép: tự viết thêm phép tính, ma trận, kết luận; hoặc là dòng bị đọc sai thứ tự (đoạn bị xoá chỗ này, thêm chỗ khác).",
     "Như trên + nhấn mạnh 'không giải bài' trong câu nhắc, giảm độ dài sinh tối đa cho ô ngắn."),
    ("struck", "Chép cả chữ đã bị gạch xoá",
     "Nét gạch xoá lẫn với gạch phân số/gạch chân trên trang toán; mô hình không bọc <del> nên đoạn gạch bị tính là thêm chữ.",
     "Tăng độ nhạy bộ định vị gạch xoá (U-Net) ở vùng công thức; thêm mẫu huấn luyện gạch phân số vs gạch xoá."),
    ("boundary", "Đặt nội dung vào sai câu",
     "Gemma tự chia câu trên cả trang: gộp chữ ngoài khung vào câu trước, hoặc dồn cả bài vào một câu trống. (Qwen/OCRia trong bench được ghép theo ô cắt nên gần như không bị.)",
     "Ghép câu theo ô cắt (mỗi ô ↔ một câu) thay vì để mô hình tự chia."),
    ("other", "Lặt vặt: dấu câu, chữ số, cụm công thức viết lại",
     "Dấu ; , . lẫn nhau, 4↔9, 1↔2, 5↔S, viết lại một cụm công thức theo cách khác.",
     "Ít lợi; để sau."),
]
GNAME = {k: n for k, n, _, _ in GROUPS}
ALL = [n for n, _ in RULES]
TOK = re.compile(r"\\[A-Za-z]+|\S")
VN = re.compile(r"[à-ỹđÀ-ỸĐ]")
SYM = re.compile(r"^(\\[A-Za-z]+|[A-Za-z])$")


def toks(s):
    return TOK.findall(apply(STRUCK.sub(" ", s).replace("$", ""), ALL))


def classify(rows):
    lab, pred = collections.defaultdict(dict), collections.defaultdict(dict)
    for x in rows:
        lab[x["sample_id"]][int(x["idx"])] = x["label"]
        pred[x["sample_id"]][int(x["idx"])] = x["prediction"]
    base = sum(int(x["edits"]) for x in rows)
    cat = collections.Counter(notation=base - sum(L.distance(nk(apply(x["label"], ALL)), nk(apply(x["prediction"], ALL))) for x in rows))
    for x in rows:
        if int(x["edits"]) == 0:
            continue
        sid, i = x["sample_id"], int(x["idx"])
        gt = json.loads((ROOT / f"data/gt_v3/final/{sid}.json").read_text(encoding="utf-8"))["cau"][i]
        struck = " ".join(s for s in (gt.get("gach_xoa") or []) if "không đọc" not in s)
        a, b = toks(x["label"]), toks(x["prediction"])
        ol = " ".join(t for j, t in lab[sid].items() if j != i)
        op_ = " ".join(t for j, t in pred[sid].items() if j != i)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            A, B = "".join(a[i1:i2]), "".join(b[j1:j2])
            c = L.distance(nk(A), nk(B))
            if not c:
                continue
            if not A and len(nk(B)) >= 10:
                k = ("struck" if struck and fuzz.partial_ratio(nk(B), nk(struck)) >= 75 else
                     "boundary" if ol and fuzz.partial_ratio(nk(B), nk(ol)) >= 80 else "add")
            elif not B and len(nk(A)) >= 10:
                k = "boundary" if op_ and fuzz.partial_ratio(nk(A), nk(op_)) >= 80 else "drop"
            elif A and B and SYM.match(a[i1]) and i2 - i1 <= 2 and j2 - j1 <= 2 and not re.search(r"\d", A + B):
                k = "symbol"
            elif VN.search(A + B):
                k = "vietnamese"
            else:
                k = "other"
            cat[k] += c
    return cat, base


stats = {}
for sp in ("test", "dev"):
    for m, (_, _, p) in MODELS.items():
        rows = list(csv.DictReader(open(ROOT / p.format(sp), encoding="utf-8-sig")))
        cat, base = classify(rows)
        tot = sum(cat.values())
        by_de, by_len = collections.Counter(), collections.Counter()
        for x in rows:
            by_de[x["sample_id"].rsplit("_", 1)[0]] += int(x["edits"])
            n = int(x["ref_len"])
            by_len["<100" if n < 100 else "100–249" if n < 250 else "≥250"] += int(x["edits"])
        stats[(m, sp)] = {"pct": {k: 100 * cat[k] / tot for k, *_ in GROUPS}, "abs": dict(cat), "base": base,
                          "de": {k: 100 * v / base for k, v in by_de.items()},
                          "len": {k: 100 * v / base for k, v in by_len.items()}}
        print(sp, m, base, {k: round(v, 1) for k, v in stats[(m, sp)]["pct"].items()})
json.dump({f"{m}|{s}": v for (m, s), v in stats.items()}, open(OUT / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

INK, INK2, GRID = "var(--ink)", "var(--ink2)", "var(--grid)"


def esc(s):
    return html.escape(str(s))


def hbars(title, cats, series, unit="%", width=760, bar=9, gap=2, label_w=290, vmax=None, step=5):
    """Nhóm thanh ngang: mỗi hạng mục một nhóm, mỗi mô hình một thanh (màu theo mô hình)."""
    vmax = vmax or max(v for s in series for v in s[2]) * 1.12
    plot_w = width - label_w - 60
    grp_h = len(series) * (bar + gap) + 14
    h = 30 + len(cats) * grp_h + 10
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="{esc(title)}"><g font-size="12">']
    t = 0
    while t <= vmax:
        x = label_w + plot_w * t / vmax
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="22" y2="{h - 8}" stroke="{GRID}"/>'
                   f'<text x="{x:.1f}" y="15" text-anchor="middle" fill="{INK2}">{t}{unit}</text>')
        t += step
    for gi, c in enumerate(cats):
        y0 = 30 + gi * grp_h
        out.append(f'<text x="{label_w - 10}" y="{y0 + len(series) * (bar + gap) / 2 + 4:.1f}" text-anchor="end" fill="{INK}">{esc(c)}</text>')
        for si, (name, color, vals) in enumerate(series):
            v = vals[gi]
            y = y0 + si * (bar + gap)
            w = max(plot_w * v / vmax, 1)
            out.append(f'<g class="hit"><title>{esc(name)} · {esc(c)}: {v:.1f}{unit}</title>'
                       f'<rect x="{label_w}" y="{y - 1}" width="{plot_w}" height="{bar + 2}" fill="transparent"/>'
                       f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar}" rx="2" fill="{color}"/>'
                       f'<text x="{label_w + w + 5:.1f}" y="{y + bar - 1}" fill="{INK2}" font-size="11">{v:.1f}</text></g>')
    out.append("</g></svg>")
    return "".join(out)


def legend():
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{esc(n)}</span>' for n, c, _ in MODELS.values()) + "</div>"


def ser(sp, key, cats):
    return [(n, c, [stats[(m, sp)][key].get(k, 0) for k in cats]) for m, (n, c, _) in MODELS.items()]


g_keys = [k for k, *_ in GROUPS]
chart_cer = hbars("CER", ["dev", "test"], [(n, c, list(CER[m])) for m, (n, c, _) in MODELS.items()], vmax=16, step=2, label_w=80)
chart_test = hbars("Nhóm lỗi test", [GNAME[k] for k in g_keys], ser("test", "pct", g_keys), vmax=30)
chart_dev = hbars("Nhóm lỗi dev", [GNAME[k] for k in g_keys], ser("dev", "pct", g_keys), vmax=55)
top_de = [d for d, _ in sorted(stats[("gemma", "test")]["de"].items(), key=lambda t: -t[1])[:6]]
DE_NAME = {"lop05_bai02": "lop05_bai02 (PageRank)", "lop04_bai02": "lop04_bai02 (KKT)"}
chart_de = hbars("Theo đề", [DE_NAME.get(d, d) for d in top_de], ser("test", "de", top_de), vmax=50, label_w=230, step=10)
lens = ["<100", "100–249", "≥250"]
chart_len = hbars("Theo độ dài", [f"nhãn {k} ký tự" for k in lens], ser("test", "len", lens), vmax=60, label_w=230, step=10)

preds = {m: {(x["sample_id"], int(x["idx"])): x for sp in ("test", "dev")
             for x in csv.DictReader(open(ROOT / p.format(sp), encoding="utf-8-sig"))} for m, (_, _, p) in MODELS.items()}
inputs = {r["id"]: r for s in ("dev", "test") for r in map(json.loads, open(ROOT / f"data/v8_final_inputs/{s}.jsonl", encoding="utf-8"))}


def crop_b64(sid, i):
    cau = json.loads((ROOT / f"data/gt_v3/final/{sid}.json").read_text(encoding="utf-8"))["cau"]
    rec = inputs[sid]
    if rec["mode"] != "crops":
        return None
    idxs = list(range(len(cau))) if rec["n_crops"] == len(cau) else [j for j, c in enumerate(cau) if c.get("vung") != "ngoai_khung"]
    if i in idxs:
        k = idxs.index(i)
    elif rec.get("margin_extended_into") is not None:
        k = rec["margin_extended_into"]
    else:
        return None
    im = Image.open(ROOT / f"data/v8_final_inputs/img/{sid}/c{k}.png").convert("RGB")
    im.thumbnail((1100, 900))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode()


def diff_html(ref, hyp):
    # so theo "từ" (giữ khoảng trắng gốc của dự đoán) để đọc được
    a = re.findall(r"\S+|\s+", STRUCK.sub(" ", ref))
    b = re.findall(r"\S+|\s+", STRUCK.sub(" ", hyp))
    o = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            o.append(esc("".join(b[j1:j2])))
        else:
            if "".join(a[i1:i2]).strip():
                o.append(f'<del>{esc("".join(a[i1:i2]))}</del>')
            if j2 > j1:
                o.append(f'<ins>{esc("".join(b[j1:j2]))}</ins>' if "".join(b[j1:j2]).strip() else esc("".join(b[j1:j2])))
    return "".join(o)


EXAMPLES = [
    ("notation", "lop04_bai02_0028", 1, "Sinh viên viết hệ bằng dấu [ và f′; mô hình viết \\begin{cases} và ^{\\prime} → nội dung giống, điểm vẫn bị trừ."),
    ("symbol", "lop05_bai02_0022", 0, "Chữ λ viết tay bị Gemma đọc thành R ở mọi chỗ trong ô (hàng chục lỗi từ một lần nhầm)."),
    ("symbol", "lop05_bai02_0012", 1, "r viết tay đọc thành v; Gemma còn gom các dòng thành \\begin{cases}."),
    ("vietnamese", "lop14_bai01_0032", 0, "Chữ tiếng Việt khó đọc → mô hình đoán từ khác nghĩa."),
    ("vietnamese", "lop11_bai01_0029", 2, "Đề lập trình: tên biến không dấu (a_o) bị Gemma tự thêm dấu."),
    ("drop", "lop04_bai02_0035", 0, "Ô công thức dài: Qwen lặp vô hạn <del>…</del> nên mất trắng; Gemma đọc được nhưng sai dấu và bỏ đoạn."),
    ("add", "lop05_bai02_0008", 1, "Mô hình 'giải bài': tự viết các phép tính λ_A^(2)… không có trên giấy."),
    ("struck", "lop04_bai02_0056", 1, "Đoạn 'Không phải tối ưu của hàm primal' đã bị gạch nhưng Gemma vẫn chép."),
    ("boundary", "lop04_bai02_0025", 0, "Câu này sinh viên để trống, nhưng Gemma dồn cả bài của câu kế tiếp vào đây."),
]
ex_html = []
for g, sid, i, note in EXAMPLES:
    img = crop_b64(sid, i)
    lab = next((preds[m][(sid, i)]["label"] for m in preds if (sid, i) in preds[m]), "")
    rows = []
    for m, (n, c, _) in MODELS.items():
        x = preds[m].get((sid, i))
        if not x:
            continue
        cer = 100 * int(x["edits"]) / max(int(x["ref_len"]), 1)
        rows.append(f'<div class="pred"><div class="who"><i style="background:{c}"></i>{esc(n)} '
                    f'<span class="muted">· {x["edits"]} ký tự lỗi</span></div><div class="txt">{diff_html(lab, x["prediction"][:900])}</div></div>')
    ex_html.append(f'<div class="ex"><div class="tag">{esc(GNAME[g])}</div><h4>{esc(sid)} · câu thứ {i + 1}</h4>'
                   f'<p>{esc(note)}</p>'
                   + (f'<img src="data:image/jpeg;base64,{img}" alt="Ảnh bài làm {esc(sid)}">' if img else "<p class=muted>(câu này không có ảnh cắt riêng)</p>")
                   + f'<div class="pred"><div class="who"><b>Nhãn (chép tay chuẩn)</b></div><div class="txt">{esc(lab[:900]) or "(để trống)"}</div></div>'
                   + "".join(rows) + "</div>")

trs = []
for k, n, cause, fix in GROUPS:
    cells = "".join(f'<td class="num">{stats[(m, "test")]["pct"][k]:.1f}%</td>' for m in MODELS)
    trs.append(f"<tr><td><b>{esc(n)}</b></td>{cells}<td>{esc(cause)}</td><td>{esc(fix)}</td></tr>")
table = ("<table><thead><tr><th>Nhóm lỗi</th>" + "".join(f"<th>{esc(n)}</th>" for n, _, _ in MODELS.values())
         + "<th>Nguyên nhân</th><th>Hướng xử lý</th></tr></thead><tbody>" + "".join(trs) + "</tbody></table>")

page = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phân tích lỗi OCR — Gemma, Qwen, OCRia</title>
<style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--grid:#e6e5e1;--card:#fff;--del:#fde2e1;--ins:#dff3e9}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--grid:#3a3a37;--card:#232321;--del:#5a2524;--ins:#1f4a37}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:26px;margin:0 0 6px}} h2{{font-size:20px;margin:40px 0 8px}} h4{{margin:4px 0}}
.muted{{color:var(--ink2)}} .lead{{color:var(--ink2);max-width:760px}}
.card{{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:16px 18px;margin:12px 0}}
svg{{width:100%;height:auto;display:block}} svg text{{font-family:inherit}} .hit:hover rect[rx]{{opacity:.8}}
.legend{{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:4px 0 8px}}
.legend i,.who i{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.kpi>b{{font-size:24px;display:block}} .kpi span{{color:var(--ink2);font-size:13px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} @media(max-width:820px){{.grid2{{grid-template-columns:1fr}}}}
.ex{{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:14px 16px;margin:16px 0}}
.ex img{{max-width:100%;border:1px solid var(--grid);border-radius:6px;margin:8px 0;background:#fff}}
.tag{{display:inline-block;font-size:12px;padding:2px 8px;border:1px solid var(--grid);border-radius:20px;color:var(--ink2)}}
.pred{{border-top:1px solid var(--grid);padding:8px 0}} .who{{font-size:13px;margin-bottom:3px}}
.txt{{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;white-space:pre-wrap;word-break:break-word}}
del{{background:var(--del);text-decoration:line-through}} ins{{background:var(--ins);text-decoration:none}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}} th,td{{border-bottom:1px solid var(--grid);padding:8px 6px;text-align:left;vertical-align:top}}
td.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
</style></head><body><main>
<h1>Mô hình đọc sai ở đâu, vì sao?</h1>
<p class="lead">So sánh 3 cấu hình tốt nhất trên cùng tập dev (132 trang) và test (518 trang). Mỗi ký tự lỗi (sau chuẩn hoá cer_norm) được gán vào một nhóm bằng cách so từng đoạn khác nhau giữa nhãn và dự đoán. Tỉ lệ là phần trăm tổng số lỗi của chính mô hình đó; phân loại tự động nên sai lệch khoảng ±3%.</p>

<h2>1. Điểm tổng (CER %, càng thấp càng tốt)</h2>
<div class="card">{legend()}{chart_cer}</div>
<div class="kpis">
<div class="card kpi"><b>~¾</b><span>số lỗi test nằm trong <b>2 đề toán</b> (PageRank, KKT)</span></div>
<div class="card kpi"><b>8–21%</b><span>lỗi test <b>không phải đọc sai</b> — chỉ khác cách viết ký hiệu (Gemma 17%, Qwen 21%, OCRia 8%)</span></div>
<div class="card kpi"><b>~2.5%</b><span>số ô gây ra <b>50%</b> tổng lỗi — lỗi dồn vào ít ô dài</span></div>
</div>

<h2>2. Lỗi thuộc nhóm nào? (test, % tổng lỗi của mô hình)</h2>
<div class="card">{legend()}{chart_test}</div>
<h2>Trên dev (không có đề toán dài) bức tranh khác hẳn</h2>
<p class="lead">Dev chủ yếu là chữ tiếng Việt nên lỗi đọc chữ chiếm phần lớn.</p>
<div class="card">{legend()}{chart_dev}</div>

<h2>3. Lỗi dồn vào đâu? (test, % tổng lỗi của mô hình)</h2>
<div><div class="card"><b>Theo đề</b>{legend()}{chart_de}</div>
<div class="card"><b>Theo độ dài nhãn của ô</b>{legend()}{chart_len}</div></div>

<h2>4. Nguyên nhân và hướng xử lý (tỉ lệ trên test)</h2>
<div class="card">{table}</div>

<h2>5. Ví dụ thật</h2>
<p class="lead">Ảnh là ô cắt đưa vào mô hình. Trong dự đoán: <del>đỏ gạch ngang</del> = có trong nhãn nhưng mô hình đọc khác hoặc bỏ; <ins>nền xanh</ins> = mô hình viết khác hoặc thêm.</p>
{''.join(ex_html)}
</main></body></html>"""
(OUT / "bao_cao_loi.html").write_text(page, encoding="utf-8")
print("→", OUT / "bao_cao_loi.html", round(len(page) / 1e6, 2), "MB")
