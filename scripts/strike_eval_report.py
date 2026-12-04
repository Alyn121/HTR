"""Trang báo cáo bộ định vị gạch xóa: ma trận nhầm lẫn + ảnh ví dụ + liên kết ảnh từng bước, ảnh nhúng base64.
Chạy sau scripts/eval_strike_localize.py:
    python -X utf8 scripts/strike_eval_report.py  -> docs/v8_walkthrough/strike_eval/report.html
"""
import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/v8_walkthrough/strike_eval"
S = json.loads((D / "summary.json").read_text(encoding="utf-8"))
E = html.escape


def img(name, cap=""):
    p = D / name
    if not p.exists():
        return ""
    b = base64.b64encode(p.read_bytes()).decode()
    return f"<figure><img src='data:image/png;base64,{b}'><figcaption>{E(cap)}</figcaption></figure>"


def row(s):
    return (f"<tr><td>{E(s['name'])}</td><td>{s['TP']}</td><td>{s['FP']}</td><td>{s['FN']}</td><td>{s['TN']}</td>"
            f"<td>{s['precision']:.1%}</td><td>{s['recall']:.1%}</td><td>{s['f1']:.3f}</td><td>{s['specificity']:.1%}</td></tr>")


HEAD = "<tr><th>Bộ phát hiện</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Precision</th><th>Recall</th><th>F1</th><th>Specificity</th></tr>"
w = S.get("tu_tong_hop", {})
p = S["tham_so"]
math = S.get("ky_hieu_toan_test", {})
steps = [s for s in ("lop05_bai02_0047", "lop14_bai01_0014", "lop01_bai06_0006") if (ROOT / "docs/v8_walkthrough" / s / "steps.html").exists()]
ERR = ""
ef = D / "errors_all.json"
if ef.exists():   # scripts/analyze_strike_errors.py: toàn bộ ô train + dev + test, phân loại nguyên nhân lỗi
    R = json.loads(ef.read_text(encoding="utf-8"))
    sps = [k for k in R["ma_tran"]]

    def cause_table(key):
        names = sorted({c for sp in ("train", "dev", "test") for c in R[key].get(sp, {})},
                       key=lambda c: -sum(R[key].get(sp, {}).get(c, 0) for sp in ("train", "dev", "test")))
        rows_ = "".join(f"<tr><td>{E(c)}</td>" + "".join(f"<td>{R[key].get(sp, {}).get(c, 0)}</td>" for sp in ("train", "dev", "test"))
                        + f"<td><b>{sum(R[key].get(sp, {}).get(c, 0) for sp in ('train', 'dev', 'test'))}</b></td></tr>" for c in names)
        return f"<div class=tw><table><tr><th>Nguyên nhân</th><th>train</th><th>dev</th><th>test</th><th>Tổng</th></tr>{rows_}</table></div>"

    L = R["do_dai_doan_gach"]
    ERR = (f"<h2>5. Toàn bộ ô thật (train + dev + test) và nguyên nhân lỗi</h2>"
           f"<div class=tw><table>{HEAD}" + "".join(f"<tr><th colspan=9 style='text-align:left'>{E(sp)}</th></tr>" + "".join(row(s) for s in R['ma_tran'][sp]) for sp in sps)
           + "</table></div>" + img("cm_cell_all.png") + img("errors_all.png")
           + f"<p>Độ dài đoạn bị gạch trong nhãn ({L['n']} đoạn đọc được): ≤ 3 ký tự {L['≤3 ký tự']} ({L['≤3 ký tự'] / max(1, L['n']):.0%}), "
           f"4–10 ký tự {L['4–10']}, > 10 ký tự {L['>10']}; trung vị {L['trung_vi']:.0f} ký tự.</p>"
           "<h3>Bỏ sót (FN) theo nguyên nhân — bộ định vị</h3>" + cause_table("fn")
           + "".join(img(f, f"Bỏ sót — {c}") for c, f in R.get("anh_fn", {}).items())
           + "<h3>Báo nhầm (FP) theo nguyên nhân — bộ định vị</h3>" + cause_table("fp")
           + "".join(img(f, f"Báo nhầm — {c}") for c, f in R.get("anh_fp", {}).items()))

DARK = "--bg:#15171b;--ink:#eceef1;--muted:#a3a9b3;--line:#2d3036;--card:#1d2025;color-scheme:dark"
doc = f"""<!doctype html><meta charset=utf-8><title>Định vị gạch xóa</title>
<style>:root{{--bg:#fff;--ink:#16181d;--muted:#5d6470;--line:#e3e5e8;--card:#f6f7f9}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{{DARK}}}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,'Segoe UI',sans-serif;padding:0 16px}}
main{{max-width:1150px;margin:0 auto;padding:24px 0 60px}} h2{{font-size:19px;margin-top:34px;border-top:1px solid var(--line);padding-top:12px}}
img{{max-width:100%;background:#fff;border:1px solid var(--line);border-radius:6px}} figure{{margin:12px 0}} figcaption,.muted{{color:var(--muted);font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}} td,th{{border:1px solid var(--line);padding:5px 8px;text-align:center}}
td:first-child,th:first-child{{text-align:left}} th{{background:var(--card)}} .tw{{overflow-x:auto}}
.box{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px}}</style><main>
<h1>Định vị đoạn gạch xóa bằng xử lý ảnh — đánh giá bằng ma trận nhầm lẫn</h1>
<div class=box><b>Cách làm</b> (<code>src/strike_localize.py</code>, chỉ NumPy, không huấn luyện):
<ol><li>Mặt nạ mực nửa độ phân giải; <b>xóa dòng kẻ in</b> (dòng liền / chấm mờ / hơi nghiêng: dải mỏng ≤ 5 hàng, mực trải đều ≥ 8/10 đoạn bề rộng vùng viết) và cột nhãn, cột ô tròn.</li>
<li><b>Tách dòng chữ</b> theo các dòng kẻ in (chữ viết tay có tử/mẫu, dấu nên tách theo khoảng trắng không được).</li>
<li><b>Nét gạch dài</b>: mở hình thái theo đoạn ngang 32 px ở vùng giữa dòng ({p['MID']:.0%}–{1 - p['MID']:.0%} chiều cao),
nối mảnh cách ≤ 3 cột; nhận khi dài ≥ {p['MIN_WIDTH']} × chiều cao dòng và có ≥ {p['MIN_CROSS']} đoạn cột mà nét chữ <b>chạm sát</b> ngay trên/dưới nét.
Nét chéo dài (dấu X) phủ ≥ {p['DIAG_SPAN']} × chiều cao dòng.</li>
<li><b>Không cắt ký hiệu toán</b>: gạch trong θ, ∅, ≠ quá ngắn; gạch phân số, dấu = tách khỏi tử/mẫu nên không "chạm"; gạch chân, dòng kẻ nằm ngoài vùng giữa dòng.</li>
<li><b>Khung</b> thu về từ cột chạm đầu tiên đến cuối cùng; vẽ khung đỏ lên ảnh ô gửi mô hình và nhắc chép chữ trong khung vào <code>&lt;del&gt;…&lt;/del&gt;</code> (hậu xử lý bỏ phần này). Trong pipeline chỉ khoanh ở ô mà ConvMLP báo có gạch.</li></ol>
Tham số chọn trên ảnh gạch tổng hợp từ trang <b>train</b>, ô thật <b>dev</b> và ô ký hiệu toán sạch của <b>train</b>; tập test chỉ dùng để báo kết quả.</div>

<h2>1. Mức từ — ảnh tổng hợp (biết chính xác chỗ gạch)</h2>
<p class=muted>{w.get('cells', 0)} ô sạch của trang train; mỗi ô kẻ một nét gạch dài qua 1–4 từ liền nhau, chấm mọi từ của ô trước và sau khi kẻ.
Từ "bị gạch" = nằm trong đoạn đã kẻ; "dự đoán gạch" = khung cùng dòng phủ ≥ 50% bề rộng từ.</p>
<div class=tw><table>{HEAD}{row(w) if w else ''}</table></div>
<p>Recall theo kiểu gạch: {', '.join(f'{k} {v}' for k, v in w.get('recall_theo_kieu_gach', {}).items())}</p>
{img('cm_word_synth.png')}{img('ex_synth.png', 'Ví dụ: nét gạch kẻ thêm (màu mực) và khung bộ định vị khoanh (đỏ)')}

<h2>2. Mức ô — ảnh thật (nhãn gach_xoa)</h2>
<h3>Dev</h3><div class=tw><table>{HEAD}{''.join(row(s) for s in S.get('o_dev', []))}</table></div>{img('cm_cell_dev.png')}
<h3>Test</h3><div class=tw><table>{HEAD}{''.join(row(s) for s in S.get('o_test', []))}</table></div>{img('cm_cell_test.png')}
{img('ex_real_tp.png', 'Ô thật có gạch xóa và khung bộ định vị khoanh')}
{img('ex_real_fn.png', 'Ô thật có gạch xóa nhưng không khoanh: phần lớn là gạch ngắn / tô rối trên 1–3 ký tự, chưa thuộc phạm vi "nét gạch dài"')}

<h2>3. Ký hiệu toán không bị gạch — test (mọi khung là báo nhầm)</h2>
<div class=tw><table><tr><th>Nhóm ký hiệu trong nhãn</th><th>Số ô</th><th>Bị khoanh nhầm</th><th>Tỉ lệ</th></tr>
{''.join(f"<tr><td>{E(k)}</td><td>{v['ô']}</td><td>{v['bị khoanh nhầm']}</td><td>{v['tỉ lệ']:.1%}</td></tr>" for k, v in math.items())}</table></div>
{img('ex_math_fp.png', 'Ô toán bị khoanh: có ca là gạch phân số dài chạm tử số (báo nhầm thật), có ca dòng thật sự bị gạch nhưng nhãn không ghi gạch xóa')}

{ERR}
<h2>4. Ảnh từng bước trên trang thật</h2>
<p>{' · '.join(f"<a href='../{s}/steps.html'>{s}</a>" for s in steps)} — mỗi trang có: nhị phân hóa, dò đường kẻ, cắt ô,
<b>kéo dài khung câu cuối</b> phủ chữ dưới bảng (1e), mô hình nhỏ, <b>định vị đoạn gạch</b> (2d: dòng kẻ đã loại, biên dòng, nét ngang giữa dòng, cột chạm, khung cuối), lời nhắc, đầu ra và so sánh với baseline.</p>
</main>"""
(D / "report.html").write_text(doc, encoding="utf-8")
print("wrote", D / "report.html")
