"""Dựng trang minh họa pipeline v8 cho MỘT trang thật: ảnh vào → cắt ô → model DL → Pass 1 → hỏi lại → chuẩn hóa → đầu ra.

Đọc trace của lượt chạy (results_1026_v8/<run>/<dataset>/trace_v8.jsonl), ảnh gốc và nhãn gt_v3; chạy lại Stage 1 (cắt ô)
và ảnh ghép Stage 4 cục bộ để có hình. Ghi docs/v8_walkthrough/<sid>/index.html cùng các ảnh.
    python -X utf8 scripts/build_v8_walkthrough.py --sid lop14_bai01_0009
"""
import argparse
import base64
import html
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from scripts.revise_baigiai_gt import render  # noqa: E402
from src.blocks_v8 import crop_blocks_flex, detect_blocks_flex, detect_bottom_margin_overflow  # noqa: E402
from src.reask_crop_v8 import create_reask_montage  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sid", default="lop14_bai01_0009")
ap.add_argument("--run", default="results_1026_v8/v8_full_20261114")
args = ap.parse_args()
sid = args.sid
trace = pred = img_path = None
for ds, droot in (("run1453", "data/baigiai_2026_10_26_run1453"), ("baigiai", "data/baigiai")):
    p = ROOT / args.run / ds / "trace_v8.jsonl"
    if not p.exists():
        continue
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["sample_id"] == sid:
            trace, img_path = r, ROOT / droot / "images/test" / f"{sid}.png"
    if trace:
        for l in open(ROOT / args.run / ds / "predictions.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["sample_id"] == sid and not r.get("error"):
                pred = r
        break
assert trace and pred, f"không thấy {sid} trong trace/predictions"
gt = json.loads((ROOT / "data/gt_v3/final" / f"{sid}.json").read_text(encoding="utf-8"))
OUT = ROOT / "docs/v8_walkthrough" / sid
OUT.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype("arial.ttf", 22) if Path("C:/Windows/Fonts/arial.ttf").exists() else ImageFont.load_default()


def save(im: Image.Image, name: str, max_w: int = 1100) -> str:
    im = im.convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.Resampling.LANCZOS)
    im.save(OUT / name, quality=85)
    # nhúng base64 để một file HTML tự đủ hình (mở ở đâu, gửi đi đâu cũng hiện)
    return "data:image/jpeg;base64," + base64.b64encode((OUT / name).read_bytes()).decode()


page = Image.open(img_path).convert("RGB")
f_in = save(page, "0_input.jpg")

boxes = detect_blocks_flex(img_path)
crops = crop_blocks_flex(img_path, OUT / "_blocks")
margin = detect_bottom_margin_overflow(img_path, boxes)
ov = page.copy()
d = ImageDraw.Draw(ov)
for i, (y0, y1) in enumerate(boxes):
    d.rectangle([4, y0, page.width - 5, y1], outline=(42, 120, 214), width=5)
    d.rectangle([10, y0 + 6, 80, y0 + 40], fill=(42, 120, 214))
    d.text((18, y0 + 10), f"#{i + 1}", fill="white", font=font)
if margin.get("margin_bbox"):
    d.rectangle(margin["margin_bbox"], outline=(235, 104, 52), width=5)
f_s1 = save(ov, "1_layout.jpg")
crop_files = [save(Image.open(c), f"1_cell_{i + 1}.jpg", 900) for i, c in enumerate(crops)]

cells = trace["cells"]
flagged = [c["cell_idx"] for c in cells if c["stage4"]["needs_reask"]]
pils = [Image.open(c).convert("RGB") for c in crops]
f_mont = save(create_reask_montage(pils, [i for i in flagged if i < len(pils)]), "4_montage.jpg", 900) if flagged else ""

E = html.escape
gt_cells = gt.get("cau") or []


def gt_of(i):
    return (gt_cells[i].get("noi_dung") or "") if i < len(gt_cells) else ""


def gx_of(i):
    return (gt_cells[i].get("gach_xoa") or []) if i < len(gt_cells) else []


rows2 = "".join(
    f"<tr><td>#{c['cell_idx'] + 1}</td><td><img src='{crop_files[c['cell_idx']]}' class='cell'></td>"
    f"<td class='num {'hi' if c['stage2']['crossout_prob'] >= 0.5 else ''}'>{c['stage2']['crossout_prob']:.2f}</td>"
    f"<td class='num'>{c['stage2']['cc_strike_count']}</td><td class='num'>{'có' if c['stage2']['blank_candidate'] else 'không'}</td>"
    f"<td class='num'>{c['stage2']['ink_pixels']}</td></tr>"
    for c in cells if c["cell_idx"] < len(crop_files))
rows3 = "".join(
    f"<tr><td>Câu {E(c['so_cau_final'])}</td><td><pre>{E(gt_of(i))}</pre>"
    + (f"<div class=muted>gạch xóa trong nhãn: {E(' | '.join(gx_of(i)))}</div>" if gx_of(i) else "")
    + f"</td><td><pre>{E(c['stage3']['clean_body'])}</pre></td>"
    f"<td>{('<span class=tag>' + E(', '.join(c['stage4']['trigger_reasons'])) + '</span>') if c['stage4']['needs_reask'] else '—'}</td></tr>"
    for i, c in enumerate(cells))
rows4 = "".join(
    f"<tr class='{'bad' if c['stage4']['pass2_accepted'] else ''}'><td>Câu {E(c['so_cau_final'])}</td>"
    f"<td><pre>{E(c['stage3']['clean_body'])}</pre></td><td><pre>{E(c['stage4']['pass2_clean_body'])}</pre></td>"
    f"<td>{'<b>NHẬN</b>' if c['stage4']['pass2_accepted'] else 'giữ Pass 1'}<div class=muted>{E(c['stage4']['decision_reason'])}</div></td></tr>"
    for c in cells if c["stage4"]["needs_reask"])
rows5 = "".join(
    f"<tr><td>Câu {E(c['so_cau_final'])}</td><td><pre>{E(c['stage5']['before_canon'])}</pre></td>"
    f"<td><pre>{E(c['stage5']['after_canon'])}</pre></td><td class=muted>{E(', '.join(c['stage5']['applied_rules']) or 'không đổi')}</td></tr>"
    for c in cells)
t = trace["timing_ms"]
hint = trace.get("dynamic_hint_injected") or "(không có)"
mont_html = f'<img src="{f_mont}">' if f_mont else "<div class=box>Không có ô nào bị gắn cờ.</div>"

DARK = "--bg:#15171b;--ink:#eceef1;--muted:#a3a9b3;--line:#2d3036;--orange:#f08a5d;--bad:#3a2224;--card:#1d2025;color-scheme:dark"
page_html = f"""<title>Pipeline v8 từng bước</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap">
<style>
/* Trang tài liệu dọc: mỗi bước một khối, ảnh bên trái, mô tả bên phải */
:root{{--bg:#ffffff;--ink:#16181d;--muted:#5d6470;--line:#e3e5e8;--orange:#c4501f;--bad:#fdecec;--card:#f6f7f9;--font:'Inter',system-ui,'Segoe UI',sans-serif}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{{DARK}}}}}
:root[data-theme="dark"]{{{DARK}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.6 var(--font);padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
main{{max-width:1080px;margin:0 auto;padding-block:24px 60px}} h1{{font-size:24px;margin:0 0 4px;text-wrap:balance}}
.tw{{overflow-x:auto}} .two>div{{min-width:0}}
h2{{font-size:19px;margin:36px 0 6px;padding-top:12px;border-top:1px solid var(--line)}}
.sub,.muted{{color:var(--muted);font-size:13px}} img{{max-width:100%;border:1px solid var(--line);border-radius:6px}} img.cell{{max-height:90px}}
table{{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}} td,th{{border:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}}
th{{background:var(--card)}} pre{{white-space:pre-wrap;margin:0;font:13px/1.45 ui-monospace,Consolas,monospace}} .num{{text-align:center}}
.hi{{color:var(--orange);font-weight:600}} tr.bad td{{background:var(--bad)}}
.tag{{background:var(--card);border:1px solid var(--line);border-radius:4px;padding:1px 6px;font-size:12px}}
.flow{{display:flex;flex-wrap:wrap;gap:6px;margin:14px 0}} .flow span{{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 10px;font-size:13px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media (max-width:760px){{.two{{grid-template-columns:1fr}}}}
.box{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}}
</style><main>
<h1>Pipeline v8: một trang đi qua từng bước</h1>
<div class="sub">Trang <b>{E(sid)}</b> · phiếu {E(trace['loai_phieu'])} · lượt chạy {E(args.run.split('/')[-1])} · mô hình {E(trace['model'])}. Chữ lấy từ trace thật của lượt chạy; ảnh ô cắt và ảnh ghép được dựng lại bằng đúng hàm của pipeline.</div>
<div class="flow"><span>0 · Ảnh vào</span><span>1 · Xử lý ảnh</span><span>2 · Model DL</span><span>3 · Gemma Pass 1</span><span>4 · Hỏi lại</span><span>5 · Chuẩn hóa</span><span>Đầu ra</span></div>

<h2>0 · Ảnh vào</h2>
<div class="two"><div><img src="{f_in}"></div><div class="box"><b>Input:</b> ảnh chụp phiếu trả lời ({page.width}×{page.height} px), loại phiếu {E(trace['loai_phieu'])} lấy từ metadata.<br><br><b>Nhãn đúng (để đối chiếu):</b><pre>{E(render(gt))}</pre></div></div>

<h2>1 · Xử lý ảnh: tách ô, tìm chữ tràn lề dưới · {t.get('stage1_layout_ms', 0) / 1000:.2f} s</h2>
<div class="two"><div><img src="{f_s1}"></div><div class="box"><b>Làm gì:</b> tìm đường kẻ ngang của bảng, cắt thành từng ô (khung xanh, đánh số #1…#{len(boxes)}); đo mực bên dưới đáy bảng để phát hiện chữ viết tiếp ra lề (khung cam nếu có).<br><br>
<b>Output:</b> {len(boxes)} ô · chữ tràn lề dưới: {'có' if trace['has_margin_bottom_crop'] else 'không'} (mật độ mực {trace['ink_outside_bottom']}).</div></div>

<h2>2 · Model DL phụ trên từng ô · {t.get('stage2_dl_ms', 0) / 1000:.2f} s</h2>
<p class="muted">Mạng nhỏ chạy CPU trên ảnh từng ô: xác suất có gạch xóa (ngưỡng 0,5; tô màu khi vượt), số nét chữ bị gạch cắt qua, ô có trống không, lượng mực (dùng để ước độ dài chữ kỳ vọng).</p>
<div class="tw"><table><tr><th>Ô</th><th>Ảnh ô (input)</th><th>P(gạch xóa)</th><th>Nét bị cắt</th><th>Ô trống?</th><th>Điểm mực</th></tr>{rows2}</table></div>

<h2>3 · Gemma LoRA – Pass 1 · {t.get('stage3_pass1_ms', 0) / 1000:.1f} s</h2>
<div class="box"><b>Input:</b> ảnh toàn trang + {len(crop_files)} ảnh ô ở trên, câu lệnh v8 (chép nguyên văn, quy ước `$`, ô trống ghi [BLANK], chữ gạch bọc &lt;del&gt;) và gợi ý tự động từ bước 2:<pre>{E(hint)}</pre></div>
<p class="muted">Output Pass 1 so với nhãn; cột cuối là cờ do bước kiểm toán (đầu bước 4) gắn cho từng ô.</p>
<div class="tw"><table><tr><th>Ô</th><th>Nhãn đúng</th><th>Gemma đọc (Pass 1)</th><th>Cờ hỏi lại</th></tr>{rows3}</table></div>

<h2>4 · Hỏi lại các ô bị gắn cờ · {t.get('stage4_pass2_ms', 0) / 1000:.1f} s</h2>
<div class="two"><div>{mont_html}</div>
<div class="box"><b>Input:</b> ảnh ghép dọc các ô bị gắn cờ, phóng to, mỗi vùng có nhãn "VUNG O THU #k"; hỏi lại chính Gemma.<br><br>
<b>Lý do gắn cờ:</b> DEL_MISS = ảnh có dấu gạch xóa nhưng Pass 1 không có &lt;del&gt; (Gemma LoRA không bao giờ sinh &lt;del&gt; nên cờ này bật rất thường); INK_LEN = độ dài chữ lệch xa lượng mực.<br><br>
<b>Output:</b> bản đọc lại; chỉ thay Pass 1 khi qua cổng chấp nhận. Hàng tô đỏ = bị thay.</div></div>
<div class="tw"><table><tr><th>Ô</th><th>Pass 1</th><th>Pass 2 (đọc lại)</th><th>Quyết định</th></tr>{rows4}</table></div>

<h2>5 · Chuẩn hóa LaTeX / `$` theo quy ước nhãn · {t.get('stage5_post_ms', 0):.0f} ms</h2>
<div class="tw"><table><tr><th>Ô</th><th>Trước</th><th>Sau</th><th>Quy tắc áp dụng</th></tr>{rows5}</table></div>

<h2>Đầu ra cuối</h2>
<div class="two"><div class="box"><b>Pipeline v8 xuất:</b><pre>{E(pred['prediction'])}</pre></div><div class="box"><b>Nhãn đúng:</b><pre>{E(render(gt))}</pre></div></div>
<p class="muted">Cờ cấu trúc của trang: {E(', '.join(trace.get('page_flags') or []) or 'không có')}.</p>
</main>"""
(OUT / "index.html").write_text(page_html, encoding="utf-8")
print("wrote", OUT / "index.html", "| flagged", flagged, "| crops", len(crop_files))
