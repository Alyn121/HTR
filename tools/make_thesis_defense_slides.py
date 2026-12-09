"""Tạo bộ slide bảo vệ Khóa luận tốt nghiệp chuẩn VNU-UET · Viện Trí tuệ nhân tạo.

Sinh file: docs/thesis/Slide_BaoVe_KLTN_22022660_Ly_Quoc_An.pptx (22 slide chính + 3 slide phụ lục Q&A).
Cách chạy:
  py -3.14 -X utf8 tools/make_thesis_defense_slides.py
"""
from __future__ import annotations

import os
import pathlib
from typing import Iterable

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "thesis" / "latex_moi" / "figures"
OUT_PATH = ROOT / "docs" / "thesis" / "Slide_BaoVe_KLTN_22022660_Ly_Quoc_An.pptx"
IAI_LOGO = pathlib.Path(os.environ.get("IAI_LOGO", FIG_DIR / "logo_iai.png"))   # logo IAI: đặt file vào figures/ hoặc trỏ biến IAI_LOGO
UET_LOGO = FIG_DIR / "logo_uet.png"

FONT_HEAD = "Cambria"
FONT_BODY = "Calibri"

C_NAVY = RGBColor(0x00, 0x34, 0x70)
C_NAVY_DARK = RGBColor(0x00, 0x24, 0x52)
C_NAVY_MUTED = RGBColor(0x1E, 0x3A, 0x5F)
C_GREEN = RGBColor(0x15, 0x80, 0x3D)
C_IAI_GREEN = RGBColor(0x52, 0xA6, 0x25)
C_CRIMSON = RGBColor(0xB9, 0x1C, 0x1C)
C_TEXT = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_FOOTER = RGBColor(0x64, 0x74, 0x8B)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_ICE = RGBColor(0xCB, 0xD5, 0xE1)
C_CARD = RGBColor(0xF4, 0xF7, 0xFB)
C_BORDER = RGBColor(0xDC, 0xE4, 0xEE)
C_HIGHLIGHT = RGBColor(0xE6, 0xF0, 0xFA)
C_SOFT_RED = RGBColor(0xFE, 0xF2, 0xF2)
C_BORDER_RED = RGBColor(0xFE, 0xCA, 0xCA)
C_SOFT_GREEN = RGBColor(0xF0, 0xFD, 0xF4)
C_BORDER_GREEN = RGBColor(0xBB, 0xF7, 0xD0)
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
C_BORDER_AMBER = RGBColor(0xFD, 0xE6, 0x8A)
C_GRID = RGBColor(0xE2, 0xE8, 0xF0)

TOTAL_MAIN = 23


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def add_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: RGBColor | None = None,
    border: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    if fill is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    else:
        shp.fill.background()
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    margin: tuple[float, float, float, float] = (0.04, 0.04, 0.02, 0.02),
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    return tf


def add_para(
    tf,
    runs: Iterable[tuple[str, dict]],
    *,
    first: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    space_after: float = 6.0,
    space_before: float = 0.0,
    line_spacing: float | None = 1.15,
):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    if line_spacing is not None:
        p.line_spacing = line_spacing
    for txt, style in runs:
        r = p.add_run()
        r.text = txt
        r.font.name = style.get("font", FONT_BODY)
        r.font.size = Pt(style.get("size", 14.5))
        r.font.bold = bool(style.get("bold", False))
        r.font.italic = bool(style.get("italic", False))
        r.font.color.rgb = style.get("color", C_TEXT)
    return p


def add_picture_fit(
    slide,
    img_path: pathlib.Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    *,
    center: bool = True,
):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    px = x + (max_w - w) / 2.0 if center else x
    py = y + (max_h - h) / 2.0 if center else y
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), Inches(w), Inches(h))


def add_logos_header(slide, x: float = 0.55, y: float = 0.35, h_logo: float = 0.68) -> None:
    cur_x = x
    if UET_LOGO.is_file():
        add_picture_fit(slide, UET_LOGO, cur_x, y, h_logo, h_logo, center=False)
        cur_x += h_logo + 0.14
    if IAI_LOGO.is_file():
        add_picture_fit(slide, IAI_LOGO, cur_x, y, h_logo, h_logo, center=False)
        cur_x += h_logo + 0.22
    tf = add_textbox(slide, cur_x, y + 0.06, 6.2, h_logo, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        tf,
        [("VIỆN TRÍ TUỆ NHÂN TẠO", {"font": FONT_BODY, "size": 12.0, "bold": True, "color": C_IAI_GREEN})],
        first=True,
        space_after=1,
    )
    add_para(
        tf,
        [("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ — ĐHQGHN", {"font": FONT_BODY, "size": 12.0, "bold": True, "color": C_NAVY})],
        space_after=0,
    )


def add_header_and_footer(
    slide,
    sec: str,
    title: str,
    subtitle: str | None,
    page_label: str,
) -> None:
    set_bg(slide, C_WHITE)
    tf = add_textbox(slide, 0.55, 0.28, 12.23, 0.52, margin=(0, 0, 0, 0))
    add_para(
        tf,
        [
            (sec, {"font": FONT_HEAD, "size": 24, "bold": True, "color": C_NAVY}),
            ("  |  ", {"font": FONT_HEAD, "size": 24, "bold": True, "color": C_CRIMSON}),
            (title, {"font": FONT_HEAD, "size": 23, "bold": True, "color": C_TEXT}),
        ],
        first=True,
        space_after=0,
        line_spacing=1.05,
    )
    if subtitle:
        stf = add_textbox(slide, 0.55, 0.80, 12.23, 0.34, margin=(0, 0, 0, 0))
        add_para(
            stf,
            [(subtitle, {"font": FONT_BODY, "size": 12.5, "italic": True, "color": C_MUTED})],
            first=True,
            space_after=0,
        )
    ftf = add_textbox(slide, 0.55, 7.05, 9.2, 0.30, margin=(0, 0, 0, 0))
    add_para(
        ftf,
        [("ĐHQGHN · Trường ĐH Công nghệ · Viện Trí tuệ nhân tạo", {"size": 10.0, "color": C_FOOTER})],
        first=True,
        space_after=0,
    )
    ptf = add_textbox(slide, 10.8, 7.05, 1.98, 0.30, margin=(0, 0, 0, 0))
    add_para(
        ptf,
        [(page_label, {"size": 10.5, "bold": True, "color": C_NAVY})],
        first=True,
        align=PP_ALIGN.RIGHT,
        space_after=0,
    )


def add_section_divider(prs, num: str, title: str, subtitle: str, note: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_NAVY)

    ntf = add_textbox(slide, 0.9, 1.75, 4.0, 1.4, margin=(0, 0, 0, 0))
    add_para(
        ntf,
        [(num, {"font": FONT_HEAD, "size": 76, "bold": True, "color": RGBColor(0x93, 0xC5, 0xFD)})],
        first=True,
        space_after=0,
    )

    ttf = add_textbox(slide, 0.9, 3.05, 11.4, 1.2, margin=(0, 0, 0, 0))
    add_para(
        ttf,
        [(title, {"font": FONT_HEAD, "size": 40, "bold": True, "color": C_WHITE})],
        first=True,
        space_after=8,
    )

    stf = add_textbox(slide, 0.9, 4.15, 11.2, 1.1, margin=(0, 0, 0, 0))
    add_para(
        stf,
        [(subtitle, {"font": FONT_BODY, "size": 18, "color": C_ICE})],
        first=True,
        space_after=0,
    )

    ftf = add_textbox(slide, 0.9, 6.95, 11.4, 0.35, margin=(0, 0, 0, 0))
    add_para(
        ftf,
        [("ĐHQGHN · Trường ĐH Công nghệ · Viện Trí tuệ nhân tạo", {"size": 11, "color": C_ICE})],
        first=True,
        space_after=0,
    )
    add_notes(slide, note)


def set_cell_border(cell, border_hex: str = "DCE4EE", width_emu: str = "12700") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(qn(f"a:{edge}"))
        if old is not None:
            tcPr.remove(old)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        sf = OxmlElement("a:solidFill")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", border_hex)
        sf.append(srgb)
        ln.append(sf)
        tcPr.append(ln)


def add_styled_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    *,
    font_size: float = 12.0,
    highlight_rows: set[int] | None = None,
    right_align_cols: set[int] | None = None,
):
    highlight_rows = highlight_rows or set()
    right_align_cols = right_align_cols or set()
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    tbl.first_row = True
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        set_cell_border(cell, "1E3A5F")
        tf = cell.text_frame
        tf.word_wrap = True
        add_para(
            tf,
            [(htxt, {"font": FONT_BODY, "size": font_size, "bold": True, "color": C_WHITE})],
            first=True,
            align=PP_ALIGN.CENTER if j in right_align_cols else PP_ALIGN.LEFT,
            space_after=0,
            line_spacing=1.05,
        )

    for i, rdata in enumerate(rows):
        is_hi = i in highlight_rows
        bg = C_HIGHLIGHT if is_hi else (C_CARD if i % 2 == 1 else C_WHITE)
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            set_cell_border(cell, "DCE4EE")
            tf = cell.text_frame
            tf.word_wrap = True
            add_para(
                tf,
                [(val, {"font": FONT_BODY, "size": font_size, "bold": is_hi or (j == 0 and is_hi), "color": C_NAVY if is_hi else C_TEXT})],
                first=True,
                align=PP_ALIGN.CENTER if j in right_align_cols else PP_ALIGN.LEFT,
                space_after=0,
                line_spacing=1.05,
            )
    return tbl_shape


def add_image_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    img_path: pathlib.Path,
    caption: str,
    *,
    fill: RGBColor = C_CARD,
) -> None:
    add_box(slide, x, y, w, h, fill=fill, border=C_BORDER, rounded=True)
    cap_h = 0.34 if caption else 0.08
    add_picture_fit(slide, img_path, x + 0.10, y + 0.08, w - 0.20, h - cap_h - 0.14)
    if caption:
        ctf = add_textbox(slide, x + 0.08, y + h - cap_h - 0.02, w - 0.16, cap_h, margin=(0, 0, 0, 0))
        add_para(
            ctf,
            [(caption, {"size": 10.5, "italic": True, "color": C_MUTED})],
            first=True,
            align=PP_ALIGN.CENTER,
            space_after=0,
        )


def style_chart_frame(chart, title: str, *, show_legend: bool = False, font_size: float = 11.0) -> None:
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    for p in chart.chart_title.text_frame.paragraphs:
        for r in p.runs:
            r.font.name = FONT_HEAD
            r.font.size = Pt(13.5)
            r.font.bold = True
            r.font.color.rgb = C_NAVY
    chart.has_legend = show_legend
    if show_legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.name = FONT_BODY
        chart.legend.font.size = Pt(10.5)
    for ax_name in ("category_axis", "value_axis"):
        ax = getattr(chart, ax_name)
        ax.tick_labels.font.name = FONT_BODY
        ax.tick_labels.font.size = Pt(font_size)
        ax.tick_labels.font.color.rgb = C_MUTED
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = C_GRID
    chart.category_axis.has_major_gridlines = False


def build_s01_title(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_WHITE)
    add_logos_header(slide, x=0.65, y=0.45, h_logo=0.78)

    ttf = add_textbox(slide, 0.85, 1.75, 11.63, 2.35, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
    for idx, line in enumerate([
        "Đánh giá và cải thiện khả năng nhận dạng",
        "chữ viết tay tiếng Việt bằng",
        "mô hình ngôn ngữ lớn đa phương thức",
    ]):
        add_para(
            ttf,
            [(line, {"font": FONT_HEAD, "size": 34, "bold": True, "color": C_NAVY})],
            first=(idx == 0),
            align=PP_ALIGN.CENTER,
            space_after=4,
            line_spacing=1.12,
        )

    stf = add_textbox(slide, 1.2, 4.20, 10.93, 0.50, margin=(0, 0, 0, 0))
    add_para(
        stf,
        [("Khóa luận tốt nghiệp Đại học — Ngành Trí tuệ nhân tạo", {"font": FONT_HEAD, "size": 18, "bold": True, "color": C_NAVY_MUTED})],
        first=True,
        align=PP_ALIGN.CENTER,
        space_after=0,
    )

    add_box(slide, 2.95, 4.95, 7.43, 1.45, fill=C_CARD, border=C_BORDER, rounded=True)
    itf = add_textbox(slide, 3.25, 5.10, 6.83, 1.15, margin=(0.05, 0.05, 0.02, 0.02), anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        itf,
        [
            ("Sinh viên thực hiện:   ", {"size": 15.5, "bold": True, "color": C_MUTED}),
            ("Lý Quốc An — MSV: 22022660", {"size": 16, "bold": True, "color": C_NAVY}),
        ],
        first=True,
        align=PP_ALIGN.CENTER,
        space_after=10,
    )
    add_para(
        itf,
        [
            ("Giảng viên hướng dẫn:   ", {"size": 15.5, "bold": True, "color": C_MUTED}),
            ("TS. Trần Quốc Long", {"size": 16, "bold": True, "color": C_NAVY}),
        ],
        align=PP_ALIGN.CENTER,
        space_after=0,
    )

    dtf = add_textbox(slide, 1.0, 6.72, 11.33, 0.40, margin=(0, 0, 0, 0))
    add_para(
        dtf,
        [("Hà Nội, 2026", {"font": FONT_HEAD, "size": 14, "bold": True, "color": C_MUTED})],
        first=True,
        align=PP_ALIGN.CENTER,
        space_after=0,
    )
    add_notes(slide, "[0:30] Kính chào Quý thầy cô trong Hội đồng. Em là Lý Quốc An, xin trình bày khóa luận về đánh giá và cải thiện nhận dạng chữ viết tay tiếng Việt bằng mô hình ngôn ngữ lớn đa phương thức.")


def build_s02_toc(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_WHITE)
    add_logos_header(slide, x=0.65, y=0.38, h_logo=0.62)

    ttf = add_textbox(slide, 1.0, 1.25, 11.33, 0.65, margin=(0, 0, 0, 0))
    add_para(
        ttf,
        [("Nội dung trình bày", {"font": FONT_HEAD, "size": 30, "bold": True, "color": C_NAVY})],
        first=True,
        align=PP_ALIGN.CENTER,
        space_after=0,
    )

    items = [
        ("01", "Giới thiệu & Đặt vấn đề", "Động lực thực tiễn, thách thức bài toán, RQ1–RQ7 & đóng góp"),
        ("02", "Dữ liệu & Phương pháp", "Bộ dữ liệu GT v3, quy trình lai 5 bước, tách ô & U-Net"),
        ("03", "Thực nghiệm & Kết quả", "GĐ1 (3.048 ảnh), GĐ2 (518 test), 10 mô hình & mở rộng v4/Jev"),
        ("04", "Kết luận & Phát triển", "Tổng kết đóng góp, hạn chế trung thực & hướng tiếp theo"),
    ]
    cw, ch, gap, start_x, top_y = 2.75, 4.10, 0.35, 0.64, 2.15
    for idx, (num, head, desc) in enumerate(items):
        cx = start_x + idx * (cw + gap)
        add_box(slide, cx, top_y, cw, ch, fill=C_NAVY, border=None, rounded=True)
        ntf = add_textbox(slide, cx + 0.24, top_y + 0.32, cw - 0.48, 0.75, margin=(0, 0, 0, 0))
        add_para(ntf, [(num, {"font": FONT_HEAD, "size": 38, "bold": True, "color": RGBColor(0x93, 0xC5, 0xFD)})], first=True, space_after=0)

        htf = add_textbox(slide, cx + 0.24, top_y + 1.38, cw - 0.48, 0.95, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
        add_para(htf, [(head, {"font": FONT_HEAD, "size": 19, "bold": True, "color": C_WHITE})], first=True, space_after=0, line_spacing=1.12)

        dtf = add_textbox(slide, cx + 0.24, top_y + 2.52, cw - 0.48, 1.30, margin=(0, 0, 0, 0))
        add_para(dtf, [(desc, {"size": 13.5, "color": C_ICE})], first=True, space_after=0, line_spacing=1.25)

    ftf = add_textbox(slide, 0.65, 7.05, 9.0, 0.30, margin=(0, 0, 0, 0))
    add_para(ftf, [("ĐHQGHN · Trường ĐH Công nghệ · Viện Trí tuệ nhân tạo", {"size": 10.0, "color": C_FOOTER})], first=True, space_after=0)
    ptf = add_textbox(slide, 10.8, 7.05, 1.98, 0.30, margin=(0, 0, 0, 0))
    add_para(ptf, [(f"{len(prs.slides)} / {TOTAL_MAIN}", {"size": 10.5, "bold": True, "color": C_NAVY})], first=True, align=PP_ALIGN.RIGHT, space_after=0)
    add_notes(slide, "[0:25] Bài trình bày gồm 4 phần chính theo đúng mạch nghiên cứu từ đặt vấn đề, phương pháp, thực nghiệm đến kết luận.")


def build_s04_motivation(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "1", "Đặt vấn đề và Tính cấp thiết",
        "Từ nhu cầu số hóa bài thi viết tay thực tế tới khoảng trống của các mô hình nhận dạng hiện nay",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_image_card(slide, 0.55, 1.25, 5.45, 2.78, FIG_DIR / "ds_phieuA.jpg", "Bài làm tự luận viết tay trộn chữ Việt, công thức toán & gạch xóa")
    add_image_card(slide, 0.55, 4.18, 5.45, 2.65, FIG_DIR / "sample_27579.jpg", "Trang văn bản viết tay tiếng Việt tự do nhiều dòng")

    add_box(slide, 6.25, 1.25, 6.53, 5.58, fill=C_CARD, border=C_BORDER, rounded=True)
    tf = add_textbox(slide, 6.50, 1.44, 6.05, 5.20, margin=(0.04, 0.04, 0.04, 0.04))
    add_para(tf, [("Bối cảnh thực tiễn:", {"bold": True, "size": 15.5, "color": C_NAVY})], first=True, space_after=3)
    add_para(tf, [("   •  Phần lớn bài thi tự luận, phiếu bài giải và tài liệu học thuật tại Việt Nam vẫn viết tay.", {"size": 14.5})], space_after=3)
    add_para(tf, [("   ⇒  Chuyển đổi số giáo dục đòi hỏi số hóa chính xác trang viết tay (Offline HTR).", {"bold": True, "size": 14.5, "color": C_NAVY})], space_after=12)

    add_para(tf, [("Hạn chế của OCR hai giai đoạn (PaddleOCR, VietOCR):", {"bold": True, "size": 15.5, "color": C_TEXT})], space_after=3)
    add_para(tf, [("   •  Tách rời khâu phát hiện dòng và đọc dòng; đòi hỏi nhiều nhãn mức dòng.", {"size": 14.5})], space_after=3)
    add_para(tf, [("   ⇒  Dễ vỡ cấu trúc khi gặp chữ nghiêng, công thức nhiều tầng hay nét gạch xóa.", {"bold": True, "size": 14.5, "color": C_CRIMSON})], space_after=12)

    add_para(tf, [("Xu hướng VLM đa phương thức & Khoảng trống hiện tại:", {"bold": True, "size": 15.5, "color": C_TEXT})], space_after=3)
    add_para(tf, [("   •  VLM (Gemini, Gemma, Qwen-VL) đọc thẳng toàn trang, xuất văn bản kèm LaTeX.", {"size": 14.5})], space_after=3)
    add_para(tf, [("   ⇒  Năng lực thực tế trên tiếng Việt mức trang & bài làm học thuật vẫn chưa được đánh giá và giải quyết hệ thống.", {"bold": True, "size": 14.5, "color": C_CRIMSON})], space_after=0)
    add_notes(slide, "[0:45] Đặt vấn đề: Nhu cầu số hóa bài thi viết tay rất lớn. OCR truyền thống dễ gãy ở khâu cắt dòng; VLM hứa hẹn đọc toàn trang nhưng chưa được đánh giá và điều chỉnh bài bản cho tiếng Việt học thuật.")


def build_s05_problem_formulation(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "1", "Phát biểu bài toán",
        "Đầu vào, đầu ra và các ràng buộc đặc thù của bài toán nhận dạng chữ viết tay học thuật tiếng Việt",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_box(slide, 0.55, 1.28, 6.25, 5.54, fill=C_CARD, border=C_BORDER, rounded=True)
    tf = add_textbox(slide, 0.80, 1.46, 5.75, 5.18, margin=(0, 0, 0, 0))
    add_para(tf, [("Đầu vào (Input):", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_NAVY})], first=True, space_after=4)
    add_para(tf, [("• Ảnh chụp trang tài liệu viết tay tiếng Việt: (1) trang văn bản tự do nhiều dòng và (2) phiếu bài giải học thuật có khung câu hỏi.", {"size": 14.2})], space_after=12)

    add_para(tf, [("Đầu ra (Output):", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_NAVY})], space_after=4)
    add_para(tf, [("• Văn bản số đúng thứ tự câu/đoạn, biểu diễn công thức toán theo chuẩn LaTeX thống nhất.", {"size": 14.2})], space_after=12)

    add_para(tf, [("Yêu cầu cốt lõi (Chép nguyên văn — Verbatim HTR):", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_GREEN})], space_after=4)
    add_para(tf, [("• Giữ nguyên nội dung và cả lỗi sai của người viết (không tự sửa hay giải tiếp).", {"size": 14.2})], space_after=4)
    add_para(tf, [("• Loại bỏ chọn lọc chữ đã bị gạch hủy; phân biệt rõ ô bỏ trống.", {"size": 14.2})], space_after=4)
    add_para(tf, [("• Đánh giá công bằng trên tập người viết mới hoàn toàn, không trùng tập huấn luyện.", {"size": 14.2, "bold": True, "color": C_NAVY})], space_after=0)

    add_image_card(slide, 7.05, 1.28, 5.73, 3.05, FIG_DIR / "ds_phieuA.jpg", "Đầu vào: Ảnh trang phiếu bài giải viết tay thực tế", fill=C_WHITE)

    atf = add_textbox(slide, 7.05, 4.35, 5.73, 0.36, margin=(0, 0, 0, 0))
    add_para(atf, [("↓", {"size": 20, "bold": True, "color": C_NAVY})], first=True, align=PP_ALIGN.CENTER, space_after=0)

    add_box(slide, 7.05, 4.76, 5.73, 2.06, fill=C_HIGHLIGHT, border=C_BORDER, rounded=True)
    otf = add_textbox(slide, 7.28, 4.88, 5.28, 1.82, margin=(0, 0, 0, 0))
    add_para(otf, [("Đầu ra kỳ vọng (Chép nguyên văn + LaTeX):", {"font": FONT_HEAD, "size": 14.5, "bold": True, "color": C_NAVY})], first=True, space_after=6)
    add_para(otf, [("Câu 11: a. $s_0 = r_0 = \\frac{1}{4},\\ r_1 = \\frac{7}{24},\\ \\dots$", {"size": 13.5, "color": C_TEXT})], space_after=4)
    add_para(otf, [("Câu 12: [Loại bỏ dòng bị gạch hủy]  ·  Giữ nguyên ký hiệu & lỗi viết tay", {"size": 13.5, "color": C_TEXT})], space_after=4)
    add_para(otf, [("Ô không có bài làm  →  [BLANK]", {"size": 13.5, "bold": True, "color": C_GREEN})], space_after=0)
    add_notes(slide, "[0:45] Phát biểu rõ Input/Output của bài toán: khác với trợ lý giải toán, hệ thống OCR bài thi phải chép nguyên văn chữ viết của sinh viên, chuyển công thức sang LaTeX và bỏ qua chữ đã gạch xóa.")


def build_s06_challenges(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "1", "Thách thức khoa học của bài toán",
        "Ba rào cản bản chất từ đặc thù tiếng Việt, cấu trúc bài làm học thuật và hành vi của VLM",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    cards = [
        (
            "1. Chữ viết tay tiếng Việt: Hệ thống dấu nhỏ & dày",
            "Chữ Quốc ngữ xếp chồng dấu phụ và 5 dấu thanh nhỏ nhưng quyết định nghĩa từ (ma, mà, má, mả, mã, mạ); nét chữ dính, trang nhiều dòng và ảnh mờ.",
            "⇒ Dễ mất chi tiết dấu thanh và nhầm mặt chữ khi xử lý ảnh nguyên trang.",
        ),
        (
            "2. Cấu trúc phi tuyến: Công thức 2D & Nét gạch xóa",
            "Công thức 2 chiều (phân số, mũ/chỉ số, ma trận) xen tiếng Việt & chữ tràn lề; nét gạch hủy dễ nhầm với dấu thanh, dấu trừ hay nét gạch chân.",
            "⇒ Dễ vỡ cấu trúc công thức, chép nhầm chữ đã gạch hoặc xóa nhầm nét thật.",
        ),
        (
            "3. Thiên hướng VLM & Thiếu chuẩn đối chiếu công bằng",
            "VLM có thiên hướng sửa hộ chính tả, tự giải tiếp bài hoặc ảo giác khi gặp chữ mờ/ô trống; các bộ chuẩn quốc tế thiếu đánh giá tiếng Việt mức trang.",
            "⇒ Khó chẩn đoán đúng nút thắt và chưa thể đưa VLM nguyên bản vào vận hành.",
        ),
    ]
    for i, (hdr, body, cons) in enumerate(cards):
        cy = 1.28 + i * 1.88
        add_box(slide, 0.55, cy, 6.45, 1.72, fill=C_CARD, border=C_BORDER, rounded=True)
        tf = add_textbox(slide, 0.78, cy + 0.12, 6.00, 1.48, margin=(0, 0, 0, 0))
        add_para(tf, [(hdr, {"font": FONT_HEAD, "size": 15.8, "bold": True, "color": C_NAVY})], first=True, space_after=4)
        add_para(tf, [(body, {"size": 13.5, "color": C_TEXT})], space_after=4, line_spacing=1.14)
        add_para(tf, [(cons, {"size": 13.5, "bold": True, "color": C_CRIMSON})], space_after=0)

    add_image_card(slide, 7.22, 1.28, 5.56, 2.82, FIG_DIR / "zoom_page.jpg", "Trang viết tay dày đặc: chữ nhỏ, dấu thanh mảnh dễ mờ nhòe")
    add_image_card(slide, 7.22, 4.26, 5.56, 2.56, FIG_DIR / "s2_strike.png", "Ô bài làm thực tế: chữ Việt, công thức & nét gạch xóa đan xen")
    add_notes(slide, "[0:50] Ba thách thức khoa học: (1) dấu phụ và dấu thanh nhỏ trên chữ viết tay tiếng Việt; (2) công thức 2D xen nét gạch xóa dễ gây nhầm lẫn; (3) VLM hay tự sửa hộ/giải tiếp thay vì chép nguyên văn.")


def build_s07_rq_contrib(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "1", "Câu hỏi nghiên cứu và Đóng góp chính",
        "Bảy câu hỏi nghiên cứu (RQ1–RQ7) dẫn dắt trực tiếp tới bốn đóng góp thực nghiệm",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_box(slide, 0.55, 1.28, 4.70, 2.68, fill=C_CARD, border=C_BORDER, rounded=True)
    tf1 = add_textbox(slide, 0.75, 1.42, 4.30, 2.40, margin=(0, 0, 0, 0))
    add_para(tf1, [("Giai đoạn 1 — Chẩn đoán (RQ1–RQ5)", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_NAVY})], first=True, space_after=6)
    add_para(tf1, [("• RQ1: Năng lực zero-shot trên chữ viết tay tự do?", {"size": 14.0})], space_after=4)
    add_para(tf1, [("• RQ2: Tỉ trọng lỗi dấu thanh (DES) chiếm bao nhiêu?", {"size": 14.0})], space_after=4)
    add_para(tf1, [("• RQ3–4: Tác động chiến lược ảnh, độ nét & số dòng?", {"size": 14.0})], space_after=4)
    add_para(tf1, [("• RQ5: Chống nhiễu API 429/5xx thế nào để tái lập?", {"size": 14.0})], space_after=0)

    add_box(slide, 0.55, 4.12, 4.70, 2.70, fill=C_HIGHLIGHT, border=C_BORDER, rounded=True)
    tf2 = add_textbox(slide, 0.75, 4.26, 4.30, 2.42, margin=(0, 0, 0, 0))
    add_para(tf2, [("Giai đoạn 2 — Cải thiện (RQ6–RQ7)", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_NAVY})], first=True, space_after=6)
    add_para(tf2, [("• RQ6: Tinh chỉnh QLoRA & cải tiến tiền xử lý v1–v7 giảm lỗi trên phiếu bài giải ra sao?", {"size": 14.0})], space_after=8)
    add_para(tf2, [("• RQ7: Quy trình lai 2 tầng đóng góp từng phần bao nhiêu trên tập test độc lập & so với 10 mô hình VLM/OCR khác?", {"size": 14.0})], space_after=0)

    add_box(slide, 5.50, 1.28, 7.28, 5.54, fill=C_WHITE, border=C_BORDER, rounded=True)
    ctf = add_textbox(slide, 5.75, 1.42, 6.80, 5.26, margin=(0, 0, 0, 0))
    add_para(ctf, [("Bốn đóng góp chính của khóa luận", {"font": FONT_HEAD, "size": 18, "bold": True, "color": C_NAVY})], first=True, space_after=10)
    contribs = [
        ("a) Giải pháp lai hai tầng trên Gemma 4 31B: ", "Giảm 38,7% CER test (14,63% → 8,97%; không đề 9,40%), cứu 71/79 trang hỏng, nâng điểm công thức CDM 77,8 → 82,9."),
        ("b) Cơ chế đọc chữ VLM & nguyên lý thiết kế: ", "Phân tích bước dòng hiệu dụng và chứng minh can thiệp ảnh đầu vào ổn định hơn câu lệnh sau tinh chỉnh."),
        ("c) Bộ dữ liệu 2.174 trang GT v3 & khung đánh giá: ", "Chia chặt theo lớp, kiểm chứng từng ảnh + khóa SHA-256, độ đo DES, phân loại 8 nhóm lỗi & hạ tầng API tái lập."),
        ("d) Đối chiếu 10 mô hình & mở rộng mới: ", "Bảng đối chiếu + biên Pareto triển khai; nâng cấp U-Net v4 Ensemble (F1 = 0,871) & AI Judge Jev 2B (AUROC = 0,906)."),
    ]
    for lead, rest in contribs:
        add_para(ctf, [(lead, {"bold": True, "size": 14.5, "color": C_NAVY}), (rest, {"size": 14.5, "color": C_TEXT})], space_after=12, line_spacing=1.18)
    add_notes(slide, "[0:55] Trình bày 7 câu hỏi nghiên cứu gắn chặt với 4 đóng góp chính, nổi bật là mức giảm 38,7% CER test và các kết quả mở rộng mới nhất.")


def build_s08_datasets(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "2", "Bộ dữ liệu thực nghiệm và Quy trình tạo nhãn GT v3",
        "Kết hợp tập công khai văn bản tự do (GĐ1) và 2.174 trang phiếu bài giải kiểm chứng ảnh gốc (GĐ2)",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_box(slide, 0.55, 1.25, 5.95, 5.58, fill=C_CARD, border=C_BORDER, rounded=True)
    tf1 = add_textbox(slide, 0.78, 1.40, 5.50, 2.35, margin=(0, 0, 0, 0))
    add_para(tf1, [("GĐ1: Viet-Handwriting (công khai)", {"font": FONT_HEAD, "size": 17.5, "bold": True, "color": C_NAVY})], first=True, space_after=6)
    add_para(tf1, [("• Quy mô: 3.048 ảnh chung + 3.000 ảnh chọn lọc.", {"size": 14.0})], space_after=4)
    add_para(tf1, [("• Đa dạng: 8 thể loại (thơ, toán, văn, hành chính, luyện chữ…).", {"size": 14.0})], space_after=4)
    add_para(tf1, [("• Đặc trưng: Cỡ chuẩn 448×448 px, trung vị 17 dòng/trang (chiều cao dòng chỉ 12–28 px).", {"size": 14.0})], space_after=0)
    add_image_card(slide, 0.78, 3.85, 5.48, 2.80, FIG_DIR / "sample_11285.jpg", "Ví dụ ảnh Viet-Handwriting (448×448 px)", fill=C_WHITE)

    add_box(slide, 6.75, 1.25, 6.03, 5.58, fill=C_HIGHLIGHT, border=C_BORDER, rounded=True)
    tf2 = add_textbox(slide, 6.98, 1.40, 5.58, 2.65, margin=(0, 0, 0, 0))
    add_para(tf2, [("GĐ2: Phiếu bài giải toán học (GT v3)", {"font": FONT_HEAD, "size": 17.5, "bold": True, "color": C_NAVY})], first=True, space_after=6)
    add_para(tf2, [("• 2.174 trang chia theo lớp (0 trùng người viết): 1.524 train · 132 dev · 518 test (7 lớp mới, gồm 153 trang môn mới).", {"size": 14.0})], space_after=4)
    add_para(tf2, [("• Quy ước GT v3: Chép nguyên văn, không sửa chính tả, giữ <del>...</del> vùng gạch xóa & LaTeX chuẩn.", {"size": 14.0})], space_after=4)
    add_para(tf2, [("• Kiểm chứng chặt: Rà trực tiếp 2.174 ảnh gốc + khóa SHA-256; kiểm chứng mù Claude Sonnet: 88% nhãn vốn đúng.", {"size": 14.0})], space_after=0)
    add_image_card(slide, 6.98, 4.12, 5.58, 2.53, FIG_DIR / "ds_phieuB.jpg", "Phiếu bài giải viết tay & ẩn danh theo mã lớp–bài–trang", fill=C_WHITE)
    add_notes(slide, "[0:50] GĐ1 dùng hơn 6.000 ảnh công khai để chẩn đoán. GĐ2 là 2.174 trang phiếu bài giải chia chặt theo lớp để chống rò rỉ người viết.")


def build_s09_architecture(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "2", "Kiến trúc tổng thể: Quy trình lai 5 bước",
        "Chỉ duy nhất Bước 3 gọi VLM; toàn bộ tiền xử lý, mô hình phụ trợ và hậu xử lý chạy trên CPU/GPU nhỏ",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_box(slide, 0.55, 1.28, 12.23, 2.10, fill=C_HIGHLIGHT, border=C_BORDER, rounded=True)
    t1 = add_textbox(slide, 0.72, 1.34, 6.0, 0.30, margin=(0, 0, 0, 0))
    add_para(t1, [("TẦNG LÕI — giảm chủ lực 32,2% CER Baseline (14,63% → 9,92%)", {"font": FONT_HEAD, "size": 13.0, "bold": True, "color": C_NAVY})], first=True, space_after=0)

    core_boxes = [
        (0.75, "B1. Tách ô & Cứu trang", "CPU · 0,6s/trang\nCắt ô theo đường kẻ bảng\n+ mở rộng lề tràn chữ", C_WHITE, C_NAVY),
        (4.65, "B3. Gemma 4 31B QLoRA", "Duy nhất gọi VLM\nNhận trang + ô cắt (1.120 tok)\nCâu lệnh v7 chép nguyên văn", C_NAVY, C_WHITE),
        (8.65, "B5. Chuẩn hóa luật", "CPU · hậu xử lý\nQuy chuẩn LaTeX, tách chữ Việt\nNâng CDM 77,8 → 82,9 (+5,1)", C_WHITE, C_NAVY),
    ]
    for bx, btitle, bbody, bbg, bfg in core_boxes:
        add_box(slide, bx, 1.72, 3.45, 1.50, fill=bbg, border=C_NAVY, border_pt=1.5, rounded=True)
        btf = add_textbox(slide, bx + 0.14, 1.80, 3.17, 1.34, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
        add_para(btf, [(btitle, {"font": FONT_HEAD, "size": 14.5, "bold": True, "color": bfg})], first=True, align=PP_ALIGN.CENTER, space_after=4)
        add_para(btf, [(bbody, {"size": 12.0, "color": C_ICE if bbg == C_NAVY else C_MUTED})], align=PP_ALIGN.CENTER, space_after=0, line_spacing=1.15)

    for ax in (4.26, 8.21):
        atf = add_textbox(slide, ax, 2.22, 0.38, 0.45, margin=(0, 0, 0, 0))
        add_para(atf, [("→", {"size": 22, "bold": True, "color": C_NAVY})], first=True, align=PP_ALIGN.CENTER, space_after=0)

    add_box(slide, 0.55, 3.55, 12.23, 2.05, fill=C_SOFT_GREEN, border=C_BORDER_GREEN, rounded=True)
    t2 = add_textbox(slide, 0.72, 3.61, 8.0, 0.30, margin=(0, 0, 0, 0))
    add_para(t2, [("TẦNG HOÀN THIỆN — giảm thêm -0,95 điểm có ý nghĩa (9,92% → 8,97%; KTC95% [-1,54; -0,34])", {"font": FONT_HEAD, "size": 13.0, "bold": True, "color": C_GREEN})], first=True, space_after=0)

    fin_boxes = [
        (0.75, "B2a. 4 mô hình MLP (CPU)", "Ước lượng trống, gạch xóa,\nsố câu & độ dài → gợi ý trang động"),
        (4.65, "B2b. U-Net/MIL che gạch xóa", "Xóa trắng vùng gạch trên ảnh ô\nF1: 0,780 (v1) → 0,871 (v4 Ens)"),
        (8.65, "Bối cảnh đề (ctx_v2)", "Chủ đề môn, dạng câu & ký hiệu\nGiảm thêm -0,43 điểm test"),
    ]
    for bx, btitle, bbody in fin_boxes:
        add_box(slide, bx, 3.98, 3.45, 1.44, fill=C_WHITE, border=C_BORDER_GREEN, rounded=True)
        btf = add_textbox(slide, bx + 0.14, 4.06, 3.17, 1.28, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
        add_para(btf, [(btitle, {"font": FONT_HEAD, "size": 14.0, "bold": True, "color": C_GREEN})], first=True, align=PP_ALIGN.CENTER, space_after=4)
        add_para(btf, [(bbody, {"size": 12.0, "color": C_TEXT})], align=PP_ALIGN.CENTER, space_after=0, line_spacing=1.15)

    add_box(slide, 0.55, 5.78, 12.23, 0.98, fill=C_CARD, border=C_BORDER, rounded=True)
    ptf = add_textbox(slide, 0.75, 5.88, 11.83, 0.78, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        ptf,
        [
            ("Tiến hóa CER test (518 trang):  ", {"bold": True, "size": 13.5, "color": C_NAVY}),
            ("Baseline 14,63%  →  QLoRA+v7 9,92%  →  PP-Cơ sở 9,48%  →  PP-U1 9,40%  →  ", {"size": 13.5, "color": C_TEXT}),
            ("PP-Hoàn chỉnh 8,97%", {"bold": True, "size": 14.0, "color": C_GREEN}),
        ],
        first=True,
        align=PP_ALIGN.CENTER,
        space_after=4,
    )
    add_para(
        ptf,
        [("Lưu ý: B4 (Self-refine hỏi lại VLM) bị tắt có kiểm chứng vì làm hỏng 23/25 ô sửa lại (dev tăng 8,05% → 8,21%).", {"size": 12.0, "italic": True, "color": C_CRIMSON})],
        align=PP_ALIGN.CENTER,
        space_after=0,
    )
    add_notes(slide, "[1:00] Đây là kiến trúc tổng thể 5 bước. Chỉ bước 3 gọi VLM; các bước tiền xử lý, U-Net và hậu xử lý đều nhẹ và tách mô-đun rõ ràng.")


def build_s10_cell_split(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "2", "Bước dòng hiệu dụng và Tách ô theo đường kẻ (Bước 1)",
        "Tăng bước dòng hiệu dụng lên 1,75× bằng cách tách từng ô câu trả lời thay vì chỉ đọc ảnh toàn trang",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_box(slide, 0.55, 1.28, 5.70, 5.54, fill=C_CARD, border=C_BORDER, rounded=True)
    tf = add_textbox(slide, 0.80, 1.46, 5.20, 5.18, margin=(0, 0, 0, 0))
    add_para(tf, [("Vấn đề:", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_CRIMSON})], first=True, space_after=4)
    add_para(tf, [("• Nén ảnh toàn trang vào 1.120 token khiến bước dòng hiệu dụng chỉ còn 68,2 px (40,4% dòng < 64 px).", {"size": 14.0})], space_after=4)
    add_para(tf, [("⇒ Chữ Quốc ngữ mất dấu, công thức nhỏ bị đọc nhầm.", {"size": 14.0, "bold": True, "color": C_CRIMSON})], space_after=12)

    add_para(tf, [("Giải pháp (CPU · 0,6s/trang):", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_NAVY})], space_after=4)
    add_para(tf, [("• Chiếu hình chiếu phát hiện đường kẻ bảng, cắt từng ô bài làm và mở lề bắt chữ viết tràn khung.", {"size": 14.0})], space_after=4)
    add_para(tf, [("• Gửi VLM ảnh toàn trang + các ảnh ô cắt giữ nguyên trần 1.120 token/ảnh (chữ 'không': 2 tok → 18 tok).", {"size": 14.0})], space_after=12)

    add_para(tf, [("Kết quả đo được:", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_GREEN})], space_after=4)
    add_para(tf, [("• Bước dòng tăng 68,2 → 115–121 px; dòng < 64 px giảm từ 40,4% còn 13,4–16,2%.", {"size": 14.0})], space_after=4)
    add_para(tf, [("• Trang lệch cấu trúc ô giảm từ 168 → 17; CER test giảm -2,68 điểm (KTC95% [-3,62; -1,89]).", {"size": 14.0, "bold": True, "color": C_GREEN})], space_after=0)

    add_image_card(slide, 6.48, 1.28, 6.30, 2.74, FIG_DIR / "step_layout.jpg", "B1: Cứu trang hỏng khung & tách ô theo đường kẻ", fill=C_WHITE)
    add_image_card(slide, 6.48, 4.16, 6.30, 2.66, FIG_DIR / "s1_cells.png", "Kết quả tách 5 ô + mở lề bắt chữ tràn trên ảnh thực tế", fill=C_WHITE)
    add_notes(slide, "[0:50] Tách ô giúp mỗi ô có đủ ngân sách token thị giác, tăng bước dòng từ 68 px lên ~120 px và giảm ngay 2,68 điểm CER.")


def build_s11_unet_strike(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "2", "Phân đoạn và Che nét gạch xóa bằng U-Net/MIL (Bước 2b)",
        "Can thiệp trực tiếp lên ảnh ô bằng mạng phân đoạn U-Net ổn định hơn mọi câu lệnh hay khung vẽ gợi ý",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_box(slide, 0.55, 1.28, 5.75, 5.54, fill=C_CARD, border=C_BORDER, rounded=True)
    tf = add_textbox(slide, 0.78, 1.44, 5.30, 5.22, margin=(0, 0, 0, 0))
    add_para(tf, [("Vấn đề:", {"font": FONT_HEAD, "size": 16.0, "bold": True, "color": C_CRIMSON})], first=True, space_after=4)
    add_para(tf, [("• 21,9% ô có nét gạch xóa; Heil DenseNet121 (không train lại) nhầm dấu thanh & dấu +, = nên chỉ đạt F1 = 0,452.", {"size": 14.0})], space_after=4)
    add_para(tf, [("⇒ VLM sau QLoRA thường chép cả chữ bị gạch hoặc bỏ sót nếu chỉ nhắc bằng prompt.", {"size": 14.0, "bold": True, "color": C_CRIMSON})], space_after=12)

    add_para(tf, [("Giải pháp:", {"font": FONT_HEAD, "size": 16.0, "bold": True, "color": C_NAVY})], space_after=4)
    add_para(tf, [("• Huấn luyện U-Net/MIL (ResNet18 ở v1–v3; nâng cấp v4 RGB ConvNeXt-Tiny + ResNet34-ASPP) kèm mẫu âm gạch chân & phân số.", {"size": 14.0})], space_after=4)
    add_para(tf, [("• Xóa trắng trực tiếp vùng gạch trên ảnh ô (--erase-grow) trước khi đưa vào Gemma 4.", {"size": 14.0})], space_after=12)

    add_para(tf, [("Kết quả:", {"font": FONT_HEAD, "size": 16.0, "bold": True, "color": C_GREEN})], space_after=4)
    add_para(tf, [("• F1 phát hiện tăng 0,452 → 0,780 (test v1) và đạt 0,871 (dev v4 Ensemble).", {"size": 14.0, "bold": True, "color": C_GREEN})], space_after=4)
    add_para(tf, [("• Lỗi chép lại chữ đã gạch trên dev giảm từ 2,60 → 0,33 điểm CER (-87%).", {"size": 14.0})], space_after=0)

    add_image_card(slide, 6.50, 1.28, 6.28, 3.05, FIG_DIR / "s2_strike.png", "Minh họa U-Net khoanh chính xác nét gạch mà giữ nguyên chữ & công thức", fill=C_WHITE)
    add_styled_table(
        slide, 6.50, 4.48, 6.28, 2.34,
        ["Bộ phát hiện nét gạch", "Tập đo", "Precision", "Recall", "F1"],
        [
            ["Heil DenseNet121 (zero-shot)", "Test", "29,9%", "92,0%", "0,452"],
            ["ConvMLP bước 2 (CPU)", "Test", "38,7%", "81,0%", "0,524"],
            ["U-Net v1 (ResNet18 + MIL)", "Test", "—", "—", "0,780"],
            ["U-Net v4 Ensemble (mới)", "Dev", "82,8%", "91,9%", "0,871"],
        ],
        [2.68, 0.80, 0.95, 0.90, 0.95],
        font_size=11.5,
        highlight_rows={3},
        right_align_cols={1, 2, 3, 4},
    )
    add_notes(slide, "[0:50] Che trực tiếp vùng gạch trên ảnh ô bằng U-Net tốt hơn nhiều so với nhắc VLM bằng câu lệnh, nâng F1 lên 0,780 trên test và 0,871 với v4 Ensemble.")


def build_s12_qlora_ctx_norm(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "2", "Tinh chỉnh QLoRA, Bối cảnh đề và Chuẩn hóa đầu ra",
        "Ba can thiệp phía mô hình ngôn ngữ giúp chép nguyên văn chính xác và thống nhất cấu trúc công thức",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    cols = [
        (
            "1. QLoRA ngôn ngữ (Bước 3)",
            C_CARD, C_BORDER, C_NAVY,
            [
                ("Cấu hình: ", "Gemma 4 31B NF4, LoRA r=16, α=32, train 2 epoch trên 1.524 trang train."),
                ("Kỷ luật: ", "Chỉ tinh chỉnh nhánh ngôn ngữ — thử thêm LoRA thị giác (E17) làm CER tăng +0,37 điểm ⇒ loại bỏ."),
                ("⇒ Tác dụng: ", "CER test 404 trang giảm 12,50% → 10,53% (KTC95% [-2,81; -1,04]); CDM 69,6 → 76,7."),
            ],
        ),
        (
            "2. Bối cảnh đề bài (ctx_v2)",
            C_CARD, C_BORDER, C_NAVY,
            [
                ("Nội dung: ", "Cung cấp chủ đề môn học, dạng câu hỏi & bảng ký hiệu hay gặp (đpcm, ĐKXĐ, ma trận…)."),
                ("Kỷ luật khoa học: ", "Do bối cảnh dev/test dựng lại từ bài làm, luôn báo song song PP-U1 (9,40%, không đề) & PP-Hoàn chỉnh (8,97%)."),
                ("⇒ Tác dụng: ", "Giảm thêm -0,43 điểm CER test; đặc biệt giữ ổn định ký hiệu chuyên ngành."),
            ],
        ),
        (
            "3. Chuẩn hóa luật (Bước 5)",
            C_HIGHLIGHT, C_BORDER, C_GREEN,
            [
                ("Quy tắc tất định: ", "Chuẩn hóa \\frac, \\leq, mũ/chỉ số x^{2}, tách chữ Việt có dấu ra khỏi $...$, chặn vòng lặp."),
                ("An toàn: ", "Không bịa chữ mới — hoàn toàn giữ nguyên CER chuẩn hóa (0,00 điểm sai lệch)."),
                ("⇒ Tác dụng: ", "Nâng điểm cấu trúc công thức toán CDM từ 77,8 → 82,9 (+5,1 điểm)."),
            ],
        ),
    ]
    cw, gap = 3.88, 0.30
    for idx, (hdr, bg, bd, hcol, items) in enumerate(cols):
        cx = 0.55 + idx * (cw + gap)
        add_box(slide, cx, 1.30, cw, 5.50, fill=bg, border=bd, rounded=True)
        tf = add_textbox(slide, cx + 0.22, 1.48, cw - 0.44, 5.14, margin=(0, 0, 0, 0))
        add_para(tf, [(hdr, {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": hcol})], first=True, space_after=12)
        for lead, txt in items:
            is_res = lead.startswith("⇒")
            add_para(
                tf,
                [
                    (lead, {"bold": True, "size": 14.0, "color": hcol if is_res else C_NAVY}),
                    (txt, {"bold": is_res, "size": 14.0, "color": hcol if is_res else C_TEXT}),
                ],
                space_after=12,
                line_spacing=1.20,
            )
    add_notes(slide, "[0:50] QLoRA ngôn ngữ giảm gần 2 điểm CER, bối cảnh đề giảm thêm 0,43 điểm, và chuẩn hóa luật nâng điểm cấu trúc công thức CDM lên 82,9.")


def build_s14_metrics(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "3", "Thiết lập thực nghiệm và Bộ độ đo đánh giá",
        "Đo cả độ chính xác mặt chữ, tỉ trọng lỗi dấu thanh, cấu trúc công thức và tính tái lập hạ tầng",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    cards = [
        (0.55, 1.30, "CER chuẩn hóa & WER (độ đo chính)", C_HIGHLIGHT,
         "• Tính khoảng cách chỉnh sửa mức ký tự (CER) & mức từ (WER) sau chuẩn hóa định dạng cố định.\n• Mọi cải thiện đều kiểm định Bootstrap 10.000 lần (KTC 95%) và chia chặt theo lớp (0 trùng người viết)."),
        (6.78, 1.30, "DES — Tỉ trọng lỗi dấu thanh tiếng Việt", C_CARD,
         "• Công thức: DES = (CER − CER_không_dấu) / CER.\n• Tách rõ bao nhiêu phần trăm tổng lỗi do nhầm dấu thanh (sắc, huyền, hỏi, ngã, nặng) so với sai mặt chữ."),
        (0.55, 4.15, "CDM — Độ khớp cấu trúc công thức toán", C_CARD,
         "• Đánh giá tương đương hiển thị ký hiệu LaTeX cho ô công thức.\n• Tránh phạt oan các cách viết tương đương nhau (ví dụ: 1/2 với \\frac{1}{2}, x\\leq 0 với x ≤ 0)."),
        (6.78, 4.15, "Hạ tầng đánh giá tái lập dưới hạn mức API (RQ5)", C_CARD,
         "• 5 cơ chế: định tuyến cửa sổ trượt, ghi JSONL nối tiếp, tách lỗi HTTP 429/5xx, đo trên tập giao I_common, khóa manifest SHA-256.\n• Ngăn hoàn toàn hiện tượng đảo thứ hạng giả do lỗi mạng/API."),
    ]
    for cx, cy, title, bg, body in cards:
        add_box(slide, cx, cy, 6.00, 2.62, fill=bg, border=C_BORDER, rounded=True)
        tf = add_textbox(slide, cx + 0.24, cy + 0.18, 5.52, 2.28, margin=(0, 0, 0, 0))
        add_para(tf, [(title, {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_NAVY})], first=True, space_after=8)
        for idx, line in enumerate(body.splitlines()):
            add_para(tf, [(line, {"size": 14.0, "color": C_TEXT})], space_after=6 if idx == 0 else 0, line_spacing=1.20)
    add_notes(slide, "[0:40] Bộ độ đo tách bạch lỗi mặt chữ (CER), lỗi dấu (DES), cấu trúc toán (CDM) và dùng Bootstrap 10.000 lần để kiểm định ý nghĩa thống kê.")


def build_s15_phase1_results(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "3", "Kết quả GĐ1: Chẩn đoán trên Viet-Handwriting (RQ1–RQ5)",
        "Câu lệnh theo thể loại đưa CER xuống 19,93–23,78%; lỗi dấu chỉ 6,9–15,0%; số dòng & độ nét chi phối mạnh",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    cd = CategoryChartData()
    cd.categories = ["Gemini 3.1\nFlash-Lite", "Gemini 3.5\nFlash-Lite", "Gemma 4\n31B"]
    cd.add_series("Câu lệnh chung (143 ảnh val)", (33.54, 34.81, 37.25))
    cd.add_series("8 câu lệnh theo thể loại (3.048 ảnh)", (19.93, 21.18, 23.78))
    cf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.28), Inches(6.25), Inches(3.25), cd)
    ch = cf.chart
    style_chart_frame(ch, "CER (%) theo câu lệnh — GĐ1 Zero-shot", show_legend=True, font_size=11.0)
    ch.series[0].format.fill.solid()
    ch.series[0].format.fill.fore_color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    ch.series[1].format.fill.solid()
    ch.series[1].format.fill.fore_color.rgb = C_NAVY
    for ser in ch.series:
        ser.has_data_labels = True
        ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        ser.data_labels.number_format = "0.00"
        ser.data_labels.font.name = FONT_BODY
        ser.data_labels.font.size = Pt(10.5)
        ser.data_labels.font.bold = True
    ch.value_axis.minimum_scale = 0.0
    ch.value_axis.maximum_scale = 42.0
    ch.value_axis.major_unit = 7.0

    add_styled_table(
        slide, 0.55, 4.65, 6.25, 2.15,
        ["Mô hình (E2 · 3.048 ảnh)", "CER", "WER", "p50 (s)", "$/1k", "Hỏng nặng"],
        [
            ["Gemini 3.1 Flash-Lite", "19,93%", "26,49%", "4,53", "0,25", "3,1%"],
            ["Gemini 3.5 Flash-Lite", "21,18%", "27,30%", "2,60", "0,21", "6,6%"],
            ["Gemma 4 31B", "23,78%", "31,15%", "96,68", "2,93", "5,0%"],
        ],
        [2.25, 0.80, 0.80, 0.78, 0.68, 0.94],
        font_size=11.0,
        highlight_rows={0},
        right_align_cols={1, 2, 3, 4, 5},
    )

    add_box(slide, 7.05, 1.28, 5.73, 5.52, fill=C_CARD, border=C_BORDER, rounded=True)
    tf = add_textbox(slide, 7.28, 1.44, 5.28, 5.20, margin=(0, 0, 0, 0))
    add_para(tf, [("Bốn phát hiện chẩn đoán cốt lõi", {"font": FONT_HEAD, "size": 17.5, "bold": True, "color": C_NAVY})], first=True, space_after=10)
    findings = [
        ("RQ1 (Câu lệnh theo thể loại): ", "Giảm CER từ 33,5–37,3% xuống 19,93–23,78% (VLM đọc đúng ~76–80% ký tự zero-shot).", C_NAVY),
        ("RQ2 (Tỉ trọng lỗi dấu DES): ", "Chỉ chiếm 6,9–15,0%; 85–93% lỗi là đọc nhầm nét chữ/thêm bớt ⇒ sửa dấu hậu kỳ riêng không đủ.", C_NAVY),
        ("RQ3 (Chiến lược đưa ảnh): ", "Ghép đa tỉ lệ giảm lỗi ở 2/3 mô hình (chi phí 6–7×); cắt dòng tăng chi phí 2,4× nhưng không giảm lỗi.", C_CRIMSON),
        ("RQ4 (Độ nét & mật độ dòng): ", "Trang >30 dòng tăng CER 1,98–2,24×; ảnh mờ tăng CER 1,32–1,49× ở cả 3 mô hình.", C_GREEN),
    ]
    for lead, body, col in findings:
        add_para(tf, [(lead, {"bold": True, "size": 14.0, "color": col}), (body, {"size": 14.0, "color": C_TEXT})], space_after=11, line_spacing=1.18)
    add_notes(slide, "[0:55] GĐ1 chỉ ra 4 quy luật quan trọng: lỗi dấu không phải nguyên nhân chính, cắt dòng không hiệu quả, còn số dòng vượt 30 làm lỗi tăng gấp đôi.")


def build_s16_phase2_main(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "3", "Kết quả chính GĐ2: Bóc tách đóng góp trên 518 trang test",
        "Giảm 38,7% CER (14,63% → 8,97%); tầng lõi đóng góp 32,2% và tầng hoàn thiện giảm thêm có ý nghĩa -0,95 điểm",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    cd = CategoryChartData()
    cd.categories = ["Baseline\ngốc", "QLoRA\n+ v7", "PP-Cơ sở\n(E16)", "PP-U1\n(E19)", "PP-Hoàn chỉnh\n(E24)"]
    cd.add_series("Test CER (%)", (14.63, 9.92, 9.48, 9.40, 8.97))
    cf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.55), Inches(1.28), Inches(5.65), Inches(5.52), cd)
    ch = cf.chart
    style_chart_frame(ch, "CER chuẩn hóa (%) trên 518 trang test", show_legend=False, font_size=11.0)
    bar_colors = [
        RGBColor(0x94, 0xA3, 0xB8),
        RGBColor(0x64, 0x74, 0x8B),
        RGBColor(0x3B, 0x82, 0xF6),
        RGBColor(0x1D, 0x4E, 0xD8),
        C_GREEN,
    ]
    ser = ch.series[0]
    ser.has_data_labels = True
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ser.data_labels.number_format = "0.00"
    ser.data_labels.font.name = FONT_BODY
    ser.data_labels.font.size = Pt(11.5)
    ser.data_labels.font.bold = True
    for idx, col in enumerate(bar_colors):
        pt = ser.points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    ch.value_axis.minimum_scale = 0.0
    ch.value_axis.maximum_scale = 18.0
    ch.value_axis.major_unit = 3.0

    add_styled_table(
        slide, 6.42, 1.28, 6.36, 3.40,
        ["Mốc cấu hình", "Test CER", "Δ so mốc trước", "Giảm tích lũy"],
        [
            ["Baseline (Gemma 4 gốc)", "14,63%", "—", "—"],
            ["+ Bước 5 chuẩn hóa", "14,63%", "+0,00 [-0,01; +0,02]", "0,0% (CDM ↑)"],
            ["QLoRA + v7 (Tầng lõi)", "9,92%", "-4,71 [-5,54; -3,90]", "32,2%"],
            ["PP-Cơ sở (E16)", "9,48%", "-0,44 [-0,96; +0,04]", "35,2%"],
            ["PP-U1 (E19, không đề)", "9,40%", "-0,08 [-0,45; +0,27]", "35,7%"],
            ["PP-Hoàn chỉnh (E24)", "8,97%", "-0,43 [-0,92; +0,09]", "38,7%"],
        ],
        [2.26, 0.95, 1.95, 1.20],
        font_size=11.5,
        highlight_rows={5},
        right_align_cols={1, 2, 3},
    )

    add_box(slide, 6.42, 4.86, 6.36, 1.94, fill=C_SOFT_GREEN, border=C_BORDER_GREEN, rounded=True)
    tf = add_textbox(slide, 6.64, 4.98, 5.92, 1.70, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf, [("Kiểm định ý nghĩa & chất lượng thực tế (518 trang test):", {"font": FONT_HEAD, "size": 15.0, "bold": True, "color": C_GREEN})], first=True, space_after=6)
    add_para(tf, [("• Tầng hoàn thiện giảm tiếp -0,95 điểm so với QLoRA+v7 (KTC95% [-1,54; -0,34]).", {"size": 13.8})], space_after=4)
    add_para(tf, [("• WER giảm 29,62% → 18,99%; tỉ lệ trang dưới 5% CER tăng gấp đôi (33,0% → 66,7%).", {"size": 13.8, "bold": True, "color": C_NAVY})], space_after=0)
    add_notes(slide, "[0:55] Trên 518 trang test độc lập, CER giảm từ 14,63% xuống 8,97% (giảm 38,7%). Cả hai tầng đều đóng góp có ý nghĩa thống kê qua bootstrap 10.000 lần.")


def build_s17_benchmark10(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "3", "Đối chiếu 10 mô hình VLM thương mại và OCR mã nguồn mở",
        "Gemma 4 31B dẫn đầu ở cả hai mốc (8,97% / 9,40%); độ phân giải ảnh là nút thắt kiến trúc quyết định",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    cd = CategoryChartData()
    cd.categories = [
        "LightOnOCR-3 (HR 2.352px)",
        "Qwen3-VL-8B (LoRA+E24)",
        "Gemini 3.5 (PP-U1)",
        "OCRia-1 4B (LoRA+E24)",
        "Gemini 3.1 (PP-U1)",
        "Gemma 4 31B (PP-U1)",
        "Gemma 4 31B (Hoàn chỉnh)",
    ]
    cd.add_series("Test CER (%)", (14.19, 12.07, 11.75, 11.20, 10.76, 9.40, 8.97))
    cf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.55), Inches(1.28), Inches(5.65), Inches(5.52), cd)
    ch = cf.chart
    style_chart_frame(ch, "Test CER (%) — 518 trang (thấp hơn là tốt hơn)", show_legend=False, font_size=10.5)
    ser = ch.series[0]
    ser.has_data_labels = True
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ser.data_labels.number_format = "0.00"
    ser.data_labels.font.name = FONT_BODY
    ser.data_labels.font.size = Pt(10.5)
    ser.data_labels.font.bold = True
    for i in range(7):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = C_GREEN if i == 6 else (C_NAVY if i == 5 else RGBColor(0x64, 0x74, 0x8B))
    ch.value_axis.minimum_scale = 0.0
    ch.value_axis.maximum_scale = 16.0
    ch.value_axis.major_unit = 4.0

    add_styled_table(
        slide, 6.38, 1.28, 6.40, 3.85,
        ["Mô hình", "Cấu hình", "Dev", "Test", "WER", "Toán"],
        [
            ["Gemma 4 31B", "PP-Hoàn chỉnh (E24)", "5,63", "8,97", "18,99", "29,67"],
            ["Gemma 4 31B", "PP-U1 (không đề)", "7,23", "9,40", "21,22", "29,35"],
            ["Gemini 3.1 FL", "Qua PP-U1 (API)", "9,02", "10,76", "21,88", "39,73"],
            ["OCRia-1 (4B)", "LoRA ô + E24", "6,63", "11,20", "21,56", "30,16"],
            ["Gemini 3.5 FL", "Qua PP-U1 (API)", "9,29", "11,75", "23,72", "45,97"],
            ["Qwen3-VL-8B", "LoRA ô + E24", "6,39", "12,07", "22,18", "35,14*"],
            ["LightOnOCR-3 1B", "LoRA-HR (2.352 px)", "8,77", "14,19", "26,31", "—"],
        ],
        [1.55, 1.75, 0.72, 0.72, 0.80, 0.86],
        font_size=11.0,
        highlight_rows={0, 1},
        right_align_cols={2, 3, 4, 5},
    )

    add_box(slide, 6.38, 5.28, 6.40, 1.52, fill=C_CARD, border=C_BORDER, rounded=True)
    tf = add_textbox(slide, 6.58, 5.38, 6.00, 1.32, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
    add_para(tf, [("• Vượt API thương mại: ", {"bold": True, "size": 13.5, "color": C_NAVY}), ("Gemma 4 31B vượt Gemini 3.1 (+1,36 điểm, có ý nghĩa thống kê) và mạnh hơn rõ ở công thức toán (29,4% vs 39,7%).", {"size": 13.5})], first=True, space_after=5)
    add_para(tf, [("• Nút thắt độ phân giải: ", {"bold": True, "size": 13.5, "color": C_GREEN}), ("LightOnOCR giảm 71,7% lỗi (50,22% → 14,19%) khi nâng trần 2.352 px; OCRia-1 4B (11,20%) tối ưu cho GPU 16 GB.", {"size": 13.5})], space_after=0)
    add_notes(slide, "[0:55] Trên 10 mô hình (kể cả 2 mô hình thăm dò Gemma 4 26B-A4B và Qwen3.5-0.8B), Gemma 4 31B đứng đầu tuyệt đối, còn OCRia-1 4B là lựa chọn gọn nhẹ nhất.")


def build_s18_errors_negative(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "3", "Phân tích 8 nhóm lỗi (E22) và Bài học từ thử nghiệm âm tính",
        "96,8% ô lỗi thuộc chính VLM đọc sai; 73% lỗi tập trung ở 21% trang nặng công thức toán",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_image_card(slide, 0.55, 1.28, 6.75, 5.52, FIG_DIR / "r_errtype.png", "Tỉ trọng 8 nhóm lỗi trên 518 trang test (11.334–16.798 ký tự lỗi)", fill=C_WHITE)

    add_box(slide, 7.52, 1.28, 5.26, 2.35, fill=C_CARD, border=C_BORDER, rounded=True)
    tf1 = add_textbox(slide, 7.72, 1.40, 4.86, 2.12, margin=(0, 0, 0, 0))
    add_para(tf1, [("Truy vết 2.295 ô test:", {"font": FONT_HEAD, "size": 16.0, "bold": True, "color": C_NAVY})], first=True, space_after=6)
    add_para(tf1, [("• 96,8% ô lỗi (313/333) do chính VLM đọc sai (toán 133, chữ 130, gạch/khác 50); chỉ 20 ô do xử lý ảnh.", {"size": 13.5})], space_after=5)
    add_para(tf1, [("• 16,9–21,1% ký tự lỗi thực chất chỉ khác cách viết LaTeX tương đương.", {"size": 13.5})], space_after=5)
    add_para(tf1, [("• ~73% tổng ký tự lỗi dồn vào 21% số trang nặng công thức.", {"size": 13.5, "bold": True, "color": C_NAVY})], space_after=0)

    add_box(slide, 7.52, 3.78, 5.26, 3.02, fill=C_SOFT_RED, border=C_BORDER_RED, rounded=True)
    tf2 = add_textbox(slide, 7.72, 3.92, 4.86, 2.74, margin=(0, 0, 0, 0))
    add_para(tf2, [("Thử nghiệm âm tính đã loại bỏ có kiểm chứng:", {"font": FONT_HEAD, "size": 15.5, "bold": True, "color": C_CRIMSON})], first=True, space_after=8)
    add_para(tf2, [("• B4 Self-refine (hỏi lại ô nghi ngờ): Hỏng 23/25 ô sửa lại (dev 8,05% → 8,21%) ⇒ Tắt.", {"size": 13.5})], space_after=6)
    add_para(tf2, [("• LoRA thị giác (E17): Tăng CER +0,37 điểm so với chỉ train nhánh ngôn ngữ ⇒ Loại.", {"size": 13.5})], space_after=6)
    add_para(tf2, [("• Che gạch trên ảnh toàn trang (E20): Mất ngữ cảnh chữ lân cận ⇒ Chỉ che trên ảnh ô.", {"size": 13.5})], space_after=0)
    add_notes(slide, "[0:45] Truy vết từng ô cho thấy nút thắt còn lại nằm ở công thức toán dày đặc. Đồng thời, các quyết định tắt B4 hay bỏ LoRA thị giác đều có kiểm chứng số liệu.")


def build_s19_extensions(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "3", "Mở rộng sau phản biện: U-Net v4 Ensemble & AI Judge Jev 2B",
        "Thực nghiệm bổ sung trên GPU G4 96 GB: lập kỷ lục mới về tách gạch, CER dev/test và chấm tin cậy tự động",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    add_box(slide, 0.55, 1.28, 5.95, 5.52, fill=C_SOFT_GREEN, border=C_BORDER_GREEN, rounded=True)
    tf1 = add_textbox(slide, 0.78, 1.44, 5.50, 5.20, margin=(0, 0, 0, 0))
    add_para(tf1, [("1. U-Net v4 Ensemble & Quy trình v9-ctx", {"font": FONT_HEAD, "size": 17.5, "bold": True, "color": C_GREEN})], first=True, space_after=8)
    add_para(tf1, [("• Kiến trúc mới: ConvNeXt-Tiny (F1=0,857) + ResNet34-ASPP (F1=0,836) RGB + BF16 + đồng bộ buffer BatchNorm cho EMA.", {"size": 14.0})], space_after=6)
    add_para(tf1, [("⇒ U-Net v4 Ensemble đạt F1 = 0,871 · AP = 0,930 (vượt U-Net v3 0,786 tới +8,5 điểm F1 & +14,9 điểm Precision).", {"size": 14.0, "bold": True, "color": C_GREEN})], space_after=10)
    add_para(tf1, [("• Ghép vào Gemma 4 (v9-ctx + --erase-grow):", {"size": 14.5, "bold": True, "color": C_NAVY})], space_after=4)
    add_para(tf1, [("   – Dev (132 trang): 5,63% → 5,45% (cer_ext = 5,08%).", {"size": 14.0, "bold": True})], space_after=4)
    add_para(tf1, [("   – Test run1453 (so cùng 405 trang): 9,65% → 9,19% (-0,46%).", {"size": 14.0, "bold": True})], space_after=4)
    add_para(tf1, [("   – 2 đề nặng ma trận: 14,42% → 13,46% (-0,96 điểm!).", {"size": 14.0, "bold": True, "color": C_NAVY})], space_after=0)

    add_box(slide, 6.78, 1.28, 6.00, 5.52, fill=C_HIGHLIGHT, border=C_BORDER, rounded=True)
    tf2 = add_textbox(slide, 7.00, 1.44, 5.56, 5.20, margin=(0, 0, 0, 0))
    add_para(tf2, [("2. AI Judge Jev 2B LoRA & Đối chứng âm", {"font": FONT_HEAD, "size": 17.5, "bold": True, "color": C_NAVY})], first=True, space_after=8)
    add_para(tf2, [("• MiniCPM-OCR-Jev (2B): Tự chấm độ tin cậy từng ô không cần nhãn gốc để ưu tiên hậu kiểm (review queue).", {"size": 14.0})], space_after=6)
    add_para(tf2, [("• Sau fine-tune LoRA (3.546 ô dev, epoch 2):", {"size": 14.0, "bold": True, "color": C_NAVY})], space_after=4)
    add_para(tf2, [("   – AUROC tổng: 0,496 → 0,893  |  Toán: 0,716 → 0,785.", {"size": 14.0})], space_after=4)
    add_para(tf2, [("   – AUROC chữ Việt viết tay: 0,467 → 0,906 (+43,9 điểm!).", {"size": 14.0, "bold": True, "color": C_GREEN})], space_after=4)
    add_para(tf2, [("   – Phân tách điểm rõ: ô đúng TB 0,816 vs ô sai 0,318.", {"size": 14.0})], space_after=10)
    add_para(tf2, [("• Đối chứng âm có kiểm chứng (trên dev):", {"size": 14.0, "bold": True, "color": C_CRIMSON})], space_after=4)
    add_para(tf2, [("   – DPO (5,64%) và che mềm + zoom (7,06–7,21%) đều chưa vượt SFT + --erase-grow (5,45%).", {"size": 13.8, "color": C_TEXT})], space_after=0)
    add_notes(slide, "[0:55] Hai nâng cấp bổ sung trên G4 rất thành công: U-Net v4 Ensemble đạt F1 0,871 giúp giảm gần 1 điểm ở đề ma trận, còn Jev 2B LoRA đạt AUROC 0,906 để định tuyến hậu kiểm.")


def build_s21_conclusion(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "4", "Kết luận, Hạn chế và Hướng phát triển",
        "Hoàn thành trọn vẹn RQ1–RQ7, đánh giá trung thực giới hạn hiện tại và lộ trình mở rộng",
        f"{len(prs.slides)} / {TOTAL_MAIN}",
    )
    stats = [
        ("8,97%", "Test CER 518 trang\n(giảm 38,7% vs Baseline)", C_GREEN),
        ("0,871", "F1 U-Net v4 Ensemble\n(AP 0,930 trên dev)", C_NAVY),
        ("0,906", "AUROC Jev 2B LoRA\n(chữ Việt viết tay)", C_NAVY),
        ("10", "Mô hình VLM/OCR\n& 302 test tự động", C_NAVY_MUTED),
    ]
    sw, gap = 2.86, 0.26
    for idx, (num, lbl, col) in enumerate(stats):
        sx = 0.55 + idx * (sw + gap)
        add_box(slide, sx, 1.25, sw, 1.30, fill=C_CARD, border=C_BORDER, rounded=True)
        stf = add_textbox(slide, sx + 0.12, 1.32, sw - 0.24, 1.16, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
        add_para(stf, [(num, {"font": FONT_HEAD, "size": 28, "bold": True, "color": col})], first=True, align=PP_ALIGN.CENTER, space_after=2)
        add_para(stf, [(lbl, {"size": 11.5, "color": C_MUTED})], align=PP_ALIGN.CENTER, space_after=0, line_spacing=1.12)

    add_box(slide, 0.55, 2.75, 5.95, 4.05, fill=C_HIGHLIGHT, border=C_BORDER, rounded=True)
    tf1 = add_textbox(slide, 0.78, 2.90, 5.50, 3.75, margin=(0, 0, 0, 0))
    add_para(tf1, [("Kết luận chính", {"font": FONT_HEAD, "size": 17.0, "bold": True, "color": C_NAVY})], first=True, space_after=8)
    add_para(tf1, [("• Trả lời đầy đủ RQ1–RQ7 (4 giả thuyết chấp nhận, 2 ủng hộ một phần).", {"size": 14.0})], space_after=6)
    add_para(tf1, [("• Giải pháp lai hai tầng trên Gemma 4 31B đạt CER thấp nhất (8,97% / 9,40%), vượt Gemini Flash-Lite và các mô hình OCR mở.", {"size": 14.0})], space_after=6)
    add_para(tf1, [("• Nguyên lý thiết kế: Can thiệp ảnh đầu vào ổn định hơn câu lệnh sau tinh chỉnh.", {"size": 14.0})], space_after=6)
    add_para(tf1, [("• Mở rộng U-Net v4 & Jev 2B tiếp tục cải thiện đề ma trận và sẵn sàng định tuyến hậu kiểm thực tế.", {"size": 14.0, "bold": True, "color": C_GREEN})], space_after=0)

    add_box(slide, 6.75, 2.75, 6.03, 4.05, fill=C_CARD, border=C_BORDER, rounded=True)
    tf2 = add_textbox(slide, 6.98, 2.90, 5.58, 3.75, margin=(0, 0, 0, 0))
    add_para(tf2, [("Hạn chế trung thực & Hướng phát triển", {"font": FONT_HEAD, "size": 17.0, "bold": True, "color": C_NAVY})], first=True, space_after=8)
    add_para(tf2, [("• Hạn chế: ", {"bold": True, "size": 14.0, "color": C_CRIMSON}), ("Nhãn GT v3 chốt cuối bởi 1 người; bối cảnh đề E24 dựng từ LLM; tập test hiện chỉ có phiếu A; 73% lỗi ở 21% trang nặng toán.", {"size": 13.8})], space_after=10)
    add_para(tf2, [("• Hướng phát triển:", {"bold": True, "size": 14.0, "color": C_GREEN})], space_after=4)
    add_para(tf2, [("   – Đo đồng thuận liên người rà độc lập (~50 trang) & thử nghiệm với đề thi gốc giảng viên.", {"size": 13.8})], space_after=4)
    add_para(tf2, [("   – Chốt Best-of-N Jev trên đủ 518 trang test (sửa ánh xạ đường dẫn ảnh ô test).", {"size": 13.8})], space_after=4)
    add_para(tf2, [("   – Tích hợp bộ nhận dạng công thức chuyên biệt (CoMER / UniMERNet).", {"size": 13.8})], space_after=0)
    add_notes(slide, "[0:50] Tóm lại 4 con số chính, các đóng góp đã kiểm chứng và 4 hướng phát triển tiếp theo thẳng thắn theo góp ý phản biện.")


def build_s22_thanks(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, C_WHITE)
    add_logos_header(slide, x=0.65, y=0.45, h_logo=0.72)

    ttf = add_textbox(slide, 1.0, 2.65, 11.33, 1.0, margin=(0, 0, 0, 0))
    add_para(ttf, [("TRÂN TRỌNG CẢM ƠN QUÝ THẦY CÔ!", {"font": FONT_HEAD, "size": 40, "bold": True, "color": C_NAVY})], first=True, align=PP_ALIGN.CENTER, space_after=0)

    stf = add_textbox(slide, 1.4, 3.80, 10.53, 0.70, margin=(0, 0, 0, 0))
    add_para(stf, [("Em rất mong nhận được ý kiến nhận xét và câu hỏi góp ý từ Hội đồng.", {"size": 18, "color": C_MUTED})], first=True, align=PP_ALIGN.CENTER, space_after=0)

    add_box(slide, 2.25, 5.25, 8.83, 0.90, fill=C_CARD, border=C_BORDER, rounded=True)
    itf = add_textbox(slide, 2.45, 5.35, 8.43, 0.70, margin=(0, 0, 0, 0), anchor=MSO_ANCHOR.MIDDLE)
    add_para(
        itf,
        [("Lý Quốc An (22022660)  ·  GVHD: TS. Trần Quốc Long  ·  Viện Trí tuệ nhân tạo, ĐH Công nghệ — ĐHQGHN", {"size": 13.5, "bold": True, "color": C_NAVY})],
        first=True,
        align=PP_ALIGN.CENTER,
        space_after=0,
    )
    add_notes(slide, "[0:15] Em xin trân trọng cảm ơn Quý thầy cô đã lắng nghe và sẵn sàng trả lời các câu hỏi của Hội đồng.")


def build_s23_backup_leak(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "PL1", "Phụ lục Q&A: Kiểm soát rò rỉ môn học & Kiểm chứng mù nhãn",
        "Đảm bảo tổng quát hóa sang môn hoàn toàn chưa thấy trong tập train và tính khách quan của nhãn GT v3",
        "PL1",
    )
    add_styled_table(
        slide, 0.55, 1.32, 6.75, 3.00,
        ["Nhóm đề test", "Trang", "Base", "QLoRA+v7", "PP-U1", "Hoàn chỉnh"],
        [
            ["Môn chưa có trong train\n(lop05, lop19)", "153", "19,65%", "13,97%", "12,89%", "12,94% (-34,2%)"],
            ["Môn đã có trong train\n(7 đề còn lại)", "365", "12,40%", "8,12%", "7,86%", "7,21% (-41,9%)"],
            ["Toàn bộ tập test", "518", "14,63%", "9,92%", "9,40%", "8,97% (-38,7%)"],
        ],
        [2.20, 0.65, 0.85, 0.95, 0.85, 1.25],
        font_size=11.5,
        highlight_rows={2},
        right_align_cols={1, 2, 3, 4, 5},
    )

    add_box(slide, 0.55, 4.55, 6.75, 2.25, fill=C_CARD, border=C_BORDER, rounded=True)
    tf1 = add_textbox(slide, 0.78, 4.70, 6.30, 1.95, margin=(0, 0, 0, 0))
    add_para(tf1, [("Tổng quát hóa ngoài phân phối (OOD):", {"font": FONT_HEAD, "size": 15.5, "bold": True, "color": C_NAVY})], first=True, space_after=6)
    add_para(tf1, [("• Trên 153 trang môn hoàn toàn mới (chưa từng xuất hiện trong 1.524 trang train), CER vẫn giảm mạnh 34,2% (19,65% → 12,94%).", {"size": 13.8})], space_after=4)
    add_para(tf1, [("• Loại riêng 2 đề Tối ưu hóa của lop04 (124 trang): 394 trang test còn lại đạt CER 8,04%.", {"size": 13.8})], space_after=0)

    add_box(slide, 7.55, 1.32, 5.23, 5.48, fill=C_HIGHLIGHT, border=C_BORDER, rounded=True)
    tf2 = add_textbox(slide, 7.78, 1.48, 4.78, 5.16, margin=(0, 0, 0, 0))
    add_para(tf2, [("Kiểm chứng mù nhãn GT v3 (Claude Sonnet)", {"font": FONT_HEAD, "size": 16.5, "bold": True, "color": C_NAVY})], first=True, space_after=10)
    add_para(tf2, [("• Trong 2.174 trang đã rà trực tiếp trên ảnh gốc, tác giả tách riêng 5.455 đoạn chữ viết khó đọc/bất định để kiểm chứng mù độc lập.", {"size": 14.0})], space_after=8)
    add_para(tf2, [("• Trong 1.615 đoạn (29,6%) có phán quyết tin cậy cao: 88% nhãn GT v3 vốn đã đúng.", {"size": 14.0, "bold": True, "color": C_GREEN})], space_after=8)
    add_para(tf2, [("• Nếu sửa toàn bộ nhãn theo nhóm tin cậy cao này, CER test của PP-U1 hầu như bất biến: 9,40% → 9,39%.", {"size": 14.0})], space_after=8)
    add_para(tf2, [("⇒ Kết luận thực nghiệm không phụ thuộc vào các đoạn viết mơ hồ.", {"size": 14.0, "bold": True, "color": C_NAVY})], space_after=0)
    add_notes(slide, "Slide dự phòng cho câu hỏi về rò rỉ dữ liệu môn học và độ tin cậy của nhãn GT v3.")


def build_s24_backup_pareto(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "PL2", "Phụ lục Q&A: Tiến hóa 7 lớp test & Phương án triển khai Pareto",
        "Cải thiện đồng đều trên cả 7/7 lớp người viết mới và 4 cấu hình khuyến nghị theo ngân sách",
        "PL2",
    )
    add_image_card(slide, 0.55, 1.25, 12.23, 3.05, FIG_DIR / "chart_gemma_evolution_classes.png", "CER giảm đồng đều trên tất cả 7/7 lớp người viết độc lập trong tập test", fill=C_WHITE)

    add_styled_table(
        slide, 0.55, 4.46, 12.23, 2.34,
        ["Kịch bản triển khai", "Hệ thống khuyến nghị", "Test CER", "Tài nguyên / Độ trễ", "Ghi chú vận hành"],
        [
            ["Chính xác nhất (Nội bộ)", "Gemma 4 31B — PP-Hoàn chỉnh", "8,97% (ko đề 9,40%)", "GPU 40–80 GB", "Kèm đề thi gốc; hậu kiểm ô gạch/toán"],
            ["Ưu tiên tốc độ (API)", "Gemini 3.1 Flash-Lite + PP-U1", "10,76%", "Không cần GPU · p50 10,35s", "Phù hợp khi cho phép gọi cloud API"],
            ["Nội bộ GPU tầm trung", "OCRia-1 (4B) LoRA + E24", "11,20% (ko đề 11,73%)", "GPU 16 GB (~8× nhỏ hơn)", "Cài đặt gọn trong mạng nội bộ"],
            ["Văn bản tự do giá rẻ", "Gemini 3.1 + Prompt theo thể loại", "19,93% (GĐ1)", "$0,25 / 1.000 ảnh · p50 4,53s", "Giữ ảnh nét và ≤ 30 dòng/khung"],
        ],
        [2.35, 2.75, 2.15, 2.30, 2.68],
        font_size=11.0,
        highlight_rows={0},
        right_align_cols={2},
    )
    add_notes(slide, "Slide dự phòng cho câu hỏi về hiệu quả trên từng lớp test và chi phí triển khai thực tế.")


def build_s25_backup_ext(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide, "PL3", "Phụ lục Q&A: Chi tiết số liệu U-Net v4, AI Judge Jev & P5 v9-ctx",
        "Số liệu đầy đủ cho các thực nghiệm bổ sung trên GPU G4 96 GB",
        "PL3",
    )
    add_styled_table(
        slide, 0.55, 1.30, 6.00, 2.55,
        ["U-Net (591 ô dev)", "AP_o", "Precision", "Recall", "F1"],
        [
            ["U-Net v3 (ResNet18 cũ)", "0,9178", "67,9%", "93,4%", "0,786"],
            ["v4 ConvNeXt-Tiny (BF16+EMA)", "0,9131", "81,5%", "90,4%", "0,857"],
            ["v4 ResNet34-ASPP (BF16+EMA)", "0,9150", "81,2%", "86,0%", "0,836"],
            ["v4 Ensemble (ConvNeXt + R34)", "0,9304", "82,8%", "91,9%", "0,871"],
        ],
        [2.60, 0.85, 0.90, 0.85, 0.80],
        font_size=11.0,
        highlight_rows={3},
        right_align_cols={1, 2, 3, 4},
    )
    add_styled_table(
        slide, 0.55, 4.05, 6.00, 2.75,
        ["P5 v9-ctx (U-Net v4 Ens)", "Dev CER", "Dev ext", "Test (405 trang)", "2 đề ma trận"],
        [
            ["gemma_e24 (U-Net v2 cũ)", "5,63%", "—", "9,65%", "14,42%"],
            ["sft_ctx_grow (U-Net v4 mới)", "5,45%", "5,08%", "9,19% (-0,46%)", "13,46% (-0,96%)"],
            ["dpo_ctx_grow", "5,64%", "5,37%", "—", "—"],
            ["dpo_ctx_soft_zoom_len", "7,06%", "6,58%", "—", "—"],
            ["sft_ctx_soft_zoom_len", "7,21%", "6,74%", "—", "—"],
        ],
        [2.20, 0.82, 0.82, 1.12, 1.04],
        font_size=11.0,
        highlight_rows={1},
        right_align_cols={1, 2, 3, 4},
    )

    add_styled_table(
        slide, 6.78, 1.30, 6.00, 2.55,
        ["MiniCPM-OCR Jev 2B (dev)", "Số ô", "AUROC tổng", "Toán", "Chữ Việt"],
        [
            ["Zero-shot (trước fine-tune)", "2.955", "0,4958", "0,7158", "0,4667"],
            ["LoRA Epoch 1", "3.546", "0,8710", "0,7477", "0,8903"],
            ["LoRA Epoch 2 (Best — Drive)", "3.546", "0,8927", "0,7851", "0,9064"],
            ["LoRA Epoch 3", "3.546", "0,8914", "0,7844", "0,9039"],
        ],
        [2.45, 0.75, 1.00, 0.85, 0.95],
        font_size=11.0,
        highlight_rows={2},
        right_align_cols={1, 2, 3, 4},
    )
    add_box(slide, 6.78, 4.05, 6.00, 2.75, fill=C_CARD, border=C_BORDER, rounded=True)
    tf = add_textbox(slide, 7.00, 4.20, 5.56, 2.45, margin=(0, 0, 0, 0))
    add_para(tf, [("Ghi chú kỹ thuật & bước chốt tiếp theo:", {"font": FONT_HEAD, "size": 15.5, "bold": True, "color": C_NAVY})], first=True, space_after=8)
    add_para(tf, [("• Giải pháp vượt OOM Jev 2B: JEV_BS=8 + gradient checkpointing + tách backward BCE và ranking (đỉnh VRAM chỉ 18,8/95,6 GB).", {"size": 13.5})], space_after=6)
    add_para(tf, [("• Sửa xong lỗi EMA BatchNorm ở U-Net v4 (FP16 cũ thiếu copy buffer khiến R34 F1=0,000 → nay 0,836).", {"size": 13.5})], space_after=6)
    add_para(tf, [("• Việc còn lại: Chạy nốt 113 trang baigiai test (đủ 518 trang) & bổ sung fallback ảnh ô test cho Jev P6c (~10 phút trên G4).", {"size": 13.5, "bold": True, "color": C_NAVY})], space_after=0)
    add_notes(slide, "Slide dự phòng chi tiết toàn bộ số liệu U-Net v4, Jev 2B LoRA và DPO.")


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = "Bảo vệ Khóa luận tốt nghiệp - Lý Quốc An (22022660)"
    prs.core_properties.author = "Lý Quốc An"

    build_s01_title(prs)
    build_s02_toc(prs)
    add_section_divider(
        prs, "01", "Giới thiệu & Đặt vấn đề",
        "Đặt vấn đề, phát biểu bài toán, ba thách thức khoa học và các đóng góp chính",
        "[0:10] Chuyển sang Phần 1: Giới thiệu và Đặt vấn đề.",
    )
    build_s04_motivation(prs)
    build_s05_problem_formulation(prs)
    build_s06_challenges(prs)
    build_s07_rq_contrib(prs)

    add_section_divider(
        prs, "02", "Dữ liệu & Phương pháp",
        "Bộ dữ liệu 2.174 trang phiếu bài giải GT v3 và kiến trúc quy trình lai hai tầng năm bước",
        "[0:10] Chuyển sang Phần 2: Dữ liệu và Phương pháp đề xuất.",
    )
    build_s08_datasets(prs)
    build_s09_architecture(prs)
    build_s10_cell_split(prs)
    build_s11_unet_strike(prs)
    build_s12_qlora_ctx_norm(prs)

    add_section_divider(
        prs, "03", "Thực nghiệm & Kết quả",
        "Chẩn đoán GĐ1 (3.048 ảnh), bóc tách 518 trang test GĐ2, đối chiếu 10 mô hình & mở rộng v4/Jev",
        "[0:10] Chuyển sang Phần 3: Thực nghiệm và Kết quả.",
    )
    build_s14_metrics(prs)
    build_s15_phase1_results(prs)
    build_s16_phase2_main(prs)
    build_s17_benchmark10(prs)
    build_s18_errors_negative(prs)
    build_s19_extensions(prs)

    add_section_divider(
        prs, "04", "Kết luận & Hướng phát triển",
        "Tổng kết bảy câu hỏi nghiên cứu, hạn chế trung thực và lộ trình nâng cấp tiếp theo",
        "[0:10] Chuyển sang Phần 4: Kết luận và Hướng phát triển.",
    )
    build_s21_conclusion(prs)
    build_s22_thanks(prs)

    build_s23_backup_leak(prs)
    build_s24_backup_pareto(prs)
    build_s25_backup_ext(prs)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    print(f"Generated {OUT_PATH} ({len(prs.slides)} slides, {OUT_PATH.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
