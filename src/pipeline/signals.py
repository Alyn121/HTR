"""Tín hiệu thị giác cấp vùng (Blank / Crossout / Length / StrikeSeg) và Set-of-Mark 2D tổng quát."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.dl_models_v8 import (
    extract_dl_cell_features,
    extract_qbox_dl_features,
)
from src.pipeline.ir import Region, RegionType
from src.strike_localize import draw_strike_marks, erase_strikes, grow_boxes, localize_strikes

_SOM_COLORS: dict[RegionType, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    RegionType.EXAM_CELL: ((255, 244, 244), (195, 25, 25)),
    RegionType.FORM_FIELD: ((255, 244, 244), (195, 25, 25)),
    RegionType.MARGIN_NOTE: ((242, 245, 255), (25, 45, 195)),
    RegionType.TABLE: ((240, 252, 244), (20, 125, 55)),
    RegionType.FORMULA: ((240, 252, 244), (20, 125, 55)),
}
_DEFAULT_SOM_COLOR = ((245, 247, 250), (35, 45, 65))


def extract_region_signals(
    crop: Image.Image,
    *,
    dl_suite: tuple[Any, Any, Any, Any] | None = None,
    strike_seg: Any | None = None,
    strike_mode: str = "off",
    erase_grow: bool = False,
    check_qbox: bool = False,
) -> tuple[Image.Image, dict[str, Any]]:
    """Trích xuất đặc trưng hình thái/DL và xử lý nét gạch xóa nếu bật `strike_mode`."""
    feat65, info = extract_dl_cell_features(crop)
    signals: dict[str, Any] = dict(info)

    if dl_suite is not None:
        strike_mlp, blank_mlp, qbox_mlp, len_reg = dl_suite
        p_cross = float(strike_mlp.predict_proba(feat65[None])[0])
        p_blank = float(blank_mlp.predict_proba(feat65[None])[0])
        signals["crossout_prob"] = round(p_cross, 4)
        signals["blank_prob"] = round(p_blank, 4)
        if p_blank >= float(getattr(blank_mlp, "threshold", 0.65)):
            signals["blank_candidate"] = True
        expected_chars = float(
            len_reg.predict(
                np.asarray([info.get("ink_pixels", 0)], dtype=np.float32),
                np.asarray([info.get("ink_ratio", 0.0)], dtype=np.float32),
                np.asarray([p_cross], dtype=np.float32),
                np.asarray([info.get("strike_span_width_ratio", 0.0)], dtype=np.float32),
            )[0]
        )
        signals["expected_log_chars"] = round(expected_chars, 4)
        if check_qbox:
            qfeat = extract_qbox_dl_features(crop)
            signals["qbox_has_num_prob"] = round(float(qbox_mlp.predict_proba(qfeat[None])[0]), 4)

    processed = crop
    if strike_mode in ("mark", "erase", "del"):
        if strike_seg is not None:
            seg_score, boxes = strike_seg.cell(crop)
            signals["strike_seg_score"] = round(float(seg_score), 4)
        else:
            boxes = localize_strikes(crop)
        signals["strike_boxes"] = [b["bbox"] for b in boxes]
        if boxes:
            if strike_mode == "erase":
                erase_boxes = boxes
                if erase_grow:
                    hi_boxes = [b for b in boxes if b.get("mean", 1.0) >= 0.9]
                    if hi_boxes:
                        erase_boxes = grow_boxes(crop, hi_boxes)
                processed = erase_strikes(crop, erase_boxes)
            else:
                processed = draw_strike_marks(crop, boxes)

    return processed, signals


def render_som_2d(
    image: Image.Image,
    regions: Sequence[Region],
    *,
    draw_boxes: bool = False,
) -> Image.Image:
    """Vẽ nhãn neo Set-of-Mark `[#1]..[#K]` cho danh sách `Region` theo tọa độ 2D bất kỳ."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    w, h = out.size

    for idx, region in enumerate(regions, start=1):
        fill_rgb, border_rgb = _SOM_COLORS.get(region.region_type, _DEFAULT_SOM_COLOR)
        x0, y0, x1, y1 = region.bbox.clamp(w, h).as_tuple()
        if draw_boxes:
            draw.rectangle((x0, y0, max(x0 + 1, x1 - 1), max(y0 + 1, y1 - 1)), outline=border_rgb, width=2)

        tag = "[#M]" if region.region_type == RegionType.MARGIN_NOTE else f"[#{idx}]"
        tag_w = max(32, 7 * len(tag) + 8)
        tag_h = 15
        tx = max(1, min(x0 + 2, w - tag_w - 2))
        ty = max(1, min(y0 + 4, h - tag_h - 2))
        draw.rectangle((tx, ty, tx + tag_w, ty + tag_h), fill=fill_rgb, outline=border_rgb, width=1)
        draw.text((tx + 3, ty + 2), tag, fill=border_rgb, font=font)

    return out


def is_low_ink_crop(crop: Image.Image, min_pixels: int = 20) -> bool:
    """Kiểm tra nhanh vùng ảnh có gần như trống hoàn toàn không."""
    g = np.asarray(crop.convert("L"), dtype=np.float32)
    if g.size == 0:
        return True
    bg = float(np.percentile(g, 85))
    return int((g < min(230.0, bg - 28.0)).sum()) < min_pixels
