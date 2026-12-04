"""Set-of-Mark (SoM) Visual Anchor Overlay cho Pipeline v8 (Stage 1).

Vẽ các nhãn neo nhỏ `[#1]`, `[#2]`, ..., `[#K]` ở sát mép lề trắng bên trái ngoài khung bảng
(0% đè lên chữ viết của học sinh) để giúp VLM neo đúng thứ tự ô trả lời và không bỏ sót vùng lề dưới.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def render_som_margin_tags(
    image: Image.Image,
    boxes: list[tuple[int, int]],
    margin_bbox: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Trả về bản sao ảnh có đóng dấu `[#1]..[#K]` ở lề trái ngoài bảng (`x = 2..38`)."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()

    for idx, (y0, y1) in enumerate(boxes, start=1):
        yc = max(y0 + 8, min((y0 + y1) // 2 - 6, y1 - 14))
        label = f"[#{idx}]"
        draw.rectangle((1, yc - 2, 34, yc + 13), fill=(255, 245, 245), outline=(200, 30, 30), width=1)
        draw.text((3, yc), label, fill=(190, 0, 0), font=font)

    if margin_bbox is not None:
        _, my0, _, my1 = margin_bbox
        yc = max(my0 + 6, (my0 + my1) // 2 - 6)
        label = "[#M]"
        draw.rectangle((1, yc - 2, 34, yc + 13), fill=(245, 245, 255), outline=(30, 30, 200), width=1)
        draw.text((3, yc), label, fill=(0, 0, 190), font=font)

    return out

