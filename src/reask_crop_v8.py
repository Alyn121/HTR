"""Cổng kiểm toán cấp ô & Hỏi lại vùng phóng đại trên CÙNG MỘT VLM (Stage 3 Dynamic Hint & Stage 4 Crop Re-ask).

Hoàn toàn tuân thủ ràng buộc Single-VLM:
  - Không gọi mô hình LLM thứ 2.
  - Dùng đặc trưng hình thái học (Stage 2) để:
    (1) Bơm cảnh báo động vào Prompt Lượt 1 (chỉ đích danh ô có dấu hiệu gạch xóa / tràn lề dưới).
    (2) Kiểm toán đầu ra Lượt 1 của từng ô trong 2ms CPU: chỉ những ô bị gắn cờ nghi ngờ (~15-20% số ô)
        mới được cắt ảnh gốc phóng đại và ghép chung thành 1 dải Montage Strip để hỏi lại chính VLM đó ở Lượt 2.
    (3) Acceptance Gate tất định: chỉ nhận kết quả Lượt 2 nếu nó sửa được lỗi đã kích hoạt mà không làm hỏng LaTeX.
"""

from __future__ import annotations

import math
import re

from PIL import Image, ImageDraw, ImageFont

from src.math_canon import balanced
from src.pipeline_logger import Stage2FlagsTrace, Stage3Pass1Trace


def build_dynamic_page_hint(
    stage2_cells: list[Stage2FlagsTrace],
    has_margin_bottom_crop: bool = False,
    crossout_threshold: float = 0.53,
    strike_cells: list[int] | None = None,
    plain_cells: list[int] | None = None,
    strike_mode: str = "off",
    margin_extended_into: int | None = None,
    weak_strike_cells: list[int] | None = None,
    include_length_hints: bool = False,
) -> str:
    """Tạo câu nhắc nhở động gắn vào cuối user_prompt của Lượt 1 dựa trên tín hiệu ảnh Stage 2.

    strike_cells (chỉ số ô 0-based): ô có khung đỏ của bộ định vị gạch xóa (src/strike_localize), thay cho luật cũ
    "P >= ngưỡng HOẶC >= 3 thành phần bị cắt" (luật cũ báo 99% số ô). Chế độ "del" chia theo độ tin cậy: strike_cells =
    ConvMLP chắc (P >= ngưỡng cao), weak_strike_cells = có khung nhưng P thấp hơn; cả hai đều chỉ là gợi ý để mô hình
    tự kiểm tra lại trên ảnh. margin_extended_into: chỉ số ô (0-based) mà ảnh đã được KÉO DÀI xuống phủ chữ dưới đáy
    bảng; phần đó vẫn chép riêng theo quy ước chữ ngoài khung, không nối vào câu."""
    if strike_cells is not None:
        cross_indices = [i + 1 for i in strike_cells]
    else:
        cross_indices = [
            idx + 1
            for idx, s2 in enumerate(stage2_cells)
            if s2.crossout_prob >= crossout_threshold or s2.cc_strike_count >= 3
        ]
    blank_indices = [idx + 1 for idx, s2 in enumerate(stage2_cells) if s2.blank_candidate]

    hints: list[str] = []
    if cross_indices:
        idx_str = ", ".join(f"#{i}" for i in cross_indices)
        if strike_mode == "del":
            hints.append(
                f"- Trong ảnh ô trả lời thứ [{idx_str}], hệ thống khoanh KHUNG ĐỎ quanh các đoạn NHIỀU KHẢ NĂNG đã bị gạch "
                f"xóa (độ tin cậy cao). Nhìn lại từng khung: thấy nét gạch đè lên chữ thì chép đúng vị trí nhưng bọc trong "
                f"<del>...</del>, ví dụ `x = <del>5</del> 3`; nếu thực ra là gạch chân, gạch phân số, dấu = hay chữ bình "
                f"thường thì chép như thường. Khung đỏ là dấu do hệ thống vẽ, không phải nét bút.")
        elif strike_mode == "mark":
            hints.append(
                f"- Trong ảnh ô trả lời thứ [{idx_str}], các đoạn được khoanh KHUNG ĐỎ là chữ/công thức học sinh đã gạch "
                f"xóa: KHÔNG chép các đoạn đó, chỉ chép phần còn hiệu lực. Khung đỏ là dấu do hệ thống vẽ, không phải nét bút.")
        elif strike_mode == "erase":
            hints.append(
                f"- Trong ảnh ô trả lời thứ [{idx_str}], các đoạn đã bị gạch xóa được che bằng màu nền; ảnh toàn trang vẫn còn "
                f"nét gạch: KHÔNG chép phần đã gạch, chỉ chép phần còn hiệu lực.")
        else:
            hints.append(
                f"- Chú ý đặc biệt ở ô trả lời thứ [{idx_str}] (tính từ trên xuống): có dấu hiệu nét gạch xóa ngang/chéo "
                f"đè lên chữ. Bắt buộc bọc toàn bộ chữ/công thức bị gạch hủy trong <del>...</del>."
            )
    if weak_strike_cells:   # có khung đỏ nhưng ConvMLP chưa chắc: chỉ là nghi vấn
        hints.append(
            f"- Ảnh ô trả lời thứ [{', '.join(f'#{i + 1}' for i in weak_strike_cells)}] cũng có khung đỏ nhưng độ tin cậy "
            f"THẤP: chỉ bọc <del>...</del> khi nhìn rõ nét gạch hủy đè lên chữ trong khung; không rõ thì chép bình thường.")
    if plain_cells:   # ConvMLP báo có gạch nhưng không định vị được chỗ: nhắc chung, không khoanh
        idx_str = ", ".join(f"#{i + 1}" for i in plain_cells)
        hints.append(f"- Ô trả lời thứ [{idx_str}] có thể có chữ bị gạch xóa (không khoanh được vị trí): nhìn kỹ, đoạn nào "
                     f"có nét gạch hủy đè lên thì bọc trong <del>...</del>." if strike_mode == "del" else
                     f"- Ô trả lời thứ [{idx_str}] có thể có chữ bị gạch xóa: KHÔNG chép phần đã gạch.")
    if blank_indices:
        idx_str = ", ".join(f"#{i}" for i in blank_indices)
        hints.append(f"- Ô trả lời thứ [{idx_str}] gần như không có mực (nếu trống hoàn toàn chỉ ghi `[BLANK]`).")
    if has_margin_bottom_crop and margin_extended_into is not None:
        hints.append(
            f"- Ảnh ô trả lời thứ #{margin_extended_into + 1} đã được kéo dài xuống để thấy cả chữ viết dưới đáy khung "
            f"bảng. Phần nằm dưới đường kẻ đáy bảng là chữ NGOÀI khung: KHÔNG chép nối vào câu đó, mà ghi thành khối riêng "
            f"sau tất cả các khối, bắt đầu bằng `Câu <số>:` nếu người viết có ghi số câu, ngược lại `Câu ?:`.")
    elif has_margin_bottom_crop:
        hints.append(
            "- Ở lề dưới bên ngoài khung bảng có phần chữ viết tiếp: nếu có ghi rõ số câu hoặc mũi tên nối từ câu trên "
            "xuống, hãy ghép vào đúng `Câu N:` đó; nếu không rõ số câu thì ghi thành dòng `Câu ?:` ở cuối."
        )
    if include_length_hints:
        len_parts = [
            f"ô #{idx + 1} (~{int(round(math.expm1(s2.expected_log_chars)))} kt)"
            for idx, s2 in enumerate(stage2_cells)
            if math.expm1(max(0.0, s2.expected_log_chars)) >= 40.0
        ]
        if len_parts:
            hints.append(
                f"- Ước lượng độ dài theo mật độ mực: {', '.join(len_parts)}. "
                "Không lặp dòng và không bịa thêm ngoài nét viết thực tế."
            )
    if not hints:
        return ""
    return "\n[GỢI Ý KIỂM TRA NHANH TRÊN TRANG NÀY]:\n" + "\n".join(hints)


def check_latex_syntax(text: str) -> tuple[bool, bool]:
    """Trả về (latex_braces_balanced, dollar_balanced)."""
    single_dollars = text.replace("$$", "").count("$")
    dollar_ok = single_dollars % 2 == 0
    braces_ok = balanced(text)
    # Kiểm tra số lượng \begin{...} và \end{...}
    begins = re.findall(r"\\begin\{(\w+\*?)\}", text)
    ends = re.findall(r"\\end\{(\w+\*?)\}", text)
    env_ok = begins == ends
    return bool(braces_ok and env_ok), bool(dollar_ok)


def audit_cell_for_reask(
    stage2: Stage2FlagsTrace,
    stage3: Stage3Pass1Trace,
    crossout_reask_threshold: float = 0.55,
) -> tuple[bool, list[str]]:
    """Kiểm toán 1 ô sau Pass 1 để quyết định có cần đưa vào Montage Strip của Pass 2 hay không."""
    reasons: list[str] = []
    clean = (stage3.clean_body or "").strip()

    # 1. Cờ DEL_MISS: Ảnh có dấu hiệu gạch xóa rõ nhưng Pass 1 không xuất thẻ <del> nào và văn bản dài
    if (stage2.crossout_prob >= crossout_reask_threshold or stage2.cc_strike_count >= 4) and not stage3.deleted_spans:
        if len(clean) >= 15:
            reasons.append("DEL_MISS")

    # 2. Cờ INK_LEN_MISMATCH: Độ dài văn bản lệch xa lượng mực thực tế trong ô
    if stage3.length_flag == "ngan" and not stage2.blank_candidate and stage2.ink_pixels >= 180:
        reasons.append("INK_LEN_SHORT")
    elif stage3.length_flag == "dai" and len(clean) >= 40:
        reasons.append("INK_LEN_LONG")

    # 3. Cờ BLANK_CONFLICT: Ô gần như không có mực nhưng VLM bịa ra chuỗi dài
    if stage2.blank_candidate and len(clean) >= 12:
        reasons.append("BLANK_HALLUCINATION_SUSPECT")

    # 4. Cờ LATEX_BROKEN: Lệch ngoặc nhọn TeX, lệch \begin/\end hoặc lẻ dấu $
    if not stage3.latex_balanced or not stage3.dollar_balanced:
        reasons.append("LATEX_BROKEN")

    return bool(reasons), reasons


def create_reask_montage(
    cell_images: list[Image.Image],
    flagged_indices: list[int],
    margin_crop: Image.Image | None = None,
    target_width: int = 1400,
) -> Image.Image:
    """Ghép dọc các ảnh crop của những ô bị gắn cờ thành 1 ảnh Montage Strip duy nhất để gọi Pass 2."""
    strips: list[Image.Image] = []
    font = ImageFont.load_default()

    for idx in flagged_indices:
        if idx < 0 or idx >= len(cell_images):
            continue
        im = cell_images[idx].convert("RGB")
        scale = target_width / max(im.width, 1)
        new_h = max(32, int(round(im.height * scale)))
        resized = im.resize((target_width, new_h), Image.Resampling.BICUBIC)

        header_h = 24
        canvas = Image.new("RGB", (target_width, header_h + new_h), (240, 244, 255))
        draw = ImageDraw.Draw(canvas)
        draw.line((0, 0, target_width, 0), fill=(40, 60, 180), width=2)
        draw.text((10, 5), f"=== VUNG O THU #{idx + 1} ===", fill=(20, 30, 140), font=font)
        canvas.paste(resized, (0, header_h))
        strips.append(canvas)

    if margin_crop is not None:
        im = margin_crop.convert("RGB")
        scale = target_width / max(im.width, 1)
        new_h = max(32, int(round(im.height * scale)))
        resized = im.resize((target_width, new_h), Image.Resampling.BICUBIC)
        header_h = 24
        canvas = Image.new("RGB", (target_width, header_h + new_h), (255, 245, 238))
        draw = ImageDraw.Draw(canvas)
        draw.line((0, 0, target_width, 0), fill=(180, 60, 20), width=2)
        draw.text((10, 5), "=== VUNG VIET TIEP LE DUOI (#M) ===", fill=(150, 40, 10), font=font)
        canvas.paste(resized, (0, header_h))
        strips.append(canvas)

    if not strips:
        return Image.new("RGB", (target_width, 32), (255, 255, 255))

    total_h = sum(s.height for s in strips)
    out = Image.new("RGB", (target_width, total_h), (255, 255, 255))
    y = 0
    for s in strips:
        out.paste(s, (0, y))
        y += s.height
    return out


def accept_or_reject_pass2(
    stage2: Stage2FlagsTrace,
    stage3: Stage3Pass1Trace,
    pass2_clean: str,
    pass2_deleted: list[str],
    trigger_reasons: list[str],
) -> tuple[bool, str]:
    """Chốt kiểm duyệt tất định (Acceptance Gate): chỉ nhận kết quả Pass 2 khi nó thực sự khắc phục được lỗi."""
    p1 = (stage3.clean_body or "").strip()
    p2 = (pass2_clean or "").strip()

    if not p2 and not stage2.blank_candidate and not pass2_deleted:
        return False, "Pass 2 returned empty on non-blank cell without <del>"

    latex_ok, dollar_ok = check_latex_syntax(p2)
    if not (latex_ok and dollar_ok) and (stage3.latex_balanced and stage3.dollar_balanced):
        return False, "Pass 2 broke LaTeX/dollar balance"

    # Nếu kích hoạt do DEL_MISS và Pass 2 tìm ra được <del>
    if "DEL_MISS" in trigger_reasons and pass2_deleted and not stage3.deleted_spans:
        return True, f"Pass 2 recovered {len(pass2_deleted)} <del> span(s)"

    # Nếu kích hoạt do LATEX_BROKEN và Pass 2 đã cân bằng ngoặc/$
    if "LATEX_BROKEN" in trigger_reasons and latex_ok and dollar_ok:
        return True, "Pass 2 fixed broken LaTeX/dollar syntax"

    # Nếu kích hoạt do INK_LEN_SHORT / LONG: chọn bản có log-length gần với expected_log_chars hơn
    if "INK_LEN_SHORT" in trigger_reasons or "INK_LEN_LONG" in trigger_reasons:
        obs1 = math.log1p(len(p1.replace(" ", "")))
        obs2 = math.log1p(len(p2.replace(" ", "")))
        err1 = abs(obs1 - stage2.expected_log_chars)
        err2 = abs(obs2 - stage2.expected_log_chars)
        if err2 + 0.15 < err1:
            return True, f"Pass 2 closer to expected ink length (err {err1:.2f} -> {err2:.2f})"

    if "BLANK_HALLUCINATION_SUSPECT" in trigger_reasons and len(p2) < len(p1) // 2:
        return True, "Pass 2 reduced hallucination on near-blank cell"

    return False, "Pass 1 kept (Pass 2 showed no decisive improvement)"

