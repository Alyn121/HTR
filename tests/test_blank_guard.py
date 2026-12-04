import numpy as np
from PIL import Image

from src.blank_guard import stroke_signal, apply_blank_evidence


def test_ruled_blank_is_blank_but_faint_digit_is_not():
    a = np.full((200, 500), 250, np.uint8)
    for y in [40, 90, 140]:
        a[y:y + 2, :] = 170
    assert stroke_signal(Image.fromarray(a))["blank_candidate"]
    a[60:80, 50:54] = 160  # faint stroke: old <100 threshold misses this
    assert not stroke_signal(Image.fromarray(a))["blank_candidate"]


def test_short_minus_is_preserved():
    a = np.full((200, 500), 250, np.uint8)
    a[50:52, 50:90] = 120
    assert not stroke_signal(Image.fromarray(a))["blank_candidate"]


def test_guard_requires_matching_image_layout_and_keeps_question_identity():
    text = "Câu 31: imagined content\nCâu ?: real"
    output, changed = apply_blank_evidence(text, [{"blank_candidate": True}, {"blank_candidate": False}])
    assert output == "Câu 31:\nCâu ?: real" and changed == [0]
    assert apply_blank_evidence(text, [])[0] == text


def test_no_blank_change_preserves_original_text_exactly():
    text = "Câu 11 : abc\n\nCâu 12:   xyz\n"
    assert apply_blank_evidence(text, [{"blank_candidate": False}] * 2) == (text, [])
