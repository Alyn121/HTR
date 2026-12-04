"""Quick test for classify_content_type()."""
from src.dataset import classify_content_type

tests = [
    ("M M M M M", "luyện_chữ"),
    ("bà bà bà bà", "luyện_chữ"),
    ("ngh ngh ngh ngh", "luyện_chữ"),
    (
        "People in my area often have 3 meals a day: breakfast, lunch and dinner. "
        "For breakfast, they often eat out because they are busy with work.",
        "tiếng_anh",
    ),
    (
        "Cộng hòa xã hội chủ nghĩa Việt Nam\nĐộc lập - Tự do - Hạnh phúc\n"
        "Biên bản họp\nUBND phường",
        "hành_chính",
    ),
    (
        "x² - 2(m+1)x + m² -2m+3=0.\n"
        "Δ' = b'² - ac = m²+2m+1 - m² + 2m -3 = 4m-2\n"
        "Để pt có 2 nghiệm phân biệt => Δ' > 0",
        "toán_khoa_học",
    ),
    (
        "Bài 1. Đặt tính rồi tính\na) 2,5 + 3,8 = 6,3\nb) 4,18 - 2,05 = 2,13",
        "toán_khoa_học",
    ),
    (
        "Uống nhầm mắt ánh mắt, con say\n"
        "theo cơ đời Thăng thêm một nụ cười\n"
        "cơ mắt đời phiêu lãng\n"
        "sáng nay trời đẹp quá",
        "thơ_văn_vần",
    ),
    (
        "Một nhận định tựa như một chân lý xác đáng: Cho đi là còn mãi. "
        "Ý là một bài học quý báu về sự cho đi trong cuộc sống. "
        "Từ cho có nghĩa là sự cho đi vật chất hoặc tinh thần. "
        "Còn mãi là vẻ đẹp của tình người, là cái đẹp thiện lương còn lại. "
        "Những người biết cho đi là chỗ mặc dù không quen biết nhưng họ vẫn "
        "giúp đỡ mình mà không tính toán nhỏ nhen.",
        "bài_văn",
    ),
    ("Đầu xuân con nước", "ghi_chú"),
    ("Các mẫu chữ Ả\nA Ả Ã\nẢ", "ghi_chú"),
]

passed = 0
failed = 0

for text, expected in tests:
    got = classify_content_type(text)
    status = "PASS" if got == expected else "FAIL"
    if got != expected:
        failed += 1
        preview = text[:60].replace("\n", "\\n")
        print(f"  {status}: '{preview}...' => got={got!r}, expected={expected!r}")
    else:
        passed += 1

print(f"\n{passed}/{passed + failed} passed" + (f", {failed} FAILED" if failed else ""))
