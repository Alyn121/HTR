from scripts.build_ft_dataset import target_text
from scripts.compare_ft_runs import compare


def test_target_text_blank_cells_and_unknown_number():
    page = {"cau": [{"so_cau": "11", "noi_dung": "$x=1$"}, {"so_cau": "12", "noi_dung": ""},
                    {"so_cau": None, "noi_dung": "ngoài khung", "gach_xoa": ["bị gạch"]}]}
    assert target_text(page) == "Câu 11: $x=1$\nCâu 12: [BLANK]\nCâu ?: ngoài khung"


def test_compare_only_common_pages_and_ci_sign():
    pages = {f"lop0{i}_bai01_0001": {"cau": [{"so_cau": "1", "noi_dung": "abcdefghij"}]} for i in range(1, 6)}
    base = {k: "Câu 1: abcdeXXXXX" for k in pages}             # 50% lỗi
    new = {k: "Câu 1: abcdefghij" for k in list(pages)[:4]}    # đúng hết, thiếu 1 trang
    r = compare(pages, base, new, n_boot=200)
    assert r["pages"] == 4 and r["new"] == 0 and r["base"] > r["new"]
    assert r["ci95"][1] < 0  # tốt lên chắc chắn
