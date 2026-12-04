from src.semantic_key import semantic_key as k


def test_equivalent_forms_match():
    assert k(r"2.15") == k(r"$2 \cdot 15$")
    assert k(r"$x \to y$") == k(r"x \rightarrow y")
    assert k(r"$\leq$") == k(r"\le")
    assert k(r"$1 \times 1$") == k("1x1")
    assert k("ảnh.") == k("ảnh")
    assert k(r"$\begin{matrix} 1 & 0 \\ 0 & 1 \end{matrix}$") == k("1 0\n0 1")
    assert k(r"\begin{array}{|c|c|} \hline a & b \end{array}") == k("a b")
    assert k("khg đúng") == k("không đúng")
    assert k("gtrị") == k("giá trị")
    assert k("hoá") == k("hóa")


def test_real_errors_stay_errors():
    assert k("thẻ") != k("thể")
    assert k(r"J(w)") != k(r"J(\omega)")
    assert k("127") != k("121")
    assert k(r"\bar{x}") != k(r"\hat{x}")
    assert k("3,5") != k("35")
    assert k("khgian") != k("không gian")   # viết tắt chỉ thay ở ranh giới từ
