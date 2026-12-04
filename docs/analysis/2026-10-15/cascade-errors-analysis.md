# Phân tích lỗi của lượt inference v5

Snapshot evaluator: **721/721 ảnh thành công**, 0 ảnh còn lỗi, 0 ảnh chưa có bản ghi tại thời điểm chấm. Nguồn: `results_baigiai_v5_cascade/evaluation.json`; ID và hash mã chấm được lưu trong file đó.

**Phạm vi kết luận**

Phân loại tự động trên toàn bộ ô của các ảnh thành công trong snapshot. Có thể có thêm kết quả API đến sau thời điểm chấm. Chưa rà ảnh bằng mắt toàn bộ 721 trang. Nhãn không chắc và cờ ngữ cảnh được báo riêng; không tự động coi mọi sai khác là lỗi đọc của model.

**Nhóm lỗi và thuộc tính ngữ cảnh**

| Nhóm | Ô |
| --- | --- |
| Có edit nội dung | 1031 |
| Ngữ cảnh: nhãn không chắc | 682 |
| Ngữ cảnh: có công thức | 576 |
| Ngữ cảnh: annotation có gạch xóa | 548 |
| Nhãn nội dung trống nhưng model chép chữ | 11 |
| Sai số câu | 9 |
| Nhãn có nội dung nhưng model bỏ trống | 5 |
| Chỉ khác khoảng trắng sau lệnh TeX | 1 |
| Ô thiếu khi căn chỉnh | 1 |
| Ô thừa khi căn chỉnh | 1 |

Các nhóm có thể chồng lấn. `blank_filled` còn có thể là chép phần đã gạch, không nhất thiết ảnh không có mực. Missing/extra được tính qua căn chỉnh với nhãn; ngoài ra runner có số crop và cờ cấu trúc độc lập để đối chiếu.

**Ký tự edit trên ô ghép được, nhãn chắc**

| Nhóm edit | Ký tự |
| --- | --- |
| letter_other | 1257 |
| insert | 1337 |
| replace | 649 |
| delete | 440 |
| punctuation_space | 598 |
| math_symbol | 183 |
| diacritic | 170 |
| digit | 218 |

Các loại ký tự (dấu, số, toán, chữ khác, dấu câu/khoảng trắng) phân rã cùng tổng edit. Insert/delete/replace là một cách phân rã khác; không cộng hai nhóm với nhau. Đây là phân loại chuỗi, chưa khẳng định nguyên nhân thị giác.

**Lát cắt độ khó**

| dimension | value | cells | error_cells | edit_chars | ref_chars | cer_pct |
| --- | --- | --- | --- | --- | --- | --- |
| phieu | A | 2949 | 862 | 4938 | 89708 | 5.505 |
| phieu | B | 393 | 169 | 1973 | 26941 | 7.323 |
| unsure | False | 2660 | 506 | 2426 | 59818 | 4.056 |
| unsure | True | 682 | 525 | 4485 | 56831 | 7.892 |
| crossout_context | False | 2794 | 694 | 3442 | 83428 | 4.126 |
| crossout_context | True | 548 | 337 | 3469 | 33221 | 10.442 |
| math_context | False | 2766 | 656 | 3531 | 65444 | 5.395 |
| math_context | True | 576 | 375 | 3380 | 51205 | 6.601 |

Các lát cắt là tương quan, không phải thí nghiệm quy nguyên nhân cho gạch xóa hay công thức. Bảng có cả nhãn không chắc; đối chiếu thêm hàng unsure=False và báo cáo ablation. CER sạch chỉ gồm ô ghép được, vì vậy đọc cùng chỉ số gồm cấu trúc.

**Đối chiếu với baseline trên cùng ảnh**

| Baseline | Ảnh | CER tổng trước → v5 | CER chắc gồm cấu trúc trước → v5 | CI95 delta tổng (điểm %) |
| --- | --- | --- | --- | --- |
| v1_31 | 721 | 5.673% → 6.020% | 4.005% → 4.241% | [-0.218, 1.002] |
| v2_31 | 721 | 6.850% → 6.020% | 4.330% → 4.241% | [-1.569, -0.014] |
| v4_31 | 594 | 7.117% → 6.242% | 5.745% → 4.410% | [-1.956, 0.079] |

**Ca đã đối chiếu ảnh bằng trợ lý**

- [lop01_bai06_0066](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0066.html), phạm vi `whole_page`: Ảnh gốc là phiếu B trắng. V5 tạo hai dòng lời giải giới hạn không có nét tương ứng trong ảnh.
- [lop01_bai06_0081](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0081.html), phạm vi `whole_page`: Ảnh gốc là phiếu B trắng. V5 tạo đề hình học không có trong ảnh.
- [lop02_bai01_0026](../../../results_baigiai_v5_cascade/review/pages/lop02_bai01_0026.html), phạm vi `cell_crop`: Dòng công thức phía trên có nhiều nét gạch hủy, bên dưới còn số 8 không bị hủy. V5 chép cả công thức đã gạch và số 8.
- [lop02_bai01_0053](../../../results_baigiai_v5_cascade/review/pages/lop02_bai01_0053.html), phạm vi `cell_crop`: Công thức ở bên trái bị gạch; phần chữ Bản đồ, trạng thái phía bên phải còn hiệu lực. V5 bỏ trống cả ô. Cần nhãn vùng hủy và vùng giữ trong cùng một ô.
- [lop05_bai01_0012](../../../results_baigiai_v5_cascade/review/pages/lop05_bai01_0012.html), phạm vi `cell_crop`: Cụm kết luận sai - vì có các nét gạch qua chữ. V5 vẫn chép cụm này. Đề nghị phân xử trạng thái hủy từng vùng trước khi dùng làm nhãn huấn luyện.
- [lop04_bai01_0034](../../../results_baigiai_v5_cascade/review/pages/lop04_bai01_0034.html), phạm vi `cell_crop`: Nét biến có thể được đọc thành w hoặc omega; chỉ số reg có kiểu chữ r dễ giống l. Chưa đủ bằng chứng để gộp hai ký hiệu trong normalizer hoặc tự kết luận toàn bộ edit là lỗi model.

Đây chưa phải gán nhãn độc lập bởi hai người. Nguồn và hash ảnh của các ghi chú ở `review/visual_findings.json`. Nhãn gốc được giữ nguyên.

**25 ô nhãn chắc có nhiều edit nhất trong snapshot**

| Ảnh / ô | Edit | Cờ | Nhãn | Dự đoán |
| --- | --- | --- | --- | --- |
| [lop01_bai06_0081 / 1](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0081.html) | 175 | blank_filled\|content_error |  | Cho hình chóp S.ABCD có đáy ABCD là hình thang vuông tại A và D, $AB = 2AD = 2CD = 2a$, $SA$ vuông góc với đáy, $SA = a$. Tính thể tích khối chóp S.ABCD và khoảng cách từ D đến mặt phẳng (SBC). |
| [lop05_bai01_0030 / 1](../../../results_baigiai_v5_cascade/review/pages/lop05_bai01_0030.html) | 99 | blank_filled\|content_error\|crossout_present_in_label |  | Gây lỗi vì $x < 0$ $\rightarrow$ $b = \max(0; x)$ luôn cho ra $b = 0$. $\rightarrow$ Reduce trở về 0 nên khởi tạo $b =$ phần tử đầu của khối. |
| [lop03_bai01_0018 / 1](../../../results_baigiai_v5_cascade/review/pages/lop03_bai01_0018.html) | 95 | content_error\|crossout_present_in_label | Sai do ảnh hưởng môi trường chưa<br>tính | Sai ở định luật 1 không làm hại đến con người vì có có những rủi ro tiềm ẩn như sút bóng vào người do ảnh hưởng môi trường chưa tính |
| [lop01_bai06_0066 / 2](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0066.html) | 76 | blank_filled\|content_error |  | \lim_{x \to 1} \frac{x^2 - 3x + 2}{x - 1} = \lim_{x \to 1} \frac{(x-1)(x-2)}{x-1} = \lim_{x \to 1} (x-2) = -1 |
| [lop01_bai06_0066 / 1](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0066.html) | 72 | blank_filled\|content_error |  | \lim_{x \to 2} \frac{x^2 - 4}{x - 2} = \lim_{x \to 2} \frac{(x-2)(x+2)}{x-2} = \lim_{x \to 2} (x+2) = 4 |
| [lop01_bai06_0103 / 2](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0103.html) | 51 | content_error\|contains_math | \begin{array}{l\|c\|c\|c\|c} Mức xám & 0 & 1 & 2 & 3 \\ CDF(r_k) & 0,25 & 0,625 & 0,75 & 1 \\ S_k gốc & 1,25 & 2,375 & 2,75 & 3,5 \\ S_k làm tròn & 1 & 2 & 3 & 4 \end{array}<br>$\rightarrow$ có 3 điểm ảnh mức xám đầu vào là 1 $\rightarrow$ có 3 điểm<br>ảnh mức xám đầu ra là 2 | Mức xám \| 0 \| 1 \| 2 \| 3<br>CDF($s_k$) \| 0,25 \| 0,625 \| 0,75 \| 1<br>$S_k$ gốc \| 1,25 \| 2,375 \| 2,75 \| 3,5<br>$S_k$ làm tròn \| 1 \| 2 \| 3 \| 4<br>$\rightarrow$ Có 3 điểm ảnh mức xám đầu vào là 1 $\rightarrow$ có 3 điểm ảnh mức xám đầu ra là 2 |
| [lop01_bai06_0125 / 1](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0125.html) | 49 | blank_filled\|content_error\|crossout_present_in_label |  | $G_{cột} = \begin{bmatrix} 2.5 & 0 & -7.5 \\ 7.5 & 0 \end{bmatrix}$ |
| [lop01_bai12_0027 / 1](../../../results_baigiai_v5_cascade/review/pages/lop01_bai12_0027.html) | 47 | content_error\|contains_math\|crossout_present_in_label | $x = F@x = [103 \quad 48 \quad 420 \quad 3 \quad -2 \quad 20]^T \Rightarrow x[0] = 106$<br>$x[1] = 46$<br>$x = F@x = [106 \quad 46 \quad 440 \quad 3 \quad -2 \quad 20]^T$ $x[2] = 440 \rightarrow x[2]/10 = 44$<br>In ra 103 nếu dừng ở lần 1 $(x[0] = 103, x[1] = 48, x[2] = 420)$ $\Rightarrow 106 + 46 + 44 = 196$ | $x = F @ x = [103 48 420 3 -2 20]^T \implies x[0] = 106$<br>$x[1] = 46$<br>$x[2] = 440 \to x[2]/10 = 44$<br>$x = F @ x = [106 46 440 3 -2 20]^T$<br>In ra 103 nếu dùng ở lần 1 (x[0]=103, x[1]=48, x[2]=420) $\implies 250 \ 106 + 46 + 44 = 196$ |
| [lop01_bai01_0015 / 4](../../../results_baigiai_v5_cascade/review/pages/lop01_bai01_0015.html) | 45 | content_error\|contains_math\|crossout_present_in_label | $\begin{cases} r > 127 \Rightarrow out = 255 \\ r \leq 127 \Rightarrow out = 0 \end{cases}$. Với input $r = 127$<br>$\Rightarrow output = 0$. | { $r > 127 \Rightarrow out = 255$ . Với input $r = 127$<br>$r \leq 127 \Rightarrow out = 0 \Rightarrow output = 0.$ |
| [lop01_bai12_0027 / 4](../../../results_baigiai_v5_cascade/review/pages/lop01_bai12_0027.html) | 38 | content_error\|contains_math | best = 5. Các cách chọn: (1,2,2), $\begin{bmatrix} 4 & \textcircled{1} & 3 \\ \textcircled{2} & 0 & 5 \\ 3 & 2 & \textcircled{2} \end{bmatrix}$ | $best = 5$. Các cách chọn : $(1, 2, 2) \to \begin{bmatrix} 4 & 1 & 3 \\ 2 & 0 & 5 \\ 3 & 2 & 2 \end{bmatrix}$ |
| [lop04_bai01_0034 / 4](../../../results_baigiai_v5_cascade/review/pages/lop04_bai01_0034.html) | 26 | content_error\|contains_math\|crossout_present_in_label | Không tương đương vì $J(w)$ có $w^* = 4$<br>$J_{reg}(w)$ có $w^* = 1$. | Không tương đương vì $J(\omega)$ có $\omega^* = 4$ $J_{leg}(\omega)$ có $\omega^* = 1$ . |
| [lop01_bai12_0023 / 3](../../../results_baigiai_v5_cascade/review/pages/lop01_bai12_0023.html) | 26 | content_error\|crossout_present_in_label | Cần bổ sung mô hình dự báo (như Kalman), để cập nhật trọng số và giới hạn không gian. | Cần bổ sung mô hình dự báo, để cập nhật trọng số với giới hạn không gian (như kalman) |
| [lop04_bai01_0027 / 3](../../../results_baigiai_v5_cascade/review/pages/lop04_bai01_0027.html) | 24 | content_error\|contains_math | Nhận định sai, $J(w)$ đạt nhỏ nhất tại $w = 4$ còn<br>$J_{reg}(w)$ tại $w = 2$ | Nhận định sai, $J(\omega)$ đạt nhỏ nhất tại $\omega=4$ còn $J_{reg}(\omega)$ tại $\omega=2$ |
| [lop02_bai01_0026 / 4](../../../results_baigiai_v5_cascade/review/pages/lop02_bai01_0026.html) | 22 | content_error\|crossout_present_in_label | 8 | $G_2 = R_3 + R_4 + R_5 = 3 + 6 = 8$<br>8 |
| [lop01_bai06_0010 / 2](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0010.html) | 22 | blank_filled\|content_error\|crossout_present_in_label |  | Giảm số phép nhân tiêu |
| [lop03_bai01_0055 / 3](../../../results_baigiai_v5_cascade/review/pages/lop03_bai01_0055.html) | 21 | blank_filled\|content_error\|crossout_present_in_label |  | kết luận chưa đúng vì |
| [lop01_bai06_0123 / 1](../../../results_baigiai_v5_cascade/review/pages/lop01_bai06_0123.html) | 18 | content_error\|contains_math | Tổng số điểm ảnh : 512 \times 512 \times 200 = 52 428 800 .<br>\Rightarrow 52 428 800 byte. Mỗi byte truyền trong khung 1 + 8 + 1 = 10 bit<br>\Rightarrow 52 428 800 \times 10 = 524 288 000 bit .<br>Tốc độ truyền : 4Mbaud = 4.10^6 bit / giây<br>Thời gian truyền : 524 288 000 / (4.10^6) = 131,072 giây<br>Đáp án : 131 072 giây | Tổng số điểm ảnh: $512 \times 512 \times 200 = 52 428 800$ .<br>$\Rightarrow 52428800$ byte. Mõi byte truyền trong khung $1 + 8 + 1 = 10$ bit<br>$\Rightarrow 524 288 000$ bit .<br>Tốc độ truyền : $4 Mbaud = 4 \cdot 10^6$ bit /giây<br>Thời gian truyền : $524 288 000 / (4 \cdot 10^6) = 131,072$ giây<br>Đáp án : $131 072$ giây |
| [lop01_bai08_0013 / 5](../../../results_baigiai_v5_cascade/review/pages/lop01_bai08_0013.html) | 18 | content_error\|tex_spacing_only_review\|contains_math | Tích chập $1 \times 1$ giảm kênh trước khi dùng $3 \times 3$ hoặc $5 \times 5$ giúp giảm<br>chi phí | Tích chập $1\times1$ giảm kênh trước khi dùng $3\times3$ hoặc $5\times5$ giúp giảm chi phí |
| [lop03_bai01_0012 / 4](../../../results_baigiai_v5_cascade/review/pages/lop03_bai01_0012.html) | 18 | content_error | do A có thể kết luận còn đi đưa kiện hàng tiếp, còn B thì không, nên với mỗi<br>tác tử thì lựa chọn là hợp lý | kết luận do A có thể còn đi đưa kiện hàng tiếp, còn B thì không, nên với mỗi tác tử thì lựa chọn là hợp lý |
| [lop03_bai01_0014 / 1](../../../results_baigiai_v5_cascade/review/pages/lop03_bai01_0014.html) | 18 | content_error | Kết quả thành công trong mô phỏng không đảm bảo sự<br>chắc chắn với thành công ngoài thực tế | kết quả thâc cóg vic mô phôg Không đâm bảo sự chắc chắn với thâc cóg ngoài thực tế |
| [lop02_bai01_0031 / 4](../../../results_baigiai_v5_cascade/review/pages/lop02_bai01_0031.html) | 18 | content_error\|crossout_present_in_label | Biểu diễn trạng thái nên là: (Trạng thái các ô ở Đông, Tây, Nam, Bắc;<br>có thẻ không) vì trạng thái của mỗi ô và việc có thẻ quyết định<br>lựa chọn. | Biểu diễn trạng thái nên là : (Trạng thái các ô ở Đông, Tây, Nam, Bắc; có thể không). Vi trạng thái của một ô có thể tả và việc có thể quyết định lựa chọn |
| [lop02_bai01_0053 / 2](../../../results_baigiai_v5_cascade/review/pages/lop02_bai01_0053.html) | 17 | content_omitted\|content_error\|crossout_present_in_label | Bản đồ, trạng thái |  |
| [lop04_bai01_0061 / 3](../../../results_baigiai_v5_cascade/review/pages/lop04_bai01_0061.html) | 16 | content_error\|contains_math | Cả 2 dạng đều lồi nhưng $\inf J(w) = \min J(w) = 0$ tại $w = 0$ nên không nhất thiết phải chính<br>quy hoá ($\inf J_{reg}(w) = \min J_{reg}(w) = 12$ tại $w = 1$) | Cả 2 dạng đều lồi nhưng $\inf J(w) = \min J(w) = 0$ nên không nhất thiết phải chỉnh quy hóa $(\inf J_{reg}(w) = \min J_{reg}(w) = 12  tại  w=1)$ tại $w=0$ |
| [lop01_bai11_0017 / 1](../../../results_baigiai_v5_cascade/review/pages/lop01_bai11_0017.html) | 15 | content_error | Ghép quỹ đạo với ID có điểm IoU cao / nằm sát phát<br>hiện nhất | ghép quỹ đạo với $IoU$ cao nhất sát phát hiện nhất |
| [lop05_bai01_0012 / 3](../../../results_baigiai_v5_cascade/review/pages/lop05_bai01_0012.html) | 15 | blank_filled\|content_error\|crossout_present_in_label |  | kết luận sai - vì |

Danh sách đầy đủ: [hồ sơ 721 ảnh](../../../results_baigiai_v5_cascade/review/index.html), `cells.csv`, `remaining_errors.csv`, `error_categories.csv`, `error_slices.csv`, `clean_confusions.csv`. Bảng tổng hợp chỉ chọn 25 ví dụ để đọc; không loại các lỗi còn lại khỏi dữ liệu đánh giá.

**Hướng xử lý từ lỗi quan sát**

1. Giữ kiểm tra cấu trúc và provenance; chưa chọn v5 làm mặc định nếu CER nội dung/tổng hồi quy.
2. Ô nghi trống hoặc có bất đồng: kiểm tra ảnh/đọc lại; hard skip theo ngưỡng hậu nghiệm phải xác nhận ở dữ liệu mới.
3. Gạch xóa: gán nhãn vùng giữ/hủy; tránh quyết định bỏ cả ô vì có một phần bị gạch.
4. Dấu/chữ và công thức: crop dòng/vùng, thử recognizer chuyên biệt rồi fine-tune với nhãn phù hợp.
5. Không gom w/omega hoặc các ký hiệu có thể khác nghĩa chỉ để giảm điểm lỗi. Đánh giá riêng lỗi serialization và nhãn mơ hồ.

Kết quả các biến thể guard/consensus và giới hạn thăm dò ở [kết quả thực nghiệm](execution-results.md); phương pháp nghiên cứu ở [research](research-ocr-handwriting.md).
