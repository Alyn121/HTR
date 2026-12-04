# ĐÁNH GIÁ KHẢ NĂNG NHẬN DẠNG CHỮ VIẾT TAY TIẾNG VIỆT CỦA CÁC MÔ HÌNH NGÔN NGỮ THỊ GIÁC LỚN VÀ CÁC CHIẾN LƯỢC XỬ LÝ ẢNH ĐẦU VÀO

*(Tên đề tài tạm đặt — chỉnh lại theo tên đã đăng ký.)*

---

# Chương 1. Giới thiệu

## 1.1 Bối cảnh và tính cấp thiết của đề tài

Chữ viết tay vẫn là một kênh lưu giữ thông tin phổ biến ở Việt Nam, dù quá trình chuyển đổi số đã diễn ra mạnh mẽ trong hơn một thập kỷ qua. Bài làm của học sinh, sinh viên, phiếu khảo sát, đơn từ hành chính, biên bản, sổ sách, ghi chép cá nhân và rất nhiều tài liệu lưu trữ vẫn được tạo ra trên giấy bằng tay. Để khối tài liệu này có thể được tìm kiếm, thống kê, chấm điểm tự động hay đưa vào các hệ thống quản lý, bước đầu tiên và bắt buộc là chuyển ảnh chụp hoặc ảnh quét của trang viết thành văn bản số. Bài toán đó được gọi là nhận dạng chữ viết tay ngoại tuyến (offline Handwritten Text Recognition — HTR), một nhánh khó của nhận dạng ký tự quang học (Optical Character Recognition — OCR) [1].

So với chữ in, chữ viết tay khó nhận dạng hơn nhiều. Mỗi người có một nét chữ riêng; cùng một người cũng viết khác nhau tuỳ tốc độ, tâm trạng và dụng cụ viết. Các ký tự thường dính liền, nghiêng lệch, chồng lên dòng trên hoặc dòng dưới; trang viết có thể có gạch xoá, viết chèn, dòng kẻ ô li, lề đỏ hay vết mực loang. Với tiếng Việt, độ khó còn tăng thêm một bậc: hệ chữ Quốc ngữ sử dụng dày đặc dấu phụ (ă, â, ê, ô, ơ, ư, đ) và năm dấu thanh (sắc, huyền, hỏi, ngã, nặng). Các dấu này thường chỉ là vài nét nhỏ nằm trên hoặc dưới nguyên âm, nhưng lại mang nghĩa: "ma", "mà", "má", "mả", "mã", "mạ" là sáu từ khác nhau. Một hệ thống đọc đúng mặt chữ nhưng sai dấu vẫn cho ra văn bản sai nghĩa.

Trong nhiều năm, các hệ thống HTR tốt nhất được xây dựng theo hướng học có giám sát chuyên biệt: thu thập hàng chục nghìn ảnh dòng chữ có gán nhãn, huấn luyện một mạng kết hợp tích chập và hồi quy (CRNN) với hàm mất mát CTC [2][3], hoặc một mô hình mã hoá–giải mã dựa trên Transformer như TrOCR [4]. Hướng này cho độ chính xác cao trên đúng miền dữ liệu đã huấn luyện, nhưng đòi hỏi dữ liệu gán nhãn mức dòng, đòi hỏi một bước phát hiện và cắt dòng riêng trước khi nhận dạng, và thường suy giảm mạnh khi gặp bố cục hoặc nét chữ khác với dữ liệu huấn luyện.

Từ năm 2023, sự xuất hiện của các mô hình ngôn ngữ thị giác lớn (Vision-Language Model — VLM), còn gọi là mô hình ngôn ngữ lớn đa phương thức, đã mở ra một cách tiếp cận khác hẳn [5][6][7]. Một VLM nhận vào ảnh và một câu lệnh bằng ngôn ngữ tự nhiên, rồi sinh ra văn bản trả lời. Chỉ bằng một câu lệnh như "Hãy chép lại toàn bộ chữ viết tay trong ảnh", mô hình có thể đọc cả một trang viết mà không cần huấn luyện lại, không cần bước cắt dòng, và tận dụng được tri thức ngôn ngữ đã học để đoán đúng những từ viết tháu. Các khảo sát gần đây cho thấy VLM đạt kết quả cạnh tranh trên nhiều tác vụ đọc chữ, nhưng cũng chỉ ra những điểm yếu đặc thù: bịa thêm nội dung không có trong ảnh (hallucination), bỏ sót dòng, lặp dòng, và kém ổn định với chữ viết tay cũng như với ngôn ngữ ít tài nguyên [8].

Điều này đặt ra một câu hỏi thực tiễn cho bất kỳ tổ chức nào muốn số hoá tài liệu viết tay tiếng Việt: **có nên dùng VLM thương mại hoặc VLM trọng số mở qua API thay vì tự huấn luyện một mô hình HTR, và nếu dùng thì nên dùng như thế nào để đạt độ chính xác cao nhất với chi phí chấp nhận được?** Câu hỏi này không có câu trả lời sẵn. Các bảng xếp hạng công khai chủ yếu đánh giá trên tiếng Anh và tiếng Trung, trên chữ in hoặc ảnh cảnh vật, hiếm khi có chữ viết tay tiếng Việt mức trang. Nhà cung cấp mô hình cũng không công bố độ chính xác cho trường hợp sử dụng cụ thể này.

Bên cạnh độ chính xác, việc sử dụng VLM qua API còn kéo theo những vấn đề kỹ thuật mà các nghiên cứu HTR truyền thống không phải đối mặt: chi phí tính theo token, độ trễ mỗi yêu cầu chênh nhau hàng chục lần giữa các mô hình, hạn mức số yêu cầu mỗi phút và mỗi ngày, lỗi mạng và lỗi phía máy chủ. Một thí nghiệm đánh giá trên hàng nghìn ảnh nếu không được thiết kế cẩn thận rất dễ cho ra số liệu sai lệch: chẳng hạn, nếu các ảnh bị lỗi do hết hạn mức bị tính như ảnh đọc sai, tỉ lệ lỗi ký tự có thể bị đội lên gấp đôi mà không phản ánh đúng năng lực của mô hình. Tương tự, nếu mô hình mở đầu câu trả lời bằng một lời dẫn kiểu "Dưới đây là nội dung trong ảnh:", toàn bộ lời dẫn bị tính là lỗi, và con số đo được lúc đó phản ánh khả năng tuân thủ chỉ dẫn chứ không phải khả năng đọc chữ.

Xuất phát từ bối cảnh trên, khoá luận xây dựng một quy trình đánh giá có hệ thống, tái lập được, cho bài toán nhận dạng chữ viết tay tiếng Việt mức trang bằng VLM; đồng thời khảo sát xem cách đưa ảnh vào mô hình — nguyên trang, cắt thành từng dòng, hay kết hợp ảnh toàn trang với các mảnh phóng to — ảnh hưởng thế nào tới độ chính xác, chi phí và độ trễ.

## 1.2 Khoảng trống nghiên cứu

Thông qua việc tìm hiểu các công trình về HTR tiếng Việt và về khả năng đọc chữ của VLM [4][8][9][10], khoá luận xác định bốn khoảng trống chính.

**Thứ nhất, thiếu đánh giá có hệ thống về VLM trên chữ viết tay tiếng Việt mức trang.** Các công trình HTR tiếng Việt hiện có tập trung vào mô hình chuyên biệt huấn luyện trên ảnh dòng hoặc ảnh từ, ví dụ các thư viện dựa trên kiến trúc Transformer mã nguồn mở hay các bộ dữ liệu như UIT-HWDB [10]. Trong khi đó, các bộ đánh giá năng lực đọc chữ của VLM như OCRBench [8] chủ yếu gồm chữ in, ảnh cảnh vật và tài liệu tiếng Anh, tiếng Trung. Chưa có nghiên cứu nào đo một cách định lượng và trên cỡ mẫu đủ lớn xem các VLM thế hệ mới đọc trang viết tay tiếng Việt tốt đến đâu, và lỗi của chúng nằm ở đâu.

**Thứ hai, các độ đo thông dụng không tách được lỗi đặc thù của tiếng Việt.** Tỉ lệ lỗi ký tự (CER) và tỉ lệ lỗi từ (WER) là hai độ đo phổ biến nhất, nhưng khi áp dụng nguyên xi cho tiếng Việt thì có hai vấn đề. Một là CER gộp chung lỗi "đọc sai chữ" và lỗi "đọc đúng chữ nhưng sai dấu", trong khi hai loại lỗi này có bản chất và cách khắc phục khác nhau hoàn toàn: lỗi dấu có thể được sửa bằng kỹ thuật khôi phục dấu ở bước hậu xử lý, còn lỗi chữ thì không. Hai là WER phụ thuộc vào cách tách từ; tiếng Việt viết rời từng âm tiết nên "từ" theo khoảng trắng thực chất là âm tiết, và nếu không nói rõ điều này thì các con số WER giữa các công trình không so được với nhau.

**Thứ ba, chưa rõ chiến lược đưa ảnh vào nào là tối ưu cho VLM.** Với HTR truyền thống, cắt trang thành từng dòng là bước bắt buộc. Với VLM, mô hình có thể đọc cả trang, nhưng việc phải giữ đúng thứ tự của hàng chục dòng trong một lần sinh được cho là nguồn gốc của lỗi bỏ dòng và lặp dòng. Ngược lại, cắt dòng lại làm mất ngữ cảnh xung quanh và nhân số yêu cầu gửi lên API lên hàng chục lần. Một hướng thứ ba là gửi đồng thời ảnh toàn trang và các mảnh phóng to trong cùng một yêu cầu, tương tự cơ chế chia ô độ phân giải cao trong một số VLM mã nguồn mở [11][12]. Ba hướng này chưa từng được so sánh trực tiếp với nhau trên cùng tập ảnh, cùng câu lệnh và cùng độ đo cho chữ viết tay tiếng Việt.

**Thứ tư, thiếu một quy trình đánh giá tái lập được trong điều kiện ràng buộc của API.** Phần lớn các bài viết so sánh VLM chỉ chạy vài chục ảnh, không công bố cách xử lý lỗi, không phân biệt lỗi hạ tầng với lỗi nhận dạng, và không đảm bảo các mô hình được đánh giá trên cùng một tập ảnh. Khi quy mô lên tới hàng nghìn ảnh với hạn mức miễn phí vài yêu cầu mỗi phút, những chi tiết kỹ thuật này quyết định trực tiếp độ tin cậy của kết luận.

Tính mới của khoá luận thể hiện ở việc lấp đồng thời bốn khoảng trống trên: xây dựng một quy trình đánh giá VLM cho chữ viết tay tiếng Việt mức trang, với bộ độ đo tách được lỗi dấu, so sánh trực tiếp ba chiến lược xử lý ảnh đầu vào, và đảm bảo so sánh công bằng giữa các mô hình trong điều kiện hạn mức API chặt chẽ.

## 1.3 Mục tiêu và câu hỏi nghiên cứu

### 1.3.1 Mục tiêu nghiên cứu

Khoá luận hướng tới việc đánh giá định lượng khả năng nhận dạng chữ viết tay tiếng Việt mức trang của các VLM hiện đại, và tìm hiểu các yếu tố ảnh hưởng tới độ chính xác đó. Cụ thể:

- Xây dựng một quy trình (pipeline) đánh giá tự động, có khả năng chạy trên hàng nghìn ảnh qua API với nhiều khoá (API key) và nhiều mô hình song song, chịu được gián đoạn, tiếp tục được khi bị dừng giữa chừng, và luôn so sánh các mô hình trên cùng một tập ảnh.
- Xây dựng bộ độ đo phù hợp với tiếng Việt: CER có dấu, CER không dấu và tỉ lệ lỗi do dấu, WER mức âm tiết, khoảng cách chỉnh sửa chuẩn hoá (NED), tỉ lệ khớp tuyệt đối, cùng phân loại tự động các dạng thất bại (bịa nội dung, bị cắt cụt, từ chối trả lời, trả rỗng).
- Đánh giá ba mô hình thuộc hai họ Gemini và Gemma trên tập dữ liệu chữ viết tay tiếng Việt công khai, với cùng câu lệnh và cùng cấu hình.
- Hiện thực và so sánh ba chiến lược xử lý ảnh đầu vào: toàn trang, cắt dòng hai giai đoạn, và ghép đa tỉ lệ (multi-scale tiling).
- Phân tích điểm mạnh, điểm yếu của từng mô hình theo độ dài văn bản, thể loại nội dung và chất lượng ảnh.

### 1.3.2 Câu hỏi nghiên cứu

Trên cơ sở các mục tiêu nêu trên, khoá luận tập trung trả lời bốn câu hỏi nghiên cứu (Research Question — RQ):

- **RQ1.** Các VLM hiện đại, dùng theo kiểu không huấn luyện thêm (zero-shot) qua API, đạt độ chính xác bao nhiêu khi đọc trang chữ viết tay tiếng Việt? Trong số lỗi của chúng, bao nhiêu phần là lỗi dấu thanh, bao nhiêu phần là lỗi mặt chữ?
- **RQ2.** Chiến lược đưa ảnh vào mô hình (toàn trang, cắt dòng, ghép đa tỉ lệ) ảnh hưởng thế nào tới độ chính xác, chi phí và độ trễ? Có sự đánh đổi nào giữa ba đại lượng này không?
- **RQ3.** Độ chính xác của các mô hình thay đổi thế nào theo độ dài văn bản, thể loại nội dung (bài văn, thơ–văn vần, bài luyện chữ) và chất lượng ảnh (độ nét, độ sáng, độ tương phản)?
- **RQ4.** Cần thiết kế quy trình đánh giá như thế nào để số liệu thu được phản ánh đúng năng lực nhận dạng của mô hình, không bị nhiễu bởi lỗi hạ tầng và giới hạn hạn mức của API?

Ba câu hỏi đầu là câu hỏi về *kết quả*; câu hỏi thứ tư là câu hỏi về *phương pháp*, và là điều kiện để ba câu hỏi đầu có câu trả lời đáng tin cậy.

## 1.4 Phát biểu bài toán

Phần này hình thức hoá bài toán đánh giá để các chương sau có một hệ ký hiệu thống nhất.

### Ký hiệu

Gọi $\mathcal{D} = \{(I_i, y_i)\}_{i=1}^{N}$ là tập dữ liệu gồm $N$ cặp, trong đó $I_i$ là ảnh một trang chữ viết tay và $y_i$ là văn bản chuẩn (ground truth) tương ứng, gồm nhiều dòng phân tách bằng ký tự xuống dòng. Gọi $\mathcal{M}$ là tập các VLM được đánh giá, $\mathcal{S} = \{\textsc{Full}, \textsc{LineChunk}, \textsc{Tiling}\}$ là tập các chiến lược xử lý ảnh đầu vào, và $p$ là câu lệnh (prompt) cùng chỉ dẫn hệ thống (system instruction) được giữ cố định trong suốt quá trình so sánh.

### Hàm nhận dạng

Với mỗi mô hình $m \in \mathcal{M}$ và chiến lược $s \in \mathcal{S}$, quá trình nhận dạng một ảnh là một ánh xạ

$$
\hat{y}_i^{(m,s)} = f_{m,s}(I_i;\, p), \tag{1.1}
$$

trong đó $f_{m,s}$ gồm hai phần: một phép biến đổi ảnh $T_s$ biến ảnh gốc thành một hoặc nhiều đầu vào gửi lên mô hình, và một phép gộp $G_s$ ghép các đầu ra lại thành một văn bản:

$$
f_{m,s}(I;\,p) = G_s\big(\{\, m(J, p_J) \;:\; J \in T_s(I) \,\}\big). \tag{1.2}
$$

Ba chiến lược tương ứng với ba cách chọn $(T_s, G_s)$:

- $\textsc{Full}$: $T(I) = \{I\}$, một yêu cầu duy nhất, $G$ là phép đồng nhất.
- $\textsc{LineChunk}$: $T(I) = \{I[b_1], \dots, I[b_K]\}$, trong đó $b_1,\dots,b_K$ là các hộp bao dòng do một mô hình phát hiện (detector) trả về, sắp theo thứ tự từ trên xuống; mỗi dòng là một yêu cầu; $G$ nối các kết quả bằng ký tự xuống dòng.
- $\textsc{Tiling}$: $T(I) = \{(I, I[t_1], \dots, I[t_R])\}$, tức ảnh toàn trang cùng $R$ mảnh phóng to được gửi **trong cùng một yêu cầu**; $G$ là phép đồng nhất.

### Độ đo

Chất lượng của một dự đoán được đo bằng tỉ lệ lỗi ký tự trên văn bản đã chuẩn hoá $\nu(\cdot)$ (chuẩn Unicode NFC, gộp khoảng trắng, chữ thường; chi tiết ở Mục 2.7):

$$
\mathrm{CER}\big(\hat{y}, y\big) = \frac{d_{\mathrm{L}}\big(\nu(\hat{y}),\, \nu(y)\big)}{|\nu(y)|}, \tag{1.3}
$$

với $d_{\mathrm{L}}$ là khoảng cách Levenshtein. Ở mức toàn tập, khoá luận dùng CER mức kho ngữ liệu (corpus-level, hay micro):

$$
\mathrm{CER}_{\text{corpus}}(m,s) = \frac{\sum_{i} d_{\mathrm{L}}\big(\nu(\hat{y}_i^{(m,s)}),\, \nu(y_i)\big)}{\sum_i |\nu(y_i)|}. \tag{1.4}
$$

Bên cạnh độ chính xác, mỗi cặp $(m,s)$ còn được đặc trưng bởi chi phí trung bình mỗi ảnh $C(m,s)$, quy đổi từ số token đầu vào và đầu ra theo bảng giá, và độ trễ $L(m,s)$, báo cáo bằng trung vị và phân vị 95.

### Ràng buộc

Việc đánh giá diễn ra dưới các ràng buộc của môi trường API. Gọi $k$ là một khoá API và $r_m$ là hạn mức số yêu cầu mỗi phút của mô hình $m$:

$$
\forall (k, m),\ \forall t:\quad \big|\{\text{yêu cầu gửi bằng khoá } k \text{ tới mô hình } m \text{ trong } [t-60\text{s},\, t)\}\big| \le r_{m}, \tag{1.5}
$$

cộng thêm hạn mức số yêu cầu mỗi ngày. Điều kiện công bằng yêu cầu mọi mô hình được so sánh trên cùng một tập chỉ số:

$$
\mathcal{I}_{\text{common}} = \bigcap_{m \in \mathcal{M}} \{\, i : \text{yêu cầu cho ảnh } i \text{ tới } m \text{ thành công} \,\}. \tag{1.6}
$$

### Tổng kết

Kết hợp các thành phần trên, bài toán của khoá luận là **ước lượng tin cậy bộ ba** $\big(\mathrm{CER}_{\text{corpus}},\, C,\, L\big)$ cho mọi cặp $(m, s) \in \mathcal{M} \times \mathcal{S}$ trên tập $\mathcal{I}_{\text{common}}$, dưới ràng buộc (1.5); qua đó xác định mô hình và chiến lược nằm trên biên Pareto giữa độ chính xác và chi phí, và giải thích nguyên nhân khác biệt thông qua phân tích lỗi. Khác với các bài toán tối ưu hoá mô hình thông thường, ở đây tham số của mô hình không thay đổi; đối tượng được thiết kế là *quy trình sử dụng mô hình*: chiến lược xử lý ảnh, câu lệnh, và quy trình đo.

## 1.5 Phạm vi nghiên cứu

Để đảm bảo tính khả thi trong khuôn khổ một khoá luận và tính trung thực học thuật, khoá luận giới hạn phạm vi như sau.

- **Dữ liệu:** bộ dữ liệu công khai `5CD-AI/Viet-Handwriting-flash2` trên HuggingFace [13], gồm khoảng một trăm nghìn ảnh trang chữ viết tay tiếng Việt kèm văn bản chuẩn. Đo trên một mẫu ngẫu nhiên 200 ảnh cho thấy toàn bộ ảnh có kích thước 448×448 điểm ảnh; số dòng mỗi trang có trung vị 16, phân vị 90 là 37 và lớn nhất là 90, tức mỗi dòng chỉ cao khoảng 12 đến 28 điểm ảnh. Các thí nghiệm so sánh chạy trên một tập con 3.000 ảnh được **chọn lọc** theo tiêu chí rõ ràng: văn bản chuẩn dài 150–800 ký tự và 6–30 dòng; tỉ lệ chữ cái có dấu tiếng Việt tối thiểu 12%; loại bỏ nhãn chứa công thức toán, nhiều chữ số hoặc có dấu hiệu nhãn rách mép; chỉ giữ ba thể loại thơ–văn vần, bài văn và luyện chữ; ảnh không mờ (phương sai Laplace ≥ 500), đủ tương phản (độ lệch chuẩn ≥ 28) và độ sáng trung bình trong khoảng 90–220; sau đó lấy 3.000 ảnh có điểm chất lượng tổng hợp cao nhất. Như vậy, kết quả của khoá luận phản ánh năng lực của mô hình trên **văn bản văn xuôi và văn vần tiếng Việt, ảnh chất lượng tốt**; kết luận không được suy rộng trực tiếp cho ảnh kém chất lượng hay nội dung toán học.
- **Mô hình:** ba VLM gọi qua Gemini API của Google: `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` (họ Gemini, mã nguồn đóng) và `gemma-4-31b-it` (họ Gemma, trọng số mở). Khoá luận không huấn luyện hay tinh chỉnh (fine-tune) mô hình nào; mọi mô hình được dùng ở chế độ không huấn luyện thêm.
- **Chiến lược đầu vào:** ba chiến lược nêu ở Mục 1.4. Bước phát hiện dòng trong chiến lược cắt dòng cũng dùng VLM (`gemini-3.1-flash-lite`) chứ không dùng mô hình phân đoạn cục bộ, để không đưa thêm phụ thuộc học máy nặng vào hệ thống.
- **Câu lệnh:** dùng một chỉ dẫn hệ thống chung và bộ câu lệnh theo thể loại nội dung; câu lệnh được giữ nguyên khi so sánh giữa các mô hình. Khoá luận không tối ưu câu lệnh riêng cho từng mô hình.
- **Hạ tầng:** hạn mức miễn phí của Gemini API, khoảng 5 yêu cầu mỗi phút cho mỗi cặp (khoá, mô hình); nhiều khoá được dùng đồng thời. Chi phí được *ước tính* theo bảng giá công bố tại thời điểm thực nghiệm, không phải số tiền thực trả.
- **Độ đo:** độ chính xác mức ký tự và mức âm tiết so với văn bản chuẩn. Khoá luận không đánh giá độ đúng về bố cục (vị trí từng dòng trên trang), không phạt khác biệt ngắt dòng và chữ hoa–thường, và không đánh giá chất lượng ngữ nghĩa ở mức cao hơn.

## 1.6 Đóng góp của khoá luận

Khoá luận có các đóng góp chính sau.

1. **Quy trình đánh giá VLM tái lập được cho OCR chữ viết tay.** Quy trình gọi API trực tiếp, lập lịch theo hạn mức của từng cặp (khoá, mô hình), phân biệt lỗi tạm thời (hết hạn mức phút), lỗi kéo dài (hết hạn mức ngày) và lỗi của cặp (khoá không có quyền với mô hình). Kết quả được ghi nối tiếp (append-only) sau từng ảnh nên có thể dừng và tiếp tục bất cứ lúc nào mà không mất dữ liệu, và luôn báo cáo trên tập ảnh giao giữa các mô hình.
2. **Bộ độ đo chuyên biệt cho tiếng Việt.** Bên cạnh CER, WER, NED thông dụng, khoá luận đưa vào CER không dấu và tỉ lệ lỗi do dấu để tách lỗi dấu thanh khỏi lỗi mặt chữ; chốt WER ở mức âm tiết để số liệu không phụ thuộc bộ tách từ; và phân loại tự động năm dạng thất bại để giải thích nguyên nhân sai.
3. **So sánh trực tiếp ba chiến lược xử lý ảnh đầu vào** cho VLM trên cùng tập ảnh, cùng câu lệnh và cùng độ đo, kèm phân tích đánh đổi giữa độ chính xác, số yêu cầu, chi phí và độ trễ. Chiến lược cắt dòng được hiện thực theo kiến trúc hai giai đoạn tách rời, cho phép kiểm tra chất lượng cắt dòng bằng mắt trước khi tiêu tốn hạn mức cho giai đoạn nhận dạng.
4. **Phân tích điểm mạnh, điểm yếu theo nhiều chiều**: độ dài văn bản, các thể loại nội dung được phân loại tự động từ văn bản chuẩn, và bốn thuộc tính chất lượng ảnh đo trực tiếp trên ảnh thật, kèm thí nghiệm làm suy giảm ảnh có kiểm soát để đo độ bền vững.

## 1.7 Cấu trúc khoá luận

Phần còn lại của khoá luận được tổ chức thành các chương sau:

- **Chương 1 — Giới thiệu.** Bối cảnh, khoảng trống nghiên cứu, mục tiêu, câu hỏi nghiên cứu, phát biểu bài toán, phạm vi và đóng góp.
- **Chương 2 — Cơ sở lý thuyết và các nghiên cứu liên quan.** Bài toán nhận dạng chữ viết tay và đặc thù tiếng Việt; tiến trình phát triển các phương pháp HTR; kiến trúc và cách sử dụng VLM; các chiến lược xử lý ảnh đầu vào; các độ đo đánh giá; và các nghiên cứu liên quan.
- **Chương 3 — Phương pháp và kiến trúc hệ thống.** Thiết kế chi tiết quy trình đánh giá, bộ lập lịch gọi API, ba chiến lược xử lý ảnh và cách tổ chức dữ liệu.
- **Chương 4 — Thực nghiệm và đánh giá.** Thiết lập thực nghiệm, kết quả, phân tích lỗi và thảo luận.
- **Kết luận.** Tổng kết kết quả, hạn chế và hướng phát triển.

---

# Chương 2. Cơ sở lý thuyết và các nghiên cứu liên quan

Chương này trình bày các kiến thức nền tảng cần thiết để hiểu phương pháp ở Chương 3. Mục 2.1 và 2.2 giới thiệu bài toán nhận dạng chữ viết tay và những khó khăn riêng của chữ viết tiếng Việt. Mục 2.3 tóm lược tiến trình phát triển các phương pháp HTR, từ cách tiếp cận truyền thống tới các mô hình học sâu. Mục 2.4 và 2.5 trình bày kiến trúc của VLM và các kỹ thuật sử dụng chúng qua câu lệnh. Mục 2.6 phân tích các chiến lược xử lý ảnh đầu vào. Mục 2.7 và 2.8 trình bày hệ thống độ đo và cách đánh giá độ bền vững. Mục 2.9 trình bày các khái niệm về hạn mức API ảnh hưởng tới thiết kế thực nghiệm. Cuối cùng, Mục 2.10 tổng hợp các nghiên cứu liên quan và định vị khoá luận.

## 2.1 Bài toán nhận dạng chữ viết tay

### 2.1.1 Khái niệm và phân loại

Nhận dạng ký tự quang học (OCR) là bài toán chuyển ảnh chứa chữ thành chuỗi ký tự máy tính xử lý được. Khi chữ trong ảnh là chữ viết tay, bài toán được gọi là nhận dạng chữ viết tay (HTR). Plamondon và Srihari [1] phân biệt hai dạng:

- **Trực tuyến (online):** tín hiệu đầu vào là quỹ đạo của đầu bút theo thời gian, thu từ bảng vẽ điện tử hoặc màn hình cảm ứng. Thông tin về thứ tự và hướng nét giúp bài toán dễ hơn đáng kể.
- **Ngoại tuyến (offline):** đầu vào chỉ là ảnh tĩnh của trang giấy, thu bằng máy quét hoặc máy ảnh. Mọi thông tin động của nét bút đã mất. Khoá luận thuộc dạng này.

Theo đơn vị nhận dạng, HTR ngoại tuyến lại chia thành các mức: ký tự rời, từ, dòng, đoạn và toàn trang. Đơn vị càng lớn thì mô hình càng phải tự giải quyết thêm các bài toán phụ: tách từ khỏi dòng, tách dòng khỏi trang, xác định thứ tự đọc. Phần lớn các hệ thống HTR học sâu kinh điển làm việc ở **mức dòng**, và giả định đã có một bước phân đoạn trang thành dòng từ trước [3]. Các hệ thống gần đây bắt đầu hướng tới nhận dạng **mức đoạn và mức trang** trực tiếp [14][15], và VLM tự nhiên thuộc nhóm này.

### 2.1.2 Các thách thức của chữ viết tay

Các nguồn khó khăn chính của HTR ngoại tuyến có thể nhóm thành bốn loại:

1. **Biến thiên giữa người viết và trong cùng người viết:** hình dạng, độ nghiêng, kích thước, khoảng cách ký tự thay đổi rất lớn. Cùng một chữ "a" có thể được viết theo nhiều cách hoàn toàn khác nhau.
2. **Nét liền và chồng lấn:** chữ thường được viết liền nét nên không có ranh giới rõ giữa các ký tự; phần nhô lên của chữ ở dòng dưới (nét của "h", "k", "l") và phần kéo xuống của chữ ở dòng trên (nét của "g", "y", "p") có thể chạm nhau, khiến việc tách dòng trở nên khó.
3. **Nhiễu của trang viết:** dòng kẻ, ô li, lề, vết bẩn, mực thấm qua mặt sau, gạch xoá, viết chèn, chữ bị cắt ở mép ảnh.
4. **Điều kiện thu nhận ảnh:** ảnh chụp bằng điện thoại thường bị mờ do rung, thiếu sáng hoặc sáng không đều, nghiêng phối cảnh, nén JPEG mạnh.

Một đặc điểm quan trọng của chữ viết tay là con người đọc được chữ viết tháu nhờ **ngữ cảnh ngôn ngữ**: nhìn thấy "tôi đi h…" thì dễ đoán từ tiếp theo là "học". Đây chính là lý do các mô hình có thành phần ngôn ngữ mạnh — từ mô hình ngôn ngữ n-gram gắn vào bộ giải mã CTC tới mô hình ngôn ngữ lớn — thường vượt trội ở chữ viết tay. Đồng thời, đây cũng là nguồn gốc của một loại lỗi nguy hiểm: mô hình "sửa hộ" người viết, thay chữ sai chính tả bằng chữ đúng, hoặc bịa ra nội dung hợp lý nhưng không có trong ảnh. Với mục đích số hoá trung thực, cả hai hành vi này đều là lỗi.

## 2.2 Đặc thù của chữ viết tiếng Việt

### 2.2.1 Hệ thống chữ cái, dấu phụ và dấu thanh

Chữ Quốc ngữ dùng bảng chữ cái Latinh mở rộng gồm 29 chữ cái, trong đó có 12 nguyên âm đơn (a, ă, â, e, ê, i, o, ô, ơ, u, ư, y). Bảy chữ ă, â, ê, ô, ơ, ư, đ được tạo từ chữ Latinh gốc bằng **dấu phụ** (dấu mũ, dấu trăng, dấu móc, gạch ngang). Ngoài ra, tiếng Việt có sáu thanh điệu, trong đó thanh ngang không có dấu, năm thanh còn lại được ghi bằng **dấu thanh** đặt trên hoặc dưới nguyên âm: sắc (´), huyền (`), hỏi (ˀ), ngã (˜), nặng (.). Kết hợp 12 nguyên âm với sáu thanh cho ra 72 dạng chữ thường khác nhau của nguyên âm, trong đó nhiều dạng mang tới hai dấu cùng lúc (ví dụ "ệ", "ở", "ữ").

Hệ quả đối với nhận dạng:

- **Không gian nhãn lớn:** bộ ký tự cần nhận dạng lớn hơn nhiều so với tiếng Anh; nhiều lớp chỉ khác nhau ở một nét nhỏ.
- **Thông tin nằm ở nét nhỏ:** dấu thanh thường chỉ chiếm vài điểm ảnh. Trong một ảnh 448×448 chứa hơn 30 dòng, mỗi dòng cao khoảng 12 điểm ảnh, dấu thanh có thể chỉ còn một hai điểm ảnh — rất dễ bị mất khi mô hình giảm độ phân giải ảnh ở bước mã hoá.
- **Cặp dễ nhầm:** trong chữ viết tay, dấu hỏi và dấu ngã, dấu sắc và dấu huyền, "ơ" và "o", "ư" và "u", "d" và "đ" thường bị viết lẫn hoặc rất khó phân biệt. Ngoài ra còn các cặp nét dễ nhầm chung của chữ Latinh viết tay như u–n, o–a, c–e, r–v, h–b, và các cặp phụ âm ghép ch–nh, th–nh.
- **Dấu mang nghĩa:** khác với tiếng Pháp hay tiếng Đức, nơi mất dấu phần lớn vẫn đọc hiểu được, ở tiếng Việt mất hoặc sai dấu làm đổi nghĩa từ, nên lỗi dấu không thể bỏ qua khi đánh giá.

### 2.2.2 Biểu diễn Unicode

Mỗi ký tự có dấu của tiếng Việt có thể được mã hoá theo hai cách trong Unicode:

- **Dựng sẵn (precomposed):** một điểm mã duy nhất, ví dụ "ế" là U+1EBF.
- **Tổ hợp (decomposed):** chữ gốc cộng các dấu kết hợp, ví dụ "ế" = "e" (U+0065) + dấu mũ (U+0302) + dấu sắc (U+0301).

Hai cách hiển thị giống hệt nhau nhưng là hai chuỗi khác nhau về mặt máy tính. Nếu văn bản chuẩn dùng dạng dựng sẵn còn mô hình trả về dạng tổ hợp (hoặc ngược lại), phép so sánh chuỗi sẽ báo lỗi ở những ký tự thực ra đã được đọc đúng. Chuẩn Unicode định nghĩa hai dạng chuẩn hoá chính tắc: NFC (ưu tiên dạng dựng sẵn) và NFD (tách hết thành dạng tổ hợp). Vì vậy, **chuẩn hoá NFC cho cả dự đoán lẫn văn bản chuẩn là bước bắt buộc** trước khi tính bất kỳ độ đo nào. Ngược lại, dạng NFD lại hữu ích để **bỏ dấu**: tách chuỗi thành NFD, loại mọi ký tự thuộc lớp dấu kết hợp, rồi ghép lại bằng NFC, cộng thêm quy đổi riêng "đ" → "d" (vì "đ" không phân rã thành "d" cộng một dấu kết hợp trong Unicode). Đây là cơ sở của độ đo CER không dấu ở Mục 2.7.3.

### 2.2.3 Âm tiết và từ

Tiếng Việt là ngôn ngữ đơn lập, chữ viết tách rời theo **âm tiết**: "học sinh" gồm hai âm tiết cách nhau bởi khoảng trắng, dù về mặt ngữ nghĩa là một từ ghép. Muốn xác định ranh giới từ ghép phải dùng một bộ tách từ (word segmenter) riêng, mà các bộ này có sai số và mỗi bộ cho kết quả một khác. Điều này ảnh hưởng trực tiếp tới độ đo WER (Mục 2.7.4).

## 2.3 Tiến trình phát triển các phương pháp nhận dạng chữ viết tay

### 2.3.1 Cách tiếp cận truyền thống

Các hệ thống OCR truyền thống được xây dựng thành một chuỗi các bước thiết kế thủ công: tiền xử lý (nhị phân hoá, khử nhiễu, khử nghiêng), phân đoạn trang thành dòng rồi thành từ và ký tự, trích đặc trưng (đường viền, mật độ điểm ảnh theo vùng, đặc trưng hướng), và phân loại từng ký tự. Với chữ viết tay, bước tách ký tự thường thất bại vì chữ viết liền nét, nên các hệ thống thời kỳ này chuyển sang mô hình hoá cả dòng bằng mô hình Markov ẩn (Hidden Markov Model — HMM) trên chuỗi đặc trưng trích theo cửa sổ trượt ngang, tránh được việc phải cắt ký tự tường minh [1]. Tesseract [16] là ví dụ tiêu biểu cho một động cơ OCR truyền thống mã nguồn mở, cho kết quả tốt với chữ in rõ nét nhưng kém với chữ viết tay.

Điểm yếu chung của nhóm phương pháp này là sai số lan truyền giữa các bước: một lỗi ở bước phân đoạn không thể được sửa ở bước nhận dạng phía sau.

### 2.3.2 Mạng hồi quy và hàm mất mát CTC

Bước ngoặt đầu tiên của học sâu trong HTR đến từ việc kết hợp mạng hồi quy với hàm mất mát phân loại thời gian liên kết (Connectionist Temporal Classification — CTC) do Graves và cộng sự đề xuất [2]. Kiến trúc CRNN [3] gồm ba phần: các lớp tích chập (CNN) biến ảnh dòng thành một chuỗi véc-tơ đặc trưng theo chiều ngang, các lớp LSTM hai chiều [17] mô hình hoá ngữ cảnh dọc theo chuỗi, và một lớp phân loại cho ra phân phối xác suất trên bảng ký tự mở rộng (thêm ký hiệu rỗng "−") tại mỗi bước thời gian.

Gọi $\mathbf{x}$ là chuỗi đặc trưng độ dài $T$ và $\mathbf{y}$ là chuỗi nhãn đích. CTC định nghĩa một ánh xạ $\mathcal{B}$ gộp các ký tự lặp liền nhau rồi xoá ký hiệu rỗng, ví dụ $\mathcal{B}(\text{"hh−oo−c"}) = \text{"hoc"}$. Xác suất của nhãn đích là tổng xác suất của mọi đường căn chỉnh $\pi$ ánh xạ về nó:

$$
p(\mathbf{y}\mid\mathbf{x}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p(\pi_t \mid \mathbf{x}). \tag{2.1}
$$

Tổng này được tính hiệu quả bằng quy hoạch động (thuật toán tiến–lùi), và hàm mất mát là $-\log p(\mathbf{y}\mid\mathbf{x})$. Ưu điểm lớn nhất của CTC là **không cần căn chỉnh ký tự với vị trí trong ảnh** khi gán nhãn: chỉ cần ảnh dòng và chuỗi văn bản của dòng đó. Hạn chế là CTC giả định các bước thời gian độc lập có điều kiện với nhau, nên không tự mô hình hoá được ngôn ngữ; người ta thường phải ghép thêm một mô hình ngôn ngữ ở bước giải mã.

### 2.3.3 Cơ chế chú ý và kiến trúc Transformer

Thay vì CTC, một hướng khác dùng kiến trúc mã hoá–giải mã với cơ chế chú ý (attention): bộ giải mã sinh từng ký tự, mỗi bước "nhìn" vào vùng liên quan của ảnh. Kiến trúc Transformer [18] đẩy ý tưởng này tới cùng bằng cách thay hoàn toàn mạng hồi quy bằng cơ chế tự chú ý (self-attention). Với các ma trận truy vấn $Q$, khoá $K$ và giá trị $V$:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V, \tag{2.2}
$$

trong đó $d_k$ là số chiều của véc-tơ khoá. Chú ý đa đầu (multi-head attention) chạy song song nhiều phép chú ý trên các phép chiếu khác nhau rồi ghép kết quả. Bộ giải mã Transformer sinh chuỗi theo kiểu tự hồi quy (autoregressive): ký tự tại bước $t$ được sinh có điều kiện trên ảnh và mọi ký tự đã sinh trước đó, nhờ vậy mô hình **tự học được mô hình ngôn ngữ** từ dữ liệu.

Vision Transformer (ViT) [19] áp dụng Transformer trực tiếp cho ảnh: ảnh được chia thành các mảnh (patch) vuông kích thước $P\times P$, mỗi mảnh được chiếu tuyến tính thành một véc-tơ và cộng mã hoá vị trí, rồi toàn bộ chuỗi mảnh đi qua các lớp Transformer. Với ảnh $H\times W$, số mảnh là $HW/P^2$; ví dụ ảnh 448×448 với $P=14$ cho $32\times 32 = 1024$ mảnh. Nếu một dòng chữ chỉ cao 14 điểm ảnh, toàn bộ chiều cao dòng — kể cả dấu thanh — chỉ nằm gọn trong *một hàng mảnh*, cho thấy vì sao độ phân giải đầu vào là nút thắt với chữ nhỏ dày đặc. TrOCR [4] kết hợp một bộ mã hoá ViT được tiền huấn luyện với một bộ giải mã Transformer văn bản được tiền huấn luyện, đạt kết quả hàng đầu trên các bộ dữ liệu chữ viết tay mức dòng như IAM [20].

### 2.3.4 Nhận dạng mức trang và mô hình không dùng OCR trung gian

Các mô hình kể trên đều cần ảnh dòng làm đầu vào, tức cần một bước phân đoạn dòng từ trước. Bluche [14] là một trong những công trình đầu tiên đề xuất phân đoạn dòng ngầm bằng cơ chế chú ý để nhận dạng cả đoạn văn; DAN [15] mở rộng lên toàn trang, dùng một bộ giải mã Transformer đọc lần lượt các dòng mà không cần hộp bao dòng. Song song với đó, các mô hình "không dùng OCR" (OCR-free) cho tài liệu như Donut [21] và Nougat [22] được huấn luyện để biến trực tiếp ảnh tài liệu thành văn bản có cấu trúc. Điểm chung của nhóm này là chuyển trách nhiệm xác định thứ tự đọc và ranh giới dòng vào bên trong mô hình — đúng như cách VLM hoạt động.

### 2.3.5 Nhận dạng chữ viết tay tiếng Việt

Ở Việt Nam, các nghiên cứu HTR chủ yếu đi theo hướng mô hình chuyên biệt mức dòng. Thư viện mã nguồn mở VietOCR [23] cung cấp các mô hình dựa trên CNN kết hợp Transformer hoặc Seq2Seq, được dùng rộng rãi cho cả chữ in và chữ viết tay tiếng Việt ở mức dòng. Nguyễn và cộng sự [10] công bố bộ dữ liệu UIT-HWDB cho nhận dạng chữ viết tay tiếng Việt không ràng buộc ở mức từ và mức dòng. Các công trình này đều cần dữ liệu gán nhãn mức dòng và một bước cắt dòng riêng; chưa có công trình nào đánh giá VLM trên trang viết tay tiếng Việt ở quy mô hàng nghìn ảnh.

## 2.4 Mô hình ngôn ngữ thị giác lớn

### 2.4.1 Kiến trúc tổng quát

Một VLM hiện đại thường gồm ba khối [6][7]:

1. **Bộ mã hoá thị giác (vision encoder):** thường là một ViT được tiền huấn luyện bằng học đối sánh ảnh–văn bản như CLIP [24], biến ảnh thành một chuỗi véc-tơ đặc trưng.
2. **Bộ chiếu (projector, connector):** một mạng nhỏ (vài lớp tuyến tính hoặc một khối chú ý chéo) chiếu các véc-tơ thị giác vào không gian nhúng của mô hình ngôn ngữ, biến chúng thành các "token thị giác".
3. **Mô hình ngôn ngữ lớn (LLM):** một bộ giải mã Transformer tự hồi quy nhận chuỗi gồm token thị giác xen với token văn bản của câu lệnh, rồi sinh câu trả lời.

Gọi $\mathbf{v} = (v_1,\dots,v_n)$ là các token thị giác, $\mathbf{q}$ là token của câu lệnh và chỉ dẫn hệ thống. Mô hình sinh câu trả lời $\mathbf{a} = (a_1,\dots,a_L)$ theo phân phối

$$
p_\theta(\mathbf{a}\mid \mathbf{v}, \mathbf{q}) = \prod_{t=1}^{L} p_\theta\big(a_t \mid \mathbf{v}, \mathbf{q}, a_{<t}\big). \tag{2.3}
$$

Công thức (2.3) cho thấy mỗi token đầu ra phụ thuộc vào **toàn bộ** các token đã sinh trước đó. Khi chép lại một trang dài, mô hình phải "nhớ" mình đang ở dòng thứ mấy chỉ thông qua chính văn bản đã sinh; nếu hai dòng có phần mở đầu giống nhau, mô hình có thể nhảy nhầm dòng, lặp lại một dòng, hoặc bỏ qua một dòng. Đây là cơ sở lý thuyết cho giả thuyết rằng cắt dòng có thể giúp giảm các lỗi này (Mục 2.6.2).

VLM được huấn luyện qua nhiều giai đoạn: tiền huấn luyện trên lượng lớn cặp ảnh–văn bản và tài liệu đan xen ảnh–văn bản [6], rồi tinh chỉnh theo chỉ dẫn (instruction tuning) trên các cặp câu hỏi–trả lời về ảnh [7]. Nhờ lượng tài liệu có chữ trong dữ liệu huấn luyện, VLM học được năng lực đọc chữ như một kỹ năng "nổi lên", không cần huấn luyện riêng cho OCR.

### 2.4.2 Độ phân giải ảnh và token hoá ảnh

Bộ mã hoá thị giác thường làm việc ở độ phân giải cố định (ví dụ 224, 336 hoặc 448 điểm ảnh mỗi cạnh). Ảnh lớn hơn bị thu nhỏ, và chi tiết nhỏ như dấu thanh bị mất. Để khắc phục, nhiều VLM áp dụng kỹ thuật **chia ô độ phân giải cao**: ảnh gốc được chia thành các ô, mỗi ô được mã hoá riêng ở độ phân giải gốc của bộ mã hoá, đồng thời một bản thu nhỏ của toàn ảnh được mã hoá để giữ bố cục tổng thể. Các biến thể của ý tưởng này xuất hiện trong dòng LLaVA [11] và Monkey [12]. Hệ quả là số token thị giác — và do đó chi phí — tăng theo kích thước ảnh. Các nhà cung cấp API thương mại thường không công bố chính xác cách chia ô bên trong; người dùng chỉ quan sát được số token đầu vào được tính tiền.

Chiến lược ghép đa tỉ lệ khảo sát trong khoá luận (Mục 2.6.3) có thể xem như một cách **chủ động thực hiện ý tưởng chia ô ở phía người dùng**: thay vì trông chờ mô hình tự chia ô, ta tự cắt và phóng to các vùng của trang rồi gửi kèm ảnh toàn trang.

### 2.4.3 Các họ mô hình Gemini và Gemma

**Gemini** là họ mô hình đa phương thức của Google [25], được thiết kế để xử lý đồng thời văn bản, ảnh, âm thanh và video ngay từ khâu tiền huấn luyện, với ngữ cảnh rất dài [9]. Họ mô hình này có nhiều cấp kích thước; các phiên bản "Flash" và "Flash-Lite" được tối ưu cho độ trễ thấp và chi phí thấp, phù hợp với tác vụ xử lý khối lượng lớn như OCR hàng loạt. Gemini được cung cấp qua API dạng dịch vụ, không công bố trọng số. Một năng lực đáng chú ý của Gemini là **định vị đối tượng (grounding)**: khi được yêu cầu, mô hình có thể trả về hộp bao `box_2d` dưới dạng $[y_{\min}, x_{\min}, y_{\max}, x_{\max}]$ — lưu ý thứ tự trục tung đứng trước — chuẩn hoá về khoảng 0–1000 theo từng chiều một cách độc lập, không giữ tỉ lệ ảnh. Quy đổi về toạ độ điểm ảnh phải làm riêng từng chiều: $x_{\text{px}} = x/1000 \cdot W$, $y_{\text{px}} = y/1000 \cdot H$. Khoá luận tận dụng năng lực này cho bước phát hiện dòng.

**Gemma** là họ mô hình trọng số mở của Google, xây dựng từ cùng nền tảng nghiên cứu với Gemini [26]. Các phiên bản gần đây của Gemma bổ sung khả năng nhận ảnh đầu vào. Vì trọng số được công bố, Gemma có thể được triển khai cục bộ — một ưu điểm quan trọng khi tài liệu cần số hoá có tính nhạy cảm, không được gửi ra ngoài. Trong khoá luận, Gemma được gọi qua cùng API với Gemini để đảm bảo cùng điều kiện so sánh.

### 2.4.4 Mô hình có suy luận nội tại

Nhiều VLM thế hệ mới hỗ trợ chế độ **suy luận (thinking)**: trước khi đưa ra câu trả lời cuối, mô hình sinh một chuỗi token suy nghĩ nội bộ để phân tích bài toán. Mức độ suy luận có thể được điều chỉnh qua tham số của API. Suy luận thường cải thiện chất lượng ở các tác vụ khó, nhưng các token suy nghĩ **được tính tiền như token đầu ra** và làm tăng độ trễ. Với OCR, câu hỏi đặt ra là phần chi phí tăng thêm có tương xứng với độ chính xác tăng thêm hay không. Vì vậy, khoá luận tách riêng số token suy nghĩ ra khỏi số token câu trả lời khi báo cáo chi phí. Cũng cần lưu ý rằng không phải mô hình nào cũng hỗ trợ tham số điều chỉnh mức suy luận; với các mô hình như vậy, câu lệnh dạng chuỗi suy luận (Mục 2.5.2) là cách duy nhất để khuyến khích mô hình phân tích kỹ trước khi trả lời.

## 2.5 Kỹ thuật sử dụng VLM qua câu lệnh cho bài toán OCR

### 2.5.1 Chỉ dẫn hệ thống và câu lệnh không mẫu

Với VLM, "lập trình" hành vi mô hình được thực hiện qua văn bản: **chỉ dẫn hệ thống** (system instruction) đặt vai trò và các nguyên tắc chung, còn **câu lệnh** (prompt) mô tả nhiệm vụ cụ thể cho từng yêu cầu. Cách dùng không kèm ví dụ mẫu gọi là không mẫu (zero-shot); kèm vài ví dụ gọi là ít mẫu (few-shot) [27]. Với OCR ảnh, cách dùng ít mẫu tốn thêm rất nhiều token (mỗi ví dụ là một ảnh kèm văn bản) nên khoá luận dùng câu lệnh không mẫu.

Với bài toán OCR, câu lệnh ảnh hưởng trực tiếp tới con số đo được theo những cách không liên quan tới năng lực đọc chữ của mô hình. Ví dụ điển hình là **lời dẫn** (preamble): dù được yêu cầu "chỉ trả về văn bản", mô hình vẫn có thể mở đầu bằng câu "Dưới đây là nội dung được chép lại từ ảnh:" hoặc bọc kết quả trong khối mã markdown. Toàn bộ phần thừa này bị tính là ký tự chèn, làm CER tăng vọt dù phần chữ được đọc hoàn toàn đúng. Vì vậy, chỉ dẫn hệ thống phải quy định rõ định dạng đầu ra (chỉ văn bản thuần, không lời chào, không giải thích, không markdown), và các nguyên tắc trung thực (giữ nguyên lỗi chính tả, chữ viết tắt, dấu câu, cách xuống dòng; không biên tập, không suy đoán chữ không có nét trong ảnh). Câu lệnh và chỉ dẫn hệ thống phải được **giữ nguyên** khi so sánh giữa các mô hình; nếu không, con số của các mô hình không so được với nhau.

### 2.5.2 Chuỗi suy luận và câu lệnh theo thể loại

Kỹ thuật chuỗi suy luận (Chain-of-Thought — CoT) [28][29] khuyến khích mô hình trình bày các bước trung gian trước khi trả lời. Với OCR chữ viết tay tiếng Việt, câu lệnh có thể liệt kê các bước: quét bố cục từ trên xuống, nhận diện tiêu đề và các ô thông tin; soi kỹ các cặp nét dễ nhầm (u–n, o–a, d–đ, ch–nh); phân biệt năm dấu thanh và các dấu mũ, dấu móc; dùng ngữ cảnh để đoán chữ viết tháu nhưng giữ nguyên lỗi chính tả của người viết; và cuối cùng rà soát để không bỏ sót, không lặp và không bịa thêm dòng nào.

Ngoài ra, nội dung trang viết có nhiều thể loại với đặc điểm khác nhau: thơ cần giữ đúng ngắt dòng theo câu thơ, bài toán cần giữ công thức ở dạng văn bản thô (ví dụ "x^2", "2/3") thay vì chuyển sang LaTeX, bài tập viết có các cụm lặp lại mà mô hình dễ "tóm gọn", văn bản hành chính có tiêu đề, số hiệu và ô thông tin ở đầu trang dễ bị bỏ sót. Một câu lệnh chung khó xử lý tốt mọi thể loại; do đó có thể phân loại ảnh theo thể loại rồi dùng câu lệnh riêng cho từng loại. Khoá luận phân loại thể loại dựa trên văn bản chuẩn bằng các quy tắc từ khoá và thống kê (tỉ lệ từ lặp, mật độ ký hiệu toán, tỉ lệ từ tiếng Anh, độ dài dòng trung bình), thành tám nhóm: luyện chữ, tiếng Anh, hành chính, toán–khoa học, thơ–văn vần, bài văn, ghi chú ngắn và văn bản chung. Việc phân loại dựa trên văn bản chuẩn chỉ phục vụ phân tích trong thực nghiệm; trong ứng dụng thực tế không có văn bản chuẩn, và khi đó cần một bước phân loại dựa trên ảnh hoặc dùng câu lệnh chung.

### 2.5.3 Đầu ra có cấu trúc

Khi cần mô hình trả về dữ liệu có cấu trúc — như danh sách hộp bao dòng — câu lệnh yêu cầu mô hình xuất đúng một mảng JSON theo mẫu cho trước. Tuy nhiên, đầu ra của mô hình về bản chất vẫn là văn bản tự do: mô hình có thể bọc JSON trong khối mã markdown, trả thiếu dấu ngoặc, trả hộp theo từng từ thay vì từng dòng, hoặc nhầm thứ tự trục toạ độ. Do đó, phía sử dụng luôn cần một lớp phân tích cú pháp phòng vệ: bóc phần mảng JSON ra khỏi văn bản, loại các phần tử sai định dạng hoặc ngoài miền giá trị, và có phương án dự phòng khi toàn bộ đầu ra không dùng được. Một điểm dễ bị bỏ qua là chỉ dẫn hệ thống dành cho OCR ("chỉ trả về văn bản đọc được") **mâu thuẫn** với yêu cầu trả JSON toạ độ; bước phát hiện dòng vì thế phải dùng một chỉ dẫn hệ thống riêng.

### 2.5.4 Hiện tượng ảo giác trong OCR

Ảo giác (hallucination) là hiện tượng mô hình sinh nội dung trôi chảy, hợp lý về ngôn ngữ nhưng không có căn cứ trong đầu vào [30]. Trong OCR, ảo giác biểu hiện dưới nhiều dạng: thêm câu không có trong ảnh, "hoàn thiện" một câu bị cắt ở mép ảnh, sửa lỗi chính tả của người viết, lặp một dòng nhiều lần, hoặc với ảnh khó đọc thì bịa ra cả một đoạn. Ảo giác nguy hiểm hơn lỗi nhận dạng thông thường vì văn bản sinh ra trông hoàn toàn hợp lý, người dùng khó phát hiện nếu không đối chiếu với ảnh. Vì vậy, hệ thống độ đo của khoá luận có bước phân loại dạng thất bại để phát hiện riêng các trường hợp này (Mục 2.7.7).

## 2.6 Các chiến lược xử lý ảnh đầu vào

Cùng một mô hình và cùng một câu lệnh, cách chuẩn bị ảnh trước khi gửi lên có thể thay đổi đáng kể kết quả. Mục này phân tích ba chiến lược được khảo sát.

### 2.6.1 Chiến lược toàn trang

Cách đơn giản nhất là gửi nguyên ảnh trang trong một yêu cầu duy nhất. Ưu điểm: chi phí thấp nhất (một yêu cầu mỗi trang), mô hình thấy toàn bộ ngữ cảnh nên có thể dùng nội dung dòng trên để đoán dòng dưới, và không phụ thuộc vào bất kỳ bước phân đoạn nào. Nhược điểm: theo công thức (2.3), mô hình phải tự duy trì thứ tự của tất cả các dòng trong một lần sinh dài, và với trang dày chữ thì mỗi dòng chỉ chiếm một phần rất nhỏ của ảnh, khiến chi tiết như dấu thanh dễ bị mất ở bước mã hoá thị giác (Mục 2.4.2).

### 2.6.2 Chiến lược cắt dòng

Chiến lược cắt dòng mô phỏng lại quy trình HTR kinh điển: trước tiên phân đoạn trang thành các dòng, sau đó nhận dạng từng dòng độc lập và ghép kết quả theo thứ tự từ trên xuống.

**Phân đoạn dòng** có thể thực hiện theo nhiều cách:

- **Chiếu histogram (projection profile):** cộng số điểm ảnh tối theo từng hàng; các vùng có tổng thấp là khoảng trống giữa hai dòng. Cách này nhanh nhưng thất bại khi dòng nghiêng, dòng cong hoặc các dòng chạm nhau.
- **Mô hình phân đoạn học sâu:** các mạng phát hiện văn bản hoặc phân đoạn đường cơ sở (baseline) được huấn luyện riêng, cho kết quả tốt nhưng là một phụ thuộc học máy nặng cần triển khai cục bộ.
- **Định vị bằng VLM:** yêu cầu chính VLM trả về hộp bao của từng dòng (Mục 2.4.3). Cách này không cần huấn luyện hay triển khai thêm mô hình, nhưng độ chính xác của hộp phụ thuộc vào khả năng định vị của mô hình, vốn không được thiết kế riêng cho chữ viết tay dày đặc; mô hình có thể bỏ sót dòng ngắn, dòng sát mép, hoặc trả hộp theo từ. Một cách giảm bỏ sót là chạy hai lượt: lượt đầu phát hiện, lượt sau đưa lại số dòng đã tìm được và yêu cầu mô hình rà soát các dòng còn thiếu.

Sau khi có hộp bao, cần một số bước hậu xử lý hình học: loại hộp quá thấp (chấm mực, nét thừa) hoặc quá cao (hộp phủ cả trang), **gộp các hộp chồng lấn nhiều theo trục dọc** (trường hợp mô hình trả hộp theo từng từ thay vì từng dòng), sắp xếp theo toạ độ dọc, và **nới rộng hộp** (padding) một tỉ lệ theo chiều cao dòng để không cắt mất dấu thanh phía trên và nét móc phía dưới. Với hai hộp có khoảng dọc $[y_0, y_1]$ và $[y'_0, y'_1]$, chiều cao tương ứng $h$ và $h'$, tiêu chí gộp cùng dòng có dạng

$$
\min(y_1, y'_1) - \max(y_0, y'_0) \;>\; \rho \cdot \min(h, h'), \tag{2.4}
$$

trong đó $\rho$ là ngưỡng tỉ lệ chồng lấn (ví dụ 0,5). Bước gộp này không chỉ là để kết quả gọn: nếu thiếu nó, một lần mô hình hiểu sai câu lệnh và trả hộp theo từ sẽ sinh ra hàng trăm ảnh cắt cho một trang, và giai đoạn nhận dạng phía sau sẽ tiêu hết hạn mức chỉ trong vài phút.

Về lý thuyết, cắt dòng giúp mô hình chỉ phải đọc một dòng ngắn tại một thời điểm, loại bỏ nguồn gốc của lỗi bỏ dòng và lặp dòng, đồng thời dòng được phóng to lên kích thước ảnh đầu vào của mô hình nên chi tiết nét rõ hơn. Tuy nhiên, chiến lược này có ba cái giá: (i) **mất ngữ cảnh** giữa các dòng, nên mô hình không thể dùng dòng trước để đoán từ viết tháu ở dòng sau; (ii) **số yêu cầu tăng** bằng số dòng mỗi trang — với trung vị 16 dòng, chi phí và áp lực lên hạn mức tăng hơn mười lần; (iii) **sai số lan truyền** từ bước phân đoạn: một dòng bị bỏ sót ở bước phát hiện là một dòng mất hẳn trong kết quả, và một hộp cắt lẹm sang dòng kế bên sẽ sinh chữ thừa. Ngoài ra, khi ảnh gốc đã nhỏ (448×448) và dòng chỉ cao 12–28 điểm ảnh, phóng to một dải ảnh như vậy không tạo thêm thông tin mới so với khi dải đó nằm trong ảnh gốc — độ phân giải thông tin của dải vẫn bị giới hạn bởi ảnh gốc. Do các yếu tố ngược chiều này, hiệu quả thực của chiến lược cắt dòng cần được kiểm chứng bằng thực nghiệm chứ không thể suy ra từ lý thuyết.

### 2.6.3 Chiến lược ghép đa tỉ lệ

Chiến lược ghép đa tỉ lệ (multi-scale tiling) kết hợp ưu điểm của hai cách trên. Ảnh trang được cắt theo lưới hình học thuần tuý thành $R$ dải ngang (ví dụ hai dải: nửa trên và nửa dưới), các dải gối đầu nhau một tỉ lệ $\omega$ (ví dụ 15%) để dòng nằm ở ranh giới không bị cắt đôi mà luôn xuất hiện trọn vẹn ở ít nhất một dải. Với ảnh chiều cao $H$, $R$ dải và tỉ lệ gối đầu $\omega$ tính theo chiều cao dải, chiều cao mỗi dải $h$ thoả mãn

$$
R\,h - (R-1)\,\omega h = H \quad\Longrightarrow\quad h = \frac{H}{R - (R-1)\,\omega}. \tag{2.5}
$$

Ví dụ, với $H = 448$, $R = 2$ và $\omega = 0{,}15$, mỗi dải cao khoảng $448/1{,}85 \approx 242$ điểm ảnh, và hai dải chồng lên nhau khoảng 36 điểm ảnh — đủ chứa trọn một đến hai dòng chữ.

Sau đó, **ảnh toàn trang và các dải phóng to được gửi cùng nhau trong một yêu cầu duy nhất**, tận dụng khả năng nhận nhiều ảnh đầu vào của VLM. Ảnh toàn trang cung cấp bố cục, thứ tự dòng và ngữ cảnh xuyên suốt; các dải phóng to cung cấp chi tiết nét và dấu thanh. Câu lệnh phải nói rõ vai trò của từng ảnh và yêu cầu mô hình không đọc lặp các dòng nằm ở vùng gối đầu.

So với cắt dòng, ghép đa tỉ lệ **không phụ thuộc bộ phát hiện dòng**, giữ nguyên số yêu cầu là một mỗi trang, và không làm mất ngữ cảnh. Cái giá là số token đầu vào tăng (thêm $R$ ảnh) và rủi ro mô hình đọc lặp ở vùng gối đầu. Bảng 2.1 tóm tắt so sánh định tính giữa ba chiến lược.

**Bảng 2.1.** So sánh định tính ba chiến lược xử lý ảnh đầu vào

| Tiêu chí | Toàn trang | Cắt dòng | Ghép đa tỉ lệ |
|---|---|---|---|
| Số yêu cầu mỗi trang | 1 | 1–2 (phát hiện) + số dòng | 1 |
| Phụ thuộc bộ phát hiện dòng | Không | Có | Không |
| Ngữ cảnh giữa các dòng | Đầy đủ | Mất | Đầy đủ |
| Độ chi tiết của nét chữ | Thấp | Cao | Cao |
| Nguồn gốc lỗi bỏ/lặp dòng | Mô hình | Bộ phát hiện | Mô hình, thêm vùng gối đầu |
| Token đầu vào mỗi trang | Thấp | Cao (cộng dồn) | Trung bình |
| Kiểm tra được bằng mắt trước khi nhận dạng | Không cần | Có (xem hộp bao) | Không cần |

## 2.7 Các độ đo đánh giá

### 2.7.1 Chuẩn hoá văn bản

Trước khi so sánh, cả dự đoán và văn bản chuẩn đều qua cùng một hàm chuẩn hoá $\nu$: (i) chuẩn hoá Unicode NFC (Mục 2.2.2); (ii) thay mọi chuỗi khoảng trắng — kể cả ký tự xuống dòng — bằng một dấu cách; (iii) cắt khoảng trắng hai đầu; (iv) chuyển về chữ thường. Dấu thanh và dấu câu được giữ nguyên. Việc gộp xuống dòng thành dấu cách có nghĩa là độ đo không phạt việc ngắt dòng khác đi, mà chỉ đo nội dung chữ; việc chuyển chữ thường có nghĩa là lỗi viết hoa không được tính. Đây là các lựa chọn có chủ ý để độ đo tập trung vào năng lực đọc chữ, và phải được nêu rõ khi trích dẫn số liệu.

### 2.7.2 Khoảng cách Levenshtein và tỉ lệ lỗi ký tự

Khoảng cách Levenshtein [31] giữa hai chuỗi $a$ và $b$ là số phép biến đổi tối thiểu — thay thế (substitution, $S$), chèn (insertion, $I$), xoá (deletion, $D$) một ký tự — để biến chuỗi này thành chuỗi kia. Nó được tính bằng quy hoạch động [32]:

$$
D(i,j) = \min
\begin{cases}
D(i-1, j) + 1 \\
D(i, j-1) + 1 \\
D(i-1, j-1) + \mathbb{1}[a_i \ne b_j]
\end{cases},
\qquad D(i,0)=i,\ D(0,j)=j, \tag{2.6}
$$

với độ phức tạp thời gian $O(|a|\cdot|b|)$. Tỉ lệ lỗi ký tự của một mẫu là

$$
\mathrm{CER} = \frac{S + I + D}{N_{\text{ref}}}, \tag{2.7}
$$

trong đó $N_{\text{ref}}$ là số ký tự của văn bản chuẩn. Cần lưu ý CER **không bị chặn trên bởi 1**: nếu mô hình sinh ra 100 ký tự trong khi văn bản chuẩn chỉ có 3 ký tự, số phép chèn là 97 và CER xấp xỉ 32. Việc tách riêng $S$, $I$, $D$ cũng cho biết xu hướng của mô hình: $I \gg D$ nghĩa là mô hình hay bịa thêm, còn $D \gg I$ nghĩa là mô hình hay đọc thiếu.

### 2.7.3 CER không dấu và tỉ lệ lỗi do dấu

Để tách lỗi dấu thanh khỏi lỗi mặt chữ, khoá luận tính thêm CER trên văn bản đã bỏ dấu. Gọi $\delta(\cdot)$ là hàm bỏ mọi dấu thanh và dấu phụ (Mục 2.2.2; ví dụ "tiếng Việt" → "tieng Viet", "đ" → "d"):

$$
\mathrm{CER}_{\text{nd}} = \frac{d_{\mathrm{L}}\big(\delta(\nu(\hat y)),\, \delta(\nu(y))\big)}{|\delta(\nu(y))|}. \tag{2.8}
$$

Từ đó, **tỉ lệ lỗi do dấu** (diacritic error share) được định nghĩa là phần CER biến mất khi bỏ dấu:

$$
\mathrm{DES} = \max\!\left(0,\ \frac{\mathrm{CER} - \mathrm{CER}_{\text{nd}}}{\mathrm{CER}}\right). \tag{2.9}
$$

Diễn giải: nếu CER cao nhưng $\mathrm{CER}_{\text{nd}} \approx 0$ thì $\mathrm{DES} \approx 1$, tức mô hình đọc đúng mặt chữ nhưng đặt sai dấu — loại lỗi có thể khắc phục bằng câu lệnh tốt hơn hoặc bằng một mô hình khôi phục dấu ở bước hậu xử lý. Ngược lại, nếu cả hai đều cao thì mô hình đọc sai mặt chữ, và hậu xử lý dấu không giúp được gì. Ví dụ, với văn bản chuẩn "tôi đi học" và dự đoán "toi di hoc", CER là 0,3 (3 lỗi trên 10 ký tự) nhưng $\mathrm{CER}_{\text{nd}} = 0$, nên $\mathrm{DES} = 1$: toàn bộ lỗi là lỗi dấu. Ở mức toàn tập, $\mathrm{CER}_{\text{nd}}$ được tổng hợp có trọng số theo độ dài văn bản chuẩn, cùng cách với CER mức kho (Mục 2.7.6).

### 2.7.4 Tỉ lệ lỗi âm tiết

Tỉ lệ lỗi từ (WER) được tính tương tự CER nhưng trên chuỗi token:

$$
\mathrm{WER} = \frac{S_w + I_w + D_w}{N_w}. \tag{2.10}
$$

Như đã phân tích ở Mục 2.2.3, "từ" trong tiếng Việt có thể hiểu là âm tiết hoặc từ ghép. Khoá luận **chốt token hoá ở mức âm tiết**: bỏ dấu câu rồi tách theo khoảng trắng. Lý do: (i) không phụ thuộc bộ tách từ, nên số đo tái lập được và so sánh được giữa các nghiên cứu; (ii) văn bản chuẩn không có nhãn ranh giới từ ghép. Hệ quả là con số này thực chất là **tỉ lệ lỗi âm tiết** (Syllable Error Rate) và thường thấp hơn WER tính trên từ ghép, vì một từ ghép hai âm tiết sai một âm tiết chỉ tính nửa lỗi; khi trích dẫn phải ghi rõ "WER mức âm tiết". Ví dụ, "hoc sinh" so với "học sinh" có WER bằng 0,5.

### 2.7.5 Khoảng cách chỉnh sửa chuẩn hoá và tỉ lệ khớp tuyệt đối

Để có một độ đo luôn nằm trong đoạn $[0,1]$, các cuộc thi đọc chữ như ICDAR 2017 RCTW [33] dùng khoảng cách chỉnh sửa chuẩn hoá (Normalized Edit Distance — NED), chia cho độ dài lớn hơn giữa hai chuỗi:

$$
\mathrm{NED} = \frac{d_{\mathrm{L}}(\hat y, y)}{\max(|\hat y|, |y|)}, \qquad \mathrm{Acc}_{\mathrm{NED}} = 1 - \overline{\mathrm{NED}}. \tag{2.11}
$$

Vì mẫu số tăng theo độ dài dự đoán, một câu trả lời bịa rất dài không đẩy NED vượt quá 1, nên giá trị trung bình của NED không bị một vài mẫu cá biệt chi phối như CER. Bên cạnh đó, **tỉ lệ khớp tuyệt đối** (Exact Match) là tỉ lệ mẫu có dự đoán trùng khít văn bản chuẩn sau chuẩn hoá. Với trang viết dài hàng trăm ký tự, độ đo này thường rất thấp và chủ yếu có ý nghĩa với văn bản ngắn.

### 2.7.6 Tổng hợp mức kho ngữ liệu và mức trung bình mẫu

Có hai cách tổng hợp CER trên cả tập:

- **Mức trung bình mẫu (macro):** $\overline{\mathrm{CER}} = \frac{1}{N}\sum_i \mathrm{CER}_i$. Mỗi mẫu có trọng số như nhau, bất kể dài ngắn.
- **Mức kho ngữ liệu (micro, corpus):** công thức (1.4), tổng số lỗi chia tổng số ký tự chuẩn. Mỗi *ký tự* có trọng số như nhau.

Hai cách có thể cho kết quả rất khác nhau khi độ dài mẫu chênh lệch. Ví dụ, một mẫu dài 1 ký tự đọc sai hoàn toàn (CER = 1) và một mẫu dài 100 ký tự sai 1 ký tự (CER = 0,01) cho CER trung bình mẫu là 0,505 nhưng CER mức kho chỉ là $2/101 \approx 0{,}02$. CER mức kho phản ánh đúng hơn tỉ lệ ký tự bị sai khi dùng hệ thống trên thực tế, nên được dùng làm **số chính để báo cáo**; CER trung bình mẫu cùng trung vị, độ lệch chuẩn và phân vị 90 được báo cáo kèm để thấy phân bố và các mẫu ngoại lai.

### 2.7.7 Phân loại dạng thất bại

Các độ đo trên cho biết *mức độ* sai, nhưng không cho biết *kiểu* sai. Khoá luận phân loại tự động mỗi dự đoán vào một trong các dạng sau, xét theo thứ tự từ trên xuống (Bảng 2.2).

**Bảng 2.2.** Các dạng thất bại và điều kiện phân loại

| Dạng | Điều kiện | Ý nghĩa |
|---|---|---|
| Lỗi API | yêu cầu thất bại sau khi hết số lần thử lại | lỗi hạ tầng, không phải lỗi nhận dạng |
| Rỗng | dự đoán rỗng | mô hình không trả nội dung |
| Từ chối | dự đoán ngắn và khớp mẫu câu từ chối ("tôi không thể…", "xin lỗi…") | mô hình từ chối nhiệm vụ |
| Ảo giác | dự đoán dài hơn 1,5 lần văn bản chuẩn **và** CER > 0,5 | mô hình bịa thêm nội dung |
| Cắt cụt | dự đoán ngắn hơn 0,6 lần văn bản chuẩn | mô hình bỏ sót phần lớn nội dung |
| Bình thường | các trường hợp còn lại | lỗi nhận dạng thông thường, nếu có |

Các ngưỡng trên là quy tắc kinh nghiệm để phân loại thô, đủ để thấy xu hướng lỗi của từng mô hình; muốn chính xác hơn cần gán nhãn thủ công một tập mẫu rồi hiệu chỉnh lại ngưỡng. Điểm quan trọng nhất của bước này là tách được **lỗi API** khỏi lỗi nhận dạng: nếu một ảnh không nhận được kết quả vì hết hạn mức mà lại bị tính như dự đoán rỗng (CER = 1), CER tổng hợp sẽ bị đội lên một cách giả tạo.

### 2.7.8 Độ đo tốc độ và chi phí

**Độ trễ** (latency) là thời gian từ lúc gửi tới lúc nhận xong một yêu cầu, không tính thời gian chờ hạn mức. Vì phân phối độ trễ thường lệch phải mạnh, khoá luận báo cáo trung vị (p50) và các phân vị cao (p95, p99) thay vì chỉ báo cáo giá trị trung bình. **Thông lượng** thực tế (số yêu cầu mỗi phút theo đồng hồ thực) bị chi phối bởi hạn mức API hơn là bởi mô hình, nên chỉ mang tính tham khảo; so sánh tốc độ giữa các mô hình phải dựa vào phân vị độ trễ.

**Chi phí** của một yêu cầu được quy đổi từ số token theo bảng giá của nhà cung cấp:

$$
C = \frac{n_{\text{in}}}{10^6}\,\pi_{\text{in}} + \frac{n_{\text{out}} + n_{\text{think}}}{10^6}\,\pi_{\text{out}}, \tag{2.12}
$$

trong đó $n_{\text{in}}$ là số token đầu vào (gồm cả token của ảnh), $n_{\text{out}}$ là số token câu trả lời, $n_{\text{think}}$ là số token suy nghĩ, và $\pi_{\text{in}}, \pi_{\text{out}}$ là giá cho một triệu token đầu vào và đầu ra. Tỉ lệ $n_{\text{think}} / (n_{\text{out}} + n_{\text{think}})$ cho biết phần tiền đầu ra dành cho suy nghĩ. Với chiến lược cắt dòng, chi phí của một trang là tổng chi phí của mọi dòng cộng chi phí phát hiện dòng; khoá luận báo cáo tách riêng hai phần này, vì chi phí phát hiện tính theo giá của mô hình phát hiện và chỉ phát sinh một lần rồi được dùng lại cho mọi mô hình nhận dạng. Độ trễ cộng dồn các dòng phản ánh *lượng tính toán* chứ không phản ánh thời gian chờ thực tế, vì các dòng được gửi song song.

## 2.8 Đánh giá độ bền vững theo chất lượng ảnh

Một hệ thống OCR hữu ích phải chịu được ảnh chất lượng kém. Khoá luận đánh giá độ bền vững ở hai tầng.

**Tầng thứ nhất — phân nhóm ảnh thật theo chất lượng**, không tốn thêm yêu cầu API. Bốn thuộc tính được đo trực tiếp trên ảnh xám $g$:

- **Độ nét:** phương sai của ảnh sau phép lọc Laplace, $\mathrm{Var}(\nabla^2 g)$, một độ đo tiêu điểm kinh điển [34]; giá trị thấp nghĩa là ảnh mờ, vì ảnh mờ có ít cạnh sắc nên đáp ứng của bộ lọc đạo hàm bậc hai ít biến thiên.
- **Độ sáng:** giá trị trung bình của $g$; thấp nghĩa là thiếu sáng.
- **Độ tương phản:** độ lệch chuẩn của $g$; thấp nghĩa là ảnh bạc màu hoặc quét kém.
- **Độ phân giải:** số điểm ảnh $H\times W$.

Ảnh được chia thành ba nhóm thấp–trung bình–cao theo **phân vị của chính tập dữ liệu** chứ không theo ngưỡng cố định, rồi tính CER cho từng nhóm. Cách chia theo phân vị đảm bảo mỗi nhóm có số mẫu tương đương và không phụ thuộc vào các ngưỡng đặt tuỳ ý. Với tập dữ liệu mà mọi ảnh cùng kích thước 448×448, chiều độ phân giải không phân biệt được các ảnh, nên phân tích tập trung vào ba thuộc tính còn lại. Cũng cần lưu ý rằng tập thực nghiệm đã loại sẵn ảnh mờ, ảnh thiếu tương phản và ảnh quá tối hoặc quá sáng (Mục 1.5), nên nhóm "thấp" ở tầng này vẫn là ảnh đạt chuẩn; tầng thứ nhất đo độ nhạy của mô hình *trong* dải chất lượng tốt, còn tác động của ảnh thực sự kém được đo ở tầng thứ hai.

**Tầng thứ hai — làm suy giảm ảnh có kiểm soát**, theo tinh thần của các bộ đánh giá độ bền vững với nhiễu thông dụng [35]. Từ mỗi ảnh gốc, sinh ra các biến thể: làm mờ Gauss, xoay nghiêng vài độ, giảm sáng và giảm tương phản, thu nhỏ rồi phóng to lại (mất độ phân giải), và nén JPEG chất lượng thấp. So sánh CER của cùng một mô hình trên ảnh gốc và trên từng biến thể cho biết mô hình nhạy với loại suy giảm nào nhất. Mỗi biến thể nhân số yêu cầu API lên, nên tầng này chỉ chạy trên tập con nhỏ.

## 2.9 Hạn mức API và ảnh hưởng tới thiết kế thực nghiệm

Khác với mô hình chạy cục bộ, VLM dùng qua API bị giới hạn bởi hạn mức (rate limit) của nhà cung cấp, thường gồm: số yêu cầu mỗi phút (Requests Per Minute — RPM), số token mỗi phút và số yêu cầu mỗi ngày (Requests Per Day — RPD). Hạn mức thường được tính theo từng dự án và từng mô hình, nên hai mô hình khác nhau trên cùng một khoá có hạn mức độc lập, còn nhiều khoá thuộc cùng một dự án có thể chia sẻ chung hạn mức. Khi vượt hạn mức, máy chủ trả mã lỗi HTTP 429, kèm thông tin cho biết loại hạn mức bị chạm và thời gian nên chờ.

Các khái niệm liên quan tới thiết kế thực nghiệm:

- **Cửa sổ trượt:** để tuân thủ RPM, bộ gửi yêu cầu đếm số yêu cầu đã gửi trong 60 giây gần nhất cho mỗi cặp (khoá, mô hình), và chỉ gửi thêm khi con số này còn dưới hạn mức, đúng như ràng buộc (1.5). Với $K$ khoá, $M$ mô hình và hạn mức $r$ mỗi cặp, thông lượng lý thuyết tối đa là $K \cdot M \cdot r$ yêu cầu mỗi phút.
- **Phân biệt lỗi tạm thời và lỗi kéo dài:** hết hạn mức phút là lỗi tạm thời, chỉ cần chờ rồi thử lại; hết hạn mức ngày thì phải chờ tới khi hạn mức được đặt lại, thử lại liên tục là vô ích. Lỗi máy chủ (5xx) và hết thời gian chờ là lỗi có thể thử lại vài lần. Lỗi không có quyền truy cập (403) hoặc không tìm thấy mô hình (404) là lỗi của *cặp* (khoá, mô hình) chứ không phải lỗi của ảnh, nên cách xử lý đúng là đổi sang khoá khác chứ không đánh dấu ảnh là thất bại.
- **Điều chỉnh tốc độ thích nghi:** khi hạn mức thực tế thấp hơn hạn mức danh nghĩa, có thể dùng cơ chế tăng cộng–giảm nhân (Additive Increase, Multiplicative Decrease — AIMD), vốn được dùng trong điều khiển tắc nghẽn mạng: giảm một nửa tốc độ khi gặp lỗi 429, tăng dần từng bước khi chạy ổn định.
- **Lỗi hạ tầng không được tính là lỗi mô hình:** một mẫu thất bại vì hạ tầng phải được đánh dấu để chạy lại, không được đưa vào tổng hợp độ đo như một dự đoán sai (Mục 2.7.7). Với chiến lược cắt dòng, điều này còn chặt hơn: một trang chỉ được ghép kết quả khi *mọi* dòng đều đã nhận dạng thành công; nếu ghép khi còn thiếu dòng, các dòng thiếu sẽ bị tính là lỗi xoá và làm CER tăng vì lý do hạ tầng.
- **Tập so sánh chung:** vì các mô hình có hạn mức và độ trễ khác nhau, sau cùng một khoảng thời gian chúng có thể đã xử lý những tập ảnh khác nhau. So sánh công bằng đòi hỏi báo cáo trên giao các tập ảnh đã xử lý thành công, như công thức (1.6).

Những yếu tố này không phải chi tiết cài đặt thuần tuý; chúng quyết định trực tiếp tính đúng đắn của số liệu. Chương 3 trình bày cách khoá luận hiện thực chúng.

## 2.10 Các nghiên cứu liên quan

### 2.10.1 Đánh giá năng lực đọc chữ của VLM

Liu và cộng sự [8] xây dựng OCRBench, đánh giá nhiều mô hình đa phương thức lớn trên các tác vụ nhận dạng văn bản, trả lời câu hỏi dựa trên chữ trong ảnh, hiểu tài liệu và nhận dạng chữ viết tay. Kết quả cho thấy các mô hình đạt kết quả tốt với chữ in phổ biến nhưng kém rõ rệt với chữ viết tay, với văn bản không mang nghĩa từ điển và với các ngôn ngữ ngoài tiếng Anh; các tác giả cũng ghi nhận mô hình có xu hướng dựa vào ngữ nghĩa để "đoán" thay vì đọc đúng từng ký tự. Tuy nhiên, OCRBench không có chữ viết tay tiếng Việt và phần lớn đánh giá ở mức từ hoặc câu ngắn, không phải trang dài nhiều dòng.

### 2.10.2 Kỹ thuật tăng độ phân giải cho VLM

Dòng LLaVA [7][11] cùng Monkey [12] cho thấy việc chia ảnh độ phân giải cao thành nhiều ô và mã hoá riêng từng ô, kèm một bản thu nhỏ toàn cảnh, cải thiện đáng kể các tác vụ cần chi tiết nhỏ như đọc chữ và hiểu tài liệu. Các công trình này thay đổi kiến trúc và huấn luyện lại mô hình. Khoá luận khảo sát một phiên bản ở phía người dùng của ý tưởng này — ghép ảnh toàn trang với các dải phóng to trong cùng một yêu cầu — áp dụng được cho mô hình đóng mà không cần can thiệp vào kiến trúc.

### 2.10.3 Nhận dạng chữ viết tay mức trang

DAN [15] và các công trình trước đó [14] cho thấy mô hình có thể nhận dạng cả trang mà không cần phân đoạn dòng tường minh, và nhận dạng mức trang có thể đạt độ chính xác tương đương hoặc tốt hơn quy trình phân đoạn–nhận dạng hai bước nhờ tránh được sai số lan truyền từ bước phân đoạn. Kết quả này gợi ý rằng lợi ích của việc cắt dòng không phải là điều hiển nhiên, và là một lý do để khoá luận kiểm chứng lại câu hỏi này với VLM.

### 2.10.4 Nhận dạng chữ viết tay tiếng Việt

Như đã trình bày ở Mục 2.3.5, các nghiên cứu HTR tiếng Việt chủ yếu dùng mô hình chuyên biệt mức dòng [10][23], đòi hỏi dữ liệu gán nhãn và bước cắt dòng. Bộ dữ liệu `5CD-AI/Viet-Handwriting-flash2` [13] cung cấp ảnh mức trang với văn bản chuẩn nhiều dòng, phù hợp để đánh giá nhận dạng mức trang, nhưng chưa có công trình nào công bố kết quả đánh giá VLM một cách hệ thống trên bộ dữ liệu này.

### 2.10.5 Định vị khoá luận

Bảng 2.3 tổng hợp so sánh khoá luận với các hướng nghiên cứu liên quan.

**Bảng 2.3.** So sánh khoá luận với các nghiên cứu liên quan

| Tiêu chí | HTR chuyên biệt tiếng Việt [10][23] | HTR mức trang [15] | Đánh giá VLM [8] | Khoá luận |
|---|---|---|---|---|
| Chữ viết tay tiếng Việt | Có | Không | Không | Có |
| Nhận dạng mức trang | Không | Có | Hạn chế | Có |
| Không cần huấn luyện | Không | Không | Có | Có |
| Độ đo tách lỗi dấu thanh | Không | Không | Không | Có |
| So sánh chiến lược đầu vào | Không | Một phần | Không | Có (3 chiến lược) |
| Báo cáo chi phí và độ trễ | Không | Không | Không | Có |
| Xử lý ràng buộc hạn mức API | Không áp dụng | Không áp dụng | Không nêu | Có |

Tóm lại, khoá luận kế thừa các nền tảng lý thuyết về HTR (CTC, Transformer, nhận dạng mức trang), về VLM (kiến trúc, định vị đối tượng, chia ô độ phân giải cao, suy luận nội tại) và về đánh giá OCR (CER, WER, NED), đồng thời bổ sung: (i) bộ độ đo tách lỗi dấu thanh cho tiếng Việt; (ii) so sánh trực tiếp ba chiến lược đưa ảnh vào VLM; (iii) quy trình đánh giá chịu được ràng buộc hạn mức API và đảm bảo so sánh công bằng.

## 2.11 Kết chương

Chương 2 đã trình bày các kiến thức nền tảng cho khoá luận. Về bài toán, chữ viết tay tiếng Việt khó ở cả hai phía: biến thiên nét chữ chung của mọi chữ viết tay, và hệ thống dấu thanh, dấu phụ dày đặc mang nghĩa, nằm ở những nét rất nhỏ. Về phương pháp, HTR đã phát triển từ quy trình thủ công nhiều bước, qua CRNN–CTC và Transformer mức dòng, tới nhận dạng mức trang và VLM; VLM mang lại khả năng đọc cả trang không cần huấn luyện nhưng kèm theo nguy cơ ảo giác, bỏ dòng, lặp dòng. Về cách sử dụng, câu lệnh, chỉ dẫn hệ thống và chiến lược xử lý ảnh đầu vào — toàn trang, cắt dòng, ghép đa tỉ lệ — là những biến số có thể điều chỉnh, mỗi biến số kèm những đánh đổi riêng giữa độ chính xác, chi phí và độ trễ. Về đánh giá, bộ độ đo gồm CER mức kho, CER không dấu và tỉ lệ lỗi do dấu, WER mức âm tiết, NED và phân loại dạng thất bại, cùng với các độ đo tốc độ, chi phí và độ bền vững, cho phép trả lời các câu hỏi nghiên cứu đã đặt ra ở Chương 1. Chương 3 sẽ trình bày cách hiện thực các nội dung này thành một hệ thống đánh giá hoàn chỉnh.

---

# Tài liệu tham khảo (Chương 1–2)

[1] R. Plamondon and S. N. Srihari, "Online and off-line handwriting recognition: A comprehensive survey," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 22, no. 1, pp. 63–84, 2000.

[2] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, "Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks," in *Proc. 23rd International Conference on Machine Learning (ICML)*, 2006, pp. 369–376.

[3] B. Shi, X. Bai, and C. Yao, "An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 39, no. 11, pp. 2298–2304, 2017.

[4] M. Li, T. Lv, J. Chen, L. Cui, Y. Lu, D. Florencio, C. Zhang, Z. Li, and F. Wei, "TrOCR: Transformer-based optical character recognition with pre-trained models," in *Proc. AAAI Conference on Artificial Intelligence*, 2023.

[5] OpenAI, "GPT-4 technical report," *arXiv preprint arXiv:2303.08774*, 2023.

[6] J.-B. Alayrac et al., "Flamingo: A visual language model for few-shot learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.

[7] H. Liu, C. Li, Q. Wu, and Y. J. Lee, "Visual instruction tuning," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

[8] Y. Liu, Z. Li, M. Huang, B. Yang, W. Yu, C. Li, X. Yin, C.-L. Liu, L. Jin, and X. Bai, "OCRBench: On the hidden mystery of OCR in large multimodal models," *Science China Information Sciences*, vol. 67, 2024.

[9] Gemini Team, Google, "Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context," *arXiv preprint arXiv:2403.05530*, 2024.

[10] N. H. Nguyen, D. T. D. Vo, and K. Van Nguyen, "UIT-HWDB: Using transferring method to construct a novel benchmark for evaluating unconstrained handwriting image recognition in Vietnamese," in *Proc. RIVF International Conference on Computing and Communication Technologies*, 2022.

[11] H. Liu, C. Li, Y. Li, and Y. J. Lee, "Improved baselines with visual instruction tuning," in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[12] Z. Li, B. Yang, Q. Liu, Z. Ma, S. Zhang, J. Yang, Y. Sun, Y. Liu, and X. Bai, "Monkey: Image resolution and text label are important things for large multi-modal models," in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[13] 5CD-AI, "Viet-Handwriting-flash2," HuggingFace Datasets. [Online]. Available: https://huggingface.co/datasets/5CD-AI/Viet-Handwriting-flash2

[14] T. Bluche, "Joint line segmentation and transcription for end-to-end handwritten paragraph recognition," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2016.

[15] D. Coquenet, C. Chatelain, and T. Paquet, "DAN: A segmentation-free document attention network for handwritten document recognition," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 45, no. 7, pp. 8227–8243, 2023.

[16] R. Smith, "An overview of the Tesseract OCR engine," in *Proc. 9th International Conference on Document Analysis and Recognition (ICDAR)*, 2007, pp. 629–633.

[17] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.

[18] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention is all you need," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.

[19] A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. International Conference on Learning Representations (ICLR)*, 2021.

[20] U.-V. Marti and H. Bunke, "The IAM-database: An English sentence database for offline handwriting recognition," *International Journal on Document Analysis and Recognition*, vol. 5, no. 1, pp. 39–46, 2002.

[21] G. Kim, T. Hong, M. Yim, J. Nam, J. Park, J. Yim, W. Hwang, S. Yun, D. Han, and S. Park, "OCR-free document understanding transformer," in *Proc. European Conference on Computer Vision (ECCV)*, 2022.

[22] L. Blecher, G. Cucurull, T. Scialom, and R. Stojnic, "Nougat: Neural optical understanding for academic documents," *arXiv preprint arXiv:2308.13418*, 2023.

[23] Q. Pham, "VietOCR: Transformer OCR for Vietnamese," GitHub repository. [Online]. Available: https://github.com/pbcquoc/vietocr

[24] A. Radford et al., "Learning transferable visual models from natural language supervision," in *Proc. International Conference on Machine Learning (ICML)*, 2021.

[25] Gemini Team, Google, "Gemini: A family of highly capable multimodal models," *arXiv preprint arXiv:2312.11805*, 2023.

[26] Gemma Team, Google DeepMind, "Gemma 3 technical report," *arXiv preprint arXiv:2503.19786*, 2025.

[27] T. B. Brown et al., "Language models are few-shot learners," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.

[28] J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, F. Xia, E. Chi, Q. Le, and D. Zhou, "Chain-of-thought prompting elicits reasoning in large language models," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.

[29] T. Kojima, S. S. Gu, M. Reid, Y. Matsuo, and Y. Iwasawa, "Large language models are zero-shot reasoners," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.

[30] Z. Ji, N. Lee, R. Frieske, T. Yu, D. Su, Y. Xu, E. Ishii, Y. Bang, A. Madotto, and P. Fung, "Survey of hallucination in natural language generation," *ACM Computing Surveys*, vol. 55, no. 12, 2023.

[31] V. I. Levenshtein, "Binary codes capable of correcting deletions, insertions, and reversals," *Soviet Physics Doklady*, vol. 10, no. 8, pp. 707–710, 1966.

[32] R. A. Wagner and M. J. Fischer, "The string-to-string correction problem," *Journal of the ACM*, vol. 21, no. 1, pp. 168–173, 1974.

[33] B. Shi, C. Yao, M. Liao, M. Yang, P. Xu, L. Cui, S. Belongie, S. Lu, and X. Bai, "ICDAR2017 competition on reading Chinese text in the wild (RCTW-17)," in *Proc. 14th IAPR International Conference on Document Analysis and Recognition (ICDAR)*, 2017.

[34] J. L. Pech-Pacheco, G. Cristóbal, J. Chamorro-Martínez, and J. Fernández-Valdivia, "Diatom autofocusing in brightfield microscopy: A comparative study," in *Proc. 15th International Conference on Pattern Recognition (ICPR)*, 2000.

[35] D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. International Conference on Learning Representations (ICLR)*, 2019.
