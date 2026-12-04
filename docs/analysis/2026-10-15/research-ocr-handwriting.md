# Nghiên cứu giải pháp cho OCR chữ viết tay tiếng Việt và phiếu bài làm

Ngày tra cứu: 15/10/2026. Nguồn ưu tiên là bài báo, tài liệu và repository của tác giả. Đây là khảo sát các hướng chính có thể kiểm chứng cho dự án; không có cơ sở để khẳng định đã tìm hết mọi giải pháp hoặc một model tốt nhất khi chưa chạy đối chứng trên dữ liệu này.

**Kết luận để ra quyết định**

Deep learning áp dụng được ở nhiều tầng: phát hiện dòng/ô, phân biệt chữ giữ lại với chữ bị gạch xóa, đọc dòng tiếng Việt, đọc công thức và nhận dạng cấu trúc trang. Các Gemini/Gemma đang gọi qua API cũng đã là mô hình DL. Câu hỏi thực tế là nên bổ sung hoặc fine-tune thành phần nào để sửa nhóm lỗi đang chiếm ưu thế.

Với phiếu bài làm, hướng ưu tiên là **bố cục từ ảnh → đọc theo ô → kiểm tra cấu trúc → chuyển các ô khó sang mô hình chuyên biệt/người rà soát**. Số liệu baseline 3.1 v1 trên ô nhãn chắc cho thấy nhóm có ghi chú gạch xóa đạt CER-eq 9,18%, nhóm không gạch xóa 2,09%. Đây là tương quan; hai nhóm có độ dài và độ khó khác nhau. Không thể quy toàn bộ chênh lệch cho gạch xóa, nhưng có bằng chứng để ưu tiên thử mô hình/nhãn cho vùng bị xóa.

Các thí nghiệm consensus cần phân biệt nhiều lần đọc với nhiều model độc lập. Trong nhánh fallback, dự đoán mới có thể là 3.5 và một dự đoán lịch sử cũng là 3.5; ba ứng viên không luôn là ba model khác nhau. Sai số có tương quan, nên phải lưu provenance và kiểm chứng thực nghiệm thay vì giả định voting luôn cải thiện.

**Các nghiên cứu làm như thế nào và có thể áp dụng ở đâu**

| Hướng / nguồn chính | Cách nghiên cứu xây dựng giải pháp | Áp dụng trong dự án và điểm phải kiểm chứng |
|---|---|---|
| [CRNN — Shi et al.](https://arxiv.org/abs/1507.05717) | CNN trích đặc trưng ảnh, recurrent network mô hình hóa chuỗi, CTC chuyển chuỗi đặc trưng sang ký tự mà không cần bbox từng ký tự. | Baseline gọn cho một dòng chữ. Cần cắt dòng đúng, bảng chữ cái tiếng Việt đủ và nhãn giữ lỗi người viết. Không phù hợp trực tiếp cho cả ô nhiều dòng hoặc ma trận 2D. |
| [VietOCR — mã tác giả](https://github.com/pbcquoc/vietocr) | Có CNN kết hợp attention Seq2Seq hoặc Transformer, pretrained và công cụ fine-tune với cặp ảnh–text. Tác giả công bố mô hình cho tiếng Việt. | Ứng viên đầu tiên cho dòng tiếng Việt tại máy cục bộ. So sánh pretrained với fine-tune; kiểm tra từ viết tắt, dấu, lỗi chính tả, chữ gạch xóa và domain scan. Kết quả demo của tác giả không thay thế benchmark của dự án. |
| [TrOCR — Li et al.](https://arxiv.org/abs/2109.10282) | Encoder Transformer cho ảnh + decoder Transformer cho văn bản; pretrain dữ liệu lớn rồi fine-tune dữ liệu gán nhãn. | Fine-tune trên dòng tiếng Việt đã xác thực. Phải kiểm tra tokenizer/ký tự và nguồn pretrained; trọng số handwritten thông dụng không tự bảo đảm tiếng Việt tốt. Không ép ảnh nhiều dòng vào recognizer một dòng. |
| [DAN — Coquenet et al.](https://arxiv.org/abs/2203.12273) | FCN encoder + Transformer decoder đọc toàn tài liệu và phát token cấu trúc; học từ nhãn chuỗi có thẻ bố cục, không cần nhãn cắt dòng riêng. | Hướng nghiên cứu end-to-end cho trang/ô nhiều dòng. Đổi nhãn thành thẻ câu/ô rồi train; cần dữ liệu đa dạng hơn 721 trang để kết luận tổng quát hóa. Bài báo kiểm chứng trên READ/RIMES, không phải tiếng Việt của dự án. |
| [Donut — Kim et al.](https://arxiv.org/abs/2111.15664) | Transformer xử lý ảnh tài liệu thành cấu trúc đầu ra, pretrain bằng mục tiêu cross-entropy; có bộ sinh tài liệu SynthDoG. | Có thể học xuất danh sách ô/JSON. Cần train theo nhiệm vụ chép nguyên văn, tránh học suy ra đáp án hoặc chuẩn hóa lỗi của học sinh. Domain biểu mẫu in khác chữ viết tay bài giải. |
| [CRAFT — Baek et al.](https://arxiv.org/abs/1904.01941) | Học bản đồ vùng ký tự và quan hệ giữa các ký tự để phát hiện vùng chữ. | Bổ sung detector dòng/từ trong ô khi cần crop nhỏ. Chữ dính, dấu nằm xa thân và nét gạch xóa cần dữ liệu fine-tune. Detector tốt chưa bảo đảm thứ tự đọc tốt. |
| [DBNet — Liao et al.](https://arxiv.org/abs/1911.08947) | Học bản đồ vùng text và ngưỡng nhị phân thích nghi trong mạng segmentation. | Baseline detector nhẹ. Giữ dấu tiếng Việt và ký hiệu nhỏ khi hậu xử lý bbox; đo recall theo vùng chứ không chỉ tốc độ. |
| [CoMER — Zhao & Gao](https://arxiv.org/abs/2207.04410) | Transformer nhận dạng công thức, thêm Attention Refinement Module dùng thông tin vùng đã được chú ý để giảm thiếu/lặp ký hiệu. | Dùng cho crop công thức đã tách khỏi chữ; fine-tune nhãn LaTeX chuẩn. Đo exact expression/ExpRate và lỗi ký hiệu 2D. Các số CROHME trong bài không so trực tiếp với CER toàn trang. |
| [UniMERNet — Wang et al.](https://arxiv.org/abs/2404.15254) | Xây UniMER-1M đa dạng, kết hợp encoder chú ý chi tiết/ngữ cảnh và decoder cho nhận dạng công thức. | Thử thêm baseline chuyên công thức, nhất là số mũ, phân số, ma trận. Cần tách chữ giải thích tiếng Việt và kiểm tra chữ viết tay thật; dữ liệu công thức khác miền không giải quyết được gạch xóa tự động. |
| [MathWriting — Gervais et al.](https://arxiv.org/abs/2404.10690) | Cặp digital ink–LaTeX, gồm dữ liệu người viết và tổng hợp; có bản chuẩn hóa nhãn và có thể render thành ảnh cho nhận dạng offline. | Nguồn pretrain/augmentation công thức. Render ink lên nền phiếu, thêm mờ/độ nghiêng hợp lý; sau đó fine-tune scan thật. Không coi online strokes có sẵn là đầu vào của ảnh scan dự án. |
| [GOT OCR-2.0 — Wei et al.](https://arxiv.org/abs/2409.01704) | Mô hình 580M gồm encoder nén ảnh và decoder; xử lý text và nhiều dạng ký hiệu, hỗ trợ vùng và bố cục ảnh. | Baseline OCR mở đáng thử cho ô hỗn hợp. Cần kiểm chứng tiếng Việt viết tay; nhỏ hơn VLM lớn nhưng bộ nhớ ảnh, KV cache và backend vẫn ảnh hưởng khả năng chạy. |
| [PaddleOCR-VL — Cui et al.](https://arxiv.org/abs/2510.14528) | VLM 0,9B kết hợp encoder độ phân giải động và language model nhỏ để nhận dạng nhiều loại thành phần tài liệu. | Thử đọc ô/bảng/công thức. Khả năng nhiều ngôn ngữ không phải bằng chứng đạt CER thấp với bài giải viết tay. Pin phiên bản thay vì lấy mặc định mới nhất. |
| [PaddleOCR: release chính thức](https://github.com/PaddlePaddle/PaddleOCR/releases) | Dòng VL đã tiếp tục phát triển sau bản báo cáo ban đầu; release hiện có đề cập 1.5 và 1.6. | Nếu đưa vào vòng thử mới, lưu chính xác phiên bản weights/package, prompt và giới hạn ảnh. Không gán kết quả của paper bản đầu cho model phiên bản mới. |
| [Qwen2.5-VL — báo cáo tác giả](https://arxiv.org/abs/2502.13923) | Encoder xử lý độ phân giải động, học localization và đọc tài liệu có cấu trúc. | Ứng viên VLM mở để SFT/LoRA trên ảnh ô. Cần kiểm chứng độ trung thành với ảnh và hiện tượng tự sửa đáp án; môi trường GPU 4 GB rất hạn chế cho fine-tune VLM. |
| [DeepSeek-OCR](https://arxiv.org/abs/2510.18234) và [OCR 2 — repo tác giả](https://github.com/deepseek-ai/DeepSeek-OCR-2) | Dòng OCR nghiên cứu nén/biểu diễn thị giác; repo OCR 2 cung cấp code, weights và cách chạy với crop động. | Baseline bổ sung cho bố cục phức tạp. Số liệu nén tài liệu không chứng minh giữ được dấu tiếng Việt nhạt hoặc chữ bị xóa. Cần kiểm tra tương thích môi trường trước khi chọn cho máy Windows/GTX 1650. |
| [LoRA — Hu et al.](https://arxiv.org/abs/2106.09685) | Giữ phần lớn trọng số và học cập nhật ma trận hạng thấp. | Có thể thích nghi decoder/VLM với quy ước nhãn. Đây là kỹ thuật fine-tune, không tự bổ sung dữ liệu hoặc bảo đảm model nhìn được nét nhỏ. Cần giữ tập xác nhận và đo cả lỗi phát sinh. |
| [Strikethrough Removal — Heil et al., code ICDAR 2021](https://github.com/RaphaelaHeil/strikethrough-removal-cyclegans) | Có mô hình phân biệt/tách loại gạch xóa và CycleGAN để khôi phục chữ bên dưới nét xóa. | Phần detection/classification hữu ích. Nhiệm vụ của dự án yêu cầu BỎ chữ đã xóa: khôi phục rồi đưa hết sang OCR có thể làm chép thêm chữ không được giữ lại. Hướng phù hợp hơn là phát hiện vùng xóa, đánh dấu vai trò và đọc phần còn hiệu lực. |
| [Giữ lỗi chính tả — BEA 2023](https://aclanthology.org/2023.bea-1.28/) | Tạo transcript giữ lỗi người học và train HWR; khảo sát ảnh hưởng từ điển tới đầu ra. | Rất gần yêu cầu chép bài làm. Tách transcription khỏi sửa bài; nếu thêm language model, phải đo tỷ lệ nó sửa nhầm lỗi chính tả hoặc công thức của người viết. |
| [UIT-HWDB — Nguyen et al.](https://arxiv.org/abs/2211.05407) | Dùng phương pháp chuyển dữ liệu để đưa đặc tính gần ảnh offline vào dữ liệu viết tay tiếng Việt tổng hợp; chỉ ra hạn chế của nối stroke đơn giản. | Nguồn pretrain/đối chứng tiếng Việt. Có khoảng cách miền với phiếu scan thật; cần giữ riêng dữ liệu chuyển/tổng hợp và dữ liệu người viết thực khi đánh giá. |
| [VNOnDB — bài báo tác giả](https://web.tuat.ac.jp/~nakagawa/pub/2017/pdf/PR_A_database_of_unconstrained_Vietnamese_online_handwriting_and_recognition_experiments_by_recurrent_neural_networks.pdf) | Thu thập viết tay online tiếng Việt và nghiên cứu RNN; chú ý dấu được viết trễ. | Hữu ích để pretrain và hiểu dấu tiếng Việt. Ảnh scan hiện tại không có thứ tự stroke/thời gian; không áp dụng trực tiếp mô hình cần các tín hiệu này. |
| [HTR-VT — Li et al.](https://arxiv.org/abs/2409.08573) | CNN thay patch embedding đơn giản; Transformer encoder, SAM optimizer và span masking để học hiệu quả hơn khi dữ liệu ít. | Baseline đáng thử cho crop dòng, cùng CRNN/VietOCR. Cần transcript dòng chính xác và kiểm chứng tiếng Việt; hiệu quả trên IAM/READ/LAM không tự chuyển sang phiếu có công thức. |
| [HTR-ConvText — Truc et al., 2025](https://arxiv.org/abs/2512.05021) | Residual CNN + MobileViT có vị trí, encoder kết hợp đặc trưng nét cục bộ và ngữ cảnh; module văn bản phụ trợ cho CTC. Có đánh giá trên HANDS-VNOnDB. | Ưu tiên đưa vào shortlist recognizer tiếng Việt nhờ miền đánh giá gần hơn. Vẫn phải đo trên scan đích; chưa chạy weights này tại máy. [Model card của nhóm](https://huggingface.co/DAIR-Group/HTR-ConvText) có hướng dẫn và cấu hình, nhưng đường GitHub được thử trong lần tra cứu trả 404 nên chưa coi môi trường đã sẵn sàng tái lập. |
| [SVTRv2 — Du et al.](https://arxiv.org/abs/2411.15858) | Nghiên cứu recognizer CTC cạnh tranh với encoder–decoder trên scene text. | Thử nhánh CTC cho độ trễ và hạn chế phụ thuộc decoder ngôn ngữ. Dữ liệu scene text khác HTR tiếng Việt; không suy luận rằng CTC luôn ít hallucination hoặc luôn chính xác hơn. |
| [Cross-out words — Pathirage et al., IJDAR 2026](https://link.springer.com/article/10.1007/s10032-026-00603-8) | So CRNN, Seq2Seq và character spotting trên bảy kiểu gạch; thử thêm ảnh gạch xóa vào train và thử làm sạch nét gạch trước nhận dạng, dùng dữ liệu tổng hợp và thật. | Gợi ý ablation có đối chứng theo kiểu gạch và dữ liệu thật. Bài tập trung đọc chữ bên dưới gạch; dự án cần loại phần bị hủy, vì vậy phải đổi mục tiêu nhãn và đo cả xóa nhầm phần còn hiệu lực. |
| [WriteViT — 2025](https://arxiv.org/abs/2505.13235) | Nghiên cứu sinh chữ viết tay bằng Vision Transformer, có thí nghiệm tiếng Việt và tiếng Anh. | Hướng tăng dữ liệu chữ có dấu/phong cách viết. Chỉ dùng dữ liệu sinh cho train với kiểm tra nhãn; không thay thế tập người viết thật hoặc dùng làm test chất lượng thực. |

**Các hướng bổ sung vừa đối chiếu từ nguồn chính thức**

| Phương án | Cách làm và khả năng áp dụng |
|---|---|
| [Kraken: training](https://kraken.re/6.0.0/tutorials/training.html), [segmentation](https://kraken.re/6.0.0/training/segtrain.html) | Tách việc học vùng/dòng và học nhận dạng; dùng nhãn PAGE XML/ALTO. Có thể tổ chức gán nhãn và huấn luyện bằng eScriptorium. Phù hợp xây baseline HTR có bbox/thứ tự đọc; vẫn cần transcript dòng tiếng Việt và kiểm chứng dấu, gạch xóa. |
| [PyLaia — repository tác giả](https://github.com/jpuigcerver/PyLaia) | CNN kiểu VGG + BLSTM, CTC trên ảnh dòng và transcript; hỗ trợ xuất mạng để decode với language model ngoài. Đây là đối chứng thực tế cho nhánh nhận dạng dòng. Cần kiểm tra môi trường riêng; language model phải được đo khả năng sửa nhầm lỗi học sinh. |
| [Calamari — paper](https://arxiv.org/abs/1807.02004), [mã tác giả](https://github.com/Calamari-OCR/calamari) | CNN/LSTM + CTC cho ảnh dòng, hỗ trợ pretraining và voting. Có thể so recognizer một model với ensemble nhiều model trên cùng dòng; chi phí nhận dạng/gán nhãn phải tính đủ. Không đưa nguyên trang nhiều dòng vào API ảnh dòng. |
| [HTR tiếng Việt end-to-end — Nguyen et al., 2019](https://arxiv.org/abs/1905.05381) | Attention encoder–decoder cho ảnh viết tay tiếng Việt offline. Thêm baseline nghiên cứu gần ngôn ngữ đích; vẫn khác scan phiếu có công thức và phần chữ bị hủy. Không lấy kết quả của tác giả làm kết quả dự án. |
| [HTR từ nhãn crowdsourcing — 2023](https://arxiv.org/abs/2306.10878) | Thử học từ nhiều transcript nhiễu, gồm tạo consensus transcript hoặc train với nhiều bản chép. Gợi ý xử lý bất đồng annotator của bộ phiếu. Nhiều dự đoán model tương quan không thay thế nhiều người chép độc lập; giữ nhãn test được xác nhận. |
| [Google Enterprise Document OCR](https://docs.cloud.google.com/document-ai/docs/enterprise-document-ocr) | Có text/layout, handwriting, chất lượng ảnh và Math OCR tùy cấu hình. Là đối chứng dịch vụ cho cả vùng chữ và công thức; phải pin processor version, kiểm tra tiếng Việt và loại công thức thực. Tài liệu quy định Math OCR và selection-mark detection không bật đồng thời, nên nhánh toán và OMR cần thiết kế request phù hợp. |
| [Azure Document Intelligence: language support](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/language-support/ocr?view=doc-intel-4.0.0), [Vision Read](https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/language-support) | Danh sách handwritten hiện được tra cứu không có tiếng Việt, dù danh sách printed/language detection rộng hơn. Vì vậy không chọn làm giải pháp đã được công bố hỗ trợ HTR tiếng Việt. Có thể benchmark thử khi có truy cập; phải báo đúng phạm vi hỗ trợ. |
| [Transkribus: custom HTR training](https://help.transkribus.org/training-text-recognition-models), [API recognition](https://docs.transkribus.org/processing/text-recognition) | Có quy trình train model riêng và trả transcript kèm vùng/dòng/tọa độ. Là lựa chọn nền tảng gán nhãn + HTR nếu phù hợp ngân sách và quyền truy cập; chưa xác nhận model công khai tiếng Việt nào phù hợp bộ phiếu và chưa gọi dịch vụ. |

Các phương án dịch vụ ở bảng này mới được nghiên cứu tài liệu. Chưa có credentials/processor cho các dịch vụ đó trong pipeline hiện tại, chưa phát sinh lượt benchmark ở đây. Không thể suy ra chất lượng hoặc giá thực tế chỉ từ danh sách tính năng.

Ngoài đổi model, cần thử riêng các nhóm giải pháp: đăng ký ảnh theo mẫu phiếu để ổn định crop; cắt dòng và xác định thứ tự đọc; tăng dữ liệu bảo toàn dấu/nét; fine-tune từ dữ liệu thật; pseudo-label có kiểm định; distillation; voting; routing theo bất đồng và chất lượng ảnh; rà soát có người tham gia. Đây là các hướng thiết kế cần đối chứng trên dữ liệu dự án, không phải tính năng đã được xác nhận có lợi.

**Bản đồ giải pháp theo nguồn lỗi**

| Nhóm vấn đề | Hướng ngắn hạn | Hướng DL / dữ liệu | Phép đo bắt buộc |
|---|---|---|---|
| Thiếu/thừa/lặp ô | Gắn số crop cụ thể, xác thực cấu trúc, chỉ gỡ nhóm lặp hoàn toàn có bằng chứng | Detector layout, structured decoder | Số ô thiếu/thừa/sai số câu, recall vùng chữ |
| Ô trắng / chữ nhạt | Giữ ô nghi ngờ cho OCR, tránh ngưỡng mực cứng | CNN/MLP blank classifier có calibration, học từ ca chữ nhạt | Nonblank recall và số ô có chữ bị bỏ, không chỉ accuracy |
| Chép phần bị gạch | Prompt rõ nhiệm vụ, đọc lại crop có dấu xóa | Detector/segmentation vùng hủy, nhãn vùng giữ/hủy/chưa chắc, hard-negative mining | Crossout leakage, CER trên ô có/không gạch, lỗi nhầm dấu toán thành nét xóa |
| Dấu tiếng Việt | Crop đủ độ phân giải, tránh binarize làm mất dấu | Fine-tune VietOCR/TrOCR; augment nét/dấu hợp lý | Dấu + nguyên âm + ký tự; CER/WER tiếng Việt |
| Số câu phiếu B | Đọc riêng hai ô vuông, không lấy OMR | Digit detector/classifier có lớp blank, ghép hai chữ số | Exact number, blank precision; không dùng đáp án để đoán số |
| Công thức 2D | Tách vùng công thức; thống nhất serialization | CoMER/UniMERNet, dữ liệu MathWriting/CROHME + scan đích | ExpRate, edit ký hiệu, structural expression; giữ công thức sai của người viết |
| Bảng / ma trận | Schema rows/cells, renderer LaTeX xác định | Table structure model + recognizer từng ô | Đúng hàng/cột và giá trị; tách khỏi phạt chuỗi markup |
| Bỏ dòng / sai thứ tự | Crop theo dòng hoặc vùng; kiểm tra tọa độ | Detector + reading-order graph, DAN | Line recall, order edit và CER end-to-end |
| Model tự suy đoán/sửa bài | Prompt chép nguyên văn, giữ raw, review ảnh | Fine-tune dữ liệu có lỗi thật, reward/label theo độ trung thành với ảnh | Tỷ lệ sửa nhầm và thêm nội dung ngoài ảnh |
| Nhãn sai/không chắc | Rà ẩn danh, lưu phiên bản và nhiều phương án chấp nhận | Active learning, annotator agreement, selective training | Kết quả trên nhãn chắc + coverage; không tự sửa nhãn theo đa số model |
| Độ trễ/chi phí | Cache theo hash, queue/backoff theo quota, routing theo rủi ro | Model nhỏ cục bộ, distillation có kiểm định, cascade | Cost toàn request, p50/p95, tỷ lệ lỗi, quality–coverage |

Deskew, dewarp, denoise, tăng contrast, bỏ đường kẻ và super-resolution đều là hướng thử được. Nhưng phải chạy ablation trên bản gốc và bản xử lý: tẩy đường kẻ có thể xóa dấu trừ/phân số, binarize có thể xóa dấu thanh, mô hình tăng nét có thể tạo nét không có thật. V5 hiện dùng ảnh gốc và crop, chưa thêm các biến đổi này.

**Một lỗi phép đo đã được kiểm chứng**

Normalizer cũ dùng regex word-boundary cho `\\times`, nên `1\\times1` và `1 \\times 1` có thể bị chấm khác dù cùng token lệnh TeX. Quy tắc control word kết thúc ở ký tự không phải chữ cái được mô tả trong [LaTeX reference manual](https://latexref.xyz/Control-sequences.html). Đã thêm phép chẩn đoán riêng `src/metric_checks.py`, kiểm tra trên mọi run đã audit và cả v5. Một ô có ba phép nhân trong v5 bị phạt 18 edit do lỗi này. Chỉ số legacy vẫn được giữ, chỉ số sửa ranh giới TeX được báo thêm; không lặng lẽ thay thước đo chỉ cho model mới. Phép sửa này không tự giải quyết tương đương ngữ nghĩa công thức hoặc các phép chuẩn hóa quá rộng khác.

**Áp dụng DL bằng nguồn lực hiện tại**

Đã kiểm tra máy: GTX 1650 4 GB; interpreter đang chạy chưa có PyTorch/Transformers. Mức khả thi sau đây là đánh giá kỹ thuật, chưa phải số đo peak memory:

| Phương án | Khả thi ở máy hiện có | Dữ liệu cần bổ sung |
|---|---|---|
| MLP/CNN nhỏ phân loại vùng | CPU hoặc GPU nhỏ; thích hợp thử nhanh | Nhãn trống/có nội dung và các ca nhạt/gạch xóa khó |
| VietOCR/CRNN dòng | Ứng viên thực tế; kiểm tra batch/chiều rộng, có thể freeze backbone | Crop dòng có transcript đúng, tập người viết mới |
| TrOCR nhỏ / fine-tune giới hạn | Phải đo bộ nhớ, giảm batch và dùng accumulation; không bảo đảm vừa 4 GB | Dòng tiếng Việt đã xác thực và vocabulary phù hợp |
| VLM 0,6–0,9B inference | Cần kiểm tra backend/precision/ảnh; weights vừa không bảo đảm toàn runtime vừa | Bộ thử cùng ảnh với baseline API |
| Fine-tune VLM nhiều tỷ tham số | Nên dùng GPU ngoài có bộ nhớ lớn hơn; LoRA vẫn tốn activation/vision memory | Cặp ảnh–transcript đa dạng, holdout độc lập |
| Train OCR/VLM lớn từ đầu | Chưa hợp lý với 721 trang | Dữ liệu lớn, compute và thiết kế benchmark mới |

Đã tạo `data/baigiai_dl_v1`: 3.343 crop ô, transcript cấp ô, cờ gạch xóa/không chắc và manifest chia theo lớp–bài. Có 2.157 ô đủ điều kiện ban đầu để thử recognizer theo tiêu chí crop đáng tin, nhãn chắc, có nội dung. Đây là transcript **ô nhiều dòng**, chưa phải tập dòng cho VietOCR/TrOCR. Cần gán nhãn/căn chỉnh dòng trước khi train mô hình chỉ đọc một dòng.

Chia nhóm hiện tại cho ra train 1.840 ô, validation 1.208 ô và test thăm dò 295 ô. Tất cả phiếu B nằm trong một nhóm bài và rơi vào validation; train/test thăm dò hiện chỉ có A. Không được gọi đây là đánh giá đại diện cho cả hai loại phiếu, cũng chưa có metadata để chia theo người viết. Cần thu thập thêm nhóm phiếu B hoặc thiết kế hai thí nghiệm: generalization theo bài và adaptation có dữ liệu B, ghi rõ sự đánh đổi.

Đã chạy thử một MLP hai tầng ẩn bằng NumPy: `1024 → 48 → 24 → 1`, dự đoán ô trắng từ đặc trưng ảnh, không nhận dạng chữ. Chọn epoch bằng validation BCE. Khi buộc không bỏ nhầm ô có chữ trên validation, ngưỡng được chọn là >1, tức không tự loại được ô trắng nào. Kết quả này không hỗ trợ bật cơ chế bỏ ô tự động. Nó cho thấy cần đặc trưng/nhãn/mô hình tốt hơn và calibration đúng; không kết luận DL nói chung không phù hợp. Weights và kết quả nằm trong `data/baigiai_dl_v1/blank_mlp*`.

Ở ngưỡng 0,5, MLP đạt accuracy 96,36% trên validation nhưng bỏ nhầm 14/1.029 ô có chữ. Ở 0,9 vẫn bỏ nhầm 3 ô. Đây là ví dụ cụ thể vì sao accuracy cao chưa đủ để quyết định bỏ ô trước OCR. Ngưỡng bảo thủ được chọn bằng validation; không chọn ngưỡng theo kết quả test thăm dò.

**Thiết kế nghiên cứu phù hợp cho khóa luận**

1. Đóng băng định nghĩa bài toán: chép phần viết tay còn hiệu lực, giữ lỗi người viết; tách ô và số câu; xác định quy ước bảng, công thức và đoạn không đọc được.
2. Thu tập xác nhận mới theo người viết/nguồn chụp. Bộ 721 đã được dùng chọn prompt và nghiên cứu lỗi, nên kết quả chạy lại trên bộ này là thực nghiệm thăm dò.
3. Giữ ba baseline: VLM cả trang, VLM + crop ô, detector + recognizer dòng tiếng Việt. Thêm recognizer công thức cho vùng toán và đo lợi ích riêng.
4. Ablation từng biến: layout, ảnh toàn trang, prompt số ô, gạch xóa, thinking, hậu xử lý, model chuyên biệt, voting. Không quy hiệu quả của cả gói thay đổi cho một thành phần.
5. Đánh giá CER/WER, strict CER và CER-eq, cấu trúc ô, gạch xóa, dấu/chữ số, ExpRate công thức, API failures, cost/latency. Bootstrap theo trang/người viết; không coi các ô trong một trang độc lập.
6. Thử active learning: ưu tiên gán nhãn các ô có bất đồng model, chữ nhạt, xóa đè và bảng. Giữ một phần mẫu ngẫu nhiên để ước lượng chất lượng thực, tránh toàn bộ test chỉ gồm ca khó.
7. Nếu dùng pseudo-label từ tập 100k, kiểm tra nguồn nhãn, trùng ảnh, trùng người viết và lỗi do teacher. Manifest local ghi nguồn `5CD-AI/Viet-Handwriting-flash2`; chưa xác minh được chất lượng/nguồn gán nhãn chỉ từ tên dataset. Không dùng dự đoán teacher làm nhãn test độc lập.

**Pipeline đã triển khai và pipeline nghiên cứu tiếp theo**

```mermaid
flowchart TD
    A[Ảnh gốc và metadata loại phiếu] --> B[Hash ảnh và khóa cấu hình run]
    B --> C[Phát hiện ranh giới ô từ ảnh]
    C -->|Tin cậy| D[Ảnh toàn trang và từng ô]
    C -->|Không tin cậy| E[Ảnh toàn trang và tiles]
    D --> F[OCR với số ô cụ thể]
    E --> F
    F --> G[Lưu raw và token của từng lần gọi]
    G --> H[Chuẩn hóa định dạng và xác thực cấu trúc]
    H --> I[Kết quả OCR và cờ cần kiểm tra]
    I --> J[Đánh giá offline bằng nhãn phiên bản cố định]
    I -. hướng thử tiếp .-> K[Ô khó: detector dòng / VietOCR / model công thức]
    K -.-> L[Chọn theo bằng chứng từ ảnh hoặc rà soát]
```

V5 hiện triển khai đường liền. Các nhánh nét đứt là hướng nghiên cứu chưa được bật. Gỡ lặp chỉ khi các nhóm ô hoàn toàn trùng nhau và số crop ảnh hỗ trợ quyết định đó; không tự chọn câu trả lời theo nhãn. Lượt chạy mới giữ ảnh/nhãn/config hashes, raw response text, flags và lịch sử API để có thể đối chứng lại.
