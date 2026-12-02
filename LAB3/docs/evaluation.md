# LAB3 — Đánh giá kết quả train và test

Kết quả thuộc lần chạy `epochs5_20261119`, sau khi tăng `lm_adapt` và ngân sách mỗi run DistilBERT lên 5 epoch. Cấu hình chi tiết thuộc [trainning.md](trainning.md), giao thức test thuộc [demo.md](demo.md); tài liệu này chỉ phân tích artifact thực tế.

## 1. Lần chạy và nguồn bằng chứng

| Hạng mục | Kết quả / nguồn |
|---|---|
| Dữ liệu | CSV local, split cố định 40.000 train / 5.000 validation / 5.000 test, cân bằng hai lớp, seed 42; fingerprint giữ nguyên so với training |
| ULMFiT | Hoàn thành 12 global epoch: LM warmup 1 + LM adaptation 5 + sentiment classifier 6 |
| DistilBERT-256 / 512 | Ngân sách **5 epoch/run**, thực tế **3 epoch/run**; history ghi `early_stopped` sau 2 lần validation loss không cải thiện liên tiếp |
| Checkpoint và early stopping | Best chọn bằng validation accuracy; dừng sớm theo validation loss. Vì khác tiêu chí, best checkpoint vẫn có thể ở epoch dừng |
| Trạng thái | Đã dừng training theo yêu cầu; không gọi hai run DistilBERT là đã train đủ 5 epoch |
| Training HTML mới | [report_all_models.html](../reports/report_all_models.html), đã ghi đè báo cáo cũ |
| History | [ULMFiT](../runs/epochs5_20261119/reports/ulmfit/history.json), [DistilBERT-256](../runs/epochs5_20261119/reports/distilbert_256/history.json), [DistilBERT-512](../runs/epochs5_20261119/reports/distilbert_512/history.json) |
| Chọn model | [best_models.csv](../runs/epochs5_20261119/reports/best_models.csv), [selection.json](../runs/epochs5_20261119/reports/selection.json) |
| Test HTML mới | [Predict_Report.html](../reports/Predict_Report.html), gồm cả hai bài, ví dụ và phân tích NLP |

Máy đã có khoảng gián đoạn phần cứng trong quá trình chạy, còn artifact cuối ghi trạng thái `early_stopped`. Hai sự việc cần phân biệt; elapsed kéo dài không phải bằng chứng model đã tính toán GPU liên tục trong toàn khoảng đó.

## 2. Kết quả train / validation

### 2.1. So sánh checkpoint tốt nhất

| Run | Best global epoch | Train accuracy tại best | Validation CE | Validation accuracy | Macro F1 | Lỗi / 5.000 |
|---|---:|---:|---:|---:|---:|---:|
| ULMFiT | 12 | 95,790% | **0,178356** | **94,46%** | **0,944600** | **277** |
| DistilBERT-256 | 3 | 97,170% | 0,342240 | 91,88% | 0,918734 | 406 |
| DistilBERT-512 | 3 | 97,645% | 0,259422 | 93,72% | 0,937199 | 314 |

| Đối chiếu | Quan sát và diễn giải |
|---|---|
| 512 so với 256 | Accuracy tăng **1,84 điểm phần trăm**, giảm **92 lỗi** validation; Macro F1 tăng khoảng 0,018465 |
| Điều kiện so sánh độ dài | Cùng split, seed, pretrained và hash khởi tạo toàn model; cấu hình giống nhau ngoài `max_length` |
| Liên hệ EDA | Phù hợp giả thuyết giữ thêm ngữ cảnh có ích cho review dài; chưa xác nhận nguyên nhân từng lỗi hoặc độ ổn định qua nhiều seed |
| ULMFiT so với 512 | Cao hơn **0,74 điểm phần trăm**, ít hơn **37 lỗi** validation; được chọn trước test |
| Phạm vi test | Chỉ test global best ULMFiT cho Bài 2; không có điểm test riêng của hai checkpoint DistilBERT fine-tune trong lần đánh giá này |

Checkpoint được chọn là [ULMFiT epoch 12](../runs/epochs5_20261119/checkpoints/ulmfit/checkpoint_best.pth), stage `cls_full`, SHA-256 `9606c04c1656d3d669bc9895bd9bc52af38a79bced464eaeff044c4d5d76d4be`.

### 2.2. ULMFiT: thích nghi language model và sentiment classifier

| Global epoch | Stage | Validation CE | Token accuracy | Perplexity |
|---:|---|---:|---:|---:|
| 1 | LM warmup | 4,252367 | 27,874% | 70,2716 |
| 2 | LM adapt 1/5 | 4,142428 | 29,129% | 62,9555 |
| 3 | LM adapt 2/5 | 4,108827 | 29,611% | 60,8753 |
| 4 | LM adapt 3/5 | 4,045706 | 30,302% | 57,1515 |
| 5 | LM adapt 4/5 | 3,981629 | 31,120% | 53,6043 |
| 6 | LM adapt 5/5 | 3,954247 | 31,406% | 52,1564 |

LM validation CE và perplexity giảm qua các epoch, thể hiện dự đoán token tốt hơn trên validation. Đây không phải sentiment accuracy; warmup đã cập nhật weights nên không đại diện pretrained trước thích nghi.

| Global epoch | Phạm vi classifier được train | Train CE | Validation CE | Validation accuracy |
|---:|---|---:|---:|---:|
| 7 | Chỉ head | 0,309902 | 0,207918 | 91,96% |
| 8 | Head + LSTM cuối | 0,257753 | 0,173119 | 93,68% |
| 9 | Head + hai LSTM cuối | 0,225849 | 0,165910 | 94,02% |
| 10 | Toàn encoder, epoch 1/3 | 0,186854 | 0,168985 | 93,98% |
| 11 | Toàn encoder, epoch 2/3 | 0,169033 | **0,164227** | 94,12% |
| 12 | Toàn encoder, epoch 3/3 | 0,134624 | 0,178356 | **94,46%** |

Các stage tiếp tục từ weights đã học. Validation accuracy tăng từ 91,96% ở head-only lên 94,46% cuối cùng nhưng không tăng đều qua mọi epoch. Epoch 12 có accuracy cao nhất, đúng quy tắc checkpoint đã khóa, dù CE cao hơn epoch 11.

### 2.3. Loss và dấu hiệu quá khớp

| Run | Train CE theo epoch | Validation CE theo epoch | Nhận xét |
|---|---|---|---|
| DistilBERT-256 | 0,297172 → 0,172354 → 0,104275 | 0,222180 → 0,279311 → 0,342240 | Train loss giảm, validation loss tăng hai lần liên tiếp; kích hoạt patience 2 dù accuracy tăng 91,16% → 91,30% → 91,88% |
| DistilBERT-512 | 0,270619 → 0,151556 → 0,089825 | 0,200019 → 0,204966 → 0,259422 | Cùng dấu hiệu theo CE; accuracy vẫn tăng 92,54% → 93,44% → 93,72% |
| ULMFiT, epoch 11 → 12 | 0,169033 → 0,134624 | 0,164227 → 0,178356 | Accuracy tăng 0,34 điểm phần trăm nhưng CE xấu đi; ít lỗi hơn không bảo đảm confidence tốt hơn |

Không đổi cấu hình hoặc chọn lại checkpoint theo test. Cần đọc cả accuracy lẫn CE; chưa có phép đo calibration để coi softmax là xác suất đúng đã hiệu chỉnh.

## 3. Kết quả test hai bài

Mỗi nhánh chạy đủ **5.000 review**, gồm 2.500 negative / 2.500 positive, FP32, batch 32, không cập nhật weights. Nguồn: [metrics Bài 1](../runs/epochs5_20261119/reports/test/bai1_pretrained/test_metrics.json), [metrics Bài 2](../runs/epochs5_20261119/reports/test/bai2_best/test_metrics.json), [CSV Bài 1](../runs/epochs5_20261119/reports/test/bai1_pretrained/test_predictions.csv), [CSV Bài 2](../runs/epochs5_20261119/reports/test/bai2_best/test_predictions.csv).

| Model test | CE | Accuracy | Macro precision | Macro recall | Macro F1 | Số lỗi |
|---|---:|---:|---:|---:|---:|---:|
| Bài 1: DistilBERT sentiment SST-2 có sẵn | 0,483916 | 87,68% | 0,878943 | 0,876800 | 0,876626 | 616 |
| Bài 2: ULMFiT epoch 12, thích nghi IMDB | **0,158964** | **94,70%** | **0,947001** | **0,947000** | **0,947000** | **265** |

| Model / lớp | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Bài 1 / negative | 0,850446 | 0,914400 | 0,881264 | 2.500 |
| Bài 1 / positive | 0,907439 | 0,839200 | 0,871987 | 2.500 |
| ULMFiT / negative | 0,947537 | 0,946400 | 0,946968 | 2.500 |
| ULMFiT / positive | 0,946464 | 0,947600 | 0,947032 | 2.500 |

| Model / nhãn thật | Dự đoán negative | Dự đoán positive |
|---|---:|---:|
| Bài 1 / negative | 2.286 | 214 |
| Bài 1 / positive | 402 | 2.098 |
| ULMFiT / negative | 2.366 | 134 |
| ULMFiT / positive | 131 | 2.369 |

| Quan sát | Đánh giá |
|---|---|
| Chênh lệch tổng thể | ULMFiT cao hơn **7,02 điểm phần trăm**, giảm **351 lỗi**, tương đương **56,98%** số lỗi Bài 1 |
| Cân bằng hai lớp | Bài 1 bỏ sót positive nhiều hơn: FN 402, FP 214. ULMFiT có FN 131, FP 134; recall hai lớp gần nhau |
| Phân phối dự đoán | Negative/positive: Bài 1 = 2.688/2.312; ULMFiT = 2.497/2.503 trên test cân bằng |
| Validation so với test | ULMFiT test 94,70% so với validation 94,46%, cao hơn 0,24 điểm phần trăm; chưa thấy sụt mạnh trên split này |
| Cách hiểu so sánh | Bài 1 học sentiment từ SST-2, không fine-tune IMDB local; Bài 2 thích nghi trên 40.000 review IMDB. Chênh lệch phản ánh cả nguồn học, tokenizer và pipeline, không tách riêng tác động kiến trúc |

### 3.1. Đối chiếu trên cùng review

| Kết quả ghép theo source index | Số review |
|---|---:|
| Cả hai đúng | 4.266 |
| Chỉ Bài 1 đúng | 118 |
| Chỉ ULMFiT đúng | 469 |
| Cả hai sai | 147 |

ULMFiT sửa đúng 469 review Bài 1 sai, đồng thời sai 118 review Bài 1 đúng. Cải thiện tổng thể không có nghĩa tốt hơn trên từng mẫu; bảng được tính từ hai CSV đã lưu.

### 3.2. Phân tích lỗi NLP từ ví dụ thực tế

HTML có bốn nhóm FP, FN, đúng negative và đúng positive, mỗi nhóm 4 review. Lỗi chọn confidence cao nhất; mẫu đúng chọn seed 42. Toàn văn và số đo: [ví dụ Bài 1](../runs/epochs5_20261119/reports/test/bai1_pretrained/examples.json), [ví dụ ULMFiT](../runs/epochs5_20261119/reports/test/bai2_best/examples.json).

| Model / review | Nhãn CSV → dự đoán | Quan sát | Diễn giải có giới hạn |
|---|---|---|---|
| Bài 1 / `csv:11130` | negative → positive | 40 từ whitespace, 57 WordPiece, không bị cắt; nội dung khen bản chuyển thể Shakespeare và diễn viên | Có lỗi trên review ngắn; nhãn có vẻ cần kiểm tra, không thể quy lỗi cho truncation |
| Bài 1 / `csv:44412` | negative → positive | 887 từ whitespace; 1.253 WordPiece gồm CLS/SEP, cap 256 nên bỏ 997 token nội dung; có phủ định và tương phản | Mất ngữ cảnh ở review dài; chưa chứng minh phần bị cắt gây dự đoán sai |
| Bài 1 / `csv:27529` | positive → negative | 257 WordPiece, chỉ bỏ 1 token; review kinh dị khen/chê xen kẽ, có `not`, `no`, `But` | Tổng hợp thái độ có thể khó ngay cả khi gần như giữ đủ văn bản; chưa xác nhận model dùng cue nào |
| ULMFiT / `csv:41623` | negative → positive | Review Harold Lloyd có nhận xét hạn chế nhưng nhìn chung khen phim và diễn xuất; confidence khoảng 0,9999998 | Cần kiểm tra nhãn/tiêu chí; softmax cao không chứng minh nhãn CSV sai |
| ULMFiT / `csv:25031` | positive → negative | Review National Velvet chê tình tiết thiếu thực tế, sau đó khen diễn xuất/đạo diễn và kết bằng “A sentimental classic.” | Ví dụ thái độ pha trộn; cần đọc toàn văn, không suy nguyên nhân từ riêng cue tương phản |
| ULMFiT / `csv:38616` | positive → negative | Review Soylent Green chê phim và không khuyên xem; confidence khoảng 0,9999477 | Dấu hiệu nhãn không khớp nội dung cần người xác minh; chưa phải audit toàn bộ nhãn |

WordPiece được đo bằng tokenizer Bài 1 trước truncation. ULMFiT dùng tokenizer/vocab fastai, chunk 72 và `max_len=1440` cho hidden states được giữ; không gọi giới hạn này là cắt 1.440 WordPiece. Cue là mẫu từ vựng có ngữ cảnh thực tế, không phải giải thích nhân quả của model. Giữ nguyên CSV, nhãn và metrics; các ví dụ chọn lọc không đại diện tỷ lệ hiện tượng toàn tập.

## 4. Tài nguyên và thời gian quan sát

| Run | Tham số sentiment model | Peak allocated GPU (MiB) | Tổng elapsed các epoch (phút) |
|---|---:|---:|---:|
| ULMFiT | 39.302.280 | 2.663,37 | 181,87 |
| DistilBERT-256 | 66.955.010 | 1.717,91 | 22,30 |
| DistilBERT-512 | 66.955.010 | 2.569,13 | 474,43 |

512 dùng peak allocated khoảng **1,50 lần** 256. Riêng epoch 3 của 512 ghi elapsed **26.846,28 giây**, gồm khoảng gián đoạn phần cứng; trước đó máy cũng từng bị giới hạn GPU 10 W khi pin thấp. Không dùng tổng elapsed để kết luận mức chênh tốc độ tính toán. Peak allocated là bộ nhớ PyTorch ghi nhận, không phải tổng VRAM hệ thống.

| Test trên 5.000 review | Bài 1 | ULMFiT |
|---|---:|---:|
| Nạp model (giây) | 53,43 | 0,54 |
| Forward có đồng bộ GPU (giây) | 31,55 | 26,31 |
| Đánh giá và xuất artifact, không gồm nạp model (giây) | 32,49 | 29,26 |

Đây là một lượt đo trên RTX 3050 Laptop 6 GB. Chi phí khởi tạo/cache và tokenizer/batching/độ dài khác nhau; không dùng thời gian đơn lẻ để khẳng định kiến trúc nào luôn nhanh hơn.

## 5. Kiểm chứng và giới hạn kết luận

| Kiểm chứng | Bằng chứng |
|---|---|
| Training, selection và checkpoint | [verification.json](../runs/epochs5_20261119/reports/verification.json): đối chiếu số mẫu, fingerprint, hash weights và best validation; weights không đổi sau test |
| Ghép đúng review | Mỗi CSV có đúng 5.000 source index duy nhất, nhãn khớp split, support 2.500/lớp; kiểm tra thứ tự sau fastai SortedDL |
| Metrics độc lập | Tính lại accuracy/F1/CM từ CSV; xác suất khớp softmax raw logits. CE tính bằng `logsumexp(logits) - logit_nhãn_đúng`, lệch JSON khoảng 5,99×10⁻⁹ ở Bài 1 và 7,86×10⁻⁹ ở ULMFiT |
| Ví dụ và NLP | Đối chiếu 16 ví dụ/nhánh với CSV và văn bản; kiểm tra độc lập WordPiece bằng tokenizer thực tế |
| HTML offline | [QA desktop/mobile](../runs/epochs5_20261119/reports/qa/verification.json): không ảnh hỏng, request HTTP hay lỗi JavaScript; [report-only](../runs/epochs5_20261119/reports/qa/report_artifact_checks.json) dựng lại cùng HTML mà không nạp Corpus/model |

| Giới hạn | Hệ quả |
|---|---|
| Một seed, một split | Chưa xác nhận độ ổn định của chênh lệch qua nhiều lần chạy |
| Test nội bộ, thiếu movie/source ID | Không so trực tiếp với official IMDB benchmark; chưa bảo đảm độc lập theo phim hoặc loại hết near-duplicate |
| Test đã dùng ở lần chạy trước | Đây là đánh giá lại trên cùng test, không phải benchmark mới hoàn toàn chưa từng quan sát |
| DistilBERT dừng ở 3/5 epoch | Không kết luận hiệu quả train đủ 5 epoch; đã chấp nhận dừng tại trạng thái lưu được |
| Confidence và nhãn | Chưa hiệu chỉnh xác suất hoặc audit toàn bộ nhãn; nhận xét thủ công không thay nhãn chuẩn |
| Khác nguồn học/pipeline | Không quy riêng mức tăng test cho kiến trúc ULMFiT, LM adaptation hoặc độ dài |

Model được chọn bằng validation là **ULMFiT epoch 12**, đạt **test accuracy 94,70% và Macro F1 0,947000**. DistilBERT-512 tốt hơn 256 trên validation ở lần chạy này với mức dùng bộ nhớ cao hơn; chưa có kết quả test riêng để mở rộng kết luận đó sang test.
