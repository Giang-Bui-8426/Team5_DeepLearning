# Dữ liệu và EDA — LAB3 phân tích cảm xúc

Tài liệu quy định nguồn dữ liệu, split, preprocessing và các quyết định từ EDA. Khảo sát dữ liệu  ở [EDA report HTML](../reports/eda_report.html)

## 1. Nguồn và hợp đồng dữ liệu

| Thành phần | Đặc tả đã kiểm tra |
|---|---|
| Nguồn duy nhất | [IMDB_Film_Dataset.csv](../data/IMDB_Film_Dataset.csv) do người dùng cung cấp |
| Dung lượng / số mẫu |  50.000 review |
| Schema | hai cột `review`, `sentiment`; dùng CSV parser vì review có thể chứa dấu phẩy hoặc xuống dòng |
| Bài toán / nhãn | Review phim tiếng Anh; `negative → 0`, `positive → 1`|

## 2. Split cố định 40.000 / 5.000 / 5.000

| Tập | Tổng | Negative | Positive | Vai trò |
|---|---:|---:|---:|---:|
| Train fit | 40.000 | 20.000 | 20.000 | Cập nhật trọng số; phân tích từ vựng và đề xuất preprocessing |
| Validation | 5.000 | 2.500 | 2.500 | Kiểm chứng cấu hình, Early Stopping và chọn checkpoint |
| Test nội bộ | 5.000 | 2.500 | 2.500 | Đánh giá cuối sau khi khóa lựa chọn bằng validation |

![Phân phối nhãn theo split](../reports/figures/eda_01_labels.png)

## 3. EDA 

### 3.1. Độ dài đầy đủ trên train fit

Số đo WordPiece được đối chiếu offline từ cache theo SHA-256 đã lưu

| Đặc trưng train fit | Q1 (25%) | Trung vị | Q3 (75%) | Ý nghĩa |
|---|---:|---:|---:|---|
| Ký tự review gốc | 700 | 970 | 1.587 | Độ dài CSV trước làm sạch |
| Từ cách nhau bởi whitespace sau làm sạch | 125 | 171 | 277 | Mô tả độ dài dễ đọc, không thay thế WordPiece |
| WordPiece trước làm sạch | 167 | 231 | 377 | Có thể gồm token từ markup HTML |
| WordPiece sau làm sạch | 160 | 220 | 356 | Đo trước truncation/padding, gồm `[CLS]` và `[SEP]` |

![Phân phối độ dài đầy đủ](../reports/figures/eda_02_lengths.png)

| Quan sát | Nhận xét / hệ quả |
|---|---|
| Median token sạch train / valid / test = 220 / 219 / 222; Q3 = 356 / 352 / 367,25 | Phân phối kích thước token giữa các hợp khá đều nhau|

### 3.2. Tác động của truncation

![Tác động của truncation](../reports/figures/eda_04_truncation.png)

| max_length | Số review bị cắt | Tỷ lệ review bị cắt | Token còn giữ |
|---:|---:|---:|---:|
| 128 | 35.070 / 40.000 | 87,68% | 41,43% |
| 256 | 16.247 / 40.000 | 40,62% | 68,55% |
| 512 | 5.156 / 40.000 | 12,89% | 89,15% |
### 3.3 Khảo sát thiếu và thừa token không liên quan
![.](../reports/figures/eda_05_padding_cleanup.png)

> Do độ dài token lớn hơn 256 khá nhiều nên việc dùng Dynamic logest (Bù pad dựa vào kích thước token của sample lớn nhất trong lần batch nhưng không vượt quá 256) không làm giảm tỉ lệ bù token bao nhiêu cả 

> Ngoài ra các sample vẫn còn xuất hiên dữ liệu nhiễu nhưng với mât độ khá nhỏ 

### 3.4 Mức độ ảnh hưởng của những từ quyết định 
![.](../reports/figures/eda_06_negation_tail.png)

> Số lượng từ phủ định như no/not/never/neither/nor/cannot xuất hiện ở văn bản được nhãn negation hơn 80% trong tập train (chứng tỏ nó có đóng góp rất lớn trong việc dự đoán nhãn này) nhưng khi bắt cắt để về kích thước số token bằng 256 thì nó chỉ còn có hơn 20% , giảm rất đáng kể . Điều này cho thấy việc cắt về 256 sẽ làm mất khá nhiều thông tin để dự đoán

### 3.5. Tín hiệu positive bị mất khi cắt token

Trong **20.000 review positive**, biểu đồ được thực hiện trên các từ , token thường xuyên xuất hiện trong các review trên

![Mất cue positive theo giới hạn token](../reports/figures/eda_08_positive_truncation.png)

| max_length | Lượt cue giữ | Lượt cue mất | % lượt cue mất | Review mất ≥1 cue | Review mất hết cue |
|---|---|---|---|---|---|
| 128 | 1.911 | 2.708 | 58,63% | 2.076 (59,48%) | 1.902 (54,50%) |
| 256 | 3.278 | 1.341 | 29,03% | 1.020 (29,23%) | 879 (25,19%) |
| 512 | 4.172 | 447 | 9,68% | 337 (9,66%) | 256 (7,34%) |

**Mẫu số:** phần trăm lượt cue tính trên **4.619 lượt**; hai cột review tính trên **3.490 review positive có cue trước cắt**, không phải toàn bộ 20.000 review positive. Mất hết ở 256 là **879/20.000 = 4,40%** toàn lớp positive; ở 512 là **256/20.000 = 1,28%**.

| Cue | Review positive có cue | Review negative có cue | Lượt mất 256 / trước cắt (positive) | Lượt mất 512 / trước cắt (positive) |
|---|---|---|---|---|
| a must | 642 | 70 | 167 / 657 | 52 / 657 |
| must see | 611 | 85 | 165 / 626 | 54 / 626 |
| beautifully | 589 | 88 | 182 / 620 | 66 / 620 |
| wonderfully | 391 | 55 | 126 / 412 | 45 / 412 |
| highly recommend | 371 | 41 | 118 / 382 | 35 / 382 |
| well worth | 349 | 28 | 130 / 357 | 43 / 357 |
| delightful | 311 | 43 | 96 / 334 | 32 / 334 |
| captures | 264 | 39 | 97 / 283 | 39 / 283 |
| is perfect | 253 | 35 | 66 / 268 | 17 / 268 |
| is amazing | 244 | 26 | 65 / 263 | 20 / 263 |
| perfection | 209 | 26 | 81 / 222 | 29 / 222 |
| is wonderful | 193 | 28 | 48 / 195 | 15 / 195 |

**Tái lập:** chạy `python LAB3/EDA.py --positive-cues-only`. Nguồn: [HTML EDA](../reports/eda_report.html#positive-cues) · [tổng hợp](../reports/positive_truncation_summary.csv) · [từng cue](../reports/positive_truncation_terms.csv) · [từng review](../reports/positive_truncation_records.csv) · [ví dụ](../reports/positive_truncation_examples.csv) · [phương pháp/hash](../reports/positive_truncation.json).

## 4. Preprocessing và đề xuất từ EDA

| Hạng mục | ULMFiT (AWD-LSTM) | DistilBERT | Căn cứ / Lưu ý |
|---|---|---|---|
| **Văn bản gốc** | Giữ nguyên CSV | Giữ nguyên CSV | Có thể truy ngược review khi phân tích lỗi |
| **Train / Valid / Test** | Dùng cùng split cố định | Dùng cùng split cố định | Không thay đổi mẫu và nhãn giữa hai model |
| **Làm sạch** | Minimal HTML/whitespace cleanup | `html.unescape` một lần → thay `<br>` bằng space → gộp whitespace | ULMFiT nên dùng tokenizer/preprocessing fastai tương thích pretrained weights; tránh double-cleanup |
| **Nội dung giữ lại** | Giữ phủ định, dấu câu và ngữ cảnh | Giữ phủ định, dấu câu và ngữ cảnh | Không xóa stopwords, stemming hoặc lemmatization tùy tiện |
| **Tokenizer** | fastai tokenizer tương thích ULMFiT | distilbert-base-uncased` WordPiece |  |
| **Vocabulary** | 	Xây vocabulary từ train fit theo quy trình fastai, ánh xạ pretrained embeddings | Vocabulary từ checkpoint DistilBERT | Phải giữ đúng ánh xạ token ID ↔ embedding |
| **Lowercase** | Theo tokenizer và quy trình pretrained ULMFiT | Do uncased tokenizer xử lý | Không tự lowercase toàn bộ văn bản trước tokenizer |
| **Độ dài baseline** | Dynamic theo batch, giới hạn theo cấu hình fastai | `truncation=True`, `max_length=256`, cắt phải | Không ép ULMFiT dùng 256 WordPiece tokens |
| **Padding baseline** | Theo fastai text collator, hỗ trợ xử lý chuỗi độ dài khác nhau | `padding="max_length"` | Hai hệ thống có cơ chế batching riêng |
| **Attention mask** | Không sử dụng BERT-style `attention_mask` | `attention_mask=0` tại PAD | ULMFiT xử lý padding theo pipeline recurrent |
| **Tensor đầu ra** | Token IDs và labels theo fastai | `input_ids`, `attention_mask`: `int64 [B,256]`; `labels`: `int64 [B]` | Nhãn dùng thống nhất `0 = negative`, `1 = positive` |
| **Pretrained weights** | AWD-LSTM pretrained language model | `distilbert-base-uncased` pretrained | Cả hai đều dùng transfer learning |
| **Fine-tuning** | Fine-tune language model trên train fit → fine-tune sentiment classifier | Fine-tune sequence classification model trên train fit | ULMFiT có thêm giai đoạn language-model adaptation |
| **Evaluation** | Accuracy, Macro-F1, Precision, Recall, Confusion Matrix | Các metrics giống ULMFiT | Chọn checkpoint bằng validation, test chỉ dùng cuối cùng |
| **Thí nghiệm bổ sung** | Kiểm tra cấu hình sequence/batching của ULMFiT sau khi có baseline | `max_length=512` | EDA ghi nhận tỷ lệ token nội dung giữ lại tăng từ **68,55% lên 89,15%** khi tăng giới hạn DistilBERT từ 256 lên 512 |
