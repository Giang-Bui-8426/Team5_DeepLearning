# LAB3 — Thiết kế ULMFiT và DistilBERT

> Tài liệu đặc tả kiến trúc, luồng tensor và cách chuyển trọng số 

## 1. Lựa chọn mô hình và hướng khảo sát

| Nhánh | Nguồn pretrained | Lý do chọn | Thiết kế fine-tuning |
|---|---|---|---|
| **ULMFiT · AWD-LSTM** | AWD-LSTM forward của fastai, pretrained WikiText-103 | Khảo sát transfer learning với encoder hồi quy và bước thích nghi ngôn ngữ miền review | Thích nghi language model trên train fit, chuyển encoder sang classifier mới hai lớp, mở khóa dần |
| **DistilBERT** | `distilbert/distilbert-base-uncased` | Khảo sát encoder self-attention hai chiều với đặc trưng ngữ cảnh và kiến trúc gọn hơn BERT-base | Giữ encoder, tạo sequence-classification head hai lớp và full fine-tuning |

## 2. Luồng tổng quan và giao tiếp

![Hai nhánh chuyển giao và fine-tuning](assets/model_transfer_flow.png)

*Hình 1. Mũi tên chỉ thứ tự tiếp nối trọng số. LM adaptation của ULMFiT học dự đoán token kế tiếp, chưa phải phân loại cảm xúc. [Mở SVG](assets/model_transfer_flow.svg).*

## 3. ULMFiT — thích nghi language model rồi phân loại

![Kiến trúc LM và classifier ULMFiT](assets/model_ulmfit_flow.png)

*Hình 2. Cùng encoder được chuyển từ nhánh trái sang nhánh phải; hai decoder phục vụ hai mục tiêu khác nhau. [Mở SVG](assets/model_ulmfit_flow.svg).*

### 3.1. Encoder và hai loại head

| Thành phần | Cấu trúc baseline fastai | Luồng tensor |
|---|---|---|
| Embedding | `V × 400`, PAD theo vocab fastai | `[B,S] → [B,S,400]` |
| AWD-LSTM forward | Ba tầng một chiều: `400→1152`, `1152→1152`, `1152→400`; giữ embedding/recurrent/weight dropout của fastai | Output tầng cuối `[B,S,400]` |
| LM decoder | Linear `400→V`, weight tying với embedding | Logits token `[B,S,V]`, target là token kế tiếp `[B,S]` |
| SentenceEncoder | Đưa review qua encoder theo các chunk BPTT | Hidden giữ lại `[B,T_keep,400]` cùng mask PAD nội bộ |
| Concat pooling | Nối last valid hidden + max pooling + mean pooling và loại PAD khi pooling | `[B,T_keep,400] → [B,1200]` |
| Sentiment head | Hai khối `LinBnDrop`: `1200→50→2`, có ReLU ở lớp ẩn | Logits `[B,2]` |

- `V` là tổng các vocabulary đã lưu ( output ở Decoder có nghĩa là xác suất xuất hiện ở token tiếp theo của V token) 
- `S`(seq_len) là số lượng token (chunk) xử lí 1 batch LM / khi đổi mục tiêu dự đoán sang nhị phân thì sẽ có cơ chế để nhận biết số chunk 1 review để thực hiện recurrent
- `max_len` : kích thước tối đa cho đầu vào decoder 

### 3.2. Chuyển trọng số và mở khóa

| Stage | Embedding | LSTM 1 | LSTM 2 | LSTM 3 | Head |
|---|---|---|---|---|---|
| U1a | Mở\* | Đóng | Đóng | Đóng | — |
| U1b | Mở | Mở | Mở | Mở | — |
| U2 | Đóng | Đóng | Đóng | Đóng | Mở |
| U3 | Đóng | Đóng | Đóng | Mở | Mở |
| U4a | Đóng | Đóng | Mở | Mở | Mở |
| U4b | Mở | Mở | Mở | Mở | Mở |

\* U1a mở embedding và LM decoder dùng chung trọng số. Cột Head chỉ sentiment head; `—` là chưa có sentiment head.

Các lần mở khóa tiếp tục từ classifier của giai đoạn trước theo chính sách checkpoint trong `trainning.md`; **không nạp lại WikiText-103, không tạo lại head đã học**. Chỉ bước U1→U2 thay loại head từ token prediction sang sentiment. Các nhóm tham số dùng splitter native fastai để áp dụng gradual unfreezing và learning rate phân bậc; epoch/rate cụ thể được chốt trong tài liệu training.



## 4. DistilBERT —  fine-tuning sequence classifier

![Luồng tensor và block DistilBERT](assets/model_distilbert_flow.png)

*Hình 3. Nhánh phải mở chi tiết một trong sáu block; nhánh trái thể hiện head thực tế của thư viện. [Mở SVG](assets/model_distilbert_flow.svg).*

| Thành phần | Cấu trúc / tensor |
|---|---|
| Embeddings | Vocab 30.522; token embedding và position embedding 768 chiều, LayerNorm, Dropout 0,1 → `[B,L,768]` |
| Encoder | 6 Transformer blocks; mỗi block có 12 attention heads, mỗi head 64 chiều; FFN `768→3072→768`, GELU, residual và LayerNorm |
| Biểu diễn review | Lấy hidden state tại `[CLS]`: `hidden[:,0,:] → [B,768]`; không thêm BERT pooler |
| Head mới | `Linear(768,768) → ReLU → Dropout(0.2) → Linear(768,2)` |
| Đầu ra | `outputs.logits: [B,2]`; không sigmoid một đầu ra |
| Giới hạn vị trí | Checkpoint hỗ trợ tối đa 512 vị trí; baseline 256 và phương án thử 512 theo `data.md` |

Thông số encoder/dropout theo [checkpoint config](https://huggingface.co/distilbert/distilbert-base-uncased/blob/main/config.json); luồng head theo [DistilBERT sequence classifier source](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/distilbert/modeling_distilbert.py). DistilBERT không có token-type embeddings; chỉ truyền các input được model hỗ trợ.

| Giai đoạn | Chính sách |
|---|---|
| Khởi tạo | `AutoModelForSequenceClassification.from_pretrained(..., num_labels=2, id2label={0:"negative",1:"positive"}, label2id={"negative":0,"positive":1})`; ghi revision thực tế của model/tokenizer |
| Nguồn trọng số | Nạp encoder từ base checkpoint; `pre_classifier` và `classifier` là head mới, được khởi tạo để học sentiment. Head masked-LM không được dùng làm classifier |
| Fine-tuning | Mở gradient cho embedding, cả 6 blocks và head ngay trong run sentiment; không thêm bước LM adaptation hoặc gradual unfreezing của ULMFiT vào nhánh này |
| Restore/inference | Nạp đủ encoder, head, config và tokenizer của checkpoint sentiment; không gọi lại base checkpoint để thay head đã học |



## 5. Phạm vi `model.py` và điều kiện kiểm tra

`LAB3/model.py` **chưa triển khai**. Source dự kiến chỉ chứa hàm dựng/nạp model, cấu hình kiến trúc và nhóm trainable

| Kiểm tra trước train | Điều kiện đạt |
|---|---|
| Nguồn pretrained | Weights và vocab/tokenizer hợp lệ, có provenance/hash hoặc revision; thiếu/hỏng phải báo lỗi, không âm thầm chạy encoder ngẫu nhiên |
| Input/output | LM trả logits token `[B,S,V]`; hai classifier trả logits sentiment `[B,2]`; nhãn đúng thứ tự negative/positive |
| Chuyển encoder ULMFiT | Encoder classifier bằng encoder LM đã lưu trước optimizer step đầu; vocab/embedding cùng ánh xạ; classifier không còn LM decoder |
| Gradual unfreezing | Đúng nhóm tham số mở ở từng bước; mở khóa không đổi giá trị weights hoặc reset head; gradient đến được phần được mở |
| Mask/PAD và hidden | Pooling ULMFiT loại PAD và không mang state giữa batch review; DistilBERT dùng attention mask hợp lệ |
| Head DistilBERT | Có đầy đủ pre-classifier, ReLU và dropout 0,2; backbone dropout 0,1; không coi head mới là pretrained sentiment |
| Khôi phục | Nạp lại checkpoint đầy đủ với mapping/config/vocab/tokenizer tương ứng; logits ở `eval()` khớp trong sai số số học phù hợp |

Đây là tiêu chí nghiệm thu khi triển khai source, chưa phải các kiểm tra model đã chạy. [Source dựng hình](assets/render_model_flows.py) chỉ tái tạo hình kiến trúc, không tải weights hoặc huấn luyện.


## 6. Bài 1 — Transformer pretrained nhận diện cảm xúc

> Tải model đã học nhận diện cảm xúc từ Hugging Face, giữ nguyên trọng số để suy luận. Model được nạp ở nhánh test và kết quả được dùng tạo report; không huấn luyện trong LAB3 và không đưa vào `trainning.md`.

| Hạng mục | Đặc tả Bài 1 |
|---|---|
| Model | **`distilbert/distilbert-base-uncased-finetuned-sst-2-english`** — [model trên Hugging Face](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) |
| Lý do chọn | Transformer phân loại cảm xúc tiếng Anh đã fine-tune trên SST-2, có sẵn head hai lớp negative/positive |
| Nạp model | `pipeline("sentiment-analysis", model=MODEL_ID, tokenizer=MODEL_ID)` hoặc `AutoTokenizer` và `AutoModelForSequenceClassification` từ cùng checkpoint/revision; không dùng model mặc định ngầm |
| Encoder và head | 6 DistilBERT blocks, hidden size 768; `[CLS] → Linear(768,768) → ReLU → Dropout(0.2) → Linear(768,2)`; nạp cả encoder và head sentiment đã học, không thay head mới |
| Input | Review tiếng Anh, cleanup theo [data.md](data.md); tokenizer của checkpoint, `truncation=True`, `max_length=256`, `padding="max_length"`; `input_ids`, `attention_mask`: `int64 [B,256]` |
| Mapping nhãn | Theo [config checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/blob/main/config.json): `0=NEGATIVE`, `1=POSITIVE`; chuẩn hóa tên thành `negative/positive` khi xuất report, giữ nguyên ID |
| Chế độ suy luận | `model.requires_grad_(False)`, `model.eval()` và `torch.inference_mode()`; không optimizer, backward hoặc cập nhật trọng số |
| Đầu ra | Logits `[B,2]` → softmax một lần → `p_negative`, `p_positive`, nhãn `argmax` và confidence; nếu dùng pipeline đã trả xác suất thì không softmax lại, ghép điểm theo tên nhãn |
| Dữ liệu test | Dùng đúng `test_indices` đã khóa trong `data/splits.npz`; câu nhập tay để minh họa riêng, không có nhãn chuẩn thì không tính accuracy/F1 |
| Giao tiếp với report | Nhánh Bài 1 của `Predict.py` nhận model từ `model.py`, chạy inference, ghép sample/index CSV với nhãn thật để tính metrics và xuất report theo [demo.md](demo.md). Ghi model ID/revision cùng preprocessing; không tạo history hoặc checkpoint training |

![Bài 1 — Luồng Transformer pretrained nhận diện cảm xúc](assets/model_bai1_inference.png)

*Luồng Bài 1: review → tokenizer → encoder và head sentiment đã học → xác suất/nhãn → test và report. [Mở SVG](assets/model_bai1_inference.svg).*

Model nguồn học trên SST-2; kết quả test ở LAB3 là đánh giá trên IMDB local
