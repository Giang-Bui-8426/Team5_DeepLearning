# LAB3 — Đặc tả huấn luyện ULMFiT và DistilBERT

Tài liệu quy định cấu hình, thực thi, checkpoint/resume, tracking và báo cáo huấn luyện của dựa vào  kiến trúc nêu ở [model.md](model.md) và nguồn dữ liệu/preprocessing theo [data.md](data.md). 

## 1. Nguyên tắc chung

| Hạng mục | Quy định |
|---|---|
| Bộ run bắt buộc | `ulmfit`: LM adaptation → sentiment classifier mở khóa dần ; `distilbert_256` và `distilbert_512`là hai run full fine-tuning độc lập khác cấu hình `max_length` |
| Dữ liệu | Chia dữ liệu dựa theo [data.md](data.md) |
| Train / validation | Cập nhật weights bằng train fit; validation dùng `eval()` và không gradient. LM dùng text không kèm nhãn sentiment, classifier dùng nhãn 0/1 |
| Tập test | Không tạo test loader hoặc tính test metrics trong training; chỉ đánh giá sau khi khóa lựa chọn theo [demo.md](demo.md) |
| Pretrained | Phải nạp đúng nguồn trong `model.md`; thiếu weights/tokenizer/vocab thì báo lỗi, không âm thầm dùng encoder ngẫu nhiên |
| Tài nguyên | Chạy tuần tự, một pipeline trên GPU mỗi lần. CUDA nếu có, CPU nếu không; ghi thiết bị và phiên bản thư viện thực tế |
| Tái lập | Seed 42 cho Python/NumPy/PyTorch, sampler và DataLoader  |
| Cấu hình thay đổi | Run ID/output riêng khi đổi hyperparameter hoặc dữ liệu; không ghi đè kết quả run đã có |

## 2. Cấu hình train

| Thiết lập | ULMFiT · LM | ULMFiT · Classifier | DistilBERT |
|---|---|---|---|
| API điều phối | fastai `LMLearner` | fastai `TextLearner` | Transformers `Trainer` |
| Batch train / validation | 16 / 16 | 16 / 32 | 16 / 32 |
| Gradient accumulation | 1 | 1 | 1 |
| Độ dài / batching | `LMDataLoader`, `seq_len=80`; stream train/valid riêng | `seq_len=72`, `max_len=1440`; padding/chunking và sắp batch theo fastai | `max_length=256` hoặc `512` theo run; fixed padding đến độ dài tương ứng |
| Dropout | Config AWD-LSTM LM native, `drop_mult=1.0` | Config AWD-LSTM classifier native, `drop_mult=0.5` | Config model theo `model.md` |
| Optimizer | fastai `Adam`, decoupled weight decay | fastai `Adam`, decoupled weight decay | `torch.optim.AdamW` qua Trainer |
| Weight decay | 0.1 | 0.01 | 0.01; không decay bias/LayerNorm |
| Gradient clipping | Global norm 0.25 | Global norm 0.25 | Global norm 1.0 

## 3. Lịch huấn luyện từng pipeline

### 3.1. ULMFiT — một chuỗi stage nối tiếp

| Stage | Lệnh trainable native fastai | Epoch tối đa | LR cực đại | Trọng số bắt đầu |
|---|---|---:|---|---|
| `lm_warmup` · U1a | `freeze()` theo splitter LM: nhóm embedding/decoder có weight tying | 1 | `1e-2` | Pretrained forward LM đã remap embedding theo vocab train fit |
| `lm_adapt` · U1b | `unfreeze()` | 5 | `1e-3` cho các nhóm | Best checkpoint của `lm_warmup` |
| `cls_head` · U2 | `freeze()` theo splitter classifier | 1 | `2e-2` cho head | Encoder từ best LM toàn nhánh U1; head sentiment mới |
| `cls_last` · U3 | `freeze_to(-2)` | 1 | `1e-2` cho head, LR phân bậc bên dưới | Best classifier của `cls_head` |
| `cls_last_two` · U4a | `freeze_to(-3)` | 1 | `5e-3` cho head, LR phân bậc | Best classifier của `cls_last` |
| `cls_full` · U4b | `unfreeze()` | 3 | `1e-3` cho head, LR phân bậc | Best classifier của `cls_last_two` |

| Cơ chế | Đặc tả |
|---|---|
| LR phân bậc classifier | Năm nhóm theo thứ tự embedding, LSTM1, LSTM2, LSTM3, head; `lr_max[i] = head_lr / 2.6**(4-i)`, `i=0..4`; chỉ nhóm đã mở được cập nhật. Ghi LR thực tế từng nhóm |
| Chuyển stage | Nạp best weights của stage trước, giữ nguyên head đã học; tạo optimizer và schedule mới cho stage mới. Đây là chuyển giai đoạn, không phải resume |
| LM → classifier | Chọn best LM bằng validation token loss qua cả hai stage LM, xuất encoder và vocab cùng provenance; bỏ LM decoder, chỉ tạo head sentiment một lần |
| Loss LM | CE dự đoán token kế tiếp và AR/TAR native fastai (`alpha=2`, `beta=1`) khi train; validation đo CE thuần. Log token accuracy/perplexity riêng, không gọi token accuracy là sentiment accuracy |
| Loss classifier | Cross-entropy với nhãn sentiment; giữ tuple output và callbacks RNN native để AR/TAR regularization hoạt động, `alpha=2`, `beta=1` |
| Early Stopping | Chỉ áp dụng trong `lm_adapt` và `cls_full`, theo validation CE loss, patience 2, `min_delta=0`; không bỏ các stage mở khóa một epoch. Reset bộ đếm khi chuyển stage |

### 3.2. DistilBERT 

| Run ID | max_length train / validation | Padding |
|---|---:|---|
| `distilbert_256` | 256 | Fixed 256 |
| `distilbert_512` | 512 | Fixed 512 | 

Hai run có checkpoint, log và history riêng

| Tham số | Giá trị |
|---|---|
| Model khởi tạo | Base encoder và head mới theo `model.md` |
| Epoch tối đa | 5 |
| Learning rate | `2e-5` |
| Schedule | Linear warmup 500 optimizer steps, sau đó linear decay đến 0 theo tổng số step của run |
| Validation / save | Cuối mỗi epoch; lưu cả last trạng thái training và best theo validation |
| Best checkpoint | `eval_accuracy` lớn nhất |
| Early Stopping | Patience 2, `min_delta=0`theo validation CE loss |
| Logging | Mỗi 100 optimizer steps và cuối epoch; TensorBoard local, không gửi log tới dịch vụ ngoài |


## 4. Validation và lựa chọn checkpoint

| Quyết định | Quy tắc |
|---|---|
| Best LM | Validation token CE loss nhỏ nhất , khi bằng nhau giữ checkpoint sớm hơn.|
| Best từng stage classifier ULMFiT | Validation accuracy lớn nhất trong stage, hòa thì giữ epoch sớm hơn |
| Best sentiment mỗi run | Validation accuracy lớn nhất qua mọi epoch classifier của run, hòa giữ epoch sớm hơn. Lưu cả loss/F1 và phase của chính checkpoint đó|
| Global best | So ba best sentiment hợp lệ từ `ulmfit`, `distilbert_256`, `distilbert_512`: accuracy cao hơn → macro F1 cao hơn → CE loss thấp hơn → kết thúc train sớm hơn |
| Điều kiện chọn global | Đủ cả ba run hoàn tất theo lịch hoặc Early Stopping hợp lệ; run bị lỗi/ngắt chưa được coi hoàn thành. Thiếu một run thì báo pending |
| Loss tổng hợp | Validation CE tính theo tổng số review thực sự, không trung bình đơn giản các batch. LM CE tính theo số target token hợp lệ; perplexity là `exp(token_CE)` |
| Metrics sentiment | Accuracy, macro precision/recall/F1 với hai lớp 0/1 cố định, `zero_division=0`; confusion matrix hàng thật/cột dự đoán |
| Early Stopping và best | Epoch cuối vẫn phải lưu history/checkpoint/log trước khi dừng |

## 5. Các giá trị lưu trong checkpoint

| Mô hình | File | Nội dung lưu |
|---|---|---|
| ULMFiT | `<stage>_best.pth`, `lm_best.pth`, `checkpoint_best.pth` | `state_dict` của model tại epoch được chọn |
| ULMFiT | `lm_encoder.pth` | `state_dict` của encoder LM |
| ULMFiT | `vocab.json` | Danh sách token theo thứ tự ID |
| ULMFiT | `last_checkpoint.pth` | `model`: weights và buffers; `opt`: trạng thái optimizer và param groups |
| ULMFiT | `last_state.pt` | `stage_index`, `next_epoch`, `stage_done`, `stage_train_iter`, `history`, `stage_best`, `es_loss`, `bad`, `rng`, `scaler`, `native_sha256`, `train_rng`, `valid_rng`; stage LM thêm `train_rng_items`, `valid_rng_items` |
| DistilBERT | `model.safetensors`, `config.json` | Weights, cấu hình kiến trúc và mapping nhãn |
| DistilBERT | `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt` | Tokenizer, vocabulary và special tokens |
| DistilBERT | `training_args.bin` | Các tham số `TrainingArguments` |
| DistilBERT | `optimizer.pt`, `scheduler.pt`, `scaler.pt` | Trạng thái optimizer, scheduler và AMP scaler (`scaler.pt` khi dùng FP16) |
| DistilBERT | `rng_state.pth` | RNG `python`, `numpy`, `cpu`, `cuda` (khi dùng CUDA) |
| DistilBERT | `trainer_state.json` | Epoch/global step, best metric/checkpoint/step, log history, tiến độ/cấu hình chạy và trạng thái callbacks của Trainer |
| DistilBERT | `lab_state.pt` | `history`, `bad` (số epoch loss không cải thiện), `es_loss` (validation loss tốt nhất) |

## 6. Output và tracking

 Xuất , cập nhật file báo cáo tổng hợp tại `reports/report_all_models.html` khi mỗi run kết thúc

| Mục lục  | Nội dung |
|---|---|
| Tổng quan | Đủ ba run `ulmfit`, `distilbert_256`, `distilbert_512`, trạng thái và cấu hình; ghi cả stage LM prerequisite của ULMFiT. Run chưa xong thể hiện pending/interrupted, không có metrics giả |
| So sánh classifier | Best epoch/stage, validation accuracy/macro F1/loss, số tham số và thời gian; thời gian ULMFiT gồm cả LM adaptation, đồng thời tách riêng LM/classifier |
| Biểu đồ | Các biểu đồ Loss, sentiment accuracy/macro F1, LR theo epoch/step của các model  |
| Chi tiết best | Validation confusion matrix và bảng precision/recall/F1/support đúng best checkpoint |
| Khả năng sử dụng | UTF-8, hình nhúng, không CDN, bảng/nhãn đọc được, thiếu số đo hiện N/A |

| Output tương đối từ `LAB3/` | Vai trò |
|---|---|
| `logs/<run_id>/<stage>/` | TensorBoard của từng stage để theo dõi quá trình train |
| `reports/<run_id>/history.json` | Một history cho mỗi run trong bộ ba, có trường stage/task và cấu hình độ dài |
| `checkpoints/<run_id>/` | Best/last native, best stage dùng chuyển tiếp, encoder/vocab LM khi có, cùng metadata/resume state; mọi đường dẫn được ghi rõ trong history |
| `reports/best_models.csv` | Ba dòng tổng hợp best sentiment, kèm run ID và `max_length` với DistilBERT; không đưa LM vào bảng xếp hạng classifier |
| `reports/selection.json` | Danh sách ba candidate run ID và trạng thái, global-best run/architecture, metric selection, checkpoint path/hash và config/split fingerprint; lưu cấu hình độ dài được chọn, chỉ hoàn chỉnh khi đủ ba run hợp lệ |
| `reports/report_all_models.html` | Báo cáo training/validation tự chứa; dựng lại được từ history và artifact đã lưu |

Kết quả thực nghiệm và nhận xét hiệu quả được viết trong [evaluation.md](evaluation.md) từ output thật.
