# LAB3 — Đặc tả test, demo và báo cáo dự đoán

Tài liệu quy định đầu vào, quy trình suy luận/đánh giá và output của `LAB3/Predict.py`

## 1. Hai nhánh kiểm thử

| Nhánh | Model đưa vào test  | Phạm vi đánh giá |
|---|---|---|
| **Bài 1 · `bai1_pretrained`** | `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, giữ nguyên encoder và head đã học | Nhận diện cảm xúc bằng model có sẵn, đánh giá chuyển miền SST-2 → IMDB  |
| **Bài 2 · `bai2_best`** | Best sentiment checkpoint được chọn bằng validation từ **`ulmfit`, `distilbert_256`, `distilbert_512`**, đọc từ `reports/selection.json` | Đánh giá cuối của model được chọn bằng validation, không chọn lại bằng test |

## 2. Đầu vào và cấu hình thực thi

| Thành phần | Yêu cầu |
|---|---|
| Dataset | CSV local trong `data.md`; dùng đúng `test_indices` đã lưu trong `data/splits.npz` |
| Quy mô test | Đủ 5.000 review, gồm 2.500 negative / 2.500 positive |
| Mapping | `0=negative`, `1=positive` |
| Preprocessing | Khôi phục tokenizer/vocab và cấu hình của chính checkpoint |
| Batch  | Batch size 32 |
| Device  | CUDA nếu có, CPU nếu không |
| Chế độ model | `requires_grad_(False)`, `eval()` và `torch.inference_mode()`; không optimizer, backward, augmentation hoặc cập nhật weights |

## 3. Quy trình của `Predict.py`

| Bước | Xử lý bắt buộc |
|---|---|
|1 . Nạp data & model | Dựa theo thông tin đã nêu ở mục 1 và 2 |
| 3 · Tạo test loader | Dùng preprocessing đã khóa; giữ `source_index` xuyên suốt batching. Với fastai, sắp batch theo độ dài không được làm ghép sai review với dự đoán |
| 4 · Forward | Lấy logits hai lớp cho từng batch |
| 5 · Tổng hợp | Tính CE loss, xác suất và nhãn, cộng dồn đủ 5000 mẫu rồi tính metrics toàn tập |
| 6 · Lưu kết quả | Lưu JSON/CSV/PNG để truy vết |
| 7 · Report | Dựng một HTML tổng hợp từ dữ liệu đã lưu|


## 4. Metrics 

| Hạng mục | Định nghĩa |
|---|---|
| Xác suất / nhãn | `softmax(logits, dim=1)` cho hai lớp; `predicted_id=argmax`; `confidence=max(p_negative,p_positive)` |
| Tổng thể | Accuracy, macro precision/recall/F1 với hai lớp 0/1 cố định, `zero_division=0`; tính trên toàn tập test |
| Theo lớp | Precision, recall, F1 và support; support mỗi lớp bằng 2.500 |
| Confusion matrix | Ma trận 2×2; hàng là nhãn thật, cột là nhãn dự đoán, thứ tự negative rồi positive; tổng các ô bằng 5.000 |

## 5. Nội dung report HTML

| Phần | Nội dung cần có |
|---|---|
| Tổng quan | Bài 1 pretrained sentiment và Bài 2 global best, trạng thái từng nhánh, model nguồn, device, số mẫu và fingerprint. Bài 2 ghi kiến trúc/run và cấu hình độ dài thực tế được chọn bằng validation từ bộ ba candidate |
| Bảng kết quả | Test loss, accuracy, macro precision/recall/F1 và thời gian của từng nhánh đã chạy đủ; không ghép số liệu validation vào cột test hoặc gọi model chưa chạy là thua |
| Theo từng nhánh | Classification report, confusion matrix và phân phối dự đoán; mapping negative/positive rõ ràng |
| Ví dụ lỗi | Tối đa 4 false positive và 4 false negative có confidence cao nhất; đồng điểm xếp theo source index, thiếu nhóm nào ghi rõ. Giữ index, nhãn thật/dự đoán, xác suất và toàn văn trong khối mở rộng |
| Ví dụ đúng | Chọn tối đa 4 review đúng mỗi lớp bằng seed 42; thiếu thì lấy số hiện có. Ghi cách chọn để người đọc không coi minh họa là mẫu đại diện toàn tập |
| Nhận xét NLP | Minh họa phủ định, câu tương phản hoặc review dài khi thực sự có trong ví dụ; chỉ là chẩn đoán sau test, không kết luận nhân quả từ cue. Nếu hiển thị thông tin cắt WordPiece phải đo từ tokenizer tương ứng; không gọi giới hạn hidden của ULMFiT là cùng loại truncation |
| Đối chiếu và so sánh hai bài | Cùng tập test nhưng khác nguồn pretrained, quy trình thích nghi và tokenizer. Model Bài 1 học sentiment trên SST-2; Bài 2 được train trên train fit IMDB local hãy dựa vào đó để đưa ra các nhận xét chính xác về chúng|

Report phải dựng từ artifact thật. `evaluation.md` sẽ phân tích kết quả sau khi train/test hoàn tất; không điền trước accuracy/F1, ví dụ dự đoán hoặc kết luận mô hình thắng.
