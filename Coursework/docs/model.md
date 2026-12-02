# Coursework — CNN–Transformer phân loại và hồi quy

Hai model **độc lập về weights và checkpoint**, cùng cấu trúc CNN–Transformer. Mỗi model chỉ có một head; regression train từ đầu, không nạp classifier.

![CNN–Transformer regression](assets/model_cnn_transformer.png)

| Bước chung | Phép toán | Shape |
|---|---|---|
| Input | Top10 RF theo [data.md §2.1](data.md#21-top-10-dùng-chung) · lịch sử 2 giờ | `[B,12,10]` |
| CNN | Đổi trục → Conv1D 10→64, kernel=3, padding=1 → ReLU | `[B,64,12]` |
| Pooling | MaxPool1D kernel=2, stride=2 | `[B,64,6]` |
| Transformer | Đổi trục + sinusoidal PE; 2 layer, d_model=64, 4 head, FFN=128, dropout=0,1, ReLU, post-norm | `[B,6,64]` |
| Biểu diễn | Token cuối | `[B,64]` |

| Model trong model.py | Lớp cuối | Output / ý nghĩa |
|---|---|---|
| `CNNTransformerClassifier` | `Linear(64→3)` | Logits `[B,3]`; softmax khi dự đoán ba mức **độ lớn** biến động |
| `CNNTransformerRegressor` | **`Linear(64→1)`, không softmax/activation** | **Delta_z `[B,1]`**, mức thay đổi điện năng có dấu |

Với regression: inverse delta_z bằng scaler Train → delta Wh; cộng `Appliances` cuối input để dự báo Wh 10 phút tới. Không clip/làm tròn. Class ID hoặc xác suất classifier không tham gia dự báo regression.

CNN học mẫu cục bộ; pooling giảm còn 6 token; Transformer tổng hợp quan hệ thời gian. Pooling có thể mất chi tiết bước nhảy nên cần đánh giá theo nhóm lỗi; chưa khẳng định cải thiện trước khi kiểm chứng.

`forward(X)` trả output của từng model; `return_attention=True` trả thêm hai tensor `[B,4,6,6]`. Token j có tâm lag `12−(2j+0,5)`, vùng tiếp nhận `[2j−1,2j+2]` cắt tại biên. Attention thuộc token CNN/pooling, không phải importance từng lag/cảm biến.

## Model kết hợp classifier 35 feature

`CNNTransformerGuidedRegressor` nhận `[B,12,35]`, cùng bộ 35 cột của regression; bỏ `T_inside_mean`, `RH_inside_mean`.

| Nhánh | Kiến trúc / output |
|---|---|
| Classifier | CNN–Transformer → Linear(64→3) → softmax; `[B,3]` |
| Regression encoder | CNN–Transformer riêng → token cuối `[B,64]` |
| Kết hợp | Concat `[B,64]` + `[B,3]` → Linear(67→1) → delta_z |

Classifier khởi tạo từ best của `cnn_classifier35`; nhánh regression khởi tạo mới. Khi train kết hợp, cả hai nhánh đều mở; MSE truyền gradient qua softmax classifier. Đây là model riêng, không thay hai regression độc lập.

## CNN–LSTM 35 feature

Giữ CNN/pooling và thay Transformer bằng **LSTM 2 tầng, hidden=64, một chiều, dropout giữa tầng=0,1**; không dùng positional encoding/attention.

| Bước | Shape |
|---|---|
| Input → Conv1D(35→64,k=3,p=1) → ReLU | `[B,12,35]` → `[B,64,12]` |
| MaxPool1D(k=2,s=2) → đổi trục → LSTM | `[B,64,6]` → `[B,6,64]` |
| Hidden cuối tầng cuối | `[B,64]` |
| Classifier head | Linear(64→3); softmax khi lấy xác suất |
| Regression kết hợp | Encoder CNN–LSTM riêng: 64 chiều + xác suất classifier: 3 chiều → Linear(67→1) → delta_z |

`CNNLSTMClassifier` train trước. `CNNLSTMGuidedRegressor` nạp best classifier, mở cả hai nhánh để fine-tune bằng MSE; giữ cách inverse delta và khôi phục Wh. Nhánh regression khởi tạo mới. Các model Transformer được giữ để đối chiếu.

### CNN–LSTM top10

Cùng kiến trúc CNN–LSTM ở trên, đổi input thành `[B,12,10]`, Conv1D đầu tiên **10→64**; giữ đúng thứ tự top10 RF. Classifier trả 3 logits. Regression ghép hidden 64 chiều với 3 xác suất classifier rồi qua Linear(67→1). Classifier nguồn là best của `cnn_lstm_classifier10`; cả hai nhánh mở khi train regression. Không dùng weights classifier 35 feature.
