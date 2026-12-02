# Coursework — CNN–Transformer phân loại và hồi quy

Dự báo Appliances 10 phút tới từ lịch sử 12 mốc của top10 feature RF. Hai model độc lập: classifier học mức độ biến động; regression học delta có dấu rồi khôi phục điện năng Wh.

| Thành phần | Phạm vi |
|---|---|
| Model | Conv1D → ReLU → MaxPool1D → Transformer → head phân loại hoặc hồi quy; train từ đầu, mở toàn bộ |
| Input | Top10 theo RF trên Train, gồm daily lag và std 2h; data.md |
| Target/loss | Classifier: 3 lớp, Weighted CE/Focal. Regression: delta_z liên tục, MSE |
| Vấn đề | Dự báo sát mức tải thông thường và bước tăng/giảm lớn; kiểm tra cả MAE/RMSE và nhóm bước nhảy |
| Chọn checkpoint | Classifier: Macro-F1 Val cao nhất; regression: S Val thấp nhất. Test chỉ đánh giá cuối |
| Log ưu tiên | Classifier: loss train/val, F1 Macro Val; regression: MSE Val Wh², RMSE Val Wh |
| Đối chứng | Persistence và Transformer 2 giờ cũ; không so class ID với metric hồi quy |
| Bằng chứng | Checkpoint, prediction CSV, metric, HTML/PDF và evaluation sau khi người dùng train/test thật |

Split thời gian giữ nguyên, scaler/RF chỉ fit Train; không dùng dữ liệu tương lai trong input. Test đã được xem trong các thực nghiệm trước nên không coi là holdout mới. Checkpoint/log của classifier và regression được lưu riêng; không nạp weights classifier cho regression.
