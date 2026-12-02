# Coursework — Regression top10

| Công việc | Trạng thái |
|---|---|
| Kiến trúc | CNN–MaxPool–Transformer–regression 64→1, top10; train từ đầu toàn bộ |
| Target/scaler | Delta_z; input/target scaler fit Train hợp lệ sau warmup daily lag |
| Log | MSE Val Wh² và RMSE Val Wh; MSE Train (z), score/patience |
| Kiểm tra chức năng | 5 kiểm tra đạt: shape/gradient/pooling, AMP, dữ liệu/scaler, exact resume/early stop và predict/HTML/PDF bằng fixture riêng |
| Kết quả classifier | Giữ checkpoint/history hai run và classification_results.html |
| Train/test chính thức | Chưa chạy; người dùng tự thực thi |
