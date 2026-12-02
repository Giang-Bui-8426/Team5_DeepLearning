# Coursework — Test classifier và regression top10

Chọn task bằng `--task regression` (mặc định) hoặc `--task classification`; dùng best checkpoint đã chọn bằng validation của từng task. Không chọn lại bằng Test.

| Hạng mục | Quy định |
|---|---|
| Cohort | 2.961 target Test, split thời gian giữ nguyên; top10/scaler từ checkpoint |
| Input | 12 mốc trước target; daily lag và std 2h causal theo data.md; không fit lại scaler/RF |
| Inference | eval/inference_mode, FP32, batch 256 |
| Output | Regression: inverse delta_z về Wh rồi cộng Appliances cuối input, không clip/làm tròn. Classifier: class ID + ba xác suất softmax |
| Metric | Regression: MSE Wh², RMSE/MAE/bias/Peak MAE Wh, R²/skill. Classifier: Macro-F1/accuracy/precision/recall, confusion matrix/từng lớp |
| Attention | 6 token CNN/pooling; từng layer/head, mẫu cố định validation index 1480 và trung bình validation; tâm lag 1,5…11,5 để định vị nhóm, không phải attention từng lag gốc |
| CSV mới | Tối thiểu 156 mốc quan sát liên tiếp cách 10 phút; trả delta và dự báo Wh tại timestamp +10 phút; không có nhãn thì không tính metric |

Mỗi task lưu `reports/test/<task>/manifest.json`, metrics và `<run>/predictions.csv`. Regression có thêm nhóm lỗi, ví dụ lỗi và attention NPZ/metadata/hình. HTML chung có hai tab; PDF `Predict_Report_<task>.pdf` dùng artifact riêng từng task. Test cache hợp lệ thì bỏ qua inference; --report-only chỉ đọc artifact.

```powershell
python Coursework/Predict.py --task regression
python Coursework/Predict.py --task classification
python Coursework/Predict.py --report-only
python Coursework/Predict.py --input-csv input.csv --out forecast.csv
```

--output-root khớp root training. Kiểm tra prediction=anchor+delta, đúng cohort/scaler/feature order và hash dữ liệu/RF/source/checkpoint. Test từng được xem trong các lần trước nên không coi là holdout hoàn toàn mới. Chỉ viết evaluation khi có train/test thật.
