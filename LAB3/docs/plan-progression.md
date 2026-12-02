# LAB3 — Tiến độ triển khai và nghiệm thu

Trạng thái dưới đây phân biệt code đã có, kiểm tra trên subset và thực nghiệm đầy đủ. History/selection là nguồn theo dõi tiến trình run; không đánh dấu hoàn tất chỉ vì source hoặc report đã tồn tại.

## 1. Trạng thái hiện tại

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| CSV và split cố định | Đã kiểm tra | [EDA](../reports/eda_report.html), [data.py](../data.py), `data/splits.npz`; CSV gốc giữ nguyên |
| Môi trường riêng | Đã cài và kiểm tra import | [requirements](../requirements.txt), `.venv/`; dùng PyTorch CUDA hiện có |
| Pretrained assets | Đã chuẩn bị | `data/pretrained/manifest.json` lưu model ID/revision/hash; không tải dataset thay thế |
| Tiền xử lý / loader | Đã triển khai và kiểm tra | [data.py](../data.py), cache `data/prepared/`; vocab fastai chỉ fit train |
| Model và freeze policy | Đã triển khai và kiểm tra trên dữ liệu thật | [model.py](../model.py), [tests.py](../tests.py); head → LSTM cuối → thêm LSTM → toàn encoder |
| Native checkpoint / resume | Đạt kiểm tra subset | [verification.json](../smoke/verification02/verification.json): fastai và Trainer có max absolute weight difference 0 khi so chạy liên tục với dừng/tiếp tục |
| Training đầy đủ Bài 2 | Đã hoàn tất cả ba run | [ULMFiT](../reports/ulmfit/history.json): 4 LM + 6 classifier epoch; [DistilBERT-256](../reports/distilbert_256/history.json) và [512](../reports/distilbert_512/history.json): 3 epoch/run |
| Chọn global best | Đã khóa ULMFiT epoch 10 bằng validation | [best_models.csv](../reports/best_models.csv), [selection.json](../reports/selection.json); không chọn lại bằng test |
| HTML training | Đã sinh từ history đầy đủ | [TrainReport.py](../TrainReport.py), [report_all_models.html](../reports/report_all_models.html) |
| Test Bài 1 | Đã hoàn tất 5.000 review | [Metrics](../reports/test/bai1_pretrained/test_metrics.json), [HTML](../reports/Predict_Report.html) |
| Test Bài 2 | Đã hoàn tất 5.000 review, đúng checkpoint đã chọn | [Metrics](../reports/test/bai2_best/test_metrics.json): accuracy 94,74%; [verification](../reports/verification.json): index/nhãn/hash/metrics khớp, CE tính lại từ raw logits |
| HTML offline | Đã kiểm tra hai report cuối | [HTML QA cuối](../smoke/html_qa_final/verification.json): desktop/mobile, ảnh nhúng, không request HTTP khi mở offline; report-only dựng lại thành công |
| Evaluation cuối LAB | Đã cập nhật từ training và test thật | [evaluation.md](evaluation.md): so sánh validation 256/512, ULMFiT, test, lỗi, tài nguyên và giới hạn |
| Bảo trì source theo form LAB1 | Đã tách cấu hình, recorder và các bước predict; kiểm tra tương thích đạt | [Hướng dẫn source](../README.md), [regression](../smoke/refactor_lab1/regression.json), [kiểm tra resume](../smoke/refactor_lab1/final_verification/verification.json); CSV dự đoán của hai bài khớp bản trước trên đủ 5.000 review/bài |

## 2. Bàn giao

Các bước triển khai, train, chọn checkpoint, test và báo cáo của bộ run đã duyệt đã hoàn tất. [Verification cuối](../reports/verification.json) lưu đối chiếu ba run, fingerprint gốc, checkpoint, cùng khởi tạo 256/512, metrics từ CSV và CE từ raw logits. Các giới hạn thống kê và nghi vấn nhãn được ghi trong evaluation; chưa thay đổi dataset hoặc mở thêm thí nghiệm.

Hướng dẫn thực thi và phạm vi từng source ở [README LAB3](../README.md). Source không cần import runtime từ các LAB khác. Các đầu ra `smoke/` dùng kiểm tra chức năng, không thay kết quả thực nghiệm trên split đầy đủ.
