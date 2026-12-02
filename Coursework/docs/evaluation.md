# Coursework — Đánh giá thực nghiệm

> **Phạm vi kết quả:** Báo cáo dưới đây thuộc cấu hình trước: 28 kênh, hồi quy trực tiếp mức Appliances, Transformer/LSTM với lịch sử 2/4 giờ. [Trang tổng hợp kết quả cũ](../reports/previous_results.html) chỉ giữ Transformer 2 giờ và persistence. [Trang CNN–Transformer](../reports/report_all_models.html) dành cho kiến trúc mới, chưa có kết quả chính thức; không dùng số liệu cũ như đánh giá CNN–Transformer.

**LSTM 2 giờ** được chọn bằng validation và giữ nguyên khi test. Trên test, mô hình giảm RMSE **10,00%** nhưng MAE tăng **0,72%** so với persistence. Hai Transformer chưa đạt yêu cầu giảm đồng thời MAE và RMSE ít nhất 5% trên validation.

## 1. Giao thức đã thực hiện

| Hạng mục | Thực tế |
|---|---|
| Dữ liệu | CSV local theo [data.md](data.md); 19.735 mốc, bước 10 phút, split thời gian giữ nguyên |
| Mẫu đánh giá | 2.960 target validation; 2.961 target test, 07/05/2016 04:40–27/05/2016 18:00; cùng rows/timestamps cho mọi phương pháp |
| Đầu vào và mục tiêu | 28 kênh, có hour/weekday, bỏ rv1/rv2; W=12/24; dự báo một bước 10 phút. Scaler fit train, giữ nguyên khi dự báo |
| Training | Bốn run seed 42 trên RTX 3050; AMP FP16 train, FP32 eval; cấu hình tại [trainning.md](trainning.md) |
| Checkpoint | Best từng run theo score validation đã đăng ký; lựa chọn chính tại [selection.json](../reports/selection.json), không chọn lại bằng test |
| Cách test | Rolling one-step dùng quan sát thật trước target, kể cả lịch sử cuối validation; không clipping/làm tròn dự đoán. Attention dùng validation, không dùng test |

## 2. Training, validation và test

| Run | Epoch đã chạy | Best epoch | Score validation |
|---|---|---|---|
| Transformer 4 giờ | 23 | 13 | 0,989156 |
| LSTM 4 giờ | 15 | 5 | 0,952395 |
| Transformer 2 giờ | 28 | 18 | 0,973909 |
| LSTM 2 giờ | 15 | 5 | 0,950593 |

Cả bốn run dừng đúng patience 10 sau best. Best checkpoint được nạp lại và tái tạo metric validation; không dùng weights epoch cuối thay cho best.

| Phương pháp | MAE val | RMSE val | MAE test | RMSE test | R² test | Peak MAE test | Bias test |
|---|---|---|---|---|---|---|---|
| Persistence | 26,162 | 66,430 | 26,738 | 66,837 | 0,459 | 145,859 | -0,125 |
| Transformer 4 giờ | 25,878 | 60,333 | 26,930 | 64,412 | 0,498 | 153,061 | -12,769 |
| LSTM 4 giờ | 24,917 | 58,747 | 26,383 | 61,169 | 0,547 | 144,718 | -7,614 |
| Transformer 2 giờ | 25,480 | 60,388 | 26,246 | 60,770 | 0,553 | 136,852 | -4,474 |
| LSTM 2 giờ | 24,870 | 59,300 | 26,930 | 60,154 | 0,562 | 139,301 | -4,705 |

MAE/RMSE/Peak MAE/Bias theo Wh; R² không đơn vị. Ngưỡng tải cao giữ ở target ≥196 Wh, có **238 mốc validation** và **256 mốc test**. Số liệu đầy đủ tại [metrics.csv](../reports/test/metrics.csv).

| Quan sát | Diễn giải |
|---|---|
| LSTM 2 giờ: MAE 26,930; RMSE 60,154 Wh | Là lựa chọn đã khóa, có RMSE test thấp nhất trong bốn run; MAE cao hơn persistence 0,193 Wh. Không gọi là tốt hơn ở mọi metric |
| Transformer 2 giờ: MAE 26,246; RMSE 60,770 Wh | MAE test thấp nhất quan sát được; giảm 1,84% MAE và 9,08% RMSE so persistence. Không dùng kết quả này để đổi lựa chọn chính |
| LSTM 4 giờ: MAE 26,383; RMSE 61,169 Wh | Có MAE thấp hơn LSTM 2 giờ nhưng RMSE cao hơn. Cửa sổ dài hơn chưa cho cải thiện đồng thời cả hai metric |
| Validation → test | MAE tăng ở cả bốn run, không riêng Transformer. LSTM 2 giờ tăng 8,29%, Transformer 2 giờ tăng 3,01%; persistence tăng 2,20%. Chưa xác định nguyên nhân chỉ từ chênh lệch hai tập |

## 3. Sai số theo mức tải và biến động

Bảng so sánh ba phương pháp với W=12; [báo cáo HTML](../reports/Predict_Report.html) có đầy đủ cả hai W, MAE/RMSE/bias, giờ, thứ và lỗi lớn.

| Nhóm test | N | Persistence MAE | Transformer 2h MAE | LSTM 2h MAE |
|---|---|---|---|---|
| Thấp: ≤100 Wh | 2.332 | 12,161 | 12,575 | 13,669 |
| Vừa: 100–196 Wh | 373 | 36,113 | 35,806 | 32,715 |
| Cao: ≥196 Wh | 256 | 145,859 | 136,852 | 139,301 |
| Không đổi | 872 | 0,000 | 9,044 | 10,424 |
| Có thay đổi | 2.089 | 37,899 | 33,427 | 33,820 |
| Tăng ≥200 Wh | 58 | 315,517 | 315,722 | 313,945 |
| Giảm ≤−200 Wh | 50 | 275,600 | 98,507 | 103,367 |

Ở **872 mốc không đổi**, persistence đúng hoàn toàn còn LSTM thêm khoảng **9.090 Wh tổng sai số tuyệt đối**. Ở **2.089 mốc thay đổi**, LSTM giảm tổng sai số tuyệt đối khoảng **8.520 Wh**. Phần tiết kiệm chưa bù hết phần tăng lỗi, giải thích trực tiếp vì sao MAE toàn test tăng.

LSTM giảm MAE ở bước giảm ≥200 Wh từ **275,600 xuống 103,367 Wh**, trong khi bước tăng ≥200 Wh chỉ giảm từ **315,517 xuống 313,945 Wh**. Vì vậy, giảm RMSE không chứng minh mô hình dự báo tốt các lần bật tải đột ngột. Hai nhóm tăng/giảm là tập con của nhóm thay đổi; không cộng các hàng chồng lấn.

Ở tải thấp, bias LSTM là **+8,039 Wh**; ở tải cao là **−124,558 Wh**. Mô hình có xu hướng dự báo cao ở vùng thấp và bỏ hụt tải cao. Peak MAE giảm xuống **139,301 Wh** vẫn chưa giải quyết được mức dự báo thiếu này.

## 4. Nhiệt độ và tổng quát hóa theo thời gian

Nhóm dùng T_out tại mốc cuối input; các ngưỡng lấy từ train, nhãn khoảng làm tròn khi hiển thị.

| T_out (°C) | N train | N test | Đỉnh test % | Persistence MAE | Transformer 2h MAE | LSTM 2h MAE |
|---|---|---|---|---|---|---|
| < -5.00°C | 0 | 0 | — | — | — | — |
| [-5.00, 2.83)°C | 3.441 | 0 | — | — | — | — |
| [2.83, 5.67)°C | 3.459 | 45 | 2,22 | 14,222 | 11,932 | 12,751 |
| [5.67, 8.80)°C | 3.428 | 277 | 1,08 | 15,343 | 13,531 | 14,147 |
| [8.80, 19.70]°C | 3.486 | 2.184 | 6,91 | 25,137 | 24,780 | 25,515 |
| > 19.70°C | 0 | 455 | 22,20 | 42,593 | 42,440 | 42,905 |

Có **455 mốc** ngoài mức nhiệt độ cao nhất train (>19,7°C), tương đương **15,37% test**. LSTM có MAE **42,905 Wh** ở nhóm này, so với **25,515 Wh** tại [8,8;19,7]°C. Tuy nhiên, tỷ lệ tải cao cũng tăng từ **6,91% lên 22,20%**, và persistence cùng tăng lỗi. Đây là liên hệ với điều kiện khác biệt, chưa chứng minh nhiệt độ gây sai số.

Phân tích theo **24 giờ**, **7 thứ** và năm lỗi lớn của từng phương pháp được lưu tại [group_metrics.csv](../reports/test/group_metrics.csv), [examples.csv](../reports/test/examples.csv). Mỗi nhóm có N để tránh diễn giải các nhóm ít mẫu như một kết luận ổn định.

## 5. Attention và ACF

Trích attention ở eval/FP32 trên **2.960 cửa sổ validation**. Mẫu heatmap cố định tại row **15294**, **26/04/2016 22:00**, dùng cùng target cho hai W.

| Transformer | Layer | Lag cực đại H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|
| Transformer 4 giờ | 1 | 23 | 10 | 2 | 11 |
| Transformer 4 giờ | 2 | 4 | 11 | 4 | 24 |
| Transformer 2 giờ | 1 | 2 | 11 | 11 | 9 |
| Transformer 2 giờ | 2 | 8 | 12 | 3 | 4 |

Trọng số tập trung khác nhau theo head: có cực đại gần target (lag 2/3) và gần biên cũ (lag 23/24 với W=24; lag 11/12 với W=12). ACF train mạnh nhất ở lag 1 (0,7588), giảm còn 0,3128 ở lag 12 và 0,1099 ở lag 24; vị trí cực đại attention không bắt buộc trùng ACF.

Key index j được đối chiếu với lag W−j; hàng query cuối của heatmap khớp đường của chính mẫu đó. Đường trung bình toàn validation được ghi riêng. Attention mô tả trọng số giữa các mốc, không chứng minh importance cảm biến hoặc nhân quả, và không giải thích LSTM chính.

Nguồn: [attention W24](../reports/test/attention/01_transformer_w24/metadata.json), [W12](../reports/test/attention/03_transformer_w12/metadata.json), toàn bộ heatmap/đường lag từng head trong HTML/PDF.

## 6. Nghiệm thu, kiểm chứng và giới hạn

| Transformer | Giảm MAE val | Giảm RMSE val | R² val | Theo đề cương |
|---|---|---|---|---|
| Transformer 4 giờ | 1,08% | 9,18% | 0,572 | Chưa đạt: giảm MAE <5% |
| Transformer 2 giờ | 2,61% | 9,09% | 0,571 | Chưa đạt: giảm MAE <5% |

Chưa đạt mục tiêu cải thiện đồng thời cả hai sai số ít nhất 5% trên validation. Test cho thấy lợi ích chủ yếu ở RMSE và các bước giảm tải; persistence vẫn là đối chứng quan trọng cho tải ổn định. Giữ nguyên kết luận này, không thay loss, cửa sổ hay checkpoint sau khi xem test.

| Kiểm chứng | Bằng chứng |
|---|---|
| Chức năng | 8 kiểm tra đạt: scaler/cửa sổ, model/gradient/attention, trục lag, AMP, resume, CSV mới và dữ liệu sai; [tests.py](../tests.py) |
| Số liệu và checkpoint | Tính lại độc lập metric tổng thể và 340 dòng metric nhóm khớp CSV; hash weights và lựa chọn chính giữ nguyên; [testing.json](../reports/verification/testing.json) |
| Dựng lại báo cáo | Đã chặn hàm load model/forward và đọc CSV gốc: cache và report-only vẫn chạy; hash dự đoán/attention không đổi |
| Hiển thị | HTML desktop/mobile offline, bộ lọc và CSV nhúng đã kiểm tra; PDF đủ mục, font Unicode, không có text ngoài trang |

Mỗi cấu hình mới có một seed; dữ liệu chỉ một ngôi nhà và test đã được xem trong khảo sát trước. Kết quả là chênh lệch quan sát được, chưa đủ chứng minh ưu thế ổn định của kiến trúc hoặc khả năng chuyển sang nhà khác.

**Báo cáo và nguồn cũ:** [Tổng hợp Transformer 2 giờ](../reports/previous_results.html) · [HTML training lưu gốc](../archives/20261122_192442/reports/report_all_models.html) · [HTML test lưu gốc](../reports/Predict_Report.html). Các bảng nhiều model ở trên thuộc bộ gốc; không phải kết quả A/B.
