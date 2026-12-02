# Coursework — Huấn luyện CNN–Transformer

Hai classifier và một regressor train từ đầu, mở toàn bộ; không truyền weights giữa các run. Kiến trúc theo [model.md](model.md), input/target theo [data.md](data.md).

## 1. Run và tiêu chí lựa chọn

| Run | Loss tối ưu | Best / early stopping | Log cuối epoch |
|---|---|---|---|
| `cnn_weighted_ce` | Weighted Cross-Entropy; `w∝1/√p`, chuẩn hóa `Σp·w=1` từ Train thực dùng | **Macro-F1 Val tăng** | **Loss Train, Loss Val, F1 Macro Val** |
| `cnn_focal` | Focal γ=2, không class weight | **Macro-F1 Val tăng** | **Loss Train, Loss Val, F1 Macro Val** |
| `cnn_regression_top10` | MSE trên delta_z | **S Val giảm** | **MSE Val (Wh²), RMSE Val (Wh)**; kèm MSE Train (z) |

`S=max(MAE_val/MAE_persistence, RMSE_val/RMSE_persistence)` trên Wh đã khôi phục. Chọn best classifier bằng Macro-F1; best regression bằng S. Không so trực tiếp hai loại score; test không tham gia chọn.

## 2. Cấu hình chung

| Thiết lập | Giá trị |
|---|---|
| Input / cohort | Top10 RF, W12; Train 13.658, Validation 2.960 target |
| AdamW | LR=1e-3, weight decay=1e-4 |
| Ngân sách | Tối đa 100 epoch/run, seed=42 |
| Batch / loader | Train 64, eval 256, workers=0; shuffle cửa sổ Train, giữ thứ tự trong cửa sổ |
| Scheduler | ReduceLROnPlateau theo score của run, factor=0,5, patience=4, threshold=0, min LR=1e-5 |
| Early stopping | **10 epoch hoàn chỉnh không cải thiện score**; hòa giữ best sớm hơn |
| Precision | CUDA AMP FP16 train, FP32 eval; CPU FP32; clip gradient norm=1 sau unscale |

Train dùng counts `[11825,1234,599]`; trọng số Weighted CE ≈ `[0,746079;2,309552;3,314911]`. Focal không dùng trọng số này. Không oversampling/augmentation.

## 3. Checkpoint và output

| Nội dung lưu | Best | Last |
|---|---|---|
| Weights/config/task, epoch/best score/metrics, feature order, scaler, target schema, seed, hashes CSV/split/RF/source; counts/weights lớp | Có | Có |
| AdamW/scheduler/AMP, RNG/shuffle, global step/patience và history | Không | Có |

Ghi nguyên tử; mỗi epoch lưu last, chỉ thay best khi score cải thiện. Cuối run nạp best, xác nhận metric và xuất validation CSV.

| Output | Đường dẫn |
|---|---|
| Từng run | `checkpoints/<run>/{best.pt,last.pt}`, `logs/<run>/`, `reports/<run>/{history.json,validation_predictions.csv}` |
| Nhóm lỗi regression | `reports/cnn_regression_top10/{group_metrics.csv,examples.csv}` |
| Lựa chọn riêng từng task | `reports/selection_<task>.json`, `checkpoints/checkpoint_best_<task>.pt` |
| HTML chung / từng task | `reports/report_all_models.html`, `classification_results.html`, `regression_results.html` |
| Tracking | tqdm batch; console cuối epoch; TensorBoard loss/metric/score/LR; HTML cập nhật sau mỗi epoch |

HTML chung có hai tab phân loại/hồi quy. Tab hồi quy giữ đối chứng Transformer 2 giờ cũ. Đường học train eval và validation ghi rõ cùng đơn vị; loss z-score không so trực tiếp với Wh².

```powershell
python Coursework/train.py --run cnn_regression_top10 --resume
python Coursework/train.py --run cnn_weighted_ce --resume
python Coursework/train.py --run cnn_focal --resume
python Coursework/train.py --run all --resume
python Coursework/train.py --report-only
```

`--resume` tiếp tục last; run hoàn tất tương thích được kiểm tra checkpoint/hash/scaler và metric validation rồi bỏ qua train. Source hash gốc giữ làm provenance; run chưa hoàn tất đổi source cần restart/root riêng. `--restart` lưu output của run vào archives rồi train mới. Ctrl+C giữ last của epoch hoàn chỉnh gần nhất.

## Classifier 35 feature → regression kết hợp

| Thứ tự | Run | Khởi tạo / loss / best |
|---|---|---|
| 1 | `cnn_classifier35` | Train classifier 35 feature từ đầu; Weighted CE inverse square-root frequency từ Train; best/early stop theo Macro-F1 Val |
| 2 | `cnn_regression_guided35` | Nạp best của `cnn_classifier35`; mở cả classifier và regression để train MSE delta_z; best/early stop theo S Val |

Giữ ngân sách/optimizer/scheduler theo cấu hình chung. Log classifier: Loss Train, Loss Val, F1 Macro Val; regression: MSE Val Wh², RMSE Val Wh. Từng run lưu checkpoint/log/report riêng; checkpoint kết hợp chứa weights cả hai nhánh và run/hash/epoch classifier nguồn. Resume dùng weights trong last, không nạp lại classifier ban đầu.

```powershell
python Coursework/train.py --run cnn_classifier35
python Coursework/train.py --run cnn_regression_guided35
```

## CNN–LSTM: classifier trước, regression sau

| Run | Khởi tạo | Loss / best / log |
|---|---|---|
| `cnn_lstm_classifier35` | Từ đầu, input 35 feature | Weighted CE; best/early stop theo Macro-F1 Val; log Loss Train, Loss Val, F1 Macro Val |
| `cnn_lstm_regression_guided35` | Best của `cnn_lstm_classifier35`; mở classifier và regression | MSE delta_z; best/early stop theo S Val; log MSE Val Wh², RMSE Val Wh |

Giữ optimizer, LR, ngân sách và patience của cấu hình chung. Mỗi run lưu checkpoint/log/report riêng. Checkpoint regression chứa cả hai nhánh và nguồn classifier; không ghi đè kết quả Transformer.

```powershell
python Coursework/train.py --run cnn_lstm_classifier35
python Coursework/train.py --run cnn_lstm_regression_guided35
```

### Chạy CNN–LSTM top10

| Run | Quy trình |
|---|---|
| `cnn_lstm_classifier10` | Top10 RF; train từ đầu bằng Weighted CE; best/early stopping theo Macro-F1 Val |
| `cnn_lstm_regression_guided10` | Nạp best của `cnn_lstm_classifier10`; fine-tune cả classifier và regression bằng MSE delta_z; best/early stopping theo S Val |

Giữ các thông số chung và cách log đã nêu. Output nằm riêng trong `checkpoints/<run>/`, `logs/<run>/`, `reports/<run>/`.

```powershell
python Coursework/train.py --run cnn_lstm_classifier10
python Coursework/train.py --run cnn_lstm_regression_guided10
```
