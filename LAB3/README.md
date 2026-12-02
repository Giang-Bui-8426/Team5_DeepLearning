# LAB3 — Source và cách chạy

Đặc tả tại [docs](docs/lab-description.md). Dataset duy nhất là `data/IMDB_Film_Dataset.csv`; dùng `data/splits.npz` đã khóa. Source không tải dataset khác.

Code theo form LAB1: cấu hình ở đầu file → hàm theo từng nhiệm vụ → `main()` điều phối. `RunRecorder` quản lý history, hai callback nối events native vào recorder. LAB3 dùng fastai/Transformers cho NLP, không import runtime từ LAB1.

| Muốn bảo trì phần nào | Vị trí sửa |
|---|---|
| Ba run, batch, LR, epoch và lịch mở khóa | `train.py`: `CONFIG_PARAMETER`, `DISTILBERT_CONFIG`, `STAGES`, `ONE_CYCLE_CONFIG`; `experiment_parameter()` điều phối từng run |
| Kiến trúc / dropout / độ dài chunk ULMFiT | `model.py`: `LM_CONFIG`, `CLASSIFIER_CONFIG`; `set_trainable()` áp dụng freeze policy |
| CSV, cleanup, tokenization và batching | `data.py`: `Corpus`, `WordPieceDataset`, `fastai_tokens()`, `classification_loader()`, `fastai_loaders()` |
| Ghi history, chọn best theo epoch, HTML training | `TrainReport.py`: `RunRecorder`, `load_runs()`, `build_report()`; LM và sentiment có biểu đồ riêng |
| Test / demo văn bản | `Predict.py`: `load_model()` → `create_test_loader()` → `evaluate()` → lưu CSV/JSON và vẽ hình; `predict_text()` riêng cho nhập tay |
| HTML test | `Predict.py`: `build_prediction_report()` đọc bundle đã lưu, không gọi inference |

Chạy từ gốc repository bằng môi trường riêng (tái sử dụng PyTorch CUDA hiện có):

```powershell
python -m venv --system-site-packages LAB3/.venv
LAB3/.venv/Scripts/python.exe -m pip install -r LAB3/requirements.txt
LAB3/.venv/Scripts/python.exe LAB3/model.py --prepare
LAB3/.venv/Scripts/python.exe LAB3/data.py
LAB3/.venv/Scripts/python.exe LAB3/tests.py
LAB3/.venv/Scripts/python.exe -u LAB3/train.py --run all
LAB3/.venv/Scripts/python.exe -u LAB3/Predict.py --task all
```

`model.py --prepare` tải weights/tokenizer DistilBERT và WikiText-103 forward LM chính thức vào `data/pretrained/`, ghi hash/revision trong manifest. `data.py` kiểm tra CSV/split và cache tokenization; vocab fastai chỉ fit trên train.

| Source | Nhiệm vụ |
|---|---|
| `data.py` | CSV/split, preprocessing và loader/cache riêng từng model |
| `model.py` | Pretrained assets, cấu hình kiến trúc, dựng model/learner native và freeze policy |
| `metrics.py` | Metrics, fingerprint, RNG và I/O dùng chung |
| `train.py` | Cấu hình ba run, điều phối native training, checkpoint/resume và TensorBoard |
| `TrainReport.py` | `RunRecorder` ghi history và dựng một HTML training từ history đã lưu |
| `Predict.py` | Test Bài 1/Bài 2, demo câu nhập tay và HTML tự chứa |
| `tests.py` | Kiểm tra dữ liệu, freeze policy, batch dài, FP16/TAR và resume thực tế |

Chạy riêng bằng `train.py --run ulmfit`, `--run distilbert_256` hoặc `--run distilbert_512`. Tiếp tục run bị ngắt bằng cùng lệnh và `--resume`; checkpoint chỉ cam kết tiếp từ cuối epoch đã lưu. Run đã hoàn tất được giữ nguyên khi `--resume`. Đổi cấu hình dùng root mới qua `--output-root`.

`train.py --smoke` chạy ít review vào `smoke/`; kết quả này không dùng làm thực nghiệm hoặc chọn model chính thức. `tests.py` cũng chỉ ghi vào `smoke/verification/`.

```powershell
LAB3/.venv/Scripts/python.exe LAB3/TrainReport.py LAB3/reports
LAB3/.venv/Scripts/python.exe LAB3/Predict.py --report-only
LAB3/.venv/Scripts/python.exe LAB3/Predict.py --task bai1 --text "The acting is excellent, but the story is disappointing."
```

Training chỉ dùng train/validation. `reports/selection.json` chỉ hoàn chỉnh khi đủ `ulmfit`, `distilbert_256`, `distilbert_512`; test Bài 2 kiểm tra selection và đúng cấu hình độ dài. Hai report: `reports/report_all_models.html` và `reports/Predict_Report.html`. Bài 1 chạy độc lập khi chưa có training; dữ liệu test và metrics không dùng chọn cấu hình.
