# LAB2 — Dữ liệu và kết luận EDA

Tài liệu quy định dữ liệu, cách chia tập, đầu vào và các kết luận EDA phục vụ triển khai. Thiết kế mạng thuộc [model.md](model.md); cấu hình augmentation và DataLoader thuộc [trainning.md](trainning.md); quy trình test thuộc [demo.md](demo.md).

## 1. Dataset và nhãn

Dùng **CIFAR-10** qua `torchvision.datasets.CIFAR10`

| Thuộc tính | Yêu cầu |
|---|---|
| Train gốc /  test | 50.000 / 10.000 ảnh, tổng 60.000 |
| Ảnh gốc | RGB, 32×32×3; mảng NHWC `[N,32,32,3]`, `uint8`, pixel 0–255 |
| Nhãn | Một nhãn nguyên 0–9 cho mỗi ảnh; không có lớp bổ sung |
| Cân bằng lớp | Train gốc 5.000 ảnh/lớp;  test 1.000 ảnh/lớp |

Thứ tự lớp phải thống nhất giữa dataset, đầu ra mạng và báo cáo dự đoán:

| ID | Lớp | ID | Lớp |
|:--:|---|:--:|---|
| 0 | airplane | 5 | dog |
| 1 | automobile | 6 | frog |
| 2 | bird | 7 | horse |
| 3 | cat | 8 | ship |
| 4 | deer | 9 | truck |

Không đổi chỉ số nhãn khi trình bày tên lớp. Cột đầu ra thứ `k` luôn ứng với lớp có ID `k`.

![Ảnh mẫu thuộc 10 lớp CIFAR-10](assets/eda_class_gallery.png)

*Ảnh mẫu trích từ báo cáo EDA*

## 2. Split cố định và giới hạn sử dụng

| Tập | Số ảnh | Mỗi lớp | Mục đích |
|---|---:|---:|---|
| Train fit | 45.000 | 4.500 | Học trọng số; fit các thống kê hoặc phép biến đổi cần học từ dữ liệu |
| Validation | 5.000 | 500 | Chọn cấu hình, augmentation, epoch và checkpoint |
|  test | 10.000 | 1.000 | Đánh giá cuối cùng sau khi khóa lựa chọn bằng validation |

Train fit và validation cùng lấy từ **50.000 ảnh train gốc**, chia phân tầng theo lớp. Test lấy riêng bằng `CIFAR10(train=False)`. [Biểu đồ phân phối nhãn](assets/eda_class_distribution.png) đối chiếu số lượng trên.


## 3. preprocessing

Áp dụng cho ba kiến trúc đã chọn: **ResNet18, VGG16 và DenseNet121**. Lựa chọn weights cụ thể thuộc [model.md](model.md); dữ liệu phải đi qua preprocessing khớp `weights.transforms()` của weights đó.

| Bước / đầu ra | Yêu cầu |
|---|---|
| Ảnh đầu vào | Giữ RGB, không flatten hoặc chuyển grayscale trước CNN |
| Resize và crop khi validation/test | Resize cạnh ngắn thành 256, giữ tỷ lệ; center crop 224×224; bilinear, antialias bật |
| Chuyển kiểu | Pixel được chuyển thành `float32` trong `[0,1]` trước normalization |
| Normalize | ImageNet mean `(0.485,0.456,0.406)`, std `(0.229,0.224,0.225)` theo thứ tự RGB |
| Batch đưa vào mạng | `x`: `[B,3,224,224]`, `float32`, mọi giá trị hữu hạn; sau normalize không còn giới hạn trong `[0,1]` |
| Batch nhãn | `y`: `[B]`, `torch.long`, giá trị 0–9, khớp từng ảnh |


Train được augmentation ngẫu nhiên theo [trainning.md](trainning.md), vẫn phải thỏa hợp đồng tensor cuối cùng. Tách dataset/transform train và validation để augmentation không lan sang validation; validation và test dùng cùng preprocessing tất định. Inference phải khớp preprocessing đã lưu cùng checkpoint

## 4. EDA 

Nguồn: [EDA Report](../reports/eda_report.html). Các phép phân tích dùng ảnh RGB gốc 32×32×3. Flatten thành 3.072 giá trị chỉ đổi cách sắp xếp pixel, không bỏ pixel

### 4.1. Các phân tích và phạm vi sử dụng

Mean/std tính trên **toàn bộ pixel RGB/255 của 45.000 train fit**:

| Kênh | Mean | Std |
|---|---:|---:|
| R | 0.49184 | 0.24705 |
| G | 0.48254 | 0.24354 |
| B | 0.44682 | 0.26169 |

Đây là số liệu mô tả CIFAR-10. Normalization đầu vào pretrained vẫn theo mục 3; không thay ImageNet mean/std bằng số liệu EDA.

![Histogram RGB từ mọi pixel ảnh gốc](assets/eda_rgb_histograms.png)

### 4.2. Màu, texture và phân bố giữa các tập

![Phân bố đặc trưng ảnh gốc theo lớp](assets/eda_class_feature_boxplots.png)

| Biểu đồ | Quan sát từ EDA | Giả thuyết / nhận xét | Đề xuất augmentation |
|---|---|---|---|
| [Toàn vẹn / phân phối lớp](assets/eda_class_distribution.png) | Train fit có 4.500 ảnh/lớp. | Không có mất cân bằng lớp theo số lượng. |  |
| [Gallery ảnh gốc](assets/eda_class_gallery.png) | Ảnh 32×32 có nền và hướng chụp khác nhau |Vật thể chiếm gần hết khung 32x32 nên chỉ crop và flip nhẹ| RandomResizedCrop(scale=(0.70,1.00), ratio=(0.90,1.10)) + HorizontalFlip(0.5) để làm ảnh đa dạng hơn |
| [Brightness](assets/eda_class_feature_boxplots.png) | Theo lớp: airplane (≈0.55) và ship (≈0.52) sáng nhất; frog (≈0.44), automobile (≈0.45) tối nhất. Whisker mọi lớp trải ≈0.13–0.91 | Các box chồng lấn mạnh nên đây là tín hiệu yếu, chưa phải shortcut nghiêm trọng. Ảnh rất tối/rất sáng có ở mọi lớp | Không đề xuất đổi brightness  |
| [Contrast](assets/eda_class_feature_boxplots.png) | Theo lớp: truck (≈0.24) và automobile (≈0.225) cao nhất; bird, deer, frog thấp nhất (≈0.165–0.17). Chênh ≈ 0.9 IQR | Phương tiện có contrast cao hơn động vật nhưng đây cũng là sự thật bởi xe thường bóng hơn | Không đề xuất đổi   |
| [Saturation / colorfulness](assets/eda_class_feature_boxplots.png) | Saturation pooled 0.171/0.255/0.356; colorfulness 0.083/0.121/0.168. Saturation theo lớp: frog (≈0.35), deer (≈0.31), bird (≈0.30) cao; truck, ship, airplane, automobile thấp (≈0.23–0.24). Colorfulness gần đồng đều giữa lớp (≈0.12–0.145) | Saturation phân hóa theo lớp (nền tự nhiên so với nền nhân tạo), colorfulness thì không | Saturation=0.2 |
| [Edge / tương quan đặc trưng](assets/eda_class_feature_boxplots.png) | Edge pooled 0.045/0.056/0.068 (đo ở 32×32 gốc). Theo lớp: automobile, truck cao nhất (≈0.067); frog, horse ≈0.063; cat, dog ≈0.055; airplane, bird, ship thấp nhất (≈0.045–0.047). Chênh giữa nhóm cao và thấp ≈ 1 IQR | Nền phẳng (trời, biển) so với nền nhiều chi tiết | RandomErasing(p=0.25) để model ít dựa vào nền |
| [Prototype / std / bố cục](assets/eda_rgb_prototypes.png) | Cặp prototype gần nhất cat–dog, Euclidean=1.618 trên 3.072 chiều. | Độ gần màu/bố cục trung bình không xác định được phép augmentation cần thiết. | Không đề xuất  |

Hình đối chiếu: [prototype/std](assets/eda_rgb_prototypes.png), [bố cục dọc/ngang](assets/eda_spatial_profiles.png), [tương đồng prototype](assets/eda_prototype_similarity.png), [tương quan đặc trưng](assets/eda_feature_correlations.png), [phân bố ba tập](assets/eda_distribution_shift.png)

### 4.3. PCA và t-SNE theo phương sai tích lũy

| Thành phần | Quy trình / kết quả thực đo |
|---|---|
| Đầu vào PCA | `[45000,3072]`, toàn bộ RGB gốc chia 255; center theo train fit |
| Ngưỡng 90% / 95% / 99% | **99 / 216 / 657 PC** |
| Quy tắc chọn PC cho t-SNE | Số PC nhỏ nhất có tổng tỷ lệ phương sai tích lũy ≥ 99%|
| Kiểm tra ngưỡng | 656 PC giữ 98.99734%; **657 PC giữ 99.00039%** phương sai train fit |
| Mẫu vẽ t-SNE | **5.000 ảnh train fit, 500 ảnh/lớp**, seed 42; lấy đủ pixel gốc rồi chiếu bằng 657 PC đã chọn |
| t-SNE | Input `[5000,657]` → output `[5000,2]`; Euclidean, perplexity 30, learning rate `auto`, tối đa 1.000 iterations |

![PCA trên toàn bộ RGB gốc và phương sai tích lũy](assets/eda_pca_variance_projection.png)

![t-SNE nhận 657 PC giữ ít nhất 99% phương sai](assets/eda_tsne_clusters.png)

- Hình [tái tạo ảnh gốc](assets/eda_pca_reconstruction.png) cho thấy việc phương sai giữ lại cao giúp bảo toàn về mặc thị giác nhưng vẫn còn mờ làm mất các chi tiết cần thiết mà còn lại tốn chi phí tái tạo lại 2D nữa .
-  PCA đã giữ 99% phương sai 10 lớp vẫn chồng lấn đáng kể trên t-SNE. Điều này cho thấy quan hệ lân cận dựa vào khoảng cách các điểm biểu diễn RGB chưa phản ánh rõ ranh giới nhãn khi trực quan hóa bằng t-SNE.
> Kết luận : Việc  dự đoán dựa trên khoảng cách pixel không làm các lớp dễ phân biệt mà có thể sẽ dựa vào nhận diện các đặc trừng nhờ CNN , do đó việc PCA để làm giảm chiều dữ liệu sẽ làm mất các chi tiết sắc nét làm ảnh hưởng đến kiến trúc CNN

Phương pháp tham chiếu: [PCA](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html), [t-SNE](https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.TSNE.html). 

