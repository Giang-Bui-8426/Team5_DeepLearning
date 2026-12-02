# Coursework — Dữ liệu và căn cứ thiết kế từ EDA

## 1. Dữ liệu 

Dùng **UCI Appliances Energy Prediction**, ghi nhận tiêu thụ điện và điều kiện môi trường tại một ngôi nhà tiết kiệm năng lượng ở Bỉ. Cảm biến nhiệt độ/độ ẩm gửi dữ liệu khoảng 3,3 phút/lần, sau đó lấy trung bình theo 10 phút; điện năng được ghi mỗi 10 phút. Thời tiết từ trạm Chièvres được nội suy về cùng bước thời gian

| Thuộc tính | Dữ liệu local đã kiểm tra |
|---|---|
| File | `Coursework/data/energydata_complete.csv` |
| Quy mô | 19.735 dòng, 29 cột: `date` + mục tiêu + 27 biến khác |
| Thời gian | 11/01/2016 17:00 → 27/05/2016 18:00;  137 ngày |
| Một dòng | Một mốc quan sát cách mốc trước 10 phút |
| Toàn vẹn | 0 giá trị thiếu/không hữu hạn; 0 timestamp trùng; 0 bước thời gian bất thường |

`Appliances` đo **Wh trong khoảng 10 phút** cung cấp mục tiêu tiêu thụ tổng hợp; không có nhãn điện năng riêng cho từng thiết bị

| Cột | Ý nghĩa và đơn vị | Vai trò |
|---|---|---|
| `date` | Ngày giờ quan sát | Sắp xếp chuỗi, chia tập, tạo đặc trưng giờ |
| `Appliances` | Điện năng thiết bị gia dụng, Wh | Giá trị tương lai là nhãn; giá trị quá khứ là đầu vào |
| `lights` | Điện năng đèn, Wh | Đầu vào quá khứ |
| `T1`–`T9` | Nhiệt độ tại 9 vị trí trong nhà, °C | Đầu vào quá khứ |
| `RH_1`–`RH_9` | Độ ẩm tương đối tại cùng các vị trí trên, % | Đầu vào quá khứ |
| `T_out`, `Tdewpoint` | Nhiệt độ ngoài trời và điểm sương tại trạm thời tiết, °C | Đầu vào quá khứ |
| `Press_mm_hg`, `RH_out` | Áp suất, mm Hg; độ ẩm ngoài trời, % | Đầu vào quá khứ |
| `Windspeed`, `Visibility` | Tốc độ gió, m/s; tầm nhìn, km | Đầu vào quá khứ |
| `rv1`, `rv2` | Hai biến ngẫu nhiên được tác giả thêm làm đối chứng | |

Chỉ số cảm biến: **1** bếp; **2** phòng khách; **3** phòng giặt; **4** văn phòng; **5** phòng tắm; **6** ngoài nhà phía bắc; **7** phòng ủi; **8** phòng ngủ trẻ; **9** phòng ngủ bố mẹ

## 2. Đặc trưng

| Thành phần đầu vào đầy đủ | Số kênh |
|---|---:|
| 27 biến khác, bỏ `T_out`, `RH_out`, `rv1`, `rv2`, `Visibility`; giữ `T6`, `RH_6` | 22 |
| Lịch sử `Appliances` | +1 |
| `hour_sin`, `hour_cos`; bỏ `hour`, `weekday` dạng số nguyên | +2 |
| `T_inside_minus_T6`; bỏ hai mean khỏi input | +1 |
| Sin/cos giờ tương tác với thứ Hai, thứ Bảy, năm ngày còn lại | +6 |
| **Tổng F** | **32** |

Input chung cho classifier và regression là **top 10** theo RF §4.7, `X float32 [B,12,10]`; target tùy task theo §3.3. Bộ nền 32 cột ở trên dùng để tạo các feature ứng viên, không phải số kênh input model.

| Feature dẫn xuất | Công thức tại mốc t |
|---|---|
| Giờ tuần hoàn | `h = hour + minute/60`; `hour_sin = sin(2πh/24)`, `hour_cos = cos(2πh/24)` |
| Nhiệt độ trong nhà — biến trung gian | `T_inside_mean = mean(T1,T2,T3,T4,T5,T7,T8,T9)`, chỉ dùng tính chênh nhiệt độ, không thêm vào input |
| Chênh nhiệt độ | `T_inside_minus_T6 = T_inside_mean − T6`, đơn vị °C |
| Hai feature thứ Hai | `monday_hour_sin/cos = is_monday × hour_sin/cos` |
| Hai feature thứ Bảy | `saturday_hour_sin/cos = is_saturday × hour_sin/cos` |
| Hai feature năm ngày còn lại | `other_days_hour_sin/cos = is_other_days × hour_sin/cos`; gồm thứ Ba–Sáu và Chủ nhật |

Vị trí 6 ở ngoài nhà nên không nằm trong trung bình nhiệt độ trong nhà. `T_inside_mean` chỉ là biến trung gian; `RH_inside_mean` bị bỏ. Ba cờ nhóm ngày chỉ dùng tính tương tác, không thêm thành input riêng. Thứ tự 32 kênh là danh sách 34 cột trong [metadata EDA đã khảo sát](../reports/eda_engineered_features.json) sau khi loại đúng hai cột mean; giữ thứ tự các cột còn lại.

### 2.1. Top 10 dùng chung

Thứ tự cố định từ RF §4.7: `Appliances`, `Appliances_volatility_2h`, `hour_sin`, `Appliances_lag144`, `RH_2`, `hour_cos`, `other_days_hour_sin`, `RH_5`, `Press_mm_hg`, `RH_6`.

RF xếp hạng theo target delta hồi quy trên Train; giữ top10 theo lựa chọn cho hai task, chưa coi là bộ tối ưu trước khi kiểm chứng validation. Feature order và hash ranking được lưu trong checkpoint.

## 3. Chia tập và tiền xử lý

### 3.1. Chia theo thời gian

| Tập | Số mốc | Khoảng thời gian | 
|---|---:|---|
| Train | 13.814 (70%) | 11/01/2016 17:00 → 16/04/2016 15:10 | 
| Validation | 2.960 (15%) | 16/04/2016 15:20 → 07/05/2016 04:30 |
| Test | 2.961 (15%) | 07/05/2016 04:40 → 27/05/2016 18:00 |

Ranh giới lưu tại `data/splits.json`


### 3.2. Quy trình biến đổi

| Bước | Quy định và căn cứ |
|---|---|
| Làm sạch | Dữ liệu đều và không thiếu nên cắt cửa sổ trực tiếp; giữ nguyên các mốc tiêu thụ cao trong CSV |
| Chọn cột | Bỏ năm cột và tạo feature theo §2; giữ thứ tự cột nhất quán giữa train và dự báo |
| Tạo feature | Tính cảm biến tổng hợp, sin/cos giờ và tương tác ngày tại cùng mốc đã quan sát, trước chuẩn hóa; không dùng target tương lai |
| Chuẩn hóa | Top10 dùng `(x−mean_train)/std_train`, ddof=0; fit trên row Train hợp lệ sau warm-up, giữ nguyên cho validation/test |
| Target | Regression: delta có dấu, z-score; classifier: ba mức độ lớn delta theo §3.3 |
| Đánh giá | Regression: MSE/RMSE/MAE trên Wh khôi phục; classifier: Macro-F1/accuracy/precision/recall |


### 3.3. Target và cửa sổ

| Thành phần | Định nghĩa |
|---|---|
| Một mẫu | Target row r dùng 12 row `[r−12,r)`; mốc cuối input là t=r−1 |
| Delta target | `delta_Wh = A_r − A_r−1`; có dấu âm/0/dương, giữ liên tục |
| Delta scaler | Mean/std ddof=0 chỉ trên target Train thực dùng: row 156…13813. `delta_z=(delta_Wh−mean_delta)/std_delta` |
| Output | Delta_z `[B,1]`; inverse về delta Wh rồi cộng Appliances thật cuối input để dự báo Wh |
| Giá trị tạo nhãn | Dùng Appliances thật ở r và r−1, trước chuẩn hóa input; không dùng target tương lai trong input |
| Target classifier | `int64 [B]`: ba lớp theo `d=abs(delta_Wh)` ở bảng dưới; cũng dùng chia nhóm lỗi regression |
| Input scaler | Fit top10 trên các row feature Train hợp lệ 144…13813; mean/std ddof=0; dùng nguyên cho validation/test |
| Train | Target row 156…13813: **13.658 mẫu**; cần đủ daily lag cho 12 input, không điền dữ liệu thiếu bằng 0 |
| Validation/Test | Giữ 2.960/2.961 target; được dùng lịch sử cuối tập liền trước, mọi input vẫn trước target |

| Nhóm lỗi | Điều kiện d (Wh) | Ý nghĩa | Toàn bộ bước chuyển Train | Train W12 trước daily lag |
|---:|---|---|---:|---:|
| 0 | 0≤d<50 | Đổi nhẹ (gồm không đổi) | 11.945 | **11.936** |
| 1 | 50≤d<200 | Đổi trung bình | 1.258 | **1.257** |
| 2 | d≥200 | Đổi mạnh | 610 | **609** |
| **Tổng** | | | **13.813** | **13.802** |

Nhóm phân tích chỉ nói về **độ lớn**, không mã hóa tăng/giảm; regression học delta có dấu. Tại đúng 50 Wh là lớp 1, đúng 200 Wh là lớp 2. Mẫu d=0 được gộp vào lớp nhẹ, không xóa dữ liệu. Không lấy target tương lai hoặc nhãn thật làm feature. Regression học delta liên tục; classifier học ba mức độ lớn.

Train hiện dùng daily lag có **11.825 / 1.234 / 599** mẫu lớp 0/1/2; bảng đếm trên giữ cohort trước daily lag để đối chiếu EDA. Ba nhóm không chồng lấn; d=0 thuộc nhẹ.

## 4. EDA cho biết gì và ảnh hưởng đến thiết kế ra sao?

EDA nền: [EDA HTML](../reports/eda_report.html). §4.4.1 lưu khảo sát 34 feature trước khi bỏ hai mean; bộ nền có 32 kênh, cả hai task dùng top10 tại §2.1. HTML nền chưa chứa các thay đổi target/kiến trúc mới.

### 4.1. Phân phối và biến động điện năng Appliances

![Phân phối mục tiêu và tỉ trọng năng lượng](assets/eda_target_distribution.png)

Bảng phân tích dùng **13.814 mốc train**; hình phân phối EDA mô tả toàn bộ dữ liệu. Appliances trên train nằm trong khoảng 10–1.080 Wh.

| Quan sát | Phân tích | Ảnh hưởng | Đề xuất |
|---|---|---|---|
| Q1 = 50 Wh, trung vị = 60 Wh, Q3 = 100 Wh, trung bình = 98,78 Wh; skewness = 3,25. | Phần lớn mốc ở mức 50 -> 100 , các mức còn lại trải với mật độ như nhau qua đó tạo phân phối lệch phải | Điều này có thể làm mô hình có thể dự báo tốt các mức tiêu thụ thông thường và dễ bị bỏ lỡ những mức cao , qua đó làm ảnh hưởng các chỉ số như MSE,RMSE | Đánh giá , phân tích các mốc sau đây để đánh giá chính xác sai số mô hình đang nằm ở ngưỡng nào  **thấp y ≤100 Wh; vừa 100 < y <196 Wh(P90); cao y ≥196 Wh** và MAE/RMSE tổng thể |
| **10% mốc tiêu thụ** cao nhất đóng góp **38,07%** điện năng train ---- Có **610 bước thay đổi tuyệt đối ≥200 Wh** giữa hai mốc liên tiếp trên train | Các mốc tải cao xuất hiện ít nhưng đóng góp đáng kể vào tổng điện năng -> Điều này chứng mức biến động giữa các lần tiêu thụ khá cao , nhưng không phải nhiễu bởi số lần biến động như vậy khá nhiều (610 lần) | MAE tổng thể khá tốt vẫn có thể che giấu sai số lớn tại những mốc quan trọng với quản lý năng lượng | Quan sát , đánh giá **Peak MAE** xem mức độ sai số ở những lần biến thiên lớn trên các model  persistence và hai Transformer A/B |


#### 4.1.1. Phân phối bước thay đổi trên Train

`ΔA_t = Appliances_t − Appliances_t−1`, đơn vị Wh, giữa hai mốc cách nhau 10 phút. Từ **13.814 mốc Train** có **13.813 bước chuyển**, từ 11/01/2016 17:10 đến 16/04/2016 15:10. Chỉ tính các cặp nằm hoàn toàn trong Train.

![Biểu đồ phân phối bước thay đổi có dấu và độ lớn thay đổi trên Train](assets/eda_train_changes_distribution.png)

Histogram bên trái giữ dấu tăng/giảm; bên phải lấy `d = abs(ΔA_t)`. **Bin rộng 10 Wh; trục số bước dùng thang log** để thấy cả vùng tập trung gần 0 và các bước hiếm ở hai đuôi. Vạch đỏ đánh dấu ±200 Wh ở hình trái, 200 Wh ở hình phải; không cắt bỏ bước nhảy lớn. Bảng bên dưới là số đếm đối chiếu, với các khoảng không chồng lấn và bao phủ mọi bước chuyển.

| Độ lớn d (Wh) | Giảm (ΔA < 0) | Không đổi | Tăng (ΔA > 0) | Tổng số bước | Tỷ lệ |
|---|---:|---:|---:|---:|---:|
| d = 0 | 0 | 3.982 | 0 | **3.982** | **28,83%** |
| 0 < d < 50 | 4.168 | 0 | 3.795 | **7.963** | **57,65%** |
| 50 ≤ d < 100 | 419 | 0 | 243 | 662 | 4,79% |
| 100 ≤ d < 200 | 331 | 0 | 265 | 596 | 4,31% |
| d ≥ 200 | **277** | 0 | **333** | **610** | **4,42%** |
| **Tổng** | **5.195** | **3.982** | **4.636** | **13.813** | **100%** |

| Đại lượng (Wh) | Nhỏ nhất | Q1 (25%) | Trung vị | Q3 (75%) | Lớn nhất | Trung bình |
|---|---:|---:|---:|---:|---:|---:|
| Bước thay đổi có dấu ΔA | −640 | −10 | 0 | 10 | 690 | 0,0029 |
| Độ lớn thay đổi d | 0 | 0 | 10 | 20 | 690 | 30,90 |

| Quan sát | Phân tích / ý nghĩa cho đánh giá |
|---|---|
| **86,48%** bước có d <50 Wh, gồm cả không đổi | Lịch sử gần thường sát mục tiêu kế tiếp, tạo lợi thế cho persistence; cần so sánh thêm sai số riêng tại bước biến động mạnh |
| d ≥200 Wh chỉ chiếm **4,42%**, nhưng đóng góp **42,33% tổng sai số tuyệt đối** và **77,03% tổng sai số bình phương của persistence** trên đúng 13.813 cặp này | Các bước nhảy có ảnh hưởng lớn đến MAE và đặc biệt MSE/RMSE. Nên phân tích cả bước tăng và giảm; chưa chứng minh đầu vào có đủ tín hiệu để dự báo trước chúng |
| Trung bình ΔA gần 0 nhưng trung bình d =30,90 Wh | Bước tăng và giảm triệt tiêu khi lấy trung bình có dấu; không được dùng trung bình ΔA để kết luận tải hầu như không biến động |

Ở đây **610** là tổng hai chiều có d ≥200 Wh; **333** chỉ là chiều tăng ΔA ≥200 Wh. Phân nhóm theo mức tải (ví dụ Appliances ≥196 Wh) là tiêu chí khác với phân nhóm theo bước thay đổi.

Nguồn: [Số liệu và fingerprint Train](../reports/eda_train_changes.json) · [Bảng phân phối CSV](../reports/eda_train_changes.csv). Tái lập: `python Coursework/EDA.py --changes`.

### 4.2. Quy luật tiêu thụ theo giờ và thứ trong tuần

![Phân bố theo giờ và ngày trong tuần](assets/eda_seasonality.png)

| Quan sát | Phân tích | 
|---|---|
| **00–06h:** trung bình và trung vị khoảng 50 Wh; IQR hẹp. | Tải nền ban đêm thấp, ít phân tán hơn ban ngày |
| **06–13h:** trung bình, trung vị và IQR nhìn chung tăng so với ban đêm, nhưng không tăng đều ở mọi giờ; trung bình cao hơn trung vị. | Tiêu thụ tăng vào buổi sáng và phân tán hơn , một số giá trị cao do độ biến động lớn đã kéo trung bình lên cao hơn so với Q3 | 
| **13–16h:** trung bình giảm so với 13h; trung vị dao động nhẹ, IQR thu hẹp ở các giờ 14–16h. | Một số giờ có mức tiêu thụ và độ phân tán thấp hơn giai đoạn trước |
| **17–19h**, nổi bật ở 18h: trung bình **204,13 Wh**, trung vị **120 Wh**, IQR rộng. | Có xu hướng tiêu thụ cao vào buổi tối, nhưng biến động lớn cho thấy không phải ngày nào cũng cao ngất ngưỡng mà chỉ cao hơn những mức thông thường  | 
| **Heatmap thứ × giờ:**  thứ Hai là ngày có mức đô tiêu thụ lớn nhất vào ban ngày kế sau đó là thứ Bảy , các ngày còn lại thì mức phối tương đối như nhau . Đặc biệt là vào lúc 18h mức tiêu thủ tất cả các ngày lớn | Có sự khác biệt về mức độ tiêu thụ điện giữa các thứ trong tuần giữa T2/T7/các ngày còn lại | 
| **Khoảng 21–06h:** heatmap chủ yếu tối ở nhiều thứ trong tuần | Tiêu thụ trung bình ban đêm thấp tương đối nhất quán theo thứ |

> *Kết luận chung* :
- `Ở biểu đồ phân phối tiêu thụ theo giờ :` 21h->6h mức tiêu thụ ổn định ở mức tải thấp , 6->13h && 13h->16h có biến động nhưng không quá lớn với mức tiêu thụ tải lớn hơn , 17->21h mứ tiêu thụ biến động mạnh với tải lớn đỉnh điểm ở 18h sau đó giảm mạnh . 
- `Ở biểu đồ theo thứ x ngày` : mức tiêu thụ cũng được phân rõ hơn khi mà mức độ tiêu thụ trung bình vào ban ngày của t2 cao hơn rõ rệt các ngày còn lại , tiếp đó là thứ 7 tiêu thụ cũng cao hơn các ngày nhưng không quá chênh lệch như thứ 


>*Đề xuất* : 
- Dùng sin/cos giờ và tương tác nhóm ngày theo §2
- Báo cáo, đánh giá theo từng khung giờ của các model Transformer A/B và persistence


### 4.3. Lịch sử gần mạnh; lịch sử một ngày là giả thuyết cần thử

![Tự tương quan và tương quan riêng phần trên train](assets/eda_acf.png)

`Tương quan mức tải tiêu thụ qua các mốc thời gian (Trả lời cho câu hỏi mức tiêu thụ sau k giờ có giống nhau không)`

| Lag | Khoảng cách | ACF Wh gốc | ACF log1p | PACF log1p |
|---:|---|---:|---:|---:|
| 1 | 10 phút | 0,7588 | 0,8332 | 0,8332 |
| 2 | 20 phút | 0,5456 | 0,6978 | 0,0118 |
| 6 | 1 giờ | 0,3245 | 0,5031 | 0,0325 |
| 12 | 2 giờ | 0,3128 | 0,4374 | 0,0325 |
| 24 | 4 giờ | 0,1099 | 0,1824 | −0,0244 |
| 36 | 6 giờ | 0,0109 | 0,0249 | 0,0069 |
| 72 | 12 giờ | −0,1066 | −0,1489 | — |
| 144 | 24 giờ | 0,2060 | 0,3486 | — |
| 288 | 48 giờ | 0,1655 | 0,2896 | — |

| Quan sát | Phân tích | Ảnh hưởng | Đề xuất  |
|---|---|---|---|
| **ACF lag 1 cao:** 0,759 trên Wh gốc; 0,833 sau log1p. | Hai mốc liên tiếp có tương quan dương mạnh | Việc dự đoán dựa theo 10 phút trước có thể mang lại độ chính xác tương đối |  |
| **ACF giảm ở các lag gần:** 1 giờ = 0,325; 2 giờ = 0,313; 4 giờ = 0,110; 6 giờ = 0,011 trên Wh gốc. | Liên hệ tuyến tính nhìn chung yếu dần đi trong 6 giờ đầu | Cửa sổ dài hơn có thể tăng chi phí nhưng chưa chắc sẽ có ích |  Tham khảo mốc  4 giờ hoặc  2 giờ để huấn luyện |
| **ACF tại 12 giờ âm nhẹ:** −0,107 trên Wh gốc; −0,149 sau log1p. | Các mốc cách nhau 12 giờ có liên hệ ngược chiều yếu, phù hợp với khác biệt tiêu thụ ngày–đêm | Có tín hiệu về nhịp ngày–đêm. | |
| **ACF tăng trở lại ở 24 giờ:** 0,206/0,349; **48 giờ:** 0,166/0,290, lần lượt trên Wh gốc/log1p. | Có dấu hiệu lặp lại khoảng một ngày | Lịch sử cùng giờ hôm trước có thể hữu ích nhưng nếu cửa sổ dài quá sẽ làm tăng chi phí | Thiết kế mới dùng 2 giờ (W=12); dùng mã hóa lịch theo §2 để cung cấp bối cảnh|


### 4.4. Tương quan đặc trưng và giá trị dự báo tiềm năng

![Tương quan với mục tiêu và giữa các đặc trưng](assets/eda_correlation.png)

Các hệ số dưới đây đối chiếu **các cột gốc trên Train**, trước bộ feature mới tại §4.4.1, với **Appliances cùng mốc**. Spearman đo liên hệ theo thứ hạng; Pearson đo liên hệ tuyến tính.

| Quan sát | Phân tích | Ảnh hưởng | Đề xuất |
|---|---|---|---|
| Trong các biến lights/cảm biến/thời tiết không biến  nào có tương quan  mạnh so với Appliances , Spearman lớn nhất cũng chỉ khoảng **0,3542**. | Một cảm biến chưa giải thích được mức tiêu thụ nhưng nếu nhiều biến kết hợp với lịch sử Appliances no vẫn có thể đóng góp cho dự đoán | Dự báo chỉ từ vài cảm biến tại một mốc có thể khó |  |
| **lights** có Spearman dương cao nhất: **0,3542**; Pearson thấp hơn: **0,2255**. | Chiếu sáng cao có thể đi kèm xu hướng Appliances cao hơn| Lights có thể bổ sung bối cảnh hoạt động trong nhà | |
| **T2, T1, T8, T4, T3** có Spearman dương khoảng **0,2385–0,3246**. | Nhiệt độ và tiêu thụ có tương quan tương đối trung bình trong train ,nó có thể phản ánh môi trường và hoạt động sử dụng thiết bị nhưng chưa chứng minh được rõ về đóng góp cho dự đoan lắm| Nhiệt độ có thể bổ sung bối cảnh  |  |
| **RH_8, RH_out, RH_6, RH_9** có Spearman âm trong khoảng **−0,2345 đến −0,1664**. | Độ ẩm cao hơn đi kèm xu hướng Appliances thấp hơn ở những vị trí này | |  |
| Nhiều biến nhiệt độ tương quan dương với nhau như **T7–T9: 0,8806**, **T6–T_out: 0,9739** theo Pearson. | Chứng tỏ các cảm biến phản ánh điều kiện môi trường liên quan nhau  | Có thể gây nhiễu cho quá trình dữ đoán bởi tình trạng đa cộng tuyến | |
| **rv1 và rv2** có Pearson với Appliances khoảng **−0,0093**, nhưng **giống hệt nhau**, Pearson giữa chúng bằng **1**. | Đây là hai biến ngẫu nhiên được tác giả thêm vào, không phải phép đo môi trường có ý nghĩa vật lý trực tiếp. | | **Loại rv1/rv2 khỏi cấu hình chính** |
| **Visibility, Windspeed, Press_mm_hg** có Spearman thấp, lần lượt **−0,0125; 0,0826; −0,1206**. | Quan hệ trực tiếp với Appliances chưa rõ | |

#### 4.4.1. EDA bộ 34 feature đã khảo sát và lựa chọn 32 input

**Phạm vi số liệu:** Bảng/hình dưới đây lưu kết quả khảo sát 34 cột trước khi bỏ `T_inside_mean`, `RH_inside_mean`. Bộ input A/B hiện hành có 32 kênh; hai mean không được đưa vào model. Số liệu này không phải kết quả train A/B.

Tính trên **13.814 mốc Train**, theo công thức dẫn xuất đã khảo sát; chưa chuẩn hóa và không dùng validation/test. Tương quan cùng mốc dùng 13.814 cặp; `feature_t` với `Appliances_t+1` dùng 13.813 cặp, không vắt ranh giới Train. Lịch sử `Appliances_t` có Pearson/Spearman với bước sau là **0,7588/0,8382**; tương quan tự thân bằng 1 không dùng xếp hạng biến bổ sung.

![Tương quan từng feature mới với Appliances](assets/eda_engineered_target.png)

| Feature mới | Pearson cùng mốc | Spearman cùng mốc | Pearson bước sau | Spearman bước sau |
|---|---:|---:|---:|---:|
| `hour_sin` | −0,2735 | −0,4631 | −0,2647 | −0,4550 |
| `hour_cos` | −0,1967 | −0,2362 | −0,2084 | −0,2549 |
| `T_inside_mean` | 0,0904 | 0,2742 | 0,0826 | 0,2647 |
| `RH_inside_mean` | −0,0339 | −0,0873 | −0,0388 | −0,0913 |
| `T_inside_minus_T6` | −0,0933 | −0,1462 | −0,0961 | −0,1502 |
| `monday_hour_sin` | −0,1482 | −0,1651 | −0,1419 | −0,1602 |
| `monday_hour_cos` | −0,1448 | −0,0666 | −0,1507 | −0,0728 |
| `saturday_hour_sin` | −0,1297 | −0,2174 | −0,1257 | −0,2092 |
| `saturday_hour_cos` | −0,0906 | −0,1039 | −0,0962 | −0,1138 |
| `other_days_hour_sin` | −0,1997 | −0,3487 | −0,1939 | −0,3409 |
| `other_days_hour_cos` | −0,1281 | −0,1590 | −0,1369 | −0,1755 |

| Feature | Q1 (25%) | Trung vị | Q3 (75%) | Cách đọc |
|---|---:|---:|---:|---|
| `hour_sin` | −0,7071 | 0,0000 | 0,7071 | Pha giờ tuần hoàn, không phải giờ trực tiếp |
| `hour_cos` | −0,7071 | 0,0000 | 0,7071 | Pha giờ tuần hoàn, không phải giờ trực tiếp |
| `T_inside_mean` | 19,21 | 20,14 | 20,87 | °C; trung bình tám vị trí trong nhà |
| `RH_inside_mean` | 38,87 | 41,22 | 44,39 | %; trung bình tám vị trí trong nhà |
| `T_inside_minus_T6` | 10,95 | 14,13 | 16,99 | °C; chênh nhiệt độ trong nhà so với T6 |

Bốn tương tác thứ Hai/thứ Bảy đều có Q1/trung vị/Q3 bằng 0 vì bằng 0 ngoài nhóm ngày; đây không phải cột hằng. Train có **1.914 mốc thứ Hai**, **1.964 mốc thứ Bảy**, **9.936 mốc thuộc năm ngày còn lại**. Q1/trung vị/Q3 của hai tương tác `other_days` là **−0,4617 / 0 / 0,4617**.

**Ma trận tương quan giữa các feature — đầy đủ 34×34 trên Train**

Mỗi hàng/cột là một feature của bộ mới, gồm cả lịch sử Appliances. Mỗi ô ghi hệ số làm tròn hai chữ số; đường chéo bằng 1 là tự tương quan. Hai ma trận đo liên hệ cùng mốc, không phải liên hệ feature hiện tại với target tương lai.

**Pearson — quan hệ tuyến tính.** [Mở ảnh đầy đủ](assets/eda_engineered_heatmap.png) · [Hệ số đầy đủ trong CSV](../reports/eda_engineered_pearson.csv).

![Ma trận Pearson 34×34 có hệ số từng ô](assets/eda_engineered_heatmap.png)

**Spearman — quan hệ đơn điệu theo thứ hạng.** [Mở ảnh đầy đủ](assets/eda_engineered_spearman_heatmap.png) · [Hệ số đầy đủ trong CSV](../reports/eda_engineered_spearman.csv).

![Ma trận Spearman 34×34 có hệ số từng ô](assets/eda_engineered_spearman_heatmap.png)

| Quan sát | Phân tích | Ảnh hưởng | Đề xuất / cách sử dụng |
|---|---|---|---|
| `hour_sin` có trị tuyệt đối Spearman lớn nhất trong các biến ngoài lịch sử Appliances: **0,4631**, so với lights 0,3542 | Mã hóa tuần hoàn thể hiện liên hệ với chu kỳ ngày; dấu âm gắn với pha sin đã chọn | Có bối cảnh giờ tiềm năng, không có nghĩa giờ tăng thì điện luôn giảm | Giữ sin/cos theo đặc tả; không suy ra cải thiện MAE/RMSE từ tương quan |
| Spearman của tương tác sin: năm ngày còn lại **−0,3487**, thứ Bảy **−0,2174**, thứ Hai **−0,1651** | Feature gộp pha giờ và nhóm ngày; quy mô các nhóm khác nhau | Hệ số gộp chưa chứng minh nhóm nào quan trọng hơn hoặc tương tác giúp hơn hai cột giờ | Đối chiếu có/không tương tác trên cùng validation trước khi kết luận |
| `T_inside_mean` có Spearman **0,2742**, thấp hơn T2 **0,3246** | Trung bình giữ bối cảnh chung nhưng làm mất khác biệt giữa phòng | Có thể tóm tắt môi trường, chưa thay thế được cảm biến riêng | Theo lựa chọn hiện tại, bỏ mean khỏi input; giữ cảm biến riêng và chỉ dùng mean nhiệt độ làm trung gian cho chênh T |
| `RH_inside_mean`: Spearman **−0,0873**, yếu hơn RH_8 **−0,2345**; chênh nhiệt độ: **−0,1462** | Chưa có quan hệ đơn biến mạnh với tải; vẫn có thể tồn tại tương tác phi tuyến | Chưa có bằng chứng các phép tổng hợp này cải thiện dự báo | Bỏ RH mean khỏi input, giữ chênh nhiệt độ; đánh giá giá trị bổ sung bằng validation, không diễn giải nhân quả |
| T6–T_out có Pearson **0,9739**; RH_6–RH_out chỉ **0,6898**, không cặp nào giống hệt từng dòng | Dư thừa nhiệt độ rõ hơn độ ẩm; rv1/rv2 mới trùng hoàn toàn | Bỏ RH_out có thể mất thông tin riêng; tương quan thấp của Visibility chưa chứng minh vô ích | Giữ T6/RH_6, bỏ năm cột theo lựa chọn đã chốt; chưa khẳng định bỏ cột làm model tốt hơn |
| Ma trận 34 kênh sau chuẩn hóa có **hạng 29** | Hai mean là tổ hợp cảm biến; chênh T = mean−T6; tổng ba nhóm sin/cos bằng sin/cos chung: **5 quan hệ tuyến tính chính xác** | 34 cột không tương đương 34 nguồn thông tin độc lập; hệ số hồi quy có thể không duy nhất nếu không regularize | Đây là hạng của bộ 34 đã khảo sát, không phải phép đếm lại trên bộ 32 hiện hành; đọc đúng tính dư thừa khi diễn giải hệ số |
| Trong 11 feature mới, trị tuyệt đối Pearson với `ΔAppliances_t+1` tối đa **0,0169**, Spearman tối đa **0,0294** | Liên hệ với mức tải không đồng nghĩa dự báo được bước tăng/giảm bất ngờ | Bộ mới chưa cho thấy tín hiệu đơn biến rõ để giải quyết bước nhảy ≥200 Wh | Vẫn đánh giá riêng bước nhảy và Peak MAE; không thay thực nghiệm dự báo bằng kết luận EDA |

**Bằng chứng:** [Metadata, công thức và thứ tự 34 cột](../reports/eda_engineered_features.json) · [Q1/trung vị/Q3 và tương quan đầy đủ](../reports/eda_engineered_features.csv) · [Ma trận Pearson](../reports/eda_engineered_pearson.csv) · [Ma trận Spearman](../reports/eda_engineered_spearman.csv). Tái lập bằng `python Coursework/EDA.py --engineered`. Source đã dùng bộ 32 kênh và hai target theo §2–3; các bảng EDA 34 cột giữ làm tham chiếu.

### 4.5. Dịch chuyển phân phối giữa các giai đoạn

![Lệch phân phối giữa các tập](assets/eda_split_shift.png)

**KS** đo mức độ khác nhau về thông số thống kê giữa các tập train/validation/test

Biểu đồ cho thấy **phân phối đầu vào thay đổi giữa các  tập nhưng applicances tương đối như nhau**

| Quan sát | Phân tích | Ảnh hưởng | Đề xuất (và lý do) |
|---|---|---|---|
| **Nhiều cảm biến nhiệt độ có KS train–test rất cao**, ví dụ T9 ≈0,997. | Phân phối nhiệt độ thay đổi rõ => test có thể chứa vùng ít gặp hoặc chưa xuất hiện trong train| Mô hình có thể tổng quát hóa kém trong điều kiện mới |  Không chia ngẫu nhiên để làm KS thấp hơn |
| Trung bình **T9: 18,59→20,08→23,05°C**; **T_out: 5,72→8,22→14,51°C**, theo thứ tự train/validation/test. | Nhiệt độ tăng qua các giai đoạn | Mô hình có thể gặp nhiệt độ ngoài vùng phổ biến trong train | **Fit scaler chỉ trên train**, dùng nguyên scaler cho validation/test. Không fit riêng từng tập để ép cùng trung bình làm thay đổi ý nghĩa thang đo giữa các giai đoạn. |
| **RH_6 cũng có KS cao:** train–validation ≈0,653; train–test ≈0,657. | Thay đổi phân phối không chỉ ở nhiệt độ mà mức thay đổi khác nhau theo cảm biến cũng có | Có thể gặp các tổ hợp điều kiện môi trường mới |  Sau train, phân tích sai số theo các khoảng nhiệt độ để kiểm chứng liên hệ với điều kiện môi trường |
| Phân phối **Appliances chồng lấn nhiều ở 40–100 Wh**; trung bình train/validation/test là **98,78/93,42/96,93 Wh**. | Mức tiêu thụ trung bình và vùng phổ biến tương đối gần nhau dù môi trường thay đổi |  |  |
| Với nhiều biến nhiệt độ, **KS train–validation thấp hơn train–test**; T_out lần lượt ≈0,193 và ≈0,671. | Validation gần train hơn test về các phân phối nhiệt độ này. | Kết quả validation tốt chưa bảo đảm test tốt khi điều kiện môi trường khác xa hơn| **Chọn checkpoint/hyperparameter bằng validation, đánh giá test ở cuối.** Nếu test kém hơn, báo cáo giới hạn tổng quát hóa theo thời gian. |

> **Phân tích ưu tiên sau train:**  kiểm tra sai số khi gặp điều kiện quen thuộc hoặc ngoài miền đã quan sát

### 4.7. Random Forest Feature Importance — 37 feature khảo sát

| Feature bổ sung | Công thức tại mốc đã quan sát t | Ý nghĩa |
|---|---|---|
| `Appliances_lag144` | `A(t−144)` (shift 144 dòng) | Mức tiêu thụ 24 giờ trước mốc input t, không phải trước target; 144 × 10 phút = 24 giờ |
| `Appliances_direction_2h` | `sign(A_t − A_t−12)` | Hướng thay đổi ròng so với 2 giờ trước: −1 giảm, 0 bằng nhau, +1 tăng; không khẳng định tăng/giảm liên tục |
| `Appliances_volatility_2h` | `std(A_t−12,…,A_t; ddof=0)` | Độ lệch chuẩn **13 mốc**, gồm cả hai đầu cách nhau 2 giờ; đơn vị Wh, không phải trị tuyệt đối chênh đầu–cuối |
| `T_inside_mean` | `mean(T1,T2,T3,T4,T5,T7,T8,T9)` | Trung bình nhiệt độ tám vị trí trong nhà; loại T6 ngoài nhà |
| `RH_inside_mean` | `mean(RH_1,RH_2,RH_3,RH_4,RH_5,RH_7,RH_8,RH_9)` | Trung bình độ ẩm tám vị trí trong nhà; loại RH_6 ngoài nhà |

| Thiết lập | Thực hiện |
|---|---|
| Bộ khảo sát | **32 feature hiện hành + 3 feature thời gian + 2 mean trong nhà = 37**; hai mean được đưa lại vào bộ khảo sát RF |
| Input RF | Cùng lịch sử 2 giờ: 12 mốc × 37 feature = 444 cột, làm phẳng theo lag; target là **delta có dấu 10 phút tới**, Wh |
| Cửa sổ thống kê 2 giờ | Tại từng mốc input t, chỉ dùng `[t−12,t]`; có 13 quan sát vì lấy cả hai đầu. Cần đủ 13 mốc, không dùng cửa sổ centered hoặc tương lai. RF vẫn dùng chuỗi 12 vector feature nên các thống kê chồng lấn có thể dùng lịch sử gốc tới lag 24 trước target; lag ngày vẫn quyết định warm-up 144 dòng |
| Chống rò rỉ | Chỉ đọc Train; input row `[r−12,r)`, target `A_r−A_r−1`; không dùng validation/test để fit, xếp hạng hoặc chọn cấu hình |
| Thiếu lịch sử | Giữ NaN ở 144 dòng đầu của lag ngày; bỏ cửa sổ chưa đủ dữ liệu, không điền 0 hoặc backfill từ tương lai |
| Mẫu RF | **13.658** target Train, row 156…13813, từ **12/01/2016 19:00** đến **16/04/2016 15:10**; 144 target đầu của bộ W=12 cũ không đủ lịch sử ngày |
| Random Forest | Regressor, 200 cây; max_depth=14, min_samples_leaf=5, max_features=sqrt, bootstrap=True, seed=42, n_jobs=2; không tuning |
| Score | `feature_importances_` (giảm impurity MSE chuẩn hóa), **cộng trên 12 lag cho từng tên feature**. Tổng score của cả 37 feature bằng 1; không chuẩn hóa lại riêng top 20 |
| Phạm vi kết luận | Đây là khảo sát chọn feature cho target delta, không phải kết quả CNN–Transformer; regression hiện chỉ chọn top10 từ ranking này theo §2.1; không dùng đủ 37 hoặc top20 |

![Top 20 RF Feature Importance trên Train](assets/eda_rf_top20.png)

| Hạng | Feature | Importance score |
|---:|---|---:|
| 1 | `Appliances` | 0.259323 |
| 2 | `Appliances_volatility_2h` | 0.096917 |
| 3 | `hour_sin` | 0.031998 |
| 4 | `Appliances_lag144` | 0.030904 |
| 5 | `RH_2` | 0.026756 |
| 6 | `hour_cos` | 0.025739 |
| 7 | `other_days_hour_sin` | 0.025487 |
| 8 | `RH_5` | 0.025221 |
| 9 | `Press_mm_hg` | 0.023852 |
| 10 | `RH_6` | 0.023778 |
| 11 | `T_inside_minus_T6` | 0.021577 |
| 12 | `RH_3` | 0.021453 |
| 13 | `RH_1` | 0.021216 |
| 14 | `T3` | 0.020009 |
| 15 | `T2` | 0.019692 |
| 16 | `T6` | 0.019649 |
| 17 | `T4` | 0.019561 |
| 18 | `Tdewpoint` | 0.019169 |
| 19 | `Windspeed` | 0.019096 |
| 20 | `RH_9` | 0.018671 |

**Các feature cần đối chiếu thêm — đã được đưa vào RF:**

| Hạng trên 37 feature | Feature | Importance score |
|---:|---|---:|
| 28 | `Appliances_direction_2h` | 0.015496 |
| 25 | `T_inside_mean` | 0.016751 |
| 22 | `RH_inside_mean` | 0.018092 |

Top 20 chiếm **77,01%** tổng importance của bộ 37 feature. Score là tỷ trọng giảm impurity mà RF quy cho feature trên Train, **không phải** mức cải thiện độ chính xác dự báo.

| Kết quả quan sát | Phân tích / ảnh hưởng đến thiết kế |
|---|---|
| `Appliances` hạng 1 (**0,259323**), độ biến động 2 giờ hạng 2 (**0,096917**) | RF khai thác lịch sử tải và mức dao động của cửa sổ 2 giờ khi học delta 10 phút tới. Std đo độ phân tán cả cửa sổ, không phải bước thay đổi 10 phút hoặc mức tăng ròng. Cần kiểm chứng cải thiện MAE/RMSE quanh bước tăng/giảm ≥200 Wh và không tăng lỗi ở mốc ổn định |
| Daily lag hạng 4 (**0,030904**) | Có tín hiệu trên Train và cung cấp lịch sử ngoài cửa sổ 2 giờ; vẫn phải tạo lag hợp lệ từ dữ liệu quá khứ. Score không chứng minh hiệu quả dự báo trên validation |
| Chiều biến động 2 giờ hạng 28 (**0,015496**), ngoài top 20 | Dấu của chênh đầu–cuối chỉ mô tả hướng ròng; hai đầu bằng nhau vẫn có thể dao động mạnh ở giữa. RF ít quy importance cho feature này hơn std trong cấu hình hiện tại; không kết luận nó vô ích chỉ từ một ranking |
| `T_inside_mean` hạng 25; `RH_inside_mean` hạng 22 | Cả hai đã được khảo sát, ngoài top 20. Chúng tổng hợp cảm biến vốn có; T mean còn liên hệ chính xác với chênh T và T6. Importance có thể chia sẻ giữa các feature tương quan |
| Có hour_sin/cos, tương tác ngày và nhiều cảm biến trong top 20 | RF có thể khai thác tương tác mà tương quan đơn biến không phản ánh. Score không cho biết chiều tác động, quan hệ nhân quả hoặc đóng góp độc lập |
| Ranking trên Train, chưa đo khả năng tổng quát hóa | Impurity importance có thể ưu ái biến liên tục. Trước khi chốt 20 input, so 32/37/top-20 trên **cùng cohort đủ lag ngày**, cùng ngân sách và validation; dùng MAE/RMSE/Peak MAE cùng sai số nhóm bước nhảy |

**Bằng chứng và tái lập:** [Ranking đủ 37 feature](../reports/eda_rf_feature_importance.csv) · [Score từng feature tại từng lag](../reports/eda_rf_lag_importance.csv) · [Công thức, cấu hình và fingerprint](../reports/eda_rf_feature_importance.json). Chạy `python Coursework/EDA.py --forest`. CSV/split gốc được giữ nguyên.

### 4.8. Baseline tham chiếu trên validation

>Đánh giá dự báo một bước trên cùng **2.960 mốc validation**, đơn vị MAE/RMSE là Wh; R² không có đơn vị.

| Phương pháp | MAE | RMSE | R² |
|---|---:|---:|---:|
|Persistence: lấy Appliances ở mốc trước | **26,16** | **66,43** | **0,481** |
| Trung bình theo giờ, fit train ( dự đoán bằng trung bình của giờ tương ứng) | 48,55 | 87,23 | 0,106 |
| Trung bình train| 53,97 | 92,39 | −0,003 |
| Trung vị train | 42,60 | 98,11 | −0,131 |
| Seasonal naive: lấy giá trị của 24 giờ trước | 53,32 | 115,38 | −0,565 |

![So sánh các baseline trên validation](assets/eda_baseline.png)

## 5. Kết luận trên để thiết kế thí nghiệm

**Nguồn kiểm chứng:** [CSV local](../data/energydata_complete.csv), [split](../data/splits.json), [số liệu EDA](../reports/eda_stats.json), [báo cáo EDA đầy đủ](../reports/eda_report.html)
