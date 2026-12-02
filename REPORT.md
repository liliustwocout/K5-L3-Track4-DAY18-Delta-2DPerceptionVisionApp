# KitCheck · Kiểm tra khay linh kiện 6 ô

Nhóm Delta · Cao Phạm Thành Đạt (2A202603970) và Lê Phạm Thành Đạt (2A202604027). [Phân công](TEAM.md)

## 1. Ý tưởng

KitCheck hỗ trợ người trực phòng thực hành kiểm bộ linh kiện trước khi bàn giao cho nhóm tiếp theo. Người dùng chụp từ trên xuống một khay 2×3 theo bố cục cố định. App xác định ô cần bổ sung, đếm số ô thiếu và hiển thị thông báo khi cả sáu ô có linh kiện. Nhóm đặt mục tiêu phát hiện ít nhất 90% ô trống và báo nhầm tối đa 20% ô có linh kiện trên dữ liệu chưa thấy. Bỏ qua ô trống khiến bộ linh kiện thiếu khi bàn giao; báo nhầm khiến người trực phải kiểm thêm.

## 2. Dữ liệu (data card)

Bộ dữ liệu KitCheck gồm 432 ảnh RGB 384×256 tự sinh trên máy bằng NumPy và Pillow. Mỗi ảnh mô phỏng một khay có sáu ô, mỗi ô trống hoặc chứa một vòng đệm (`washer`), đai ốc (`nut`) hay bu-lông (`bolt`). Mỗi phiên có seed, tông nền, hướng sáng, độ mờ, độ nhiễu và tần suất vết bẩn riêng. Vị trí, góc xoay, kích cỡ và tương phản của linh kiện thay đổi theo ảnh. Dữ liệu tự tạo, chia sẻ theo [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), không dùng ảnh tải về hoặc thông tin cá nhân.

| Tập | Phiên | Ảnh khay | Ô | Nguồn |
|---|---:|---:|---:|---|
| Train | 16 | 320 | 1.920 | `session-101`–`session-116` |
| Val | 5 | 80 | 480 | `session-201`–`session-205` |
| Test | 4 | 32 | 192 | `session-301`–`session-304` |

Gán nhãn tự động ngay lúc vẽ theo loại linh kiện đã đặt vào từng ô, ghi trong `manifest.csv` theo thứ tự A1–A3, B1–B3. Các nguồn được gán vào từng tập trước khi sinh ảnh; không có phiên nào xuất hiện ở hai tập. Trước khi đo, đối chiếu trực quan từng ảnh trong [bốn bảng rà nhãn test](docs/label-review) với sáu nhãn tương ứng. Qua 32 ảnh và 192 ô, không có nhãn cần sửa. Các trường hợp có vết vòng trên ô trống hoặc linh kiện nhạt vẫn giữ nhãn theo hình vẽ kiểm tra được.

## 3. Model và train

Bài toán là phân loại nhị phân từng ô, lấy **ô trống** làm lớp dương. Với bố cục cố định, mỗi ô dùng crop xám 80×80 quanh tâm định trước. Tập đặc trưng đầy đủ gồm 31 giá trị, đại diện cho độ tối so với trung vị nền ô, biến thiên độ sáng cục bộ và gradient dọc/ngang. Hồi quy logistic phù hợp với số mẫu nhỏ và mô hình chỉ cần lưu hệ số, bias, thống kê chuẩn hóa và ngưỡng trong [kitcheck.json](models/kitcheck.json).

Chuẩn hóa bằng trung bình và độ lệch chuẩn trên train. Tối ưu binary cross-entropy với gradient descent toàn tập 600 bước, learning rate 0,10, L2 0,005 và tham số khởi tạo bằng 0. Hai phiên bản dùng cùng dữ liệu. Trên val, thử ngưỡng từ 0,10 đến 0,90 cách nhau 0,05 và chọn cấu hình có F2 cao nhất vì F2 ưu tiên recall. Mô hình có đặc trưng texture thắng ở ngưỡng **0,40**. Lượt train và chọn ngưỡng ghi nhận **17,29 giây** trên CPU Windows với Python 3.14. Xem [log train](docs/train-log.csv), [bảng ngưỡng](docs/val-thresholds.csv) và [cấu hình đã chốt](docs/val-selection.json).

## 4. Đo trung thực

Kết quả test: Recall = 0.981132

Đo checkpoint đã chốt ở ngưỡng **0,40** trên 32 ảnh, 4 phiên riêng và 192 ô. Mô hình tìm thấy 52/53 ô trống. Có 13/139 ô có linh kiện bị báo trống; precision **0,8000**, FPR **0,0935**, accuracy **0,9271** và F2 **0,9386**. Kết quả đạt hai mục tiêu cấp ô. Ở cấp khay, app báo đủ nhầm **1/25 khay thiếu**, báo thiếu nhầm **7/7 khay đủ** và khớp chính xác cả sáu ô ở **20/32 khay**. Với kết quả này, cảnh báo cần người trực xác nhận trước khi bàn giao. [Log và mã băm checkpoint](docs/test-metrics.txt) · [Dự đoán từng ô](docs/test-predictions.csv)

Trong 14 lỗi, có 13 báo thiếu nhầm (FP) và một bỏ sót ô trống (FN). Các ảnh crop bên dưới ghi ID ảnh, ô, nhãn và điểm trống.

| Ảnh / ô | Thực tế → dự đoán | Giải thích dựa trên ảnh |
|---|---|---|
| `session-303-06` / A2 | Trống → có linh kiện (0,310) | Vết cong đậm trong ô trống tạo biên gần giống vòng đệm. A2 là ô trống duy nhất, nên app báo đủ nhầm cả khay này. |
| `session-302-00` / A1 | Bu-lông → trống (0,612) | Bu-lông nhỏ và gần màu nền lục, nên phần thân và ren có ít biên mạnh trong ảnh xám. |
| `session-304-04` / B3 | Vòng đệm → trống (0,898) | Vòng đệm sáng và phần lòng có màu gần nền sáng. Đặc trưng vùng tối yếu, điểm trống vượt ngưỡng xa. |
| `session-302-06` / A3 | Đai ốc → trống (0,882) | Đai ốc nhỏ, màu gần nền xanh và cạnh mờ. Tín hiệu gradient bị mất sau khi quy về ảnh xám. |

![Ảnh crop của toàn bộ 14 lỗi test](docs/errors/all-test-errors.png)

## 5. App

CLI đọc một ảnh ngang tỉ lệ 3:2, đưa về khung 384×256, dùng checkpoint tính điểm trống cho sáu ô, rồi so sánh với ngưỡng 0,40. Nếu có ô bị báo trống, CLI in số lượng và mã ô cần bổ sung. Nếu đủ, CLI in trạng thái có thể bàn giao. Ảnh PNG kết quả đánh dấu xanh các ô có linh kiện, đỏ các ô cần bổ sung và ghi điểm từng ô. Ảnh demo lấy từ validation, với hai trường hợp khay đủ và khay thiếu B3.

| Khay đủ | Khay thiếu B3 |
|---|---|
| ![Ảnh đầu ra khi app báo đủ](docs/demo/khay-du.png) | ![Ảnh đầu ra khi app báo thiếu B3](docs/demo/khay-thieu.png) |

## 6. Thử nghiệm thêm (tuỳ chọn)

Trên cùng 480 ô validation, mô hình chỉ dùng 10 đặc trưng sáng/tối tốt nhất ở ngưỡng 0,20, đạt F2 0,9262, recall 0,9808 và 49 FP. Thêm 21 đặc trưng texture và biến thiên cục bộ, mô hình tốt nhất ở ngưỡng 0,40 đạt F2 0,9446, recall 0,9615 và 20 FP. Nhóm giữ cấu hình đầy đủ vì giảm 29 báo nhầm trên val với mức giảm recall khoảng 1,9 điểm phần trăm. [Bảng so sánh](docs/val-selection.json)

## 7. Hạn chế và bước tiếp

Ảnh test dùng cùng bộ sinh với train, chỉ thay phiên, nên chưa đo được chất lượng trên ảnh thật. Khay lệch góc hoặc khác kích thước làm crop sai tâm; các vết lạ, bóng đổ và linh kiện nhỏ dễ gây nhầm. Nếu có thêm một tuần, thu thập ảnh thật của khay đủ và khay thiếu theo từng buổi, thêm chuẩn căn góc và đặt mục tiêu cấp khay trước khi chọn lại ngưỡng trên validation.

## 8. Cách chạy lại

Chạy từ gốc repo với Python 3.12–3.14. Dataset, model và log đã có trong Git. Dùng các lệnh dưới đây để cài, tái tạo dữ liệu, train và đo lại. Dùng `python src/audit.py` để tạo lại các bảng rà nhãn test. CLI ghi ảnh vào `runs/kitcheck.png` nếu không chỉ định đầu ra.

```sh
python -m pip install -r requirements.txt
python src/dataset.py
python src/audit.py
python src/train.py
python src/evaluate.py
python src/app.py dataset/val/session-203-03.jpg --output runs/kitcheck.png
python -X utf8 verify.py
```

Các manifest nằm ở `dataset/{train,val,test}/manifest.csv`. Trọng số, thống kê chuẩn hóa và ngưỡng nằm trong `models/kitcheck.json`. Với ảnh khác, căn bố cục khay theo ảnh nguồn mẫu trước khi chạy. [Ảnh nguồn mẫu](dataset/val/session-203-03.jpg)
