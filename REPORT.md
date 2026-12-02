# KitCheck · Kiểm tra và kiểm kê khay linh kiện 6 ô

Nhóm Delta · Cao Phạm Thành Đạt (2A202603970) và Lê Phạm Thành Đạt (2A202604027). [Phân công](TEAM.md)

## 1. Ý tưởng

KitCheck hỗ trợ người trực phòng thực hành kiểm tra nhanh bộ linh kiện trên khay 2×3 (`A1–A3`, `B1–B3`) trước khi bàn giao cho nhóm tiếp theo. Người dùng chụp từ trên xuống hoặc tải ảnh khay tỉ lệ 3:2 lên ứng dụng (CLI hoặc Web UI). App đồng thời giải hai bài toán: (1) phát hiện và đếm các ô bị thiếu linh kiện, và (2) nhận diện loại linh kiện trong từng ô (`washer`, `nut`, `bolt`) để kiểm kê số lượng và đối chiếu với định mức bộ chuẩn nếu được bật.

Mục tiêu sử dụng thực tế: ở cấp ô, phát hiện ít nhất **90% ô trống** (`Recall ≥ 0,90`), báo nhầm tối đa **5% ô có linh kiện** (`FPR ≤ 0,05`) và phân loại đúng **≥ 90%** qua cả 4 lớp; ở cấp khay, không để lọt khay thiếu khi bàn giao (`false_ready_trays = 0`) và hạn chế tối đa cảnh báo giả trên khay đã đủ (`false_alert_trays`).

## 2. Dữ liệu (data card)

Bộ dữ liệu KitCheck gồm **432 ảnh RGB 384×256** (tổng **2.592 ô**) tự sinh hoàn toàn trên máy bằng NumPy và Pillow qua [src/dataset.py](src/dataset.py). Mỗi ảnh mô phỏng khay 6 ô; mỗi ô ở trạng thái `empty` hoặc chứa một linh kiện `washer` (vòng đệm), `nut` (đai ốc) hay `bolt` (bu-lông). Mỗi phiên (`session`) có seed, bảng màu nền, hướng sáng, độ mờ Gaussian, mức nhiễu và tần suất vết bẩn riêng biệt; từng ảnh thay đổi vị trí, góc quay, kích cỡ và độ tương phản. Dữ liệu tự tạo 100%, chia sẻ theo [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), không dùng ảnh tải ngoài hay dữ liệu cá nhân.

| Tập | Phiên | Ảnh khay | Tổng ô | `empty` | `washer` | `nut` | `bolt` | Nguồn |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Train | 16 | 320 | 1.920 | 572 | 474 | 445 | 429 | `session-101`–`session-116` |
| Val | 5 | 80 | 480 | 156 | 106 | 103 | 115 | `session-201`–`session-205` |
| Test | 4 | 32 | 192 | 53 | 43 | 60 | 36 | `session-301`–`session-304` |

Nhãn được ghi tự động tại thời điểm sinh vào `manifest.csv` theo thứ tự `A1–A3, B1–B3`. Các `source` (phiên) được phân vào `train` / `val` / `test` tách biệt trước khi tạo ảnh và chỉ áp dụng augmentation trong lúc huấn luyện trên `train`, bảo đảm **0% rò rỉ** giữa các tập. Trước khi đo kiểm, toàn bộ 32 ảnh test (192 ô) đã được rà trực quan trên [bốn bảng rà nhãn test](docs/label-review) để xác nhận nhãn khớp hình ảnh và các ca khó có vết bẩn hay linh kiện nhạt màu.

## 3. Model và train

Nhóm nâng cấp từ baseline hồi quy logistic nhị phân dùng 31 đặc trưng ảnh xám (`logreg_intensity_texture`) lên mạng CNN 2D đa lớp **`KitCNN`** ([src/model.py](src/model.py), **26.992 tham số**, file weights [models/kitcheck.pt](models/kitcheck.pt)) xử lý trực tiếp từng crop RGB **80×80** quanh 6 tâm ô cố định để phân loại **4 lớp** (`empty`, `washer`, `nut`, `bolt`).

- **Lý do chọn kiến trúc và kích thước:** Giữ nguyên 3 kênh RGB giúp bảo toàn tương phản màu giữa linh kiện nhạt màu (`muted`) và nền khay — điểm yếu từng làm mô hình ảnh xám báo nhầm hàng loạt; 4 lớp `Conv2d + BatchNorm + MaxPool` kết hợp `AdaptiveAvgPool + AdaptiveMaxPool` nắm bắt được cả biên dạng hình học (vòng tròn, lục giác, thân ren) lẫn vết nhiễu nền. Lớp đầu dùng `stride=2` giúp quá trình train trên CPU hoàn tất nhanh gọn (~74 giây cho 1 lượt CNN, tổng ~153 giây cho cả 4 thí nghiệm) và suy luận chỉ ~10 ms/khay.
- **Cấu hình huấn luyện & chốt ngưỡng trên val:** Tối ưu `CrossEntropyLoss` bằng `AdamW` (`lr=3e-3`, `weight_decay=1e-4`), lịch `OneCycleLR` (`max_lr=4e-3`), `batch_size=64`, 25 epoch; augmentation trên `train` gồm lật ngang/dọc ngẫu nhiên (`p=0,5`) và biến thiên độ sáng/tương phản (`gain ∈ [0,85; 1,15]`, `bias ∈ [-0,05; 0,05]`). Checkpoint tốt nhất theo `(cls4_accuracy, F2)` trên `val` đạt ở **epoch 21**. Sau đó quét ngưỡng `P(empty)` từ `0,10` đến `0,90` (bước `0,05`) trên `val` theo tiêu chí ưu tiên `F2`, độ khớp cả 6 ô trên khay và điểm cân bằng `0,50` → chốt ngưỡng **`0,50`** (cho `F2 = 1,0000`, `0` lỗi phát hiện trống trên cả 480 ô val). Xem [log train](docs/train-log.csv), [bảng ngưỡng val](docs/val-thresholds.csv) và [cấu hình đã chốt](docs/val-selection.json).

## 4. Đo trung thực

Kết quả test: Recall = 1.000000

Đo một lượt duy nhất trên **32 ảnh / 4 phiên riêng / 192 ô** của tập `test` sau khi khóa `KitCNN` ([models/kitcheck.pt](models/kitcheck.pt)) và ngưỡng **`0,50`**:

- **Phát hiện ô trống (nhị phân, lớp dương `empty`):** `TP = 53`, `FP = 0`, `FN = 0`, `TN = 139`; **Recall = 1,0000**, **Precision = 1,0000**, **FPR = 0,0000**, **F2 = 1,0000**, **Accuracy = 1,0000**. Ở cấp khay: **0/25** khay thiếu bị báo đủ nhầm (`false_ready_trays = 0`), **0/7** khay đủ bị báo thiếu nhầm (`false_alert_trays = 0`, khắc phục triệt để mức `7/7` của baseline cũ) và khớp đúng trạng thái đủ/thiếu cả 6 ô ở **32/32 khay**.
- **Nhận diện 4 lớp (`empty`, `washer`, `nut`, `bolt`):** **Accuracy 4 lớp = 0,9479** (182/192 ô đúng), **Macro F1 = 0,9504**, khớp tuyệt đối cả 6 ô theo đúng từng loại linh kiện ở **22/32 khay**. Trong đó `empty` (`53/53`, `F1 = 1,0000`) và `bolt` (`36/36`, `F1 = 1,0000`) không có lỗi nào; toàn bộ **10 lỗi** trên tập test nằm ở cặp `washer` (`F1 = 0,8864`) và `nut` (`F1 = 0,9153`). Xem [log test](docs/test-metrics.txt) và [dự đoán từng ô](docs/test-predictions.csv).

Phân tích 4 lỗi đại diện trong tổng số **10 lỗi thật trên tập test** (toàn bộ 10 lỗi được minh họa ở ảnh crop và ma trận nhầm lẫn bên dưới):

| Ảnh / ô | Thực tế → dự đoán | Độ tin cậy | Giải thích dựa trên ảnh crop thực tế |
|---|---|---:|---|
| `session-301-06` / A1 | `washer` → `nut` | 0,733 | Một vết cong sẫm trên nền nằm chạm mép trái của vòng đệm sáng màu, phá vỡ đường biên tròn khiến mô hình nhận nhầm thành cạnh góc của đai ốc. |
| `session-303-05` / B2 | `washer` → `nut` | 0,625 | Vòng đệm kích thước rất nhỏ và độ tương phản yếu trên nền tím nhạt; sau lớp conv đầu `stride=2`, thông tin đường cong viền bị suy giảm nên dễ nhầm với đai ốc nhỏ. |
| `session-302-06` / A3 | `nut` → `washer` | 0,507 | Đai ốc nhỏ màu lục nhạt gần trùng màu nền; kết hợp làm mờ Gaussian làm 6 đỉnh lục giác bị trơn thành hình khuyên tròn gần giống vòng đệm (`p_empty = 0,002`). |
| `session-304-04` / B1 | `nut` → `washer` | 0,966 | Đai ốc sẫm xoay góc khiến phép nội suy xoay + viền sáng bên trong tạo cảm giác bo tròn đồng tâm giống vòng đệm dày. |

| Toàn bộ 10 lỗi trên test | Ma trận nhầm lẫn 4 lớp |
|---|---|
| ![Ảnh crop toàn bộ 10 lỗi trên test](docs/errors/all-test-errors.png) | ![Ma trận nhầm lẫn 4 lớp trên test](docs/errors/confusion-matrix.png) |

## 5. App

[src/app.py](src/app.py) và [src/web.py](src/web.py) triển khai đầy đủ 3 giao diện dùng chung một lõi suy luận & luật nghiệp vụ:

1. **CLI kiểm tra ảnh đơn & kiểm định mức bộ (`--recipe`):** Đọc ảnh 3:2, nhận diện cả 6 ô trong ~10 ms, đếm số lượng từng loại (`washer`, `nut`, `bolt`, `empty`), đối chiếu với định mức chuẩn nếu truyền `--recipe washer=2,nut=2,bolt=2`, xuất ảnh PNG đánh dấu từng ô và in quyết định (`ĐỦ 6 Ô · CÓ THỂ BÀN GIAO`, `BỔ SUNG k Ô`, hoặc `ĐỦ 6 Ô NHƯNG SAI ĐỊNH MỨC`).
2. **CLI kiểm tra hàng loạt thư mục (`--batch-csv`):** Duyệt toàn bộ ảnh khay của một ca trực, tổng hợp số khay đủ / thiếu / sai định mức và xuất bảng CSV đối soát.
3. **Giao diện Web FastAPI (`--serve`):** Bảng điều khiển trực quan tại `http://127.0.0.1:8000` hỗ trợ tải ảnh hoặc bấm thử nhanh các khay mẫu từ `val`, bật/tắt kiểm tra theo định mức bộ, hiển thị banner cảnh báo, bộ đếm 4 loại linh kiện, ảnh đánh dấu và bảng chi tiết 6 ô.

Demo bao gồm đầy đủ tình huống **ca đúng**, **ca khó có vết bẩn ở ô trống**, **kiểm tra sai định mức bộ**, **ca sai trên val** và **giao diện web**:

| Ca đúng: Đủ 6 ô | Ca đúng & khó: Thiếu B3 (có vết bẩn) | Sai định mức bộ (2-2-2) |
|---|---|---|
| ![Demo khay đủ 6 ô](docs/demo/khay-du.png) | ![Demo khay thiếu ô B3 dù có vết bẩn](docs/demo/khay-thieu.png) | ![Demo khay đủ 6 ô nhưng sai định mức](docs/demo/khay-sai-dinh-muc.png) |

| Ca sai trên val (`session-204-08`) | Giao diện Web FastAPI |
|---|---|
| ![Demo ca sai trên val ở ô A3](docs/demo/ca-sai-val.png) | ![Ảnh chụp giao diện Web KitCheck](docs/demo/web-ui.png) |

*(Giải thích ca sai ở `session-204-08`: ô A3 có bu-lông màu nhạt nằm đè lên vết vòng cong sẫm của nền nên mô hình dự đoán nhầm sang `nut` với độ tin cậy thấp `0,43`.)*

## 6. Thử nghiệm thêm (tuỳ chọn)

Nhóm thực hiện so sánh công bằng **4 phiên bản** trên cùng 480 ô `val` (giữ nguyên dữ liệu `val` và `test`, thay đổi từng yếu tố một) và đo đối chứng hai mô hình đã chốt độc lập trên cùng 192 ô `test` ([docs/val-selection.json](docs/val-selection.json), [docs/test-comparison.csv](docs/test-comparison.csv)):

| Phiên bản | Thay đổi so với trước | Ngưỡng (chốt trên val) | Val F2 (ô trống) | Val 4-class Acc | Test Recall / FPR | Test `false_alert_trays` | Test 4-class Acc |
|---|---|---:|---:|---:|---|---:|---:|
| `logreg_intensity` | 10 đặc trưng độ tối ảnh xám | 0,20 | 0,9262 | – | – | – | – |
| `logreg_intensity_texture` | +21 đặc trưng texture/gradient (baseline cũ) | 0,40 | 0,9446 | – | 0,9811 / 0,0935 | 7 / 7 | – |
| `cnn_rgb_no_aug` | Đổi sang `KitCNN` học trực tiếp crop RGB 80×80 | 0,50 | 1,0000 | 0,9438 | – | – | – |
| **`cnn_rgb_aug` (chọn)** | **+Augmentation trên `train` (flip + sáng/tương phản)** | **0,50** | **1,0000** | **0,9708** | **1,0000 / 0,0000** | **0 / 7** | **0,9479** |

Kết quả cho thấy việc chuyển sang `KitCNN` xử lý RGB trực tiếp giải quyết triệt để vấn đề linh kiện nhạt màu bị mất tín hiệu trên ảnh xám (kéo `false_alert_trays` từ `7/7` xuống `0/7` trên test), đồng thời augmentation chỉ áp dụng trên `train` giúp nâng độ chính xác phân loại 4 lớp trên `val` từ `94,38%` lên `97,08%` (`59/80` → `66/80` khay khớp trọn vẹn 4 lớp).

## 7. Hạn chế và bước tiếp

1. **Dữ liệu tổng hợp (synthetic):** Toàn bộ 432 ảnh vẫn được sinh bằng `src/dataset.py`, chưa có ảnh chụp camera thật ngoài phòng lab với ánh sáng chói, bóng đổ phức tạp hoặc phản xạ kim loại.
2. **Giả định bố cục cố định:** App yêu cầu ảnh ngang tỉ lệ 3:2 có khay nằm ngay ngắn quanh 6 tâm định trước; nếu khay đặt nghiêng góc hoặc chụp lệch khung, crop 80×80 sẽ cắt lệch linh kiện.
3. **Nhầm lẫn `washer` ↔ `nut` ở kích thước nhỏ:** Do lớp conv đầu dùng `stride=2`, các chi tiết lục giác nhỏ hoặc mờ dễ mất góc cạnh, tạo ra toàn bộ 10 lỗi trên test (và ca sai `session-204-08/A3` khi linh kiện trùng vết bẩn).

**Hướng phát triển nếu có thêm 1 tuần:** Tự chụp 120–180 ảnh khay linh kiện thật bằng điện thoại qua nhiều buổi và mặt bàn khác nhau (chia tách nguồn để làm tập `test` thật), thêm bước phát hiện/căn chỉnh khung khay tự động (biến đổi phối cảnh 4 góc hoặc detector) trước khi cắt 6 ô, và thử nghiệm bỏ `stride=2` ở lớp đầu kèm tăng độ phân giải crop để phân biệt tốt hơn `washer` và `nut` cỡ nhỏ.

## 8. Cách chạy lại

Chạy các lệnh dưới đây từ gốc repo (khuyến nghị Python 3.10–3.14; trên Windows cần cài PyTorch CPU/CUDA tương thích với `requirements.txt`):

```sh
python -m pip install -r requirements.txt
python src/dataset.py
python src/audit.py
python src/train.py
python src/evaluate.py
python src/app.py dataset/val/session-203-00.jpg --output runs/khay-du.png
python src/app.py dataset/val/session-203-03.jpg --output runs/khay-thieu.png
python src/app.py dataset/val/session-203-00.jpg --recipe washer=2,nut=2,bolt=2 --output runs/khay-recipe.png
python src/app.py dataset/val --batch-csv runs/val-batch.csv
python src/app.py --serve --port 8000
python -m unittest discover -s tests -v
python verify.py
```

Các manifest nằm tại `dataset/{train,val,test}/manifest.csv`. Trọng số chính nằm tại [models/kitcheck.pt](models/kitcheck.pt) (~115 KB) và baseline đối chứng nằm tại [models/baseline_logreg.json](models/baseline_logreg.json). Khi chạy `--serve`, mở trình duyệt tại `http://127.0.0.1:8000`.
