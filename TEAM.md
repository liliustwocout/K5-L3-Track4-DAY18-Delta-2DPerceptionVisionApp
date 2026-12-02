# Nhóm Delta · Day 18

| Họ và tên | MSSV | Vai trò | Phần việc được phân công |
|---|---|---|---|
| Cao Phạm Thành Đạt | 2A202603970 | Trưởng nhóm | Thiết kế dữ liệu theo nguồn, kiến trúc `KitCNN` 4 lớp RGB, pipeline train/ablation, chốt ngưỡng trên `val` và phân tích lỗi test. |
| Lê Phạm Thành Đạt | 2A202604027 | Thành viên | Xây dựng logic kiểm tra định mức bộ & batch CLI (`src/app.py`), giao diện Web FastAPI (`src/web.py`), bộ ảnh demo, unit test và kiểm chứng chạy lại. |

## Đóng góp cá nhân (INDIVIDUAL)

Các đầu ra bên dưới được hai thành viên phối hợp thực hiện cùng trợ lý AI và trực tiếp kiểm chứng từng bước trước khi nộp.

### CaoPhamThanhDat-2A202603970

- Đầu ra phần được giao: `src/dataset.py`, `src/audit.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`, `models/kitcheck.pt`, `models/baseline_logreg.json`, bảng rà nhãn và toàn bộ log train/val/test.
- Ghi chú: tách dữ liệu theo từng `session` trước khi tạo ảnh để không rò rỉ điều kiện chiếu sáng và nhiễu; giữ nguyên `val`/`test` khi nâng cấp từ logistic regression lên `KitCNN` để đảm bảo bảng so sánh công bằng và kiểm soát được tỷ lệ báo nhầm cấp khay từ 7/7 xuống 0/7.

### LePhamThanhDat-2A202604027

- Đầu ra phần được giao: `src/app.py` (CLI đơn lẻ, kiểm định mức `--recipe`, kiểm tra hàng loạt `--batch-csv`), `src/web.py` (giao diện Web FastAPI), 5 ảnh demo trong `docs/demo/`, `tests/test_kitcheck.py` và hướng dẫn chạy lại trong `REPORT.md`.
- Ghi chú: chuyển app từ mức chỉ báo trống sang đếm đủ 4 lớp linh kiện và kiểm tra định mức bộ, xử lý lỗi hiển thị font tiếng Việt trên ảnh Pillow, và xác minh giao diện web thực tế hoạt động mượt ở độ trễ ~10–30 ms/khay.
