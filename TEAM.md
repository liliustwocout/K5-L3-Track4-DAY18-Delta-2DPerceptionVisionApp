# Nhóm Delta · Day 18

| Họ và tên | MSSV | Vai trò | Phần việc được phân công |
|---|---|---|---|
| Cao Phạm Thành Đạt | 2A202603970 | Trưởng nhóm | Thiết kế dữ liệu, chia theo nguồn, huấn luyện, chốt ngưỡng và phân tích kết quả test. |
| Lê Phạm Thành Đạt | 2A202604027 | Thành viên | Xây dựng luồng kiểm tra khay, chuẩn bị demo, kiểm thử CLI và kiểm tra hướng dẫn chạy lại. |

## Đóng góp cá nhân (INDIVIDUAL)

Các đầu ra bên dưới đã được triển khai với trợ lý AI theo phân công. Phần ghi chú kỹ thuật là nội dung để hai thành viên đối chiếu khi trình bày bài.

### CaoPhamThanhDat-2A202603970

- Đầu ra phần được giao: `src/dataset.py`, `src/audit.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`, bảng rà nhãn và log train/val/test.
- Ghi chú: tách theo phiên sinh ảnh trước khi tạo mẫu để các ảnh có cùng thiết lập chiếu sáng và nhiễu không lọt sang tập khác. Chốt ngưỡng trên val và giữ nguyên khi đo test.

### LePhamThanhDat-2A202604027

- Đầu ra phần được giao: `src/app.py`, hai ảnh demo, kiểm tra hai trạng thái đầu ra và hướng dẫn chạy lại.
- Ghi chú: phát hiện đúng từng ô và ra quyết định đúng cho cả khay là hai mức đo khác nhau. Chỉ một cảnh báo nhầm cũng có thể làm khay đủ bị giữ lại.
