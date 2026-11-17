# Tài liệu kỹ thuật

Bốn tệp dưới đây mô tả thiết kế của ứng dụng: mỗi bước xử lý làm gì, chọn tham số đó
vì lý do gì, và những gì đã thử nhưng không dùng.

## Thứ tự đọc

| # | Tệp | Nội dung | Nên đọc khi |
| --- | --- | --- | --- |
| 0 | [`00_TIEN_DO.md`](00_TIEN_DO.md) | Tổng quan, phạm vi, kiến trúc phân tầng, nhật ký quyết định, lộ trình | Bắt đầu từ đây |
| 1 | [`01_SCANNER.md`](01_SCANNER.md) | Dò khung, sắp thứ tự bốn đỉnh, biến đổi phối cảnh, kích thước ảnh đích | Cần hiểu bước kéo phẳng |
| 2 | [`02_OCR.md`](02_OCR.md) | Năm tiêu chí cho Tesseract, bảy bước xử lý, ba lỗi đã sửa, hai phương án bị loại, số đo CER | Cần hiểu vì sao ảnh phải sạch |
| 3 | [`03_OMR.md`](03_OMR.md) | Hình học phiếu, vùng đếm nhỏ hơn ô tròn, ngưỡng phân loại, tiêu chí kiểm thử | Cần hiểu cách chấm điểm |

## Quy ước

- Tài liệu mô tả **thiết kế đã chốt**, bao gồm cả phần chưa triển khai xong. Trạng thái
  từng hạng mục nằm ở [`00_TIEN_DO.md`](00_TIEN_DO.md) mục 4.
- Số đo trong tài liệu là kết quả chạy thật, không phải ước lượng. Chỗ nào là tham số
  khởi tạo chưa kiểm chứng thì được ghi rõ ngay tại chỗ.
- Mọi đường dẫn trong tài liệu là đường dẫn tương đối, đọc được trực tiếp trên GitHub.

[← Về trang chính](../README.md)
