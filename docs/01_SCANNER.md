# 01 — Kéo phẳng tài liệu

## 1. Mục đích

Nhận ảnh chụp một tờ giấy nằm nghiêng trên mặt bàn, xác định bốn góc của tờ giấy
và biến đổi phối cảnh để thu được ảnh nhìn thẳng, tương đương kết quả của máy quét
phẳng.

Đây là pipeline duy nhất trong ba module có bước xử lý hình học. OCR và OMR đều
có thể dùng lại kết quả của nó.

## 2. Giao diện hàm

| | |
| --- | --- |
| Đầu vào | `numpy.ndarray` ảnh BGR |
| Đầu ra | `(ảnh_kéo_phẳng, ảnh_nhị_phân, found)` |
| Không tìm thấy khung | Trả lại ảnh gốc với `found=False`; giao diện hiển thị cảnh báo |

Không có trường hợp im lặng trả về ảnh sai: cờ `found` buộc tầng giao diện phải
thông báo cho người dùng.

## 3. Các bước xử lý

| # | Bước | Hàm OpenCV | Tham số | Cơ sở chọn tham số |
| --- | --- | --- | --- | --- |
| 1 | Chuyển ảnh xám | `cvtColor` | — | Loại bỏ thông tin màu, chỉ giữ sáng/tối |
| 2 | Làm mờ | `GaussianBlur` | kernel `(5, 5)` | Loại chi tiết bề mặt bàn (vân gỗ, hạt bụi) để Canny không sinh cạnh giả |
| 3 | Dò cạnh | `Canny` | 75 / 200 | Ngưỡng dưới bắt cạnh yếu, ngưỡng trên chỉ giữ cạnh mạnh; tỉ lệ 1 : 2.7 |
| 4 | Tìm đường bao | `findContours` | `RETR_EXTERNAL` | Chỉ lấy đường bao ngoài cùng, bỏ các đường bao lồng bên trong tờ giấy |
| 5 | Xấp xỉ đa giác | `approxPolyDP` | `epsilon = 0.02 × chu vi` | 2% chu vi đủ để cạnh hơi cong trở thành đoạn thẳng; giá trị nhỏ hơn cho ra 8–10 đỉnh |
| 6 | Lọc ứng viên | — | 4 đỉnh, đa giác lồi, diện tích ≥ 20% ảnh | Tờ giấy là vật thể lớn nhất và lồi; điều kiện này loại bỏ các vật khác |
| 7 | Sắp thứ tự đỉnh | — | tổng và hiệu toạ độ | Xem mục 3.1 |
| 8 | Biến đổi phối cảnh | `warpPerspective` | kích thước đích theo tỉ lệ thực của tờ giấy | Xem mục 3.2 |
| 9 | Nhị phân hoá (tuỳ chọn) | `adaptiveThreshold` | block 21, C 10 | Dùng cùng tham số với OCR để có bản scan đen/trắng |

### 3.1 Sắp thứ tự bốn đỉnh

`findContours` trả về bốn điểm theo thứ tự không xác định. Đưa trực tiếp thứ tự này
vào `warpPerspective` sẽ tạo ảnh bị lật hoặc xoắn. Thứ tự được chuẩn hoá như sau:

- `tổng = x + y`: tổng nhỏ nhất ứng với đỉnh trên-trái, lớn nhất ứng với đỉnh
  dưới-phải.
- `hiệu = y − x`: hiệu nhỏ nhất ứng với đỉnh trên-phải, lớn nhất ứng với đỉnh
  dưới-trái.

Đây là bước dễ triển khai sai nhất trong pipeline và cần được kiểm tra bằng ảnh
nghiêng theo cả hai chiều.

### 3.2 Kích thước ảnh đích

Kích thước không cố định. Chiều rộng lấy giá trị lớn hơn giữa cạnh trên và cạnh
dưới sau khi đo; chiều cao lấy giá trị lớn hơn giữa hai cạnh bên. Nhờ đó tờ giấy
A4 được chụp ở khoảng cách khác nhau vẫn giữ đúng tỉ lệ và chữ không bị méo.

## 4. Tiêu chí kiểm thử

| Ảnh kiểm thử | Kết quả kỳ vọng |
| --- | --- |
| Tờ giấy trắng trên nền tối, chụp thẳng | Tìm đủ bốn góc; ảnh ra gần với ảnh gốc |
| Tờ giấy nghiêng khoảng 15°, nền có vật thể khác | Tìm đúng tờ giấy, không chọn nhầm vật thể |
| Ảnh không chứa tờ giấy | `found=False`, không ngoại lệ, không treo tiến trình |
| Tờ giấy chạm mép ảnh | Thất bại đã biết; xem mục 5 |

Mỗi lần kiểm thử lưu ba ảnh: ảnh gốc, ảnh sau Canny, ảnh kéo phẳng. Việc này cho
phép xác định lỗi nằm ở bước dò cạnh hay bước biến đổi phối cảnh.

## 5. Giới hạn đã biết

- Tờ giấy chạm hoặc vượt mép ảnh không cung cấp đủ bốn góc. Cách khắc phục là chụp
  lùi ra; điều này được ghi trong hướng dẫn sử dụng.
- Nền bàn trùng màu với tờ giấy khiến Canny không phát hiện cạnh. Đây là lý do cần
  nền có độ tương phản với giấy.
- Không xử lý được giấy bị gấp, cong, hoặc bị vật thể che mất góc.

## 6. Ghi chú triển khai

- `find_document()` và `warp_document()` được đặt trong `core_ops.py` để OMR dùng
  lại mà không phụ thuộc vào module Scanner.
- Không sử dụng `cv2.imshow` hoặc `cv2.waitKey`: ứng dụng chạy trên web, không có
  cửa sổ hiển thị.
- Giao diện nên hỗ trợ chỉnh ngưỡng `Canny` trên sidebar (mặc định `75 / 200`) và
  hiển thị ảnh trung gian (`Canny`, khung 4 đỉnh phát hiện được) để kiểm tra lỗi
  dò cạnh và phục vụ trình bày đồ án.
