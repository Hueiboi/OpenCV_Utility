# 03 — Sinh phiếu và chấm trắc nghiệm (OMR)

## 1. Mục đích và phạm vi

Module sinh một phiếu trắc nghiệm 10 câu, mỗi câu 4 lựa chọn; người dùng tô đáp án
rồi tải ảnh lên để chấm điểm.

**Phạm vi:** độ chính xác được kiểm chứng trên **phiếu in ra rồi tô bằng phần mềm đồ
hoạ** hoặc tô bút dạ trên bản in. Module không cam kết chấm được ảnh chụp điện thoại
trong điều kiện thực tế (nghiêng, bóng đổ, giấy nhăn, tô chì nhạt).

Bước kéo phẳng vẫn hoạt động với ảnh chụp, do dùng chung `find_document()` và
`warp_document()` với module Scanner. Giới hạn nằm ở ngưỡng phân loại ô tô, vốn được
hiệu chỉnh cho ảnh sạch.

## 2. Hình học phiếu

Toàn bộ toạ độ được khai báo thành hằng số ở đầu `pipelines/omr.py`. Hàm sinh phiếu
và hàm chấm điểm bắt buộc dùng chung các hằng số này; nếu mỗi bên tính lại độc lập
thì sai lệch 1 px cũng đủ gây chấm sai.

| Hằng số | Giá trị | Ý nghĩa |
| --- | --- | --- |
| `SHEET_W`, `SHEET_H` | 1000 × 1414 | Kích thước ảnh phiếu gốc (tỉ lệ A4) |
| `MARGIN` | 45 px | Khoảng cách từ khung đen tới mép ảnh |
| `FRAME_W`, `FRAME_H` | 910 × 1324 | Kích thước nội khung (`SHEET_W − 2×MARGIN`, `SHEET_H − 2×MARGIN`), dùng làm kích thước đích khi `warp_document` |
| `FRAME_THICK` | 5 px | Độ dày khung đen, dùng làm mỏ neo toạ độ |
| `ROW_Y0` | 190 px | Tung độ tâm hàng câu 1 trên phiếu gốc (`y_frame = ROW_Y0 − MARGIN = 145`) |
| `ROW_DY` | 100 px | Khoảng cách giữa hai hàng liên tiếp |
| `BUBBLE_R` | 16 px | Bán kính ô tròn |
| `COL_X` | `[470, 600, 730, 860]` | Hoành độ tâm bốn ô A, B, C, D trên phiếu gốc (`x_frame = x − MARGIN`) |
| `ROI_HALF` | `BUBBLE_R × 0.6` ≈ 10 px | Nửa cạnh vùng đếm pixel |

Hàng thứ *i* (`i = 0..9`) có tâm trên phiếu gốc tại `y = ROW_Y0 + i × ROW_DY`.

> **Lưu ý hệ toạ độ sau khi kéo phẳng:** `find_document()` dò được đường bao ngoài
> của **khung đen** chứ không phải mép ảnh trắng `1000 × 1414`. Vì vậy bước
> `warp_document()` phải đưa về đúng kích thước khung là `FRAME_W × FRAME_H`
> (`910 × 1324`), và khi cắt ROI cần trừ đi `MARGIN` (`x_frame = x − MARGIN`,
> `y_frame = y − MARGIN`). Nếu warp khung đen về `1000 × 1414`, toàn bộ toạ độ ô
> sẽ bị lệch do mất lề `45 px` và bị kéo giãn theo hai trục.

### 2.1 Vùng đếm nhỏ hơn ô tròn

Đây là chi tiết quan trọng nhất của phần chấm điểm.

Ảnh được đảo nhị phân, nên **nét viền in của ô tròn cũng trở thành pixel trắng**.
Nếu đếm trên hình vuông bao quanh đường kính ô, một ô **chưa tô** đã đạt tỉ lệ trắng
khoảng 0.20 chỉ nhờ nét viền, khiến ngưỡng "đã tô" bắt nhầm mọi ô.

Biện pháp: chỉ đếm trên hình vuông nằm gọn **bên trong** đường tròn, với cạnh
`1.2 × BUBBLE_R`. Ô chưa tô cho tỉ lệ xấp xỉ 0, ô tô kín cho tỉ lệ 0.8–1.0.

## 3. Sinh phiếu mẫu

1. Tạo ảnh trắng kích thước `SHEET_H × SHEET_W`.
2. Vẽ khung đen dày `FRAME_THICK`, cách mép `MARGIN`. Khung này là mỏ neo để bước
   dò khung xác định vị trí phiếu.
3. Vẽ tiêu đề, sau đó vẽ 10 hàng: nhãn `Câu 1` … `Câu 10` bên trái, bốn vòng tròn
   chứa chữ A, B, C, D ở giữa.
4. Mã hoá PNG bằng `cv2.imencode` và cung cấp qua `st.download_button`.

Quy trình sử dụng: tải phiếu về, mở bằng phần mềm đồ hoạ, tô kín ô lựa chọn, lưu ảnh
và tải lên ứng dụng.

## 4. Luồng chấm điểm

| # | Bước | Cách thực hiện |
| --- | --- | --- |
| 1 | Bytes → ảnh | `cv2.imdecode(np.frombuffer(...), IMREAD_COLOR)` |
| 2 | Dò khung | `core_ops.find_document()` (Canny → contour → 4 đỉnh) |
| 3 | Kéo phẳng | `core_ops.warp_document()` về đúng `FRAME_W × FRAME_H` (`910 × 1324`) |
| 4 | Nhị phân đảo | `threshold(..., THRESH_BINARY_INV + THRESH_OTSU)` để ô đã tô thành trắng |
| 5 | Cắt vùng | Quy đổi `(x_frame, y_frame) = (x − MARGIN, y − MARGIN)` rồi cắt `img[y_frame−ROI_HALF : y_frame+ROI_HALF, x_frame−ROI_HALF : x_frame+ROI_HALF]` |
| 6 | Đếm | `cv2.countNonZero(roi) / roi.size` → `fill_ratio` |
| 7 | Phân loại | Theo bảng 4.1 |
| 8 | Đối chiếu | So với chuỗi đáp án nhập trên giao diện |
| 9 | Hiển thị | Vòng xanh: đúng; đỏ: sai; cam: tô nhiều ô; tuỳ chọn bật lớp debug vẽ khung ROI và `fill_ratio` |

### 4.1 Ngưỡng phân loại một câu

| `fill_ratio` | Kết luận |
| --- | --- |
| < 0.20 | Ô trống |
| 0.20 – 0.50 | Tô mờ, không đủ tin cậy; tính là sai và ghi chú |
| > 0.50 | Đã tô |

Một câu được coi là hợp lệ khi có **đúng một ô** vượt ngưỡng 0.20. Trường hợp không
ô nào vượt ngưỡng là bỏ trống; trường hợp từ hai ô trở lên là tô nhiều đáp án. Cả
hai đều cho 0 điểm nhưng hiển thị lý do khác nhau.

Các giá trị 0.20 và 0.50 là tham số khởi tạo, cần đo lại trên ảnh phiếu tô thực tế
trước khi công bố.

### 4.2 Định dạng đáp án

Một trường nhập nhận chuỗi 10 ký tự, ví dụ `ABCDABCDAB`. Chuỗi được chuẩn hoá bằng
cách bỏ khoảng trắng và chuyển sang chữ hoa. Nếu độ dài khác 10, giao diện báo lỗi
và không thực hiện chấm.

## 5. Tiêu chí kiểm thử

| Ảnh kiểm thử | Kết quả kỳ vọng |
| --- | --- |
| Phiếu chưa tô | 10/10 câu báo bỏ trống, không ngoại lệ |
| Phiếu tô đúng toàn bộ | 10/10 điểm, không có vòng đỏ |
| Phiếu tô sai 3 câu | 7/10 điểm, đánh dấu đỏ đúng 3 vị trí |
| Một câu tô hai ô | Câu đó báo tô nhiều, 0 điểm |
| Phiếu bị xoay nhẹ hoặc chụp nghiêng | Vẫn chấm được nhờ bước kéo phẳng; ghi lại tỉ lệ đúng thực tế |

Ảnh kết quả có đánh dấu màu được lưu vào `output/` để đưa vào báo cáo.

## 6. Giới hạn đã biết

- Cố định 10 câu × 4 lựa chọn. Thay đổi số câu yêu cầu sửa hằng số và vẽ lại phiếu;
  chưa có giao diện cấu hình.
- Không chấm nhiều phiếu trong cùng một ảnh.
- Không có hiệu chỉnh cho ánh sáng mạnh: nếu vùng sáng cháy đúng vào ô thì tỉ lệ
  trắng có thể sai.
- Tô lem ra ngoài vòng tròn không ảnh hưởng kết quả, do vùng đếm nằm bên trong ô.
- Điểm số chỉ lưu trong `st.session_state`, không ghi ra đĩa.

## 7. Hạng mục còn lại

- [ ] Viết `make_sheet()` và chức năng xuất PNG
- [ ] Đo `fill_ratio` thực tế trên ba trạng thái: trống, tô kín, tô mờ; chốt ngưỡng
- [ ] Viết `grade_sheet()` và chức năng vẽ kết quả
- [ ] Kiểm thử năm kịch bản ở mục 5
