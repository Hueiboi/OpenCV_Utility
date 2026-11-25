# 00 — Tổng quan dự án

## 1. Giới thiệu

Bộ công cụ xử lý tài liệu chạy hoàn toàn bằng Python, giao diện web dựng bằng
Streamlit, gồm ba module độc lập nhưng dùng chung một tầng thao tác ảnh:

| Tab | Module | Đầu vào | Đầu ra |
| --- | --- | --- | --- |
| 1 | Scan tài liệu | Ảnh chụp tờ giấy bị nghiêng | Ảnh đã kéo phẳng, tuỳ chọn bản đen/trắng |
| 2 | Smart OCR | Ảnh tài liệu | Văn bản, xuất `.txt` / `.docx` / `.csv` |
| 3 | Chấm trắc nghiệm | Ảnh phiếu đã tô + chuỗi đáp án | Điểm, bảng đúng/sai, ảnh khoanh đáp án |

Ảnh được giữ dưới dạng `numpy.ndarray` trong bộ nhớ, không ghi tệp trung gian.
Không có backend riêng: toàn bộ xử lý diễn ra trong tiến trình Streamlit.

**Đối tượng sử dụng:** người cần số hoá tài liệu giấy và tự chấm bài trắc nghiệm
mà không muốn cài đặt phần mềm chuyên dụng.

## 2. Phạm vi

### Trong phạm vi

- Ba pipeline độc lập, chia sẻ các phép OpenCV nguyên thuỷ.
- Tham số xử lý điều chỉnh được trực tiếp trên sidebar.
- Xuất kết quả ra tệp ngay trên trình duyệt.

### Ngoài phạm vi

Các giới hạn dưới đây là lựa chọn thiết kế, không phải lỗi chưa sửa:

- Không nhận dạng chữ viết tay (Tesseract không được huấn luyện cho tác vụ này).
- Không tách nhiều cột, không nhận dạng bảng biểu.
- Không chấm phiếu chụp bằng điện thoại trong điều kiện thực tế; xem
  [`03_OMR.md`](03_OMR.md) mục 1.
- Không có cơ sở dữ liệu, không đăng nhập, không lưu lịch sử ra đĩa.
- Không xử lý hàng loạt nhiều ảnh trong một lượt.

## 3. Kiến trúc

### 3.1 Cấu trúc thư mục

```
OpenCV_Tool/
├── app.py                # giao diện Streamlit, 3 tab
├── core_ops.py           # phép OpenCV nguyên thuỷ, dùng chung
├── pre_processing.py     # tạm thời; được tách ở giai đoạn 5
├── ocr.py                # script đo CER; đổi tên thành benchmark_ocr.py
├── pipelines/            # (sẽ tạo từ giai đoạn 2)
│   ├── scanner.py        # chuỗi bước kéo phẳng tài liệu
│   ├── ocr.py            # chuỗi bước làm sạch + gọi Tesseract
│   └── omr.py            # sinh phiếu + chấm điểm
├── docs/                 # tài liệu kỹ thuật
├── images/               # ảnh kiểm thử
├── output/               # ảnh từng bước, dùng cho báo cáo
├── requirements.txt
└── packages.txt          # thư viện hệ thống cho Streamlit Community Cloud
```

### 3.2 Nguyên tắc phân tầng

> `core_ops.py` chứa các **phép**. `pipelines/*.py` chứa các **chuỗi phép**.

`core_ops` không phụ thuộc vào Streamlit hay pytesseract, và không biết mình đang
phục vụ module nào. Mỗi hàm nhận ảnh vào, trả ảnh ra.

Ba pipeline không thể gộp thành một hàm tiền xử lý chung vì mục tiêu đầu ra xung
đột nhau:

- Scanner cần **cạnh** để tìm contour, nên không được nhị phân hoá trước bước dò.
- OCR cần **ảnh nhị phân nền trắng chữ đen**, nên phải phân ngưỡng và chuẩn hoá
  cực tính.
- OMR cần **hệ toạ độ tuyệt đối** trên phiếu đã chuẩn hoá về kích thước cố định,
  nên không được áp dụng `deskew` hoặc `resize`: hai phép này làm dịch chuyển vị
  trí các ô tròn và sai toàn bộ kết quả chấm.

### 3.3 Thành phần của `core_ops.py`

| Nhóm | Hàm | Sử dụng ở |
| --- | --- | --- |
| I/O | `bytes_to_image(data)` | cả ba module |
| I/O | `image_to_png_bytes(img)` | cả ba module |
| Cơ bản | `to_gray(img)` | cả ba module |
| Cơ bản | `blur(gray, ksize=5)` | Scanner, OMR |
| Cơ bản | `clahe(gray, clip=2.0, tile=8)` | OCR |
| Cơ bản | `median_denoise(gray, k=3)` | OCR |
| Cơ bản | `binarize_adaptive(gray, block=21, c=10)` | OCR; Scanner (tuỳ chọn) |
| Cơ bản | `binarize_otsu_inv(gray)` | OMR |
| Cơ bản | `ensure_white_background(binary)` | OCR |
| Hình học | `order_points(pts)` | Scanner, OMR |
| Hình học | `find_document(img)` | Scanner, OMR |
| Hình học | `warp_document(img, pts, size=None)` | Scanner, OMR |

`find_document()` thực hiện nội bộ chuỗi `to_gray` → `blur` → Canny →
`findContours` → `approxPolyDP`, và trả về bốn đỉnh đã sắp thứ tự, hoặc `None`
nếu không tìm thấy khung.

### 3.4 Thành phần riêng của từng pipeline

| Tệp | Hàm | Lý do không đưa lên `core_ops` |
| --- | --- | --- |
| `scanner.py` | `scan(img)` | Quy định thứ tự bước, tham số Canny/xấp xỉ, và xử lý trường hợp không tìm thấy khung |
| `ocr.py` | `deskew(binary)` | Chỉ OCR cần; OMR áp dụng phép xoay sẽ sai hệ toạ độ |
| `ocr.py` | `estimate_char_height(binary)` | Chỉ có ý nghĩa với ảnh chữ |
| `ocr.py` | `resize_for_ocr(binary)` | Chỉ OCR cần; OMR phải giữ đúng kích thước chuẩn `FRAME_W × FRAME_H` |
| `ocr.py` | `preprocess(img)` | Ghép bảy bước theo thứ tự đã kiểm nghiệm |
| `ocr.py` | `read_text(img, lang, psm)` | Phụ thuộc Tesseract; `core_ops` không được biết tới thư viện này |
| `omr.py` | `make_sheet()` | Vẽ phiếu theo hằng số hình học riêng của OMR |
| `omr.py` | `grade_sheet(img, key)` | Logic chấm điểm và ngưỡng tỉ lệ tô |

### 3.5 Trạng thái chuyển đổi của `pre_processing.py`

Năm bước đầu của chuỗi đã nằm trong `core_ops.py`. `pre_processing.py` hiện chỉ còn
ba hàm đặc thù OCR và hàm `pipeline` ghép bảy bước gọi lại các phép dùng chung.

Việc tách được kiểm chứng bằng `ocr.py`: CER và năm ảnh từng bước trong `output/`
giữ nguyên từng byte so với trước khi tách, tức là logic không thay đổi.

| Hàm trước khi tách | Hiện nằm ở |
| --- | --- |
| `to_grayscale` | `core_ops.to_gray` |
| `correct_lighting` | `core_ops.clahe` |
| `denoise` | `core_ops.median_denoise` |
| `threshold` | `core_ops.binarize_adaptive` |
| `ensure_polarity` | `core_ops.ensure_white_background` |
| `deskew` | `pre_processing` — chuyển sang `pipelines/ocr.py` khi tạo thư mục này |
| `estimate_char_height` | `pre_processing` — như trên |
| `resize_for_ocr` | `pre_processing` — như trên |
| `pipeline` | `pre_processing` — như trên |

Tệp `ocr.py` ở thư mục gốc là script đo CER phục vụ đánh giá, không thuộc ứng
dụng. Khi có `pipelines/ocr.py`, tệp được đổi tên thành `benchmark_ocr.py` để tránh
trùng tên.

## 4. Trạng thái triển khai

| Hạng mục | Trạng thái | Ghi chú |
| --- | --- | --- |
| OCR: bảy bước tiền xử lý | Hoàn thành | đã đo CER |
| OCR: giao diện | Hoàn thành | một vùng tải ảnh, ba tab con |
| Tài liệu kỹ thuật | Hoàn thành | bốn tệp trong `docs/` |
| `core_ops.py` | Hoàn thành | 12 hàm, ba nhóm I/O — ánh sáng — hình học |
| `pre_processing.py` | Hoàn thành | chỉ còn ba hàm đặc thù OCR và `pipeline`; CER không đổi sau khi tách |
| Scanner | Chưa bắt đầu | giai đoạn 2 |
| OMR | Chưa bắt đầu | giai đoạn 3 |
| Dựng lại `app.py` thành ba tab lớn | Chưa bắt đầu | sau khi đủ ba pipeline |
| Bộ ảnh kiểm thử và bảng CER trung bình | Chưa bắt đầu | phục vụ báo cáo |

## 5. Nhật ký quyết định thiết kế

| # | Quyết định | Lý do |
| --- | --- | --- |
| 1 | Phiếu OMR do công cụ tự sinh, tô bằng phần mềm đồ hoạ | Giữ phạm vi ở mức một đồ án môn học; loại bỏ sai số từ ảnh chụp thực tế |
| 2 | Đáp án nhập dưới dạng một chuỗi 10 ký tự (`ABCDABCDAB`) | Ít mã nguồn nhất, không cần tệp cấu hình |
| 3 | Không viết lại `pre_processing.py` | Đang hoạt động đúng và đã có số đo |
| 4 | Mỗi pipeline một tệp tài liệu, khoảng một trang | Tài liệu phục vụ tra cứu, không thay thế báo cáo |
| 5 | Thứ tự triển khai: core → scanner → OMR → OCR | OCR đã ổn định; sửa nó trước khi có module mới chỉ tạo rủi ro |
| 6 | Chia sẻ phép trong `core_ops`, không chia sẻ chuỗi pipeline | Ba module có đầu ra khác nhau; `deskew`/`resize` phá hệ toạ độ của OMR |
| 7 | `deskew` và `resize_for_ocr` đặt trong `pipelines/ocr.py` | Chỉ OCR cần; không có nhu cầu dùng chung |

## 6. Lộ trình

1. ~~`core_ops.py` — chỉ chứa phép nguyên thuỷ.~~ Đã xong.
2. `pipelines/scanner.py` — ghép `find_document` và `warp_document`; kiểm thử với
   ba ảnh: thẳng, nghiêng nhẹ, nghiêng mạnh.
3. `pipelines/omr.py` — dùng lại `find_document` và `warp_document` từ `core_ops`,
   không import từ Scanner.
4. Dựng lại `app.py` thành ba tab, nối các pipeline, bổ sung nút chuyển ảnh đã scan
   sang tab OCR.
5. Chuyển ba hàm `deskew`, `estimate_char_height`, `resize_for_ocr` và `pipeline`
   từ `pre_processing.py` sang `pipelines/ocr.py`, rồi xoá `pre_processing.py`;
   đổi tên `ocr.py` thành `benchmark_ocr.py`.
6. Thu thập ảnh kiểm thử, đo lại CER, đưa ảnh từng bước vào báo cáo.

## 7. Cài đặt và chạy

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Yêu cầu hệ thống: Python 3.9 trở lên và Tesseract OCR có gói ngôn ngữ tiếng Việt.
`app.py` tự dò `tesseract.exe` theo thứ tự: biến môi trường `PATH`, các thư mục
cài đặt mặc định trên Windows, thư mục `tesseract/` cạnh mã nguồn, và thư mục
`Tesseract-OCR/` ở cấp trên.

Trên Streamlit Community Cloud, tệp `packages.txt` khai báo `tesseract` và
`tesseract-vie` để hệ thống cài đặt tự động.

## 8. Danh mục tài liệu

| Tệp | Nội dung |
| --- | --- |
| [`01_SCANNER.md`](01_SCANNER.md) | Kéo phẳng tài liệu: dò khung, sắp đỉnh, biến đổi phối cảnh |
| [`02_OCR.md`](02_OCR.md) | Tiền xử lý cho Tesseract, các lỗi đã gặp, kết quả đo CER |
| [`03_OMR.md`](03_OMR.md) | Sinh phiếu trắc nghiệm và chấm điểm |
