<div align="center">

# All-in-One Document Utility

**Scan tài liệu · Nhận dạng chữ (OCR) · Chấm trắc nghiệm (OMR)**

Xử lý ảnh bằng OpenCV, nhận dạng chữ bằng Tesseract, giao diện web bằng Streamlit.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![Tesseract](https://img.shields.io/badge/Tesseract-5.x-4B4B4B)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)

[![01 · Scan tài liệu](https://img.shields.io/badge/01_SCAN-2563EB?style=for-the-badge)](docs/01_SCANNER.md)
[![02 · OCR](https://img.shields.io/badge/02_OCR-059669?style=for-the-badge)](docs/02_OCR.md)
[![03 · Chấm trắc nghiệm](https://img.shields.io/badge/03_OMR-D97706?style=for-the-badge)](docs/03_OMR.md)
[![Tài liệu](https://img.shields.io/badge/DOCS-6B7280?style=for-the-badge)](docs/)

</div>

---

## Giới thiệu

Một ứng dụng web duy nhất gom ba việc thường phải dùng ba phần mềm khác nhau:

- **Scan tài liệu** — chụp tờ giấy bị nghiêng, tự tìm bốn góc rồi kéo phẳng như máy scan.
- **Smart OCR** — làm sạch ảnh theo đúng đặc tính Tesseract cần, rồi trích xuất văn bản ra `.txt` / `.docx` / `.csv`.
- **Chấm trắc nghiệm** — sinh phiếu 10 câu, tô đáp án, tải ảnh lên để chấm điểm và xem câu nào sai.

Toàn bộ xử lý diễn ra trong bộ nhớ, không có backend riêng, không database, không ghi tệp trung gian.

## Ba module

| # | Module | Đầu vào | Đầu ra | Trạng thái |
| --- | --- | --- | --- | --- |
| 1 | Scan tài liệu | Ảnh chụp tờ giấy bị nghiêng | Ảnh đã kéo phẳng, tuỳ chọn bản đen/trắng | Đang triển khai |
| 2 | Smart OCR | Ảnh tài liệu | Văn bản + `.txt` / `.docx` / `.csv` | Hoạt động |
| 3 | Chấm trắc nghiệm | Ảnh phiếu đã tô + chuỗi đáp án | Điểm, bảng đúng/sai, ảnh khoanh đáp án | Đang triển khai |

## Kiến trúc

Ba pipeline độc lập, chỉ chia sẻ các **phép** OpenCV nguyên thuỷ. Chúng không thể gộp
thành một hàm tiền xử lý chung vì đầu ra yêu cầu khác nhau: Scanner cần cạnh để dò
khung, OCR cần ảnh nhị phân nền trắng chữ đen, OMR cần hệ toạ độ tuyệt đối trên phiếu
đã chuẩn hoá (xoay hay resize sẽ làm lệch vị trí các ô tròn).

```mermaid
flowchart LR
    IN[Ảnh tải lên] --> CORE["core_ops.py<br/>phép OpenCV nguyên thuỷ"]
    CORE --> SCAN["scanner.py<br/>dò khung + kéo phẳng"]
    CORE --> OCRP["ocr.py<br/>làm sạch + Tesseract"]
    CORE --> OMRP["omr.py<br/>sinh phiếu + chấm điểm"]
    SCAN -. ảnh đã kéo phẳng .-> OCRP
    SCAN -. ảnh đã kéo phẳng .-> OMRP
    OCRP --> OUT1[".txt / .docx / .csv"]
    OMRP --> OUT2["Điểm + ảnh khoanh đáp án"]
```

## Cài đặt

**1. Cài Tesseract** (bắt buộc — không phải gói Python):

| Hệ điều hành | Lệnh |
| --- | --- |
| Windows | Tải bộ cài tại [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) |
| Ubuntu / Debian | `sudo apt install tesseract-ocr tesseract-ocr-vie` |
| macOS | `brew install tesseract tesseract-lang` |

**2. Cài thư viện Python:**

```bash
pip install -r requirements.txt
```

**3. Chạy:**

```bash
streamlit run app.py
```

Ứng dụng tự dò `tesseract.exe` theo thứ tự: biến môi trường `PATH`, các thư mục cài
mặc định trên Windows, thư mục `tesseract/` cạnh mã nguồn, rồi `Tesseract-OCR/` ở cấp
trên. Không cần sửa đường dẫn trong mã nguồn.

<details>
<summary><b>Triển khai lên Streamlit Community Cloud</b></summary>

Tệp `packages.txt` đã khai báo `tesseract` và `tesseract-vie`, nền tảng sẽ tự cài khi
build. Trỏ Streamlit Cloud vào `app.py` là đủ, không cần cấu hình thêm.

</details>

## Sử dụng

<details>
<summary><b>Scan tài liệu — kéo phẳng ảnh chụp nghiêng</b></summary>

1. Tải lên ảnh có tờ giấy nằm trên nền tương phản (giấy trắng trên bàn gỗ, bàn tối).
2. Ứng dụng dò bốn góc, sắp đúng thứ tự rồi biến đổi phối cảnh về hình chữ nhật.
3. Xuất ảnh đã kéo phẳng, hoặc bật tuỳ chọn nhị phân để có bản đen/trắng.

Nếu không tìm thấy khung, ứng dụng trả lại ảnh gốc kèm cảnh báo thay vì im lặng.

</details>

<details>
<summary><b>Smart OCR — ảnh bất kỳ thành văn bản</b></summary>

1. Tải lên ảnh tài liệu (chụp điện thoại, nền màu, hơi nghiêng đều được).
2. Ảnh đi qua chuỗi bảy bước: xám hoá, cân bằng sáng CLAHE, lọc nhiễu trung vị, phân
   ngưỡng thích nghi, chuẩn hoá cực tính, deskew, phóng cỡ chữ.
3. Xem văn bản nhận dạng, ảnh từng bước, rồi tải về `.txt`, `.docx` hoặc `.csv`.

Chọn ngôn ngữ `vie`, `eng` hoặc cả hai. Chế độ phân đoạn `--psm` chỉnh được trên sidebar.

</details>

<details>
<summary><b>Chấm trắc nghiệm — phiếu 10 câu, 4 lựa chọn</b></summary>

1. Tải phiếu mẫu do ứng dụng sinh ra (PNG), tô kín ô lựa chọn bằng phần mềm đồ hoạ
   hoặc bút dạ.
2. Nhập đáp án dưới dạng một chuỗi 10 ký tự, ví dụ `ABCDABCDAB`.
3. Tải ảnh phiếu đã tô lên. Ứng dụng kéo phẳng, đếm tỉ lệ pixel tô trong từng ô, so
   với đáp án và vẽ vòng xanh (đúng) / đỏ (sai) / cam (tô nhiều ô).

</details>

## Phạm vi và giới hạn

Các giới hạn dưới đây là lựa chọn thiết kế, không phải lỗi chưa sửa:

- **Không nhận dạng chữ viết tay.** Tesseract không được huấn luyện cho tác vụ này.
- **Không tách nhiều cột, không nhận dạng bảng biểu.**
- **Không chấm phiếu chụp điện thoại trong điều kiện thực tế.** Độ chính xác của phần
  OMR được kiểm chứng trên ảnh phiếu tô sạch; bước kéo phẳng vẫn dùng được với ảnh chụp.
- **Tờ giấy chạm mép ảnh thì không kéo phẳng được** — không đủ bốn góc để xác định.
  Nền trùng màu tờ giấy cũng gây thất bại vì không có cạnh để dò.
- **Không xử lý hàng loạt**, không đăng nhập, không lưu lịch sử ra đĩa.

## Kết quả đo

Đo bằng chỉ số CER (tỉ lệ ký tự sai) trên `images/image.png`:

| Kịch bản | Chuỗi nhận dạng | CER |
| --- | --- | --- |
| Ảnh gốc | `HÓA ĐƠN ĐIỆN TỬ` | 0.00% |
| Qua pipeline tiền xử lý | `HÓA ĐƠN ĐIỆN TỬ` | 0.00% |

Ảnh này là chữ in rõ nên Tesseract đọc đúng ngay cả khi không xử lý. Chỉ số chỉ có ý
nghĩa thống kê khi chạy trên bộ ảnh đa dạng hơn — xem
[`docs/02_OCR.md`](docs/02_OCR.md) mục 6.

## Cấu trúc thư mục

```
OCR/
├── app.py                # giao diện Streamlit
├── core_ops.py           # phép OpenCV dùng chung cho cả ba module
├── pre_processing.py     # tiền xử lý cho OCR (sẽ tách vào core_ops + pipelines/ocr.py)
├── ocr.py                # script đo CER phục vụ đánh giá
├── pipelines/
│   ├── scanner.py        # chuỗi bước kéo phẳng tài liệu
│   ├── ocr.py            # chuỗi bước làm sạch + gọi Tesseract
│   └── omr.py            # sinh phiếu + chấm điểm
├── docs/                 # tài liệu kỹ thuật
├── images/               # ảnh kiểm thử
├── requirements.txt
└── packages.txt          # thư viện hệ thống cho Streamlit Community Cloud
```

## Tài liệu

| Tệp | Nội dung |
| --- | --- |
| [`docs/00_TIEN_DO.md`](docs/00_TIEN_DO.md) | Tổng quan, phạm vi, kiến trúc, nhật ký quyết định, lộ trình |
| [`docs/01_SCANNER.md`](docs/01_SCANNER.md) | Dò khung, sắp thứ tự bốn đỉnh, biến đổi phối cảnh |
| [`docs/02_OCR.md`](docs/02_OCR.md) | Năm tiêu chí cho Tesseract, bảy bước xử lý, lỗi đã gặp, số đo CER |
| [`docs/03_OMR.md`](docs/03_OMR.md) | Hình học phiếu, vùng đếm, ngưỡng phân loại ô tô |

Mục lục đầy đủ kèm thứ tự đọc: [`docs/README.md`](docs/README.md).
