# 02 — Tiền xử lý và nhận dạng văn bản (OCR)

> Tệp này hợp nhất toàn bộ ghi chú phân tích của quá trình phát triển module OCR.

## 1. Mục đích

Chuyển một ảnh bất kỳ (chụp bằng điện thoại, nền màu, hơi nghiêng, chữ nhỏ) thành
ảnh có đặc tính phù hợp nhất với Tesseract, sau đó trích xuất văn bản.

## 2. Năm tiêu chí của ảnh đầu vào

| # | Tiêu chí | Trạng thái đạt | Phép OpenCV |
| --- | --- | --- | --- |
| 1 | Tương phản tuyệt đối | Ảnh nhị phân: nền 255, chữ 0 | `cvtColor` + `adaptiveThreshold` |
| 2 | Độ sáng đồng đều | Không có vùng tối hoặc cháy sáng cục bộ | `createCLAHE` |
| 3 | Ít nhiễu | Không có hạt li ti hoặc đường kẻ lạ | `medianBlur`, có thể thêm `morphologyEx` |
| 4 | Thẳng hàng | Dòng chữ song song mép ảnh, lệch dưới 5° | `minAreaRect` + `warpAffine` |
| 5 | Cỡ chữ phù hợp | Chiều cao ký tự 20–40 px, tương đương 300 DPI | `resize` |

Bảng đối chiếu triệu chứng và phép xử lý:

| Triệu chứng trên ảnh | Tiêu chí cần đạt | Phép xử lý |
| --- | --- | --- |
| Nền màu vàng hoặc xanh | Ảnh hai mức đen/trắng | `cvtColor` + `adaptiveThreshold` |
| Bóng tay che một phần trang | Độ sáng đồng đều | `createCLAHE` |
| Nhiễu hạt | Bề mặt sạch | `medianBlur` |
| Nét chữ dính nhau | Nét tách rời | `morphologyEx` (erode) |
| Tờ giấy bị nghiêng | Dòng chữ nằm ngang | `warpAffine` |
| Chữ quá nhỏ | Chiều cao ≥ 18 px | `resize` |

## 3. Chuỗi xử lý bảy bước

```
to_grayscale → correct_lighting → denoise → threshold
→ ensure_polarity → deskew → resize_for_ocr
```

| Bước | Hàm | Tham số | Ghi chú |
| --- | --- | --- | --- |
| 1 | `to_grayscale` | — | Loại bỏ kênh màu |
| 2 | `correct_lighting` | CLAHE `clipLimit=2.0`, `tileGridSize=(8, 8)` | Tăng sáng vùng tối, giảm cháy sáng |
| 3 | `denoise` | `medianBlur(3)` | Lọc trung vị loại hẳn điểm nhiễu mà không làm mờ nét |
| 4 | `threshold` | adaptive Gaussian, `blockSize=21`, `C=10` | `blockSize` phải lẻ và lớn hơn bề rộng nét chữ; `C` bảo toàn dấu thanh mảnh |
| 5 | `ensure_polarity` | đo trung bình bốn góc ảnh | Góc tối nghĩa là nền đen, khi đó áp dụng `bitwise_not` |
| 6 | `deskew` | `minAreaRect`, ngưỡng 5° | Xoay thẳng, sau đó phân ngưỡng lại để trả về ảnh hai mức |
| 7 | `resize_for_ocr` | `MIN_CHAR_HEIGHT=18`, `TARGET=30` | Chỉ phóng to lên `TARGET=30` khi chiều cao ký tự `< 18 px`; ảnh `≥ 18 px` giữ nguyên |

> **Vị trí mã nguồn:** năm bước đầu dùng phép chung nên đã chuyển về `core_ops`;
> `deskew`, `estimate_char_height` và `resize_for_ocr` đặc thù cho OCR nên vẫn nằm
> trong `pre_processing.py`, sẽ sang `pipelines/ocr.py` khi tạo thư mục này. Bảng
> ánh xạ đầy đủ ở [`00_TIEN_DO.md`](00_TIEN_DO.md) mục 3.5. Logic không thay đổi,
> nên các số đo dưới đây giữ nguyên giá trị.

## 4. Ba lỗi đã gặp và cách khắc phục

| Lỗi | Hiện tượng | Nguyên nhân | Khắc phục |
| --- | --- | --- | --- |
| Mã hoá console | `UnicodeEncodeError` | Console Windows dùng cp1252, không biểu diễn được dấu tiếng Việt | `sys.stdout.reconfigure(encoding="utf-8")`, đặt trước mọi lệnh import |
| Tiến trình không kết thúc | Chạy xong nhưng không thoát | `cv2.waitKey(0)` chờ vô hạn | Loại bỏ; quan sát ảnh qua tệp trong `output/` |
| CER sai 53.33% | Đọc đúng hoàn toàn nhưng chỉ số vẫn 53% | So sánh `HOÁ ĐƠN` với `Hóa Đơn`, khác biệt hoa/thường | Chuẩn hoá cả hai vế bằng `normalize()` trước khi tính |

> Chỉ số 53.33% là sai số của phép so sánh, không phải lỗi của Tesseract. Khi
> trích dẫn kết quả cần nêu rõ điều này để tránh hiểu nhầm rằng pipeline làm hỏng ảnh.

## 5. Hai phương án đã thử và loại bỏ

### 5.1 Projection Profile cho bước deskew

- **Nguyên lý:** quét góc trong khoảng −10° đến +10°, xoay thử ảnh và tính tổng bình
  phương số pixel chữ trên mỗi hàng; góc cho tổng lớn nhất ứng với dòng chữ thẳng
  nhất.
- **Độ chính xác:** sai số 0.2°, cao hơn `minAreaRect`.
- **Lý do loại bỏ:** khoảng 70 dòng mã nguồn và chi phí giải thích cao, trong khi
  mức cải thiện không tương xứng với phạm vi đồ án.
- **Phương án thay thế:** `minAreaRect` trên contour lớn nhất, khoảng 15 dòng.

Đánh đổi được chấp nhận. Kết quả đo trên `image.png` xoay nhân tạo:

| Góc xoay | Văn bản nhận dạng được |
| --- | --- |
| 0° | `Hóa Đơn Điện Tử` (chính xác) |
| +4° | `THốa Đơn Điện lử` |
| +8° | `Hóa Đơn Điện 1u.` (trước khi có deskew: không nhận dạng được) |
| −8° | `rioa Đơn Điện Tú”` |

Bước deskew có tác dụng thực tế: ảnh nghiêng 8° từ chỗ không đọc được trở thành đọc
được phần lớn nội dung. Tuy nhiên kết quả không hoàn hảo và không đối xứng.

### 5.2 Ép mọi ảnh về cỡ chữ 30 px

- **Đã thử:** phóng ảnh để chiều cao ký tự luôn bằng 30 px.
- **Lý do loại bỏ:** ảnh vốn rõ ở 40 px bị phóng thêm làm nhoè nét dấu tiếng Việt;
  Tesseract đọc `Tử` thành `Tủ`. Phép biến đổi này làm giảm độ chính xác.
- **Phương án hiện tại:** chỉ phóng khi chiều cao ký tự dưới 18 px.
- Phương án đo chiều cao bằng cách dilate theo phương ngang để gộp chữ thành dòng
  cũng đã thử và loại bỏ: sai số 3–4 lần (chữ cao 40 px được đo thành 10 px) do bộ
  lọc loại mất dòng chữ. Phép đo hiện tại dùng contour lớn nhất, cùng dữ liệu với
  bước deskew.

## 6. Kết quả đo hiện tại

```
Kịch bản              Chuỗi nhận dạng       CER
A - Ảnh gốc           HÓA ĐƠN ĐIỆN TỬ       0.00%
B - Qua pipeline      HÓA ĐƠN ĐIỆN TỬ       0.00%
```

Cần diễn giải kết quả này một cách thận trọng: 0.00% ở cả hai kịch bản không chứng
minh pipeline không có tác dụng, cũng không chứng minh pipeline hoàn hảo.
`images/image.png` là ảnh chữ in rõ, nền vàng nhưng nét đều, nên Tesseract nhận
dạng đúng ngay cả khi không qua xử lý. Để chỉ số có ý nghĩa thống kê cần bộ ảnh đa
dạng hơn, xem mục 8.

## 7. Phân tích lỗi trên ảnh chữ viết tay (CER = 2901%)

1. **Sai cực tính.** Sau khi xoá đường kẻ, ảnh trở thành nền đen chữ trắng.
   Tesseract được thiết kế cho nền trắng chữ đen, nên coi các vệt sáng là ký tự và
   sinh ra chuỗi rác.
2. **Kernel xoá đường kẻ quá nhỏ.** Kernel `(30, 1)` không tương ứng với độ phân
   giải ảnh điện thoại: phép lọc xoá cả nét ngang của `T`, `E`, `A` và dấu tiếng
   Việt, làm ký tự đứt thành các mảnh vụn.
3. **Chế độ phân đoạn không phù hợp.** `--psm 6` giả định một khối văn bản in ngay
   ngắn, nên buộc Tesseract sinh ký tự để lấp đầy khối khi gặp chữ viết tay.

**Kết luận:** luôn áp dụng `bitwise_not` để bảo đảm nền trắng chữ đen; với văn bản
rời rạc dùng `--psm 11` thay cho `--psm 6`.

## 8. Giới hạn đã biết

- Không nhận dạng được chữ viết tay; Tesseract không được huấn luyện cho tác vụ này.
- Ảnh nghiêng theo chiều âm (−8°) vẫn sai dấu thanh.
- Chưa có bước xoá đường kẻ ô ly hoặc đường kẻ bảng biểu.
- Chỉ tính được CER khi biết trước nội dung ảnh.

## 9. Hướng phát triển

1. Thu thập 5–10 ảnh kiểm thử có ground truth, đa dạng về điều kiện: chữ in, chữ
   viết tay, ảnh nghiêng, nền màu, có bóng đổ. Đây là việc cải thiện độ tin cậy của
   kết quả nhiều nhất và không đòi hỏi thay đổi mã nguồn.
2. Chạy `export_ablation_matrix()` cho từng ảnh và lập bảng CER trung bình.
3. Đưa ảnh từng bước trong `output/` vào báo cáo, mỗi bước nêu rõ tiêu chí được cải thiện.
4. So sánh `--psm 6` với `--psm 11` trên ảnh chữ viết tay để kiểm chứng kết luận ở mục 7.
