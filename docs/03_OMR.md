# 03 — Hệ thống Chấm thi Trắc nghiệm Thông minh (Smart OMR)

## 1. Tổng quan & Điểm sáng kỹ thuật

Module Smart OMR được nâng cấp từ bản MVP 10 câu thành một hệ thống chấm thi trắc nghiệm hoàn chỉnh (nhánh `feat/smart-omr`), chia thành 4 trụ cột rõ ràng phù hợp cho nhóm 4 người phát triển và báo cáo:

1. **Template Engine (`pipelines/omr_template.py`)**: Đa cấu hình mẫu phiếu chuẩn khổ A4 (`1240 × 1754` @ 150 DPI) gồm **10 / 20 / 40 / 50 câu**, tích hợp lưới tô **Số báo danh (SBD 6 số)**, **Mã đề (3 số)**, **4 mốc định vị Fiducial bất đối xứng**, và xuất **PDF chuẩn A4** sẵn sàng in.
2. **Robust CV & Grading Engine (`pipelines/omr.py` + `core_ops.py`)**:
   - Dò 4 mốc định vị Fiducial + **tự động xoay đúng chiều 0°/90°/180°/270°** dựa trên dấu mốc bất đối xứng ở góc trên-trái (TL) với độ tương phản cục bộ chống bóng đổ.
   - **Chuẩn hoá ánh sáng cục bộ (`normalize_illumination`)**: ước lượng trường sáng nền bằng hình thái học (`dilate` + `GaussianBlur` trên ảnh thu nhỏ 1/4) rồi chia `gray / background × 255` để triệt tiêu bóng đổ.
   - **Mặt nạ hình tròn + Phân loại tương đối**: trừ nền cục bộ từng hàng câu hỏi, tính **Điểm tin cậy (Confidence %)** và tự động gắn cờ `faint` (tô mờ), `multiple` (tô nhiều ô), `erased_smudge` (tẩy xóa chưa sạch).
   - **Quét phiếu đáp án gốc (Scan Master Key Sheet)** và **Chế độ so sánh A/B trực tiếp** (Baseline Otsu cũ vs Smart OMR mới).
3. **Batch Grading, Human-in-the-Loop & Analytics (`pipelines/omr_analytics.py` + `app.py`)**:
   - Chấm đơn lẻ / **Chụp trực tiếp bằng Camera (`st.camera_input`)** / Chấm hàng loạt đa Mã đề.
   - **Hàng đợi duyệt thông minh (Review Queue)**: cắt zoom cận cảnh đúng dòng câu hỏi bị cảnh báo để giảng viên xác nhận 1-click và tính lại điểm.
   - **Khớp Danh sách lớp (Roster Mapping)**: tự động điền Họ tên sinh viên theo SBD, báo danh sách vắng thi và SBD trùng lặp.
   - **Phân tích đề thi chuẩn Trắc nghiệm học (Psychometric Item Analysis)**: tính độ khó **p-value**, độ phân biệt **D-index** (nhóm 27% cao nhất − 27% thấp nhất; tự cảnh báo câu lỗi khi `D < 0`) và **Cảnh báo nghi vấn sao chép** dựa trên tỉ lệ trùng phương án làm sai (≥ 80%).
   - Xuất báo cáo **Excel nhiều sheet (`.xlsx`)**, **CSV (`.csv`)** và **ZIP ảnh đã chấm (`.zip`)**.
4. **Kiểm thử tự động & Benchmark Ablation Study (`tests/test_omr_suite.py` + `scripts/benchmark_omr.py`)**:
   - Bộ test tự động kiểm chứng đủ 4 mẫu phiếu, xoay 90°/180°/270°, bóng đổ, phối cảnh, bất thường, quét Master Key và toàn bộ Analytics.

---

## 2. Hình học phiếu chuẩn A4 (`omr_template.py`)

| Thành phần | Thông số | Ý nghĩa |
| --- | --- | --- |
| Khổ ảnh gốc (`SHEET_W × SHEET_H`) | `1240 × 1754` px | Tỉ lệ A4 ở 150 DPI, sắc nét khi xuất PDF in ấn |
| 4 mốc Fiducial | Hình vuông đen `44 × 44` px, tâm cách mép `70` px | Mỏ neo định vị phối cảnh chính xác ngay cả trên nền phức tạp |
| Kích thước nội khung sau warp (`WARP_W × WARP_H`) | `1100 × 1614` px | Quy đổi toạ độ tuyến tính `(x − 70, y − 70)` không méo tỉ lệ |
| Dấu mốc định hướng bất đối xứng | Chấm tròn đen `r = 11` tại `(128, 88)` | Phân biệt chiều đứng (0°) vs úp ngược (180°) |
| Lưới SBD & Mã đề | SBD: 6 cột × 10 số (`0–9`); Mã đề: 3 cột × 10 số | Tự động nhận diện thí sinh & khớp bộ đáp án theo Mã đề |
| Lưới câu hỏi | 10 câu (1 cột), 20 / 40 / 50 câu (2 cột) | Chia nhóm mỗi 5 câu tránh tô lệch hàng |

---

## 3. Kết quả Thực nghiệm & Ablation Study

Chạy lệnh tái lập thực nghiệm:

```powershell
python scripts/benchmark_omr.py --samples 6 --output-dir output/benchmark
```

Kết quả đo trực tiếp trên mẫu **20 câu (2 cột × 10)** (tổng 36 phiếu chia đều 6 kịch bản):

| Kịch bản kiểm thử | Baseline Otsu cũ (%) | Smart OMR mới (%) | Sheet Exact (%) | SBD Acc (%) | Tốc độ TB (ms/tờ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ảnh sạch chuẩn | 100.00% | **100.00%** | 100.00% | 100.00% | 723.2 |
| Xoay ngược 180° | 0.00% | **100.00%** | 100.00% | 100.00% | 351.8 |
| Xoay ngang 90° | 1.67% | **100.00%** | 100.00% | 100.00% | 338.5 |
| Bóng đổ mạnh (62%) | 50.00% | **100.00%** | 100.00% | 100.00% | 509.8 |
| Nghiêng phối cảnh + nhiễu | 100.00% | **100.00%** | 100.00% | 100.00% | 377.0 |
| Tô bút chì nhạt | 100.00% | **100.00%** | 100.00% | 100.00% | 162.2 |

Ảnh biểu đồ so sánh (`output/benchmark/ablation_chart.png`) và ảnh 6 tầng xử lý CV (`output/benchmark/pipeline_steps_shadow.png`) được tự động xuất sẵn để đưa trực tiếp vào slide báo cáo.

---

## 4. Tương thích ngược

Các hàm `make_sheet()` và `grade_sheet()` cho phiếu 10 câu cũ vẫn được giữ nguyên trong `pipelines/omr.py` để đảm bảo không phá vỡ `tests/test_smoke.py`. Hai module `pipelines/scanner.py` và `pipelines/ocr.py` vẫn được giữ nguyên trên ổ đĩa theo yêu cầu.
