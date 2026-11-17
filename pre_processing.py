"""
pre_processing.py - Tiền xử lý ảnh cho Tesseract OCR.

MỤC ĐÍCH: biến ảnh bất kỳ (ảnh chụp điện thoại, nền màu, ảnh chụp nghiêng) thành
ảnh đúng chuẩn Tesseract đọc tốt nhất: nền trắng - chữ đen, dòng thẳng, cỡ chữ vừa.

CÁCH HOẠT ĐỘNG: 7 bước nối tiếp, mỗi bước sửa 1 tiêu chí trong docs/02_OCR.md:

    to_grayscale -> correct_lighting -> denoise -> threshold -> ensure_polarity
    -> deskew -> resize_for_ocr
"""

import os
from pathlib import Path

import cv2

# Cỡ chữ Tesseract đọc tốt nhất (tương đương scan 300 DPI). Chữ nhỏ hơn ~10px bị coi là hạt nhiễu và bị bỏ qua.
TARGET_CHAR_HEIGHT = 30
# Chỉ phóng khi chữ nhỏ hơn ngưỡng này.
# Ảnh chữ đã đủ to thì giữ nguyên -> phóng thêm -> nét dấu tiếng Việt bị nhoè.
MIN_CHAR_HEIGHT = 18
# Dòng chữ nghiêng dưới ngưỡng này coi như đã thẳng, không xoay (xoay thừa làm mờ nét).


def to_grayscale(img):
    """Tiêu chí 1: bỏ màu. Tesseract chỉ quan tâm sáng/tối, màu chỉ gây nhiễu."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def correct_lighting(gray_img):
    """Tiêu chí 2: cân bằng độ sáng cục bộ bằng CLAHE.

    Chia ảnh thành lưới 8x8, cân bằng độ sáng từng ô riêng. Ô nào bị bóng tay che thì
    được kéo sáng, ô nào lóa thì được dịu lại -> cả trang đều sáng như nhau."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_img)


def denoise(gray_img):
    """Tiêu chí 3: medianBlur lọc nhiễu mà không làm mờ chữ.

    medianBlur thay thay thế với phần trung vị: một hạt nhiễu đen lạc lõi giữa vùng
    sáng bị loại bỏ hẳn, trong khi blur thông thường sẽ làm nhoè cả nét chữ."""
    return cv2.medianBlur(gray_img, 3)


def threshold(gray_img, block_size=21, c=10):
    """Tiêu chí 1: cắt phẳng ảnh xám thành đúng 2 màu.

    threshold() toàn cục chỉ dùng 1 ngưỡng cho cả ảnh, nên vỡ nếu ảnh sáng tối không
    đều. adaptiveThreshold tính ngưỡng RIÊNG quanh từng vùng nhỏ -> vẫn cắt đúng.

    block_size: cỡ vùng lấy để tính ngưỡng, phải lớn hơn nét chữ và là số lẻ.
    c: đẩy ngưỡng lên, giúp chữ mảnh (dấu tiếng Việt) không bị mất.
    """
    _, w = gray_img.shape[:2]
    block_size = max(3, min(block_size, (min(gray_img.shape[0], w) // 2) * 2 - 1))
    return cv2.adaptiveThreshold(
        gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, c
    )


def ensure_polarity(binary_img):
    """Tiêu chí 1: bảo đảm đúng chiều màu Tesseract cần (nền trắng 255, chữ đen 0).

    Nếu ảnh bị đảo thành nền đen, Tesseract coi các vệt sáng là ký tự và sinh ra
    hàng loạt chữ rác. Thay vì mặc định đảo, ta đo thật: lấy trung bình 4 góc ảnh
    (gần như luôn là nền), nếu góc tối hơn giữa ảnh tức nền đang bị đảo -> đảo lại."""
    h, w = binary_img.shape[:2]
    k = max(1, min(h, w) // 10)      # lấy mẫu nhỏ ở 4 góc ảnh
    corner_mean = (binary_img[:k, :k].mean() + binary_img[:k, -k:].mean()
                   + binary_img[-k:, :k].mean() + binary_img[-k:, -k:].mean()) / 4
    if corner_mean < 127:            # góc tối => nền đen => đảo lại
        return cv2.bitwise_not(binary_img)
    return binary_img


def deskew(binary_img, max_angle=5.0):
    """Tiêu chí 4: xoay thẳng dòng chữ về 0 độ.

    Cách làm: tìm khối chữ lớn nhất (contour diện tích max), bọc nó bằng hộp
    minAreaRect - hộp bao nhỏ nhất xoay được quanh khối đó, cho ra đúng góc nghiêng.
    Rồi xoay ngược lại góc đó bằng warpAffine."""
    ink = cv2.bitwise_not(binary_img)          # chữ đen -> thành vùng trắng cho dễ tìm

    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary_img                       # ảnh trống
    biggest = max(contours, key=cv2.contourArea)  # khối chữ chính

    angle = cv2.minAreaRect(biggest)[-1]
    if angle > 45:      # OpenCV trả góc trong (-90, 0]; đưa về khoảng (-45, 45]
        angle -= 90
    elif angle < -45:
        angle += 90

    if abs(angle) <= max_angle:
        return binary_img                       # vốn đã thẳng, khỏi xoay

    h, w = binary_img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(binary_img, matrix, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    # Xoay bằng nội suy tạo ra mức xám trung gian, cắt lại về đúng 2 màu.
    _, rotated = cv2.threshold(rotated, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return rotated


def estimate_char_height(binary_img):
    """Ước lượng chiều cao ký tự (px) từ khối chữ lớn nhất trong ảnh.

    Khối chữ lớn nhất (contour diện tích max) là một dòng chữ hoặc một cụm chữ, nên
    chiều cao của nó chính là chiều cao một dòng. Chiều cao dòng gấp khoảng 1.4 lần
    chiều cao ký tự (vì chữ có chân xuống như chữ Q, y, g), nên chia 1.4 để ra cỡ chữ."""
    ink = cv2.bitwise_not(binary_img)
    h, w = ink.shape[:2]

    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    _, _, cw, ch = cv2.boundingRect(biggest)

    # Cụm chiếm gần hết chiều cao ảnh thì nhiều khả năng đó là khung ảnh / vết bẩn,
    # không phải dòng chữ -> không đo được, trả None để bỏ qua bước resize.
    if ch >= h * 0.9 or cw >= w * 0.98:
        return None

    return int(ch / 1.4)


def resize_for_ocr(binary_img, target=TARGET_CHAR_HEIGHT):
    """Tiêu chí 5: phóng to nếu chữ quá nhỏ.

    Chữ quá nhỏ thì Tesseract coi là nhiễu và bỏ qua - đó là lỗi phổ biến nhất nên phóng
    to chữa được. Còn lại thì giữ nguyên: thu nhỏ chẳng chữa được lỗi nào mà chỉ làm
    nét mỏng (chữ i, l, dấu) bị đứt thành vụn."""
    char_h = estimate_char_height(binary_img)
    if not char_h or char_h >= MIN_CHAR_HEIGHT:
        return binary_img

    scale = min(target / char_h, 3.0)
    # INTER_NEAREST giữ nguyên đúng 2 giá trị 0/255 khi phóng ảnh nhị phân.
    return cv2.resize(binary_img, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_NEAREST)


def pipeline(image_path, save_steps_dir=None):
    """Chạy 7 bước trên và trả về (ảnh gốc, ảnh đã xử lý).

    Nếu save_steps_dir có giá trị, lưu ảnh của TỪNG bước ra thư mục đó để đưa vào
    báo cáo. Trả về (None, None) nếu không đọc được ảnh."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[Loi] Khong doc duoc anh: {image_path}")
        return None, None

    # 7 bước nối tiếp. Giữ riêng biến cho từng bước để xuất ảnh trung gian ra báo cáo,
    # tránh ghi đè rồi mất ảnh của bước trước.
    gray = to_grayscale(img)                     # bước 1: bỏ màu
    lit = correct_lighting(gray)                  # bước 2: cân bằng sáng
    denoised = denoise(lit)                       # bước 3: khử nhiễu
    binary = ensure_polarity(threshold(denoised))  # bước 4-5: nhị phân + đúng chiều màu
    straightened = deskew(binary)                 # bước 6: xoay thẳng
    final = resize_for_ocr(straightened)          # bước 7: chỉnh cỡ chữ

    # Lưu ảnh từng bước để dán vào báo cáo (giải thích "pipeline biến ảnh thành gì")
    if save_steps_dir:
        os.makedirs(save_steps_dir, exist_ok=True)
        stem = Path(str(image_path)).stem
        for name, step_img in [
            ("1_original", img),
            ("2_grayscale_lit_denoised", denoised),
            ("3_binary", binary),
            ("4_deskew", straightened),
            ("5_resized", final),
        ]:
            cv2.imwrite(str(Path(save_steps_dir) / f"{stem}_{name}.png"), step_img)

    return img, final


# Tên gọi thân thiện hơn cho file app.py (giao diện web) dùng, tránh phải sửa logic.
pipeline_preprocessing = pipeline