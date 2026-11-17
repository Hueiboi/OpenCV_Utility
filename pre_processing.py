"""
pre_processing.py - Chuỗi 7 bước tiền xử lý ảnh cho Tesseract OCR.

Biến ảnh bất kỳ (chụp điện thoại, nền màu, hơi nghiêng, chữ nhỏ) thành ảnh đúng
chuẩn Tesseract: nền trắng - chữ đen, dòng thẳng, cỡ chữ vừa.

    to_gray -> clahe -> median_denoise -> binarize_adaptive -> ensure_white_background
    -> deskew -> resize_for_ocr

Năm bước đầu là phép chung nên nằm trong core_ops.py. Ba bước sau là đặc thù OCR:
OMR mà xoay hay đổi kích thước thì toạ độ 40 ô tròn bị dịch và chấm sai.
"""

import os
from pathlib import Path

import cv2

from core_ops import (
    binarize_adaptive,
    clahe,
    ensure_white_background,
    median_denoise,
    to_gray,
)

TARGET_CHAR_HEIGHT = 30   # cỡ chữ Tesseract đọc tốt nhất (~300 DPI), chữ nhỏ hơn ~10px bị coi là nhiễu
MIN_CHAR_HEIGHT = 18      # chỉ phóng khi chữ nhỏ hơn ngưỡng này, phóng ảnh đã rõ chỉ làm nhoè dấu


def deskew(binary_img, max_angle=5.0):
    """Xoay thẳng dòng chữ về 0 độ.

    Bọc khối chữ lớn nhất bằng minAreaRect để lấy góc nghiêng, rồi xoay ngược lại.
    Lệch dưới max_angle thì bỏ qua, vì xoay thừa chỉ làm mờ nét.
    """
    ink = cv2.bitwise_not(binary_img)          # chữ đen -> trắng để dò contour

    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary_img
    biggest = max(contours, key=cv2.contourArea)

    angle = cv2.minAreaRect(biggest)[-1]
    if angle > 45:      # OpenCV trả góc trong (-90, 0]; đưa về khoảng (-45, 45]
        angle -= 90
    elif angle < -45:
        angle += 90

    if abs(angle) <= max_angle:
        return binary_img

    h, w = binary_img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(binary_img, matrix, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    # Nội suy tạo ra mức xám trung gian nên phải cắt lại về đúng 2 màu.
    _, rotated = cv2.threshold(rotated, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return rotated


def estimate_char_height(binary_img):
    """Ước lượng chiều cao ký tự (px) từ khối chữ lớn nhất, trả None nếu không đo được."""
    ink = cv2.bitwise_not(binary_img)
    h, w = ink.shape[:2]

    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    _, _, cw, ch = cv2.boundingRect(biggest)

    # Cụm chiếm gần hết ảnh thì đó là khung/vết bẩn, không phải dòng chữ.
    if ch >= h * 0.9 or cw >= w * 0.98:
        return None

    return int(ch / 1.4)        # chiều cao dòng ~ 1.4 lần chiều cao ký tự (do chân chữ Q, y, g)


def resize_for_ocr(binary_img, target=TARGET_CHAR_HEIGHT):
    """Phóng to nếu chữ quá nhỏ, còn lại giữ nguyên (thu nhỏ chỉ làm đứt nét mảnh)."""
    char_h = estimate_char_height(binary_img)
    if not char_h or char_h >= MIN_CHAR_HEIGHT:
        return binary_img

    scale = min(target / char_h, 3.0)
    # INTER_NEAREST giữ nguyên đúng 2 giá trị 0/255 khi phóng ảnh nhị phân.
    return cv2.resize(binary_img, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_NEAREST)


def pipeline(image_path, save_steps_dir=None):
    """Chạy 7 bước, trả về (ảnh gốc, ảnh đã xử lý); (None, None) nếu không đọc được ảnh.

    save_steps_dir có giá trị thì lưu ảnh từng bước vào đó để đưa vào báo cáo.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[Loi] Khong doc duoc anh: {image_path}")
        return None, None

    # Giữ riêng biến từng bước để xuất ảnh trung gian, không ghi đè lên bước trước.
    gray = to_gray(img)
    lit = clahe(gray)
    denoised = median_denoise(lit)
    binary = ensure_white_background(binarize_adaptive(denoised))
    straightened = deskew(binary)
    final = resize_for_ocr(straightened)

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


# Tên gọi thân thiện hơn cho app.py dùng, tránh phải sửa logic giao diện.
pipeline_preprocessing = pipeline
