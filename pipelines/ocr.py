"""
pipelines/ocr.py - Chuỗi 7 bước tiền xử lý ảnh và đọc chữ bằng Tesseract OCR.

Biến ảnh bất kỳ (chụp điện thoại, nền màu, hơi nghiêng, chữ nhỏ) thành ảnh đúng
chuẩn Tesseract: nền trắng - chữ đen, dòng thẳng, cỡ chữ vừa:

    to_gray -> clahe -> median_denoise -> binarize_adaptive -> ensure_white_background
    -> deskew -> resize_for_ocr

Năm bước đầu dùng các phép xử lý chung trong core_ops.py. Ba bước sau đặc thù cho OCR
(OMR không dùng vì xoay hay đổi kích thước sẽ làm lệch toạ độ ô tròn).
"""

import cv2
import pytesseract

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


def preprocess_with_steps(img):
    """Chạy chuỗi 7 bước tiền xử lý trên ảnh BGR và trả về ảnh từng bước.

    Args:
        img: Ảnh đầu vào dạng numpy.ndarray (hệ màu BGR).

    Returns:
        Dict gồm các khóa: "original", "denoised", "binary", "deskewed", "final".
    """
    if img is None:
        raise ValueError("Ảnh đầu vào không hợp lệ (None).")

    # Giữ riêng biến từng bước để giao diện có thể hiển thị các bước trung gian.
    gray = to_gray(img)
    lit = clahe(gray)
    denoised = median_denoise(lit)
    binary = ensure_white_background(binarize_adaptive(denoised))
    straightened = deskew(binary)
    final = resize_for_ocr(straightened)

    return {
        "original": img,
        "denoised": denoised,
        "binary": binary,
        "deskewed": straightened,
        "final": final,
    }


def preprocess(img):
    """Chạy chuỗi 7 bước tiền xử lý trên ảnh BGR và trả về ảnh cuối sẵn sàng cho OCR.

    Args:
        img: Ảnh đầu vào dạng numpy.ndarray (hệ màu BGR).

    Returns:
        Ảnh nhị phân nền trắng chữ đen dạng numpy.ndarray.
    """
    return preprocess_with_steps(img)["final"]


def read_text(binary_img, lang="vie", psm=11):
    """Chạy Tesseract OCR trên ảnh (numpy.ndarray) và trả về chuỗi văn bản đọc được.

    Args:
        binary_img: Ảnh đầu vào dạng numpy.ndarray (thường là ảnh nhị phân sau tiền xử lý).
        lang: Mã ngôn ngữ Tesseract (mặc định "vie").
        psm: Chế độ phân đoạn trang của Tesseract (mặc định 11 - chữ rời rạc).

    Returns:
        Chuỗi văn bản trích xuất được từ ảnh.
    """
    config = f"--oem 3 --psm {psm} -l {lang} --dpi 300"
    return pytesseract.image_to_string(binary_img, config=config)
