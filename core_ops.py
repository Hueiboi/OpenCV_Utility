"""
core_ops.py - Các phép xử lý ảnh nguyên thuỷ dùng chung cho cả 3 module.

Chỉ chứa PHÉP (nhận ảnh, trả ảnh), không chứa CHUỖI PHÉP của pipeline nào, không
import Streamlit hay pytesseract.

Không gộp thành một hàm preprocess() chung vì ba module có đầu ra xung đột nhau:
Scanner cần cạnh, OCR cần ảnh nhị phân nền trắng chữ đen, OMR cần toạ độ tuyệt đối
trên phiếu đã chuẩn hoá (xoay hay đổi kích thước sẽ làm chấm sai).
"""

import cv2
import numpy as np


# ---------------------------------------------------------------- I/O
def bytes_to_image(data):
    """Bytes (từ Streamlit) -> ảnh BGR của OpenCV. Trả None nếu không giải mã được."""
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def image_to_png_bytes(img):
    """Ảnh -> bytes PNG để tải về. Dùng PNG vì JPEG làm nhoè nét ảnh nhị phân."""
    ok, buffer = cv2.imencode(".png", img)
    return buffer.tobytes() if ok else None


# ---------------------------------------------------------------- Ánh sáng
def to_gray(img):
    """Bỏ màu, chỉ giữ độ sáng."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def blur(gray, ksize=5):
    """Làm mờ Gauss để xoá chi tiết vụn trước khi dò cạnh. ksize phải lẻ."""
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def clahe(gray, clip_limit=2.0, tile=8):
    """Cân bằng sáng cục bộ: kéo sáng vùng bóng, dịu vùng cháy sáng."""
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(gray)


def median_denoise(gray, k=3):
    """Lọc trung vị: xoá hạt nhiễu mà không làm mờ nét chữ. k phải lẻ."""
    return cv2.medianBlur(gray, k)


def binarize_adaptive(gray, block=21, c=10):
    """Cắt 2 mức đen/trắng bằng ngưỡng thích nghi, chịu được ảnh sáng tối không đều.

    block: cỡ vùng tính ngưỡng, lẻ và lớn hơn nét chữ. c: giữ lại nét mảnh (dấu thanh).
    """
    h, w = gray.shape[:2]
    block = max(3, min(block, (min(h, w) // 2) * 2 - 1))   # kẹp để không crash ảnh nhỏ
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c
    )


def binarize_otsu_inv(gray):
    """Cắt 2 mức bằng ngưỡng Otsu và đảo màu: vùng đã tô thành trắng (255)."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def binarize_adaptive_inv(gray, block=31, c=12):
    """Phân ngưỡng thích nghi đảo màu: vùng tối/đã tô thành trắng (255), chịu bóng đổ."""
    h, w = gray.shape[:2]
    block = max(3, min(block, (min(h, w) // 2) * 2 - 1))
    if block % 2 == 0:
        block = max(3, block - 1)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c
    )


def normalize_illumination(gray, morph_size=45):
    """Chuẩn hoá ánh sáng cục bộ bằng phép chia nền ước lượng hình thái học.

    Triệt tiêu bóng đổ và vùng sáng không đều khi chụp ảnh bằng điện thoại:
    1. Thu nhỏ 1/4 để xử lý nhanh (< 3 ms), giãn nở (dilate) xoá hết nét mực/ô tô.
    2. Làm mờ Gauss mượt hoá trường sáng nền rồi phóng lại kích thước gốc.
    3. Chia ảnh gốc cho nền (gray / background * 255) -> nền giấy đồng nhất ~255.
    """
    h, w = gray.shape[:2]
    scale = 0.25 if min(h, w) >= 400 else 0.5
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    k = max(5, int(round(morph_size * scale)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.dilate(small, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (k, k), 0)

    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg, 1)
    return cv2.divide(gray, bg, scale=255)


def ensure_white_background(binary):
    """Đảm bảo nền trắng chữ đen; ảnh nền đen thì đảo lại. Đo bằng 4 góc ảnh."""
    h, w = binary.shape[:2]
    k = max(1, min(h, w) // 10)
    corner_mean = (binary[:k, :k].mean() + binary[:k, -k:].mean()
                   + binary[-k:, :k].mean() + binary[-k:, -k:].mean()) / 4
    return cv2.bitwise_not(binary) if corner_mean < 127 else binary


# ---------------------------------------------------------------- Hình học
def order_points(pts):
    """Sắp 4 đỉnh thành trên-trái, trên-phải, dưới-phải, dưới-trái.

    total = x + y: nhỏ nhất là trên-trái, lớn nhất là dưới-phải.
    diff  = y - x: nhỏ nhất là trên-phải, lớn nhất là dưới-trái.
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    total = pts.sum(axis=1)
    diff = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(total)], pts[np.argmin(diff)],
                     pts[np.argmax(total)], pts[np.argmax(diff)]], dtype="float32")


def find_document(img, min_area_ratio=0.2, canny=(75, 200), epsilon_ratio=0.02):
    """Tìm 4 góc tờ giấy, trả về đã sắp thứ tự hoặc None nếu không thấy.

    Duyệt contour theo diện tích giảm dần (tờ giấy luôn lớn nhất); nhận contour xấp
    xỉ ra đúng 4 đỉnh, lồi, chiếm >= 20% ảnh.
    """
    gray = to_gray(img)
    edges = cv2.Canny(blur(gray, 5), canny[0], canny[1])
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    min_area = gray.shape[0] * gray.shape[1] * min_area_ratio
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            break
        approx = cv2.approxPolyDP(contour, epsilon_ratio * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx)
    return None


def warp_document(img, pts, size=None):
    """Kéo 4 góc đã sắp thứ tự về hình chữ nhật bằng biến đổi phối cảnh.

    size=None: đo kích thước từ chính tờ giấy nên giữ đúng tỉ lệ. Truyền size cố
    định khi cần hệ toạ độ tuyệt đối (OMR: 1000x1414).
    """
    tl, tr, br, bl = np.asarray(pts, dtype="float32")
    if size is None:
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        size = (width, height)

    width, height = size
    destination = np.array([
        [0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]
    ], dtype="float32")
    matrix = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), destination)
    return cv2.warpPerspective(img, matrix, (width, height))
