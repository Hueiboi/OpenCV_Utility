"""
ocr.py - Đọc chữ từ ảnh bằng Tesseract, kèm đo độ chính xác (CER).

Cách chạy:
    1. Mở file này, sửa 3 biến trong phần CẤU HÌNH bên dưới cho đúng máy của bạn.
    2. Chạy:  python ocr.py

Chương trình sẽ:
    - In ra kết quả đọc được từ ảnh gốc và từ ảnh đã qua pipeline OpenCV.
    - Tính CER của cả hai, in ra bảng so sánh.
    - Xuất ảnh từng bước xử lý vào thư mục output/ để bạn dán vào báo cáo.
"""

import os
import sys

# ---------------------------------------------------------------------------
# BUG 1 (phải sửa TRƯỚC khi import thư viện khác)
# ---------------------------------------------------------------------------
# Console Windows mặc định dùng bảng mã cp1252, không in được chữ có dấu.
# Vì thế dòng này phải nằm trước mọi lệnh khác.
if hasattr(sys.stdout, "reconfigure"):      # an toàn nếu stdout bị chuyển hướng
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import pytesseract
from jiwer import cer
from pre_processing import pipeline


# ===========================================================================
# CẤU HÌNH
# ===========================================================================
INPUT_PATH = "images/image.png"     # ảnh cần đọc
GROUND_TRUTH = "Hóa Đơn Điện Tử"    # nội dung đúng của ảnh (để tính CER), bỏ "" nếu chưa biết
OUTPUT_DIR = "output"               # nơi lưu ảnh từng bước

# Đường dẫn tới tesseract.exe. Nếu Tesseract đã cài và có trong PATH thì để "" là
# được, pytesseract sẽ tự tìm. Các đường dẫn thường gặp trên Windows:
#   r"C:\Program Files\Tesseract-OCR\tesseract.exe"
#   r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
TESSERACT_CMD = r"D:\Workspace\Study\2026-2027\(2)\NMXLA\Tesseract-OCR\tesseract.exe"


# ===========================================================================
# CẤU HÌNH TESSERACT
# ===========================================================================
# oem 3: dùng engine LSTM (mới nhất, chính xác nhất).
# psm 11: coi ảnh là "chữ rời rạc", tìm chữ tự do. Hợp với chữ viết tay và ảnh không
#         bố trí thành khối. (psm 6 giả định ảnh là khối văn bản ngay ngắn -> ép
#         Tesseract đoán chữ theo hàng lối cố định, sinh ra chuỗi ký tự vô nghĩa.)
# -l vie: dùng gói ngôn ngữ tiếng Việt.
# --dpi 300: khai báo mật độ chữ, giúp Tesseract ước lượng cỡ chữ khi ảnh không có
#            thông tin DPI.
TESSERACT_CONFIG = "--oem 3 --psm 11 -l vie --dpi 300"


def setup_tesseract():
    """Chỉ đường dẫn đến tesseract.exe"""
    if TESSERACT_CMD and os.path.exists(TESSERACT_CMD):
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
        return True
    # Không có đường dẫn -> để pytesseract tự gọi lệnh "tesseract" trong PATH
    return False


def normalize(text):
    """Chuẩn hoá chuỗi trước khi tính CER.

    CER đếm sai lệch TỪNG KÝ TỰ giữa hai chuỗi. Nếu không chuẩn hoá, CER sẽ bị sai lệch vì:
    - Tesseract đọc chữ hoa/thường khác nhau, nhưng CER coi là khác nhau    
    - Khoảng trắng thừa trong chuỗi cũng làm tăng sai lệch.

    Vì vậy: đưa cả hai về cùng dạng (không phân biệt hoa/thường, bỏ khoảng trắng
    thừa) rồi mới so. Dấu tiếng Việt thì GIỮ NGUYÊN vì đó là nội dung thật."""
    return " ".join(text.upper().split())


def read_text(image):
    """Chạy Tesseract trên một ảnh (numpy array) và trả về chuỗi text."""
    return pytesseract.image_to_string(image, config=TESSERACT_CONFIG)


def export_ablation_matrix(image_path, ground_truth, save_steps_dir=None):
    """Bảng so sánh 2 kịch bản: ảnh gốc vs ảnh đã qua pipeline OpenCV."""
    raw_img, processed_img = pipeline(image_path, save_steps_dir=save_steps_dir)
    if raw_img is None:
        return None, None

    text_raw = read_text(raw_img)
    text_proc = read_text(processed_img)

    print("\n" + "=" * 64)
    print("KET QUA DOC TEXT")
    print("=" * 64)
    print("  [A] Anh goc      :", normalize(text_raw) or "(khong doc duoc)")
    print("  [B] Anh da xu ly :", normalize(text_proc) or "(khong doc duoc)")

    # Không có ground truth thì không tính được CER, dừng lại ở phần đọc text.
    if not ground_truth:
        print("\n  (Chua khai bao GROUND_TRUTH nen khong tinh duoc CER)")
        return raw_img, processed_img

    # Chuẩn hoá cả hai vế trước khi so, nếu không CER sẽ sai (xem giải thích normalize).
    gt = normalize(ground_truth)
    cer_raw = cer(gt, normalize(text_raw)) * 100
    cer_proc = cer(gt, normalize(text_proc)) * 100

    print("\n" + "=" * 64)
    print(f"BANG SO SANH CER   (ground truth: {gt})")
    print("=" * 64)
    print(f"{'Kich ban':<26}{'Chuoi doc duoc':<28}{'CER':>8}")
    print("-" * 64)
    print(f"{'A - Anh goc':<26}{normalize(text_raw):<28}{cer_raw:>7.2f}%")
    print(f"{'B - Da qua pipeline':<26}{normalize(text_proc):<28}{cer_proc:>7.2f}%")
    print("-" * 64)

    if cer_proc < cer_raw:
        print(f"  => Pipeline GIUP IMANH: CER giam {cer_raw - cer_proc:.2f} điểm")
    elif cer_proc == cer_raw:
        print("  => Hai kich ban ngang nhau")
    else:
        print(f"  => Pipeline LAM TE HON: CER tang {cer_proc - cer_raw:.2f} điểm")
    print("=" * 64)

    return raw_img, processed_img


def main():
    setup_tesseract()

    # Gọi 1 lần, nhận luôn cả kết quả OCR lẫn ảnh từng bước (tránh chạy pipeline 2 lần)
    export_ablation_matrix(INPUT_PATH, GROUND_TRUTH, save_steps_dir=OUTPUT_DIR)
    print(f"\nDa xuat anh tung buoc vao: {OUTPUT_DIR}/")

    # KHÔNG dùng cv2.waitKey(0) ở đây. waitKey(0) = chờ vô hạn cho tới khi có
    # người bấm phím, tức là script sẽ TREO MÃI và không bao giờ chạy xong.
    # Muốn xem ảnh thì mở file trong output/ bằng trình xem ảnh.
    print("\nXem cac anh trung gian trong thu muc:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
