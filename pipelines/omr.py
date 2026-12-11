"""
pipelines/omr.py - Sinh phiếu trắc nghiệm 10 câu và chấm điểm tự động.

Tham khảo thiết kế: docs/03_OMR.md
Các hàm dùng chung có sẵn trong core_ops.py:
- core_ops.find_document(img)
- core_ops.warp_document(img, pts, size=(FRAME_W, FRAME_H))
- core_ops.to_gray(img)
- core_ops.binarize_otsu_inv(gray)
"""

import cv2
import numpy as np

import core_ops

# ---------------------------------------------------------------- Hằng số hình học
# Phải dùng chung giữa make_sheet() và grade_sheet() để tránh lệch toạ độ.
SHEET_W, SHEET_H = 1000, 1414
MARGIN = 45
FRAME_W, FRAME_H = SHEET_W - 2 * MARGIN, SHEET_H - 2 * MARGIN  # 910 x 1324
FRAME_THICK = 5

ROW_Y0 = 190
ROW_DY = 100
BUBBLE_R = 16
COL_X = [470, 600, 730, 860]
ROI_HALF = int(round(BUBBLE_R * 0.6))  # 10 px -> vùng đếm 20 x 20 nằm gọn trong ô tròn

OPTIONS = ["A", "B", "C", "D"]


def make_sheet():
    """Sinh ảnh phiếu trắc nghiệm mẫu 10 câu x 4 lựa chọn (nền trắng, khung đen)."""
    sheet = np.full((SHEET_H, SHEET_W, 3), 255, dtype=np.uint8)

    # Khung đen làm mỏ neo để find_document() dò 4 góc
    cv2.rectangle(
        sheet,
        (MARGIN, MARGIN),
        (SHEET_W - MARGIN, SHEET_H - MARGIN),
        (0, 0, 0),
        FRAME_THICK,
    )

    # Tiêu đề phiếu (dùng tiếng Việt không dấu vì cv2.putText không hỗ trợ font Unicode)
    cv2.putText(
        sheet,
        "PHIEU TRAC NGHIEM (10 CAU)",
        (120, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    # Vẽ 10 hàng câu hỏi, mỗi hàng 4 ô A, B, C, D
    for i in range(10):
        y = ROW_Y0 + i * ROW_DY
        cv2.putText(
            sheet,
            f"Cau {i + 1}",
            (120, y + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        for opt, x in zip(OPTIONS, COL_X):
            cv2.circle(sheet, (x, y), BUBBLE_R, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(
                sheet,
                opt,
                (x - 7, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (100, 100, 100),
                1,
                cv2.LINE_AA,
            )

    return sheet


def grade_sheet(img, key, low_thresh=0.20, high_thresh=0.50, debug=False):
    """Chấm điểm ảnh phiếu trắc nghiệm dựa trên chuỗi đáp án 10 ký tự.

    Args:
        img: Ảnh phiếu đã tô dạng numpy.ndarray (BGR).
        key: Chuỗi 10 đáp án đúng, ví dụ "ABCDABCDAB".
        low_thresh: Ngưỡng dưới để phân biệt ô trống vs có tô.
        high_thresh: Ngưỡng trên để phân biệt tô mờ vs tô kín.
        debug: Nếu True, vẽ thêm khung vuông ROI lên ảnh kết quả.

    Returns:
        Dict chứa kết quả chấm:
        - found (bool): Có tìm thấy khung phiếu hay không.
        - score (int): Số câu đúng (0..10).
        - total (int): Tổng số câu (10).
        - details (list[dict]): Chi tiết từng câu (câu, chọn, đúng, trạng thái, ratios).
        - annotated (np.ndarray): Ảnh đã khoanh vòng kết quả (hoặc ảnh gốc nếu found=False).
    """
    key = key.strip().upper()
    if len(key) != 10:
        raise ValueError("Chuỗi đáp án phải có đúng 10 ký tự (ví dụ: ABCDABCDAB).")

    # Bước 1: Dò 4 góc khung đen bằng core_ops.find_document(img).
    # TODO: pts = ...
    pts = core_ops.find_document(img)
    if pts is None:
        return {"found": False, "score": 0, "total": 10, "details": [], "annotated": img}

    # Bước 2: Kéo phẳng về đúng kích thước NỘI KHUNG (FRAME_W, FRAME_H) bằng core_ops.warp_document().
    # Lưu ý: KHÔNG warp về (SHEET_W, SHEET_H) vì find_document bắt khung đen bên trong lề!
    warped = core_ops.warp_document(img, pts, size=(FRAME_W, FRAME_H))

    # Bước 3: Chuyển warped sang ảnh xám rồi nhị phân đảo (ô tô thành trắng = 255)
    # bằng core_ops.to_gray() và core_ops.binarize_otsu_inv().
    # TODO: binary = ...
    binary = core_ops.binarize_otsu_inv(core_ops.to_gray(warped))

    annotated = warped.copy()
    score = 0
    details = []

    # Bước 4: Duyệt từng câu i từ 0 đến 9
    for i in range(10):
        # Tính tung độ tâm hàng i TRONG HỆ TOẠ ĐỘ NỘI KHUNG (nhớ trừ MARGIN!)
        y_frame = (ROW_Y0 + i * ROW_DY) - MARGIN

        ratios = []
        for x in COL_X:
            # Tính hoành độ tâm ô TRONG HỆ TOẠ ĐỘ NỘI KHUNG (nhớ trừ MARGIN!)
            x_frame = x - MARGIN

            # Bước 5: Cắt vùng đếm ROI từ ảnh nhị phân `binary` quanh (x_frame, y_frame).
            # Nhắc nhở NumPy slicing: hàng (y) viết trước, cột (x) viết sau!
            roi = binary[y_frame - ROI_HALF : y_frame + ROI_HALF, x_frame - ROI_HALF : x_frame + ROI_HALF]

            # Tính tỉ lệ pixel trắng: cv2.countNonZero(roi) / roi.size
            fill_ratio = cv2.countNonZero(roi) / roi.size
            ratios.append(round(fill_ratio, 2))

            if debug:
                cv2.rectangle(
                    annotated,
                    (x_frame - ROI_HALF, y_frame - ROI_HALF),
                    (x_frame + ROI_HALF, y_frame + ROI_HALF),
                    (255, 180, 0),
                    1,
                )

        # Bước 6: Phân loại câu i dựa vào `ratios` và `low_thresh` / `high_thresh`
        marked = [idx for idx, r in enumerate(ratios) if r >= low_thresh]
        correct_opt = key[i]
        correct_idx = OPTIONS.index(correct_opt)

        if len(marked) == 0:
            status = "blank"
            chosen_opt = "-"
        elif len(marked) >= 2:
            status = "multiple"
            chosen_opt = "".join(OPTIONS[idx] for idx in marked)
            for idx in marked:
                cx = COL_X[idx] - MARGIN
                cv2.circle(annotated, (cx, y_frame), BUBBLE_R + 4, (0, 165, 255), 3)
        else:
            chosen_idx = marked[0]
            chosen_opt = OPTIONS[chosen_idx]
            if ratios[chosen_idx] <= high_thresh:
                status = "faint"
                cx = COL_X[chosen_idx] - MARGIN
                cv2.circle(annotated, (cx, y_frame), BUBBLE_R + 4, (0, 0, 255), 3)
            elif chosen_opt == correct_opt:
                status = "correct"
                score += 1
                cx = COL_X[chosen_idx] - MARGIN
                cv2.circle(annotated, (cx, y_frame), BUBBLE_R + 4, (0, 200, 0), 3)
            else:
                status = "wrong"
                cx = COL_X[chosen_idx] - MARGIN
                cv2.circle(annotated, (cx, y_frame), BUBBLE_R + 4, (0, 0, 255), 3)
                cv2.circle(annotated, (COL_X[correct_idx] - MARGIN, y_frame), BUBBLE_R + 4, (0, 200, 0), 1)

        details.append({
            "cau": i + 1,
            "chon": chosen_opt,
            "dap_an": correct_opt,
            "trang_thai": status,
            "ratios": ratios,
        })

    return {
        "found": True,
        "score": score,
        "total": 10,
        "details": details,
        "annotated": annotated,
    }
