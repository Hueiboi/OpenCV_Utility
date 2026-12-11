"""
pipelines/scanner.py - Chuỗi bước kéo phẳng tài liệu.

Tham khảo thiết kế: docs/01_SCANNER.md
Các hàm dùng chung có sẵn trong core_ops.py:
- core_ops.find_document(img, min_area_ratio=0.2, canny=(75, 200), epsilon_ratio=0.02)
- core_ops.warp_document(img, pts, size=None)
- core_ops.to_gray(img)
- core_ops.binarize_adaptive(gray, block=21, c=10)
"""

import core_ops


def scan(img, canny=(75, 200), block=21, c=10):
    """Kéo phẳng ảnh chụp tờ giấy và tạo thêm bản nhị phân đen/trắng.

    Args:
        img: Ảnh đầu vào dạng numpy.ndarray (hệ màu BGR).
        canny: Cặp ngưỡng (low, high) cho bước dò cạnh Canny.
        block: Kích thước vùng lân cận (số lẻ) cho adaptiveThreshold.
        c: Hằng số trừ đi trong adaptiveThreshold.

    Returns:
        Tuple (warped, binary, found):
        - warped: Ảnh BGR đã kéo phẳng (hoặc ảnh gốc nếu found=False).
        - binary: Ảnh nhị phân đen/trắng của warped (hoặc None nếu found=False).
        - found: True nếu tìm thấy 4 góc tờ giấy, ngược lại False.
    """
    # Bước 1: Gọi core_ops.find_document(...) để tìm 4 đỉnh tờ giấy (truyền img và canny).
    pts = core_ops.find_document(img, canny=canny, epsilon_ratio=0.02)

    # Bước 2: Kiểm tra nếu pts is None (không tìm thấy khung)
    # TODO: Viết điều kiện if ở đây
    if pts is None:
        return img, None, False

    # Bước 3: Gọi core_ops.warp_document(...) để kéo phẳng ảnh gốc theo pts.
    # Lưu ý: giữ size=None để ảnh giữ đúng tỉ lệ tờ giấy thực tế.
    warped = core_ops.warp_document(img, pts, size=None)

    # Bước 4: Tạo bản scan đen/trắng từ ảnh warped.
    # Nhắc nhở I/O: core_ops.binarize_adaptive() chỉ nhận ảnh XÁM (2 chiều),
    binary = core_ops.binarize_adaptive(core_ops.to_gray(warped), block=block, c=c)

    # Bước 5: Trả về kết quả (warped, binary, True)
    return warped, binary, True
