"""
pipelines/omr.py - Bộ máy nhận diện và chấm trắc nghiệm thông minh (Smart OMR).

Gồm 2 tầng API:
1. Smart OMR Engine (phiên bản nâng cấp cho đồ án):
   - detect_fiducials() + warp_and_orient(): Dò 4 mốc định vị Fiducial ở 4 góc,
     kéo phẳng và tự động xoay đúng chiều 0°/90°/180°/270°.
   - grade_smart_sheet(): Chuẩn hoá ánh sáng cục bộ (chống bóng đổ), đo mật độ tô
     bằng mặt nạ hình tròn + phân loại tương đối (phát hiện tô mờ, tô 2 ô, vết tẩy),
     giải mã SBD (6 số) + Mã đề (3 số), tính điểm tin cậy (Confidence %),
     và hỗ trợ chế độ so sánh A/B ("smart" vs "baseline_otsu").
   - extract_answer_key_from_sheet(): Quét phiếu đáp án gốc (Master Key Sheet).
   - crop_question_strip(): Cắt ảnh zoom cận cảnh câu cảnh báo cho Review Queue.

2. Legacy API (giữ tương thích ngược 100% với tests/test_smoke.py):
   - make_sheet() & grade_sheet() cho phiếu 10 câu cũ.
"""

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import core_ops
from pipelines.omr_template import (
    DIGITS,
    EXAM_CODE_BUBBLE_R,
    EXAM_CODE_COL_X,
    EXAM_CODE_DIGITS,
    EXAM_CODE_ROW_Y,
    OPTIONS,
    ORIENT_ANCHOR_WARP,
    ORIENT_OPPOSITE_WARP,
    SBD_BUBBLE_R,
    SBD_COL_X,
    SBD_DIGITS,
    SBD_ROW_Y,
    WARP_H,
    WARP_W,
    SheetTemplate,
    get_template,
)

# ============================================================================
# 1. LEGACY API (phiếu 10 câu đơn giản - giữ tương thích ngược với smoke test)
# ============================================================================
SHEET_W, SHEET_H = 1000, 1414
MARGIN = 45
FRAME_W, FRAME_H = SHEET_W - 2 * MARGIN, SHEET_H - 2 * MARGIN  # 910 x 1324
FRAME_THICK = 5

ROW_Y0 = 190
ROW_DY = 100
BUBBLE_R = 16
COL_X = [470, 600, 730, 860]
ROI_HALF = int(round(BUBBLE_R * 0.6))


def make_sheet():
    """Sinh ảnh phiếu trắc nghiệm mẫu 10 câu cũ (nền trắng, khung đen)."""
    sheet = np.full((SHEET_H, SHEET_W, 3), 255, dtype=np.uint8)
    cv2.rectangle(
        sheet,
        (MARGIN, MARGIN),
        (SHEET_W - MARGIN, SHEET_H - MARGIN),
        (0, 0, 0),
        FRAME_THICK,
    )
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
    """Chấm điểm phiếu 10 câu bản cũ (giữ tương thích ngược)."""
    key = key.strip().upper()
    if len(key) != 10:
        raise ValueError("Chuỗi đáp án phải có đúng 10 ký tự (ví dụ: ABCDABCDAB).")

    pts = core_ops.find_document(img)
    if pts is None:
        return {"found": False, "score": 0, "total": 10, "details": [], "annotated": img}

    warped = core_ops.warp_document(img, pts, size=(FRAME_W, FRAME_H))
    binary = core_ops.binarize_otsu_inv(core_ops.to_gray(warped))

    annotated = warped.copy()
    score = 0
    details = []

    for i in range(10):
        y_frame = (ROW_Y0 + i * ROW_DY) - MARGIN
        ratios = []
        for x in COL_X:
            x_frame = x - MARGIN
            roi = binary[
                y_frame - ROI_HALF : y_frame + ROI_HALF,
                x_frame - ROI_HALF : x_frame + ROI_HALF,
            ]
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
                cv2.circle(annotated, (COL_X[idx] - MARGIN, y_frame), BUBBLE_R + 4, (0, 165, 255), 3)
        else:
            chosen_idx = marked[0]
            chosen_opt = OPTIONS[chosen_idx]
            if ratios[chosen_idx] <= high_thresh:
                status = "faint"
                cv2.circle(annotated, (COL_X[chosen_idx] - MARGIN, y_frame), BUBBLE_R + 4, (0, 0, 255), 3)
            elif chosen_opt == correct_opt:
                status = "correct"
                score += 1
                cv2.circle(annotated, (COL_X[chosen_idx] - MARGIN, y_frame), BUBBLE_R + 4, (0, 200, 0), 3)
            else:
                status = "wrong"
                cv2.circle(annotated, (COL_X[chosen_idx] - MARGIN, y_frame), BUBBLE_R + 4, (0, 0, 255), 3)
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


# ============================================================================
# 2. SMART OMR ENGINE (Fiducial + Auto-Orientation + Illumination Norm)
# ============================================================================
def _extract_square_candidates(binary_inv: np.ndarray, img_area: float) -> List[Tuple[float, float, float]]:
    """Tìm các contour hình vuông đặc ứng viên cho 4 mốc Fiducial.

    Trả về danh sách tuple (cx, cy, area).
    """
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(80.0, img_area * 0.00018)
    max_area = img_area * 0.025

    candidates: List[Tuple[float, float, float]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        if rw < 6 or rh < 6:
            continue
        aspect = max(rw, rh) / max(min(rw, rh), 1e-5)
        if aspect > 1.6:
            continue

        rect_area = rw * rh
        extent = area / max(rect_area, 1e-5)
        if extent < 0.72:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / max(hull_area, 1e-5)
        if solidity < 0.85:
            continue

        # Loại các ô tròn đã tô: hình vuông có extent ~0.90-1.0, hình tròn ~0.785
        # Kiểm tra xấp xỉ đa giác: hình vuông thường ra 4..6 đỉnh và độ tròn < 0.86
        peri = cv2.arcLength(cnt, True)
        circularity = 4.0 * np.pi * area / max(peri * peri, 1e-5)
        if circularity > 0.88:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        candidates.append((cx, cy, area))

    return candidates


def _select_four_corner_fiducials(
    candidates: List[Tuple[float, float, float]], img_shape: Tuple[int, int]
) -> Optional[np.ndarray]:
    """Từ tập các hình vuông ứng viên, chọn ra đúng 4 mốc Fiducial ở 4 góc phiếu."""
    if len(candidates) < 4:
        return None

    h, w = img_shape[:2]
    img_area = float(h * w)

    # Nhóm theo kích thước (4 mốc Fiducial có diện tích tương đương nhau)
    # Sắp theo diện tích giảm dần để ưu tiên các khối vuông lớn nhất (44x44)
    cands_sorted = sorted(candidates, key=lambda c: c[2], reverse=True)

    # Loại trùng tâm quá gần nhau (< 15 px)
    dedup: List[Tuple[float, float, float]] = []
    for cx, cy, area in cands_sorted:
        if all((cx - dx) ** 2 + (cy - dy) ** 2 > 225.0 for dx, dy, _ in dedup):
            dedup.append((cx, cy, area))

    if len(dedup) < 4:
        return None

    # Chọn tập ứng viên có diện tích gần giống nhau quanh ứng viên chuẩn
    best_quad = None
    best_quad_area = 0.0

    # Thử dùng từng cụm diện tích (top 12 ứng viên lớn nhất)
    pool = dedup[:16]
    for ref_idx in range(min(6, len(pool))):
        ref_area = pool[ref_idx][2]
        group = [p for p in pool if 0.35 * ref_area <= p[2] <= 2.8 * ref_area]
        if len(group) < 4:
            continue

        pts_arr = np.array([[p[0], p[1]] for p in group], dtype="float32")
        sums = pts_arr[:, 0] + pts_arr[:, 1]
        diffs = pts_arr[:, 1] - pts_arr[:, 0]

        idx_tl = int(np.argmin(sums))
        idx_br = int(np.argmax(sums))
        idx_tr = int(np.argmin(diffs))
        idx_bl = int(np.argmax(diffs))

        if len({idx_tl, idx_tr, idx_br, idx_bl}) < 4:
            continue

        quad = np.array(
            [pts_arr[idx_tl], pts_arr[idx_tr], pts_arr[idx_br], pts_arr[idx_bl]],
            dtype="float32",
        )
        if not cv2.isContourConvex(quad.astype(np.int32)):
            continue

        q_area = float(cv2.contourArea(quad))
        if q_area < img_area * 0.12:
            continue

        if q_area > best_quad_area:
            best_quad_area = q_area
            best_quad = core_ops.order_points(quad)

    return best_quad


def detect_fiducials(img: np.ndarray) -> Optional[np.ndarray]:
    """Dò 4 tâm mốc định vị Fiducial ở 4 góc phiếu Smart OMR.

    Thử nhiều chiến lược nhị phân hoá (chuẩn hoá ánh sáng + adaptive, sau đó Otsu)
    để đạt độ ổn định cao dưới cả ảnh sạch và ảnh chụp điện thoại có bóng đổ.
    """
    gray = core_ops.to_gray(img)
    img_area = float(gray.shape[0] * gray.shape[1])

    # Chiến lược 1: Chuẩn hoá ánh sáng cục bộ + Otsu đảo màu (rất sạch và nhanh)
    norm = core_ops.normalize_illumination(gray)
    bin1 = core_ops.binarize_otsu_inv(norm)
    quad = _select_four_corner_fiducials(_extract_square_candidates(bin1, img_area), gray.shape)
    if quad is not None:
        return quad

    # Chiến lược 2: Phân ngưỡng thích nghi đảo màu (chịu bóng đổ cực gắt)
    bin2 = core_ops.binarize_adaptive_inv(norm, block=51, c=15)
    quad = _select_four_corner_fiducials(_extract_square_candidates(bin2, img_area), gray.shape)
    if quad is not None:
        return quad

    # Chiến lược 3: Ảnh xám trực tiếp + Adaptive lớn hơn
    bin3 = core_ops.binarize_adaptive_inv(gray, block=71, c=15)
    return _select_four_corner_fiducials(_extract_square_candidates(bin3, img_area), gray.shape)


def _patch_darkness(gray: np.ndarray, cx: int, cy: int, half: int = 10) -> float:
    """Đo độ tương phản tối cục bộ (0..1) của chấm mốc so với viền nền xung quanh.

    Chống nhiễu bóng đổ tuyệt đối vì so sánh chấm tâm với chính vùng giấy bao quanh nó.
    """
    h, w = gray.shape[:2]
    outer = half + 12
    ox0, ox1 = max(0, cx - outer), min(w, cx + outer)
    oy0, oy1 = max(0, cy - outer), min(h, cy + outer)
    outer_patch = gray[oy0:oy1, ox0:ox1]

    ix0, ix1 = max(0, cx - half), min(w, cx + half)
    iy0, iy1 = max(0, cy - half), min(h, cy + half)
    inner_patch = gray[iy0:iy1, ix0:ix1]

    if inner_patch.size == 0 or outer_patch.size == 0:
        return 0.0
    bg = float(np.percentile(outer_patch, 85))
    fg = float(np.mean(inner_patch))
    return max(0.0, (bg - fg) / max(bg, 1.0))


def warp_and_orient(img: np.ndarray, fid_pts: np.ndarray) -> Tuple[np.ndarray, int]:
    """Kéo phẳng theo 4 mốc Fiducial và tự động xoay đúng chiều 0°/90°/180°/270°.

    Returns:
        (warped_bgr, rotation_corrected_deg)
    """
    tl, tr, br, bl = fid_pts
    top_w = float(np.linalg.norm(tr - tl))
    bot_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))

    est_w = 0.5 * (top_w + bot_w)
    est_h = 0.5 * (left_h + right_h)

    rotation_deg = 0
    ordered = fid_pts.copy()
    if est_w > est_h * 1.05:
        # Phiếu đang nằm ngang (xoay 90° hoặc 270°) -> xoay vòng đỉnh 90° về dáng đứng
        ordered = np.array([bl, tl, tr, br], dtype="float32")
        rotation_deg = 90

    warped = core_ops.warp_document(img, ordered, size=(WARP_W, WARP_H))

    # Kiểm tra dấu mốc bất đối xứng trên 2 vùng góc nhỏ (nhanh hơn nhiều so với xử lý cả trang)
    gray_w = core_ops.to_gray(warped)
    tl_dark = _patch_darkness(gray_w, ORIENT_ANCHOR_WARP[0], ORIENT_ANCHOR_WARP[1], half=12)
    br_dark = _patch_darkness(gray_w, ORIENT_OPPOSITE_WARP[0], ORIENT_OPPOSITE_WARP[1], half=12)

    if br_dark > tl_dark + 0.06:
        warped = cv2.rotate(warped, cv2.ROTATE_180)
        rotation_deg = (rotation_deg + 180) % 360

    return warped, rotation_deg


def _measure_circular_darkness(img_2d: np.ndarray, cx: int, cy: int, r: int, is_binary: bool = False) -> float:
    """Đo mật độ tối (0..1) bên trong mặt nạ hình tròn lõi ô (bán kính 0.68 * r)."""
    inner_r = max(4, int(round(r * 0.68)))
    h, w = img_2d.shape[:2]
    x0, x1 = max(0, cx - inner_r), min(w, cx + inner_r + 1)
    y0, y1 = max(0, cy - inner_r), min(h, cy + inner_r + 1)
    roi = img_2d[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0

    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= inner_r * inner_r
    vals = roi[mask]
    if vals.size == 0:
        return 0.0

    if is_binary:
        return float(np.count_nonzero(vals) / vals.size)
    return float(np.mean(255.0 - vals) / 255.0)


def _decode_digit_grid(
    signal_img: np.ndarray,
    col_xs: List[int],
    row_ys: List[int],
    bubble_r: int,
    template: SheetTemplate,
    is_binary: bool,
    annotated: np.ndarray,
) -> Tuple[str, bool, List[Dict]]:
    """Giải mã một lưới chữ số (SBD 6 cột hoặc Mã đề 3 cột)."""
    digits_out: List[str] = []
    col_details: List[Dict] = []
    all_valid = True

    for col_idx, sx in enumerate(col_xs):
        scores: List[float] = []
        for sy in row_ys:
            wx, wy = template.to_warp_coord(sx, sy)
            scores.append(_measure_circular_darkness(signal_img, wx, wy, bubble_r, is_binary=is_binary))

        sorted_s = sorted(scores, reverse=True)
        # Nền hàng là trung bình của 7 ô nhạt nhất
        bg = float(np.mean(sorted_s[3:]))
        eff = [max(0.0, s - bg) for s in scores]
        eff_sorted = sorted(eff, reverse=True)
        top1_idx = int(np.argmax(eff))
        top1_val = eff[top1_idx]
        top2_val = eff_sorted[1] if len(eff_sorted) > 1 else 0.0
        margin = top1_val - top2_val

        marked = [i for i, e in enumerate(eff) if e >= 0.22]
        wx, wy = template.to_warp_coord(sx, row_ys[top1_idx])

        if len(marked) == 1 and top1_val >= 0.24 and margin >= 0.12:
            d_str = DIGITS[top1_idx]
            digits_out.append(d_str)
            cv2.circle(annotated, (wx, wy), bubble_r + 2, (255, 160, 0), 2, cv2.LINE_AA)
            col_details.append({"col": col_idx + 1, "digit": d_str, "status": "ok", "confidence": round(min(100.0, (top1_val + margin) * 120), 1)})
        elif len(marked) >= 2 and top1_val >= 0.42 and margin >= 0.25:
            # 1 ô đậm rõ + 1 vết tẩy mờ -> vẫn đọc được nhưng gắn cảnh báo
            d_str = DIGITS[top1_idx]
            digits_out.append(d_str)
            cv2.circle(annotated, (wx, wy), bubble_r + 2, (0, 200, 255), 2, cv2.LINE_AA)
            col_details.append({"col": col_idx + 1, "digit": d_str, "status": "smudge", "confidence": 65.0})
        else:
            digits_out.append("?")
            all_valid = False
            top_wx, top_wy = template.to_warp_coord(sx, row_ys[0])
            cv2.rectangle(annotated, (top_wx - bubble_r - 2, top_wy - bubble_r - 2), (top_wx + bubble_r + 2, template.to_warp_coord(sx, row_ys[-1])[1] + bubble_r + 2), (0, 0, 255), 1)
            col_details.append({"col": col_idx + 1, "digit": "?", "status": "invalid", "confidence": 0.0})

    return "".join(digits_out), all_valid, col_details


def _classify_question_row(
    scores: List[float],
    correct_opt: Optional[str],
    mode: str,
    low_thresh: float,
    high_thresh: float,
) -> Dict:
    """Phân loại 1 hàng câu hỏi A/B/C/D, tính Confidence % và gắn cờ bất thường."""
    if mode == "baseline_otsu":
        # Hành vi ngưỡng cứng tuyệt đối giống phiên bản cũ để làm đối chứng Ablation Study
        marked = [i for i, r in enumerate(scores) if r >= low_thresh]
        if len(marked) == 0:
            return {
                "chosen": "-",
                "status": "blank",
                "confidence": round(max(0.0, (1.0 - max(scores) / max(low_thresh, 1e-5)) * 100.0), 1),
                "needs_review": False,
                "flag": None,
            }
        if len(marked) >= 2:
            return {
                "chosen": "".join(OPTIONS[i] for i in marked),
                "status": "multiple",
                "confidence": 25.0,
                "needs_review": True,
                "flag": "multiple",
            }
        idx = marked[0]
        chosen = OPTIONS[idx]
        if scores[idx] <= high_thresh:
            return {
                "chosen": chosen,
                "status": "faint",
                "confidence": 45.0,
                "needs_review": True,
                "flag": "faint",
            }
        if correct_opt is None:
            status = "marked"
        else:
            status = "correct" if chosen == correct_opt else "wrong"
        return {
            "chosen": chosen,
            "status": status,
            "confidence": round(min(100.0, scores[idx] * 100.0), 1),
            "needs_review": False,
            "flag": None,
        }

    # --- SMART MODE: trừ nền cục bộ từng hàng + so sánh tương đối ---
    sorted_vals = sorted(scores, reverse=True)
    row_bg = float(np.mean(sorted_vals[2:]))  # trung bình 2 ô sáng nhất trong hàng
    eff = [max(0.0, s - row_bg) for s in scores]

    order = np.argsort(eff)[::-1]
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1, top2 = eff[top1_idx], eff[top2_idx]
    margin = top1 - top2

    smudge_thresh = max(0.09, low_thresh * 0.6)
    marked = [i for i, e in enumerate(eff) if e >= low_thresh]

    if len(marked) == 0:
        if top1 >= smudge_thresh and margin >= 0.06:
            return {
                "chosen": OPTIONS[top1_idx],
                "status": "faint",
                "confidence": round(min(55.0, (top1 / max(high_thresh, 1e-5)) * 60.0), 1),
                "needs_review": True,
                "flag": "faint",
            }
        return {
            "chosen": "-",
            "status": "blank",
            "confidence": round(max(60.0, (1.0 - top1 / max(low_thresh, 1e-5)) * 100.0), 1),
            "needs_review": False,
            "flag": None,
        }

    if len(marked) >= 2:
        # Phân biệt "tô 2 ô thật" vs "1 ô đậm + 1 vết tẩy xóa chưa sạch"
        if top1 >= high_thresh and margin >= 0.22 and top2 < high_thresh * 0.95:
            chosen = OPTIONS[top1_idx]
            if correct_opt is None:
                status = "marked"
            else:
                status = "correct" if chosen == correct_opt else "wrong"
            return {
                "chosen": chosen,
                "status": status,
                "confidence": round(min(78.0, 50.0 + margin * 75.0), 1),
                "needs_review": True,
                "flag": "erased_smudge",
            }
        return {
            "chosen": "".join(OPTIONS[i] for i in marked),
            "status": "multiple",
            "confidence": 20.0,
            "needs_review": True,
            "flag": "multiple",
        }

    # Đúng 1 ô vượt ngưỡng low_thresh
    idx = marked[0]
    chosen = OPTIONS[idx]
    if eff[idx] < high_thresh and margin < 0.20:
        return {
            "chosen": chosen,
            "status": "faint",
            "confidence": round(min(65.0, (eff[idx] / max(high_thresh, 1e-5)) * 70.0), 1),
            "needs_review": True,
            "flag": "faint",
        }

    if correct_opt is None:
        status = "marked"
    else:
        status = "correct" if chosen == correct_opt else "wrong"

    conf = min(100.0, (min(1.0, eff[idx] / max(high_thresh, 1e-5)) * 55.0) + (min(1.0, margin / 0.30) * 45.0))
    return {
        "chosen": chosen,
        "status": status,
        "confidence": round(conf, 1),
        "needs_review": False,
        "flag": None,
    }


def _build_heatmap_overlay(
    warped: np.ndarray, template: SheetTemplate, details: List[Dict]
) -> np.ndarray:
    """Tạo ảnh bản đồ nhiệt mật độ tô cho từng ô tròn (phục vụ giải thích XAI / báo cáo)."""
    vis = warped.copy()
    for q, d in zip(template.questions, details):
        for opt_idx, ox in enumerate(q.option_xs):
            wx, wy = template.to_warp_coord(ox, q.y)
            val = min(1.0, max(0.0, d["ratios"][opt_idx]))
            # Ánh xạ màu từ xanh lam nhạt (trống) -> vàng -> đỏ đậm (tô kín)
            color_val = int(round(val * 255))
            bgr = cv2.applyColorMap(np.array([[color_val]], dtype=np.uint8), cv2.COLORMAP_JET)[0, 0]
            color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
            cv2.circle(vis, (wx, wy), q.radius, color, -1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"{int(round(val * 100))}",
                (wx - 10, wy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return cv2.addWeighted(warped, 0.45, vis, 0.55, 0)


def grade_smart_sheet(
    img: np.ndarray,
    key: Optional[str] = None,
    template: Optional[SheetTemplate] = None,
    mode: str = "smart",
    low_thresh: float = 0.18,
    high_thresh: float = 0.34,
    score_scale: float = 10.0,
    debug: bool = False,
    return_steps: bool = False,
) -> Dict:
    """Chấm điểm ảnh phiếu trắc nghiệm Smart OMR.

    Args:
        img: Ảnh BGR đầu vào (ảnh sạch hoặc ảnh chụp điện thoại).
        key: Chuỗi đáp án đúng (độ dài == template.num_questions). Nếu None -> chỉ đọc bài.
        template: Đối tượng SheetTemplate (mặc định 20_cau).
        mode: "smart" (Illumination Norm + Circular Mask + Relative) hoặc
              "baseline_otsu" (Otsu toàn cục + ngưỡng tuyệt đối để so sánh A/B).
        low_thresh: Ngưỡng dưới phân biệt ô trống vs có tô.
        high_thresh: Ngưỡng trên phân biệt tô mờ vs tô kín.
        score_scale: Thang điểm quy đổi (mặc định 10.0).
        debug: Vẽ thêm vòng tròn ROI và tỉ lệ lên ảnh kết quả.
        return_steps: Trả thêm dict ảnh trung gian `steps` cho tab Debug / báo cáo.
    """
    t0 = time.perf_counter()
    template = template or get_template("20_cau")

    norm_key: Optional[str] = None
    if key is not None:
        norm_key = key.strip().upper()
        if len(norm_key) != template.num_questions:
            raise ValueError(
                f"Chuỗi đáp án phải có đúng {template.num_questions} ký tự cho mẫu {template.display_name}."
            )

    # Bước 1: Dò 4 mốc Fiducial
    fid_pts = detect_fiducials(img)
    if fid_pts is None:
        return {
            "found": False,
            "mode": mode,
            "sbd": "??????",
            "sbd_valid": False,
            "exam_code": "???",
            "exam_code_valid": False,
            "score": 0,
            "total": template.num_questions,
            "scaled_score": 0.0,
            "avg_confidence": 0.0,
            "rotation_corrected": 0,
            "needs_review_count": 0,
            "details": [],
            "annotated": img,
            "warped": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "steps": {} if return_steps else None,
        }

    # Ảnh vẽ 4 mốc Fiducial để trực quan hoá
    markers_vis = img.copy() if return_steps else None
    if markers_vis is not None:
        pts_int = fid_pts.astype(np.int32)
        cv2.polylines(markers_vis, [pts_int], True, (0, 200, 0), 3, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts_int):
            cv2.circle(markers_vis, (int(px), int(py)), 14, (0, 0, 255), -1)
            cv2.putText(
                markers_vis,
                ["TL", "TR", "BR", "BL"][idx],
                (int(px) + 16, int(py) + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    # Bước 2: Kéo phẳng & Tự động xoay đúng chiều
    if mode == "baseline_otsu":
        # Baseline không tự xoay 180°/90° để thể hiện rõ lợi ích của Auto-Orientation trong A/B
        warped = core_ops.warp_document(img, fid_pts, size=(WARP_W, WARP_H))
        rotation_deg = 0
    else:
        warped, rotation_deg = warp_and_orient(img, fid_pts)

    # Bước 3: Tiền xử lý cường độ
    gray_warped = core_ops.to_gray(warped)
    if mode == "baseline_otsu":
        signal_img = core_ops.binarize_otsu_inv(gray_warped)
        is_binary = True
        norm_gray = gray_warped
        binary_vis = signal_img
    else:
        norm_gray = core_ops.normalize_illumination(gray_warped)
        signal_img = norm_gray
        is_binary = False
        binary_vis = core_ops.binarize_adaptive_inv(norm_gray, block=31, c=12) if return_steps else None

    annotated = warped.copy()

    # Bước 4: Giải mã SBD & Mã đề
    sbd, sbd_valid, sbd_details = _decode_digit_grid(
        signal_img, SBD_COL_X, SBD_ROW_Y, SBD_BUBBLE_R, template, is_binary, annotated
    )
    exam_code, exam_code_valid, exam_code_details = _decode_digit_grid(
        signal_img, EXAM_CODE_COL_X, EXAM_CODE_ROW_Y, EXAM_CODE_BUBBLE_R, template, is_binary, annotated
    )

    # Bước 5: Chấm từng câu hỏi
    score = 0
    details: List[Dict] = []
    confidences: List[float] = []
    needs_review_count = 0

    for idx, q in enumerate(template.questions):
        wy = template.to_warp_coord(q.label_x, q.y)[1]
        ratios: List[float] = []
        for ox in q.option_xs:
            wx, _ = template.to_warp_coord(ox, q.y)
            val = _measure_circular_darkness(signal_img, wx, wy, q.radius, is_binary=is_binary)
            ratios.append(round(val, 3))
            if debug:
                inner_r = max(4, int(round(q.radius * 0.68)))
                cv2.circle(annotated, (wx, wy), inner_r, (255, 180, 0), 1, cv2.LINE_AA)

        correct_opt = norm_key[idx] if norm_key is not None else None
        cls = _classify_question_row(ratios, correct_opt, mode, low_thresh, high_thresh)
        status = cls["status"]
        chosen = cls["chosen"]
        conf = cls["confidence"]
        needs_review = cls["needs_review"]
        flag = cls["flag"]

        confidences.append(conf)
        if needs_review:
            needs_review_count += 1
        if status == "correct":
            score += 1

        # Vẽ kết quả lên ảnh annotated
        if status == "correct":
            c_idx = OPTIONS.index(chosen)
            cx = template.to_warp_coord(q.option_xs[c_idx], q.y)[0]
            color = (0, 200, 0) if flag != "erased_smudge" else (0, 210, 180)
            cv2.circle(annotated, (cx, wy), q.radius + 4, color, 3, cv2.LINE_AA)
        elif status == "wrong":
            c_idx = OPTIONS.index(chosen)
            cx = template.to_warp_coord(q.option_xs[c_idx], q.y)[0]
            cv2.circle(annotated, (cx, wy), q.radius + 4, (0, 0, 255), 3, cv2.LINE_AA)
            if correct_opt in OPTIONS:
                k_idx = OPTIONS.index(correct_opt)
                kx = template.to_warp_coord(q.option_xs[k_idx], q.y)[0]
                cv2.circle(annotated, (kx, wy), q.radius + 4, (0, 200, 0), 2, cv2.LINE_AA)
        elif status == "multiple":
            for ch in chosen:
                if ch in OPTIONS:
                    m_idx = OPTIONS.index(ch)
                    mx = template.to_warp_coord(q.option_xs[m_idx], q.y)[0]
                    cv2.circle(annotated, (mx, wy), q.radius + 4, (0, 140, 255), 3, cv2.LINE_AA)
            if correct_opt in OPTIONS:
                k_idx = OPTIONS.index(correct_opt)
                kx = template.to_warp_coord(q.option_xs[k_idx], q.y)[0]
                cv2.circle(annotated, (kx, wy), q.radius + 4, (0, 200, 0), 1, cv2.LINE_AA)
        elif status == "faint":
            if chosen in OPTIONS:
                f_idx = OPTIONS.index(chosen)
                fx = template.to_warp_coord(q.option_xs[f_idx], q.y)[0]
                cv2.circle(annotated, (fx, wy), q.radius + 4, (200, 0, 200), 3, cv2.LINE_AA)
            if correct_opt in OPTIONS:
                k_idx = OPTIONS.index(correct_opt)
                kx = template.to_warp_coord(q.option_xs[k_idx], q.y)[0]
                cv2.circle(annotated, (kx, wy), q.radius + 4, (0, 200, 0), 1, cv2.LINE_AA)
        elif status == "marked" and chosen in OPTIONS:
            m_idx = OPTIONS.index(chosen)
            mx = template.to_warp_coord(q.option_xs[m_idx], q.y)[0]
            cv2.circle(annotated, (mx, wy), q.radius + 4, (255, 160, 0), 3, cv2.LINE_AA)
        elif status == "blank" and correct_opt in OPTIONS:
            k_idx = OPTIONS.index(correct_opt)
            kx = template.to_warp_coord(q.option_xs[k_idx], q.y)[0]
            cv2.circle(annotated, (kx, wy), q.radius + 4, (0, 200, 0), 1, cv2.LINE_AA)

        details.append({
            "cau": q.number,
            "chon": chosen,
            "dap_an": correct_opt or "-",
            "trang_thai": status,
            "confidence": conf,
            "needs_review": needs_review,
            "flag": flag,
            "ratios": ratios,
        })

    # Ghi nhãn tóm tắt điểm & SBD lên đầu ảnh kết quả
    scaled_score = round((score / template.num_questions) * score_scale, 2) if norm_key else 0.0
    banner = (
        f"SBD: {sbd} | MA DE: {exam_code} | DIEM: {scaled_score}/{score_scale:g} ({score}/{template.num_questions})"
        if norm_key
        else f"MASTER KEY | MA DE: {exam_code}"
    )
    cv2.rectangle(annotated, (30, 12), (WARP_W - 30, 52), (245, 248, 255), -1)
    cv2.rectangle(annotated, (30, 12), (WARP_W - 30, 52), (40, 90, 200), 2)
    cv2.putText(
        annotated, banner, (48, 39),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 40, 140), 2, cv2.LINE_AA,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    steps_dict = None
    if return_steps:
        steps_dict = {
            "original": img,
            "markers_detected": markers_vis,
            "warped": warped,
            "illumination_norm": norm_gray,
            "binary": binary_vis,
            "heatmap": _build_heatmap_overlay(warped, template, details),
            "annotated": annotated,
        }

    return {
        "found": True,
        "mode": mode,
        "template_id": template.template_id,
        "sbd": sbd,
        "sbd_valid": sbd_valid,
        "sbd_details": sbd_details,
        "exam_code": exam_code,
        "exam_code_valid": exam_code_valid,
        "exam_code_details": exam_code_details,
        "score": score,
        "total": template.num_questions,
        "scaled_score": scaled_score,
        "score_scale": score_scale,
        "avg_confidence": round(float(np.mean(confidences)) if confidences else 0.0, 1),
        "rotation_corrected": rotation_deg,
        "needs_review_count": needs_review_count + (0 if sbd_valid else 1) + (0 if exam_code_valid else 1),
        "details": details,
        "annotated": annotated,
        "warped": warped,
        "elapsed_ms": elapsed_ms,
        "steps": steps_dict,
    }


def extract_answer_key_from_sheet(
    img: np.ndarray,
    template: SheetTemplate,
    low_thresh: float = 0.18,
    high_thresh: float = 0.34,
) -> Dict:
    """Quét phiếu đáp án gốc (Master Key Sheet) do giáo viên tô để trích xuất bộ đáp án chuẩn."""
    res = grade_smart_sheet(
        img,
        key=None,
        template=template,
        mode="smart",
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        return_steps=False,
    )
    if not res["found"]:
        return {
            "found": False,
            "exam_code": "???",
            "answer_key": "",
            "uncertain_questions": [],
            "annotated": res["annotated"],
        }

    chars: List[str] = []
    uncertain: List[int] = []
    for d in res["details"]:
        if d["trang_thai"] == "marked" and d["chon"] in OPTIONS:
            chars.append(d["chon"])
        else:
            chars.append("?")
            uncertain.append(d["cau"])

    return {
        "found": True,
        "exam_code": res["exam_code"],
        "exam_code_valid": res["exam_code_valid"],
        "answer_key": "".join(chars),
        "uncertain_questions": uncertain,
        "annotated": res["annotated"],
        "elapsed_ms": res["elapsed_ms"],
    }


def crop_question_strip(
    warped: np.ndarray, template: SheetTemplate, question_number: int, pad_y: int = 24
) -> Optional[np.ndarray]:
    """Cắt ảnh zoom cận cảnh 1 dòng câu hỏi từ ảnh đã warp để hiển thị trong Review Queue."""
    if warped is None:
        return None
    q = next((item for item in template.questions if item.number == question_number), None)
    if q is None:
        return None

    h, w = warped.shape[:2]
    x0_sheet = q.label_x - 16
    x1_sheet = q.option_xs[-1] + q.radius + 24
    x0, y_center = template.to_warp_coord(x0_sheet, q.y)
    x1, _ = template.to_warp_coord(x1_sheet, q.y)

    x0 = max(0, x0)
    x1 = min(w, x1)
    y0 = max(0, y_center - q.radius - pad_y)
    y1 = min(h, y_center + q.radius + pad_y)
    return warped[y0:y1, x0:x1].copy()
