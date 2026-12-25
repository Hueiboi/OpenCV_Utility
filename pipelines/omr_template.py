"""
pipelines/omr_template.py - Định nghĩa hình học chuẩn (Single Source of Truth)
cho hệ thống phiếu trắc nghiệm Smart OMR.

Hỗ trợ:
- Đa cấu hình mẫu phiếu: 10, 20, 40, 50 câu (chuẩn khổ A4 1240 x 1754 @ 150 DPI).
- Lưới tô Số báo danh (SBD - 6 chữ số) và Mã đề (3 chữ số).
- 4 điểm mốc định vị Fiducial ở 4 góc + dấu mốc bất đối xứng ở góc trên-trái (TL)
  giúp tự động căn chỉnh phối cảnh và xoay đúng chiều 0°/90°/180°/270°.
- Xuất phiếu sẵn sàng in dạng PNG và PDF chuẩn khổ A4.
"""

from dataclasses import dataclass
import io
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------- Hằng số khổ A4 (150 DPI)
SHEET_W = 1240
SHEET_H = 1754

# 4 mốc Fiducial hình vuông đen đặc đặt gần 4 góc tờ giấy
FID_MARGIN = 48
FID_SIZE = 44
FID_HALF = FID_SIZE // 2  # 22 px

# Tâm 4 mốc Fiducial trên ảnh phiếu gốc (TL, TR, BR, BL)
FID_TL = (FID_MARGIN + FID_HALF, FID_MARGIN + FID_HALF)                    # (70, 70)
FID_TR = (SHEET_W - FID_MARGIN - FID_HALF, FID_MARGIN + FID_HALF)          # (1170, 70)
FID_BR = (SHEET_W - FID_MARGIN - FID_HALF, SHEET_H - FID_MARGIN - FID_HALF)  # (1170, 1684)
FID_BL = (FID_MARGIN + FID_HALF, SHEET_H - FID_MARGIN - FID_HALF)          # (70, 1684)

# Kích thước ảnh sau khi warp theo đúng tâm 4 mốc Fiducial
WARP_ORIGIN_X = FID_TL[0]                  # 70
WARP_ORIGIN_Y = FID_TL[1]                  # 70
WARP_W = FID_TR[0] - FID_TL[0]             # 1100
WARP_H = FID_BL[1] - FID_TL[1]             # 1614

# Dấu mốc bất đối xứng kiểm tra chiều xoay 180° (hình tròn đen đặc gần TL, đối xứng BR để trắng)
ORIENT_ANCHOR_SHEET = (FID_TL[0] + 58, FID_TL[1] + 18)     # (128, 88)
ORIENT_ANCHOR_RADIUS = 11
ORIENT_ANCHOR_WARP = (
    ORIENT_ANCHOR_SHEET[0] - WARP_ORIGIN_X,
    ORIENT_ANCHOR_SHEET[1] - WARP_ORIGIN_Y,
)  # (58, 18)
ORIENT_OPPOSITE_WARP = (
    WARP_W - 1 - ORIENT_ANCHOR_WARP[0],
    WARP_H - 1 - ORIENT_ANCHOR_WARP[1],
)  # (1041, 1595)

OPTIONS = ["A", "B", "C", "D"]
DIGITS = [str(d) for d in range(10)]

# ---------------------------------------------------------------- Lưới SBD & Mã đề cố định
SBD_DIGITS = 6
SBD_COL_X = [618 + c * 45 for c in range(SBD_DIGITS)]      # 6 cột: 618..843
SBD_ROW_Y = [292 + d * 28 for d in range(10)]              # 10 hàng 0..9: 292..544
SBD_BUBBLE_R = 10

EXAM_CODE_DIGITS = 3
EXAM_CODE_COL_X = [956 + c * 52 for c in range(EXAM_CODE_DIGITS)]  # 3 cột: 956, 1008, 1060
EXAM_CODE_ROW_Y = [292 + d * 28 for d in range(10)]                # 10 hàng 0..9: 292..544
EXAM_CODE_BUBBLE_R = 10


@dataclass(frozen=True)
class QuestionGeometry:
    """Toạ độ 1 câu hỏi trên ảnh phiếu gốc (sheet coordinates)."""
    number: int
    label_x: int
    y: int
    option_xs: Tuple[int, int, int, int]
    radius: int


@dataclass(frozen=True)
class SheetTemplate:
    """Đặc tả hoàn chỉnh của một mẫu phiếu Smart OMR."""
    template_id: str
    display_name: str
    num_questions: int
    num_columns: int
    rows_per_col: int
    bubble_r: int
    questions: Tuple[QuestionGeometry, ...]

    @property
    def sheet_size(self) -> Tuple[int, int]:
        return (SHEET_W, SHEET_H)

    @property
    def warp_size(self) -> Tuple[int, int]:
        return (WARP_W, WARP_H)

    def to_warp_coord(self, x: int, y: int) -> Tuple[int, int]:
        """Quy đổi toạ độ từ hệ phiếu gốc sang hệ ảnh đã warp theo 4 Fiducial."""
        return (x - WARP_ORIGIN_X, y - WARP_ORIGIN_Y)


def _build_questions(
    num_questions: int,
    num_columns: int,
    y0: int,
    dy: int,
    bubble_r: int,
) -> Tuple[QuestionGeometry, ...]:
    rows_per_col = num_questions // num_columns
    if num_columns == 1:
        col_specs = [(335, (490, 595, 700, 805))]
    else:
        col_specs = [
            (145, (275, 355, 435, 515)),
            (665, (795, 875, 955, 1035)),
        ]

    items: List[QuestionGeometry] = []
    q_num = 1
    for col_idx in range(num_columns):
        label_x, opt_xs = col_specs[col_idx]
        for row_idx in range(rows_per_col):
            items.append(
                QuestionGeometry(
                    number=q_num,
                    label_x=label_x,
                    y=y0 + row_idx * dy,
                    option_xs=opt_xs,
                    radius=bubble_r,
                )
            )
            q_num += 1
    return tuple(items)


TEMPLATES: Dict[str, SheetTemplate] = {
    "10_cau": SheetTemplate(
        template_id="10_cau",
        display_name="10 câu (1 cột)",
        num_questions=10,
        num_columns=1,
        rows_per_col=10,
        bubble_r=18,
        questions=_build_questions(10, 1, y0=690, dy=86, bubble_r=18),
    ),
    "20_cau": SheetTemplate(
        template_id="20_cau",
        display_name="20 câu (2 cột × 10)",
        num_questions=20,
        num_columns=2,
        rows_per_col=10,
        bubble_r=17,
        questions=_build_questions(20, 2, y0=690, dy=86, bubble_r=17),
    ),
    "40_cau": SheetTemplate(
        template_id="40_cau",
        display_name="40 câu (2 cột × 20)",
        num_questions=40,
        num_columns=2,
        rows_per_col=20,
        bubble_r=14,
        questions=_build_questions(40, 2, y0=668, dy=46, bubble_r=14),
    ),
    "50_cau": SheetTemplate(
        template_id="50_cau",
        display_name="50 câu (2 cột × 25)",
        num_questions=50,
        num_columns=2,
        rows_per_col=25,
        bubble_r=13,
        questions=_build_questions(50, 2, y0=656, dy=38, bubble_r=13),
    ),
}


def get_template(template_id: str = "20_cau") -> SheetTemplate:
    """Lấy đối tượng SheetTemplate theo mã mẫu."""
    if template_id not in TEMPLATES:
        raise ValueError(
            f"Không hỗ trợ mẫu '{template_id}'. Các mẫu hợp lệ: {list(TEMPLATES.keys())}"
        )
    return TEMPLATES[template_id]


def list_templates() -> List[SheetTemplate]:
    """Trả về danh sách tất cả mẫu phiếu hỗ trợ."""
    return list(TEMPLATES.values())


def _draw_fiducial(img: np.ndarray, center: Tuple[int, int]) -> None:
    cx, cy = center
    cv2.rectangle(
        img,
        (cx - FID_HALF, cy - FID_HALF),
        (cx + FID_HALF, cy + FID_HALF),
        (0, 0, 0),
        -1,
    )


def _draw_bubble(img: np.ndarray, cx: int, cy: int, r: int, label: str) -> None:
    cv2.circle(img, (cx, cy), r, (30, 30, 30), 2, cv2.LINE_AA)
    font_scale = max(0.36, r * 0.034)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(
        img,
        label,
        (cx - tw // 2, cy + th // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (120, 120, 120),
        1,
        cv2.LINE_AA,
    )


def render_sheet(template: SheetTemplate) -> np.ndarray:
    """Sinh ảnh phiếu trắc nghiệm chuẩn A4 (BGR, 1240 x 1754) sẵn sàng in hoặc tô."""
    sheet = np.full((SHEET_H, SHEET_W, 3), 255, dtype=np.uint8)

    # 1. Vẽ 4 mốc định vị Fiducial ở 4 góc + dấu mốc bất đối xứng ở góc TL
    for corner in (FID_TL, FID_TR, FID_BR, FID_BL):
        _draw_fiducial(sheet, corner)
    cv2.circle(sheet, ORIENT_ANCHOR_SHEET, ORIENT_ANCHOR_RADIUS, (0, 0, 0), -1, cv2.LINE_AA)

    # 2. Tiêu đề phiếu (không dấu vì OpenCV Hershey font không hỗ trợ dấu tiếng Việt)
    title = "PHIEU TRA LOI TRAC NGHIEM - SMART OMR"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(
        sheet,
        title,
        ((SHEET_W - tw) // 2, 132),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    subtitle = f"MAU {template.num_questions} CAU  |  TO KIN O TRON BANG BUT CHI / BUT BI DEN"
    (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
    cv2.putText(
        sheet,
        subtitle,
        ((SHEET_W - sw) // 2, 164),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )

    # 3. Khu vực thông tin thí sinh (bên trái)
    cv2.rectangle(sheet, (115, 195), (560, 572), (60, 60, 60), 2)
    cv2.putText(
        sheet, "THONG TIN THI SINH", (135, 228),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA,
    )
    info_fields = [
        ("Ho va ten:", 280),
        ("Lop / Khoa:", 335),
        ("Mon thi:", 390),
        ("Ngay thi:", 445),
    ]
    for text, y in info_fields:
        cv2.putText(
            sheet, text, (135, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 1, cv2.LINE_AA,
        )
        cv2.line(sheet, (260, y + 4), (540, y + 4), (150, 150, 150), 1)

    cv2.putText(
        sheet, "HUONG DAN TO:", (135, 495),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2, cv2.LINE_AA,
    )
    cv2.putText(
        sheet, "Dung:", (135, 535),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA,
    )
    cv2.circle(sheet, (215, 530), 12, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.putText(
        sheet, "Sai:", (270, 535),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA,
    )
    cv2.circle(sheet, (330, 530), 12, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.line(sheet, (322, 522), (338, 538), (40, 40, 40), 2)
    cv2.line(sheet, (338, 522), (322, 538), (40, 40, 40), 2)
    cv2.circle(sheet, (380, 530), 12, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.circle(sheet, (380, 530), 4, (40, 40, 40), -1, cv2.LINE_AA)

    # 4. Khu vực lưới Số báo danh (SBD - 6 chữ số)
    cv2.rectangle(sheet, (580, 195), (885, 572), (60, 60, 60), 2)
    cv2.putText(
        sheet, "SO BAO DANH (SBD)", (625, 224),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2, cv2.LINE_AA,
    )
    for cx in SBD_COL_X:
        cv2.rectangle(sheet, (cx - 14, 238), (cx + 14, 266), (80, 80, 80), 1)
    for d, cy in enumerate(SBD_ROW_Y):
        cv2.putText(
            sheet, str(d), (590, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 80, 80), 1, cv2.LINE_AA,
        )
        for cx in SBD_COL_X:
            _draw_bubble(sheet, cx, cy, SBD_BUBBLE_R, str(d))

    # 5. Khu vực lưới Mã đề (3 chữ số)
    cv2.rectangle(sheet, (905, 195), (1125, 572), (60, 60, 60), 2)
    cv2.putText(
        sheet, "MA DE THI", (958, 224),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2, cv2.LINE_AA,
    )
    for cx in EXAM_CODE_COL_X:
        cv2.rectangle(sheet, (cx - 15, 238), (cx + 15, 266), (80, 80, 80), 1)
    for d, cy in enumerate(EXAM_CODE_ROW_Y):
        cv2.putText(
            sheet, str(d), (918, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 80, 80), 1, cv2.LINE_AA,
        )
        for cx in EXAM_CODE_COL_X:
            _draw_bubble(sheet, cx, cy, EXAM_CODE_BUBBLE_R, str(d))

    # 6. Khu vực lưới câu hỏi trắc nghiệm
    cv2.rectangle(sheet, (115, 595), (1125, 1615), (60, 60, 60), 2)
    cv2.putText(
        sheet, "PHAN TRA LOI TRAC NGHIEM", (135, 626),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2, cv2.LINE_AA,
    )

    if template.num_columns == 2:
        cv2.line(sheet, (620, 638), (620, 1600), (190, 190, 190), 1)

    # Nhãn cột A B C D phía trên mỗi cột câu hỏi
    seen_cols = set()
    for q in template.questions:
        if q.option_xs not in seen_cols:
            seen_cols.add(q.option_xs)
            header_y = q.y - max(24, q.radius + 12)
            for opt, ox in zip(OPTIONS, q.option_xs):
                cv2.putText(
                    sheet, opt, (ox - 6, header_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 2, cv2.LINE_AA,
                )

    for q in template.questions:
        # Kẻ sọc mờ xen kẽ mỗi 5 câu giúp thí sinh không tô nhầm dòng
        if (q.number - 1) % 5 == 0 and q.number > 1:
            sep_y = q.y - max(18, int(q.radius * 1.4))
            x_left = q.label_x - 10
            x_right = q.option_xs[-1] + q.radius + 14
            cv2.line(sheet, (x_left, sep_y), (x_right, sep_y), (225, 225, 225), 1)

        label_scale = 0.62 if template.num_questions <= 20 else 0.52
        cv2.putText(
            sheet,
            f"Cau {q.number:02d}",
            (q.label_x, q.y + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            label_scale,
            (0, 0, 0),
            2 if template.num_questions <= 20 else 1,
            cv2.LINE_AA,
        )
        for opt, ox in zip(OPTIONS, q.option_xs):
            _draw_bubble(sheet, ox, q.y, q.radius, opt)

    return sheet


def fill_synthetic_sheet(
    template: SheetTemplate,
    answers: Dict[int, List[str]],
    sbd: str = "123456",
    exam_code: str = "101",
    fill_intensity: int = 25,
    faint_questions: Dict[int, int] = None,
    base_sheet: np.ndarray = None,
) -> np.ndarray:
    """Tạo ảnh phiếu đã tô giả lập (dùng cho kiểm thử tự động & demo benchmark).

    Args:
        template: Mẫu phiếu.
        answers: Dict {số_câu (1-based): danh_sách_lựa_chọn}, ví dụ {1: ["A"], 2: ["B", "C"], 3: []}.
        sbd: Chuỗi 6 chữ số SBD (ký tự không phải số sẽ bỏ trống cột đó).
        exam_code: Chuỗi 3 chữ số Mã đề.
        fill_intensity: Độ đậm mực tô (0 = đen tuyệt đối, 140 = bút chì nhạt).
        faint_questions: Dict {số_câu: cường_độ_xám} để giả lập câu tô mờ hoặc vết tẩy.
        base_sheet: Ảnh phiếu trắng đã render sẵn (nếu truyền vào sẽ copy thay vì vẽ lại).
    """
    sheet = base_sheet.copy() if base_sheet is not None else render_sheet(template)
    faint_questions = faint_questions or {}

    # Tô SBD
    for col_idx, ch in enumerate(sbd[:SBD_DIGITS]):
        if ch.isdigit():
            d = int(ch)
            cx = SBD_COL_X[col_idx]
            cy = SBD_ROW_Y[d]
            cv2.circle(sheet, (cx, cy), SBD_BUBBLE_R - 1, (fill_intensity,) * 3, -1, cv2.LINE_AA)

    # Tô Mã đề
    for col_idx, ch in enumerate(exam_code[:EXAM_CODE_DIGITS]):
        if ch.isdigit():
            d = int(ch)
            cx = EXAM_CODE_COL_X[col_idx]
            cy = EXAM_CODE_ROW_Y[d]
            cv2.circle(sheet, (cx, cy), EXAM_CODE_BUBBLE_R - 1, (fill_intensity,) * 3, -1, cv2.LINE_AA)

    # Tô câu hỏi
    for q in template.questions:
        chosen = answers.get(q.number, [])
        color_val = faint_questions.get(q.number, fill_intensity)
        for opt in chosen:
            if opt in OPTIONS:
                ox = q.option_xs[OPTIONS.index(opt)]
                cv2.circle(sheet, (ox, q.y), q.radius - 2, (color_val,) * 3, -1, cv2.LINE_AA)

    return sheet


def export_sheet_pdf(template: SheetTemplate) -> bytes:
    """Xuất phiếu mẫu thành file PDF chuẩn khổ A4 (150 DPI) trực tiếp trong bộ nhớ."""
    bgr = render_sheet(template)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()
