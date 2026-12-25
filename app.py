"""
app.py - Giao diện Web Hệ thống Chấm thi Trắc nghiệm Thông minh (Smart OMR).

Cách chạy:
    pip install -r requirements.txt
    streamlit run app.py

Bốn tab chức năng chính:
    1. Tạo & In phiếu chuẩn (10 / 20 / 40 / 50 câu, SBD, Mã đề, 4 mốc Fiducial, PDF A4)
    2. Đáp án đa mã đề & Danh sách lớp (Quét phiếu đáp án gốc / Nhập tay / CSV / JSON)
    3. Chấm điểm & Duyệt lỗi (Đơn lẻ / Camera / So sánh A-B / Hàng loạt / Review Queue)
    4. Thống kê lớp & Phân tích đề (Phổ điểm, p-value, D-index, Trùng bài, Excel/ZIP)
"""

import sys
from pathlib import Path
from typing import Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import core_ops
from pipelines import omr as omr_pipeline
from pipelines import omr_analytics as analytics
from pipelines.omr_template import (
    OPTIONS,
    SheetTemplate,
    export_sheet_pdf,
    fill_synthetic_sheet,
    get_template,
    list_templates,
    render_sheet,
)


# ---------------------------------------------------------------------------
# GIAO DIỆN & THEME CSS
# ---------------------------------------------------------------------------
def inject_theme_css():
    """Bộ design tokens tối giản, tương phản cao (dark mode, WCAG 2.2 AA)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --font-primary: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif;
            --color-text-primary: oklch(0.92 0.004 286.32);
            --color-text-secondary: #ffffff;
            --color-text-tertiary: oklch(0.705 0.015 286.067);
            --color-accent: oklch(0.55 0.17 250);
            --color-accent-hover: oklch(0.61 0.18 250);
            --color-surface-base: #0b0e14;
            --color-surface-muted: rgba(34, 40, 52, 0.7);
            --color-surface-raised: #141923;
            --color-border-subtle: #2b3344;
            --radius-md: 8px;
            --radius-lg: 14px;
            --radius-pill: 9999px;
            --shadow-1: rgba(0, 0, 0, 0.35) 0px 8px 24px 0px;
            --motion-fast: 180ms cubic-bezier(0.2, 0.8, 0.2, 1);
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-primary);
            background-color: var(--color-surface-base);
            color: var(--color-text-primary);
        }

        .block-container {
            max-width: 1240px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background-color: var(--color-surface-raised);
            border-right: 1px solid var(--color-border-subtle);
        }

        .app-hero {
            background: linear-gradient(135deg, #141b2d 0%, #101622 100%);
            border: 1px solid var(--color-border-subtle);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-1);
            padding: 20px 26px;
            margin-bottom: 20px;
        }
        .app-hero-badge {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #ffffff;
            background: var(--color-accent);
            padding: 4px 11px;
            border-radius: var(--radius-pill);
            margin-bottom: 10px;
        }
        .app-hero h1 {
            font-size: 27px;
            font-weight: 700;
            line-height: 1.25;
            color: var(--color-text-secondary);
            margin: 0 0 6px 0;
        }
        .app-hero p {
            font-size: 14px;
            line-height: 22px;
            color: var(--color-text-tertiary);
            margin: 0;
        }

        [data-baseweb="tab-list"] {
            gap: 8px;
            background: var(--color-surface-raised);
            padding: 6px;
            border-radius: var(--radius-lg);
            border: 1px solid var(--color-border-subtle);
            border-bottom: none !important;
        }
        [data-baseweb="tab"] {
            border-radius: var(--radius-md) !important;
            padding: 8px 16px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            color: var(--color-text-tertiary) !important;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            background: var(--color-accent) !important;
            color: #ffffff !important;
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        [data-testid="stMetric"] {
            background: var(--color-surface-raised);
            border: 1px solid var(--color-border-subtle);
            border-radius: var(--radius-lg);
            padding: 12px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: var(--color-text-tertiary) !important;
            font-size: 12px !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--color-text-secondary) !important;
            font-size: 21px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# HÀM HỖ TRỢ SINH BỘ DEMO LỚP HỌC GIẢ LẬP (PHỤC VỤ THUYẾT TRÌNH)
# ---------------------------------------------------------------------------
def _apply_shadow_gradient(img: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Tạo bóng đổ gradient chéo giả lập chụp điện thoại dưới ánh sáng lệch."""
    h, w = img.shape[:2]
    x = np.linspace(1.0 - strength, 1.0, w, dtype=np.float32)
    y = np.linspace(1.0 - strength * 0.4, 1.0, h, dtype=np.float32)
    mask = np.outer(y, x)[:, :, None]
    return np.clip(img.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def _apply_perspective_tilt(img: np.ndarray, tilt: float = 0.05) -> np.ndarray:
    """Đặt tờ phiếu lên nền bàn tối và nghiêng phối cảnh nhẹ như chụp bằng điện thoại."""
    h, w = img.shape[:2]
    pad = 90
    canvas = np.full((h + 2 * pad, w + 2 * pad, 3), (45, 52, 62), dtype=np.uint8)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dx, dy = int(w * tilt), int(h * tilt * 0.6)
    dst = np.array(
        [
            [pad + dx, pad + dy],
            [pad + w - dx, pad],
            [pad + w, pad + h - dy],
            [pad, pad + h],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        img, M, (w + 2 * pad, h + 2 * pad), borderMode=cv2.BORDER_CONSTANT, borderValue=(45, 52, 62)
    )
    return warped


def _build_default_key(num_q: int, seed_offset: int = 0) -> str:
    pattern = "ABCDCADBACBDACDBACBD"
    return "".join(pattern[(i + seed_offset) % len(pattern)] for i in range(num_q))


def _generate_demo_classroom(template: SheetTemplate, answer_keys: Dict[str, str]):
    """Sinh 10 bài thi giả lập đa điều kiện + danh sách 12 sinh viên (có 2 bạn vắng thi)."""
    rng = np.random.default_rng(42)
    roster = {
        f"26010{i:01d}": {"sbd": f"26010{i:01d}", "ho_ten": name, "lop": "CNTT-K20"}
        for i, name in enumerate(
            [
                "Nguyễn Văn An", "Trần Thị Bình", "Lê Hoàng Cường", "Phạm Minh Dũng",
                "Hoàng Thị Hà", "Vũ Đức Huy", "Đặng Ngọc Lan", "Bùi Quang Minh",
                "Đỗ Thị Nga", "Ngô Quốc Phong", "Lý Thảo Quyên", "Trịnh Văn Sơn",
            ],
            start=1,
        )
    }
    # Đảm bảo có đủ 2 mã đề 101 và 102
    code_list = list(answer_keys.keys())
    if "101" not in answer_keys:
        answer_keys["101"] = _build_default_key(template.num_questions, 0)
    if "102" not in answer_keys:
        answer_keys["102"] = _build_default_key(template.num_questions, 2)

    demo_sheets = []
    # Tạo sẵn 1 bộ đáp án sai giống hệt nhau để demo tính năng Cảnh báo sao chép (SBD 260108 & 260109)
    key101 = answer_keys["101"]
    cheat_answers = {}
    for q in range(1, template.num_questions + 1):
        correct_opt = key101[q - 1]
        if q <= max(4, template.num_questions // 2):
            # Cùng chọn sai giống hệt nhau
            wrong_opt = OPTIONS[(OPTIONS.index(correct_opt) + 1) % 4]
            cheat_answers[q] = [wrong_opt]
        else:
            cheat_answers[q] = [correct_opt]

    # Chỉ sinh 10/12 thí sinh (2 bạn cuối vắng thi)
    sbds = list(roster.keys())[:10]
    for idx, sbd in enumerate(sbds):
        code = "101" if idx % 2 == 0 or idx in (7, 8) else "102"
        key = answer_keys[code]
        faint_map: Dict[int, int] = {}

        if idx in (7, 8):
            answers = {q: list(v) for q, v in cheat_answers.items()}
        else:
            # Mức học lực khác nhau (tỉ lệ đúng từ 40% đến 100%)
            acc_prob = [0.95, 0.85, 0.75, 0.65, 0.90, 0.55, 0.45, 0.50, 0.50, 0.80][idx]
            answers = {}
            for q in range(1, template.num_questions + 1):
                c_opt = key[q - 1]
                # Câu 3 cố tình làm câu rất khó / lỗi nhẹ để Item Analysis nổi bật
                if q == 3 and idx < 6:
                    answers[q] = [OPTIONS[(OPTIONS.index(c_opt) + 2) % 4]]
                elif rng.random() < acc_prob:
                    answers[q] = [c_opt]
                else:
                    wrong_choices = [o for o in OPTIONS if o != c_opt]
                    answers[q] = [str(rng.choice(wrong_choices))]

            # Cố tình tạo ca khó để demo Review Queue ở bài 2 và bài 4
            if idx == 1:
                answers[2] = ["A", "B"]  # tô 2 ô
            if idx == 3:
                faint_map[4] = 175       # tô chì quá mờ

        img = fill_synthetic_sheet(template, answers, sbd=sbd, exam_code=code, faint_questions=faint_map)

        # Áp biến dạng thực tế cho các bài khác nhau
        tag = "sach"
        if idx == 0:
            img = cv2.rotate(img, cv2.ROTATE_180)
            tag = "nguoc_180"
        elif idx == 2:
            img = _apply_shadow_gradient(img, strength=0.60)
            tag = "bong_do"
        elif idx == 4:
            img = _apply_perspective_tilt(img, tilt=0.04)
            tag = "nghieng_phoi_canh"
        elif idx == 6:
            img = _apply_shadow_gradient(_apply_perspective_tilt(img, tilt=0.03), strength=0.50)
            tag = "nghieng_bong_do"

        demo_sheets.append((f"bai_{idx + 1:02d}_{sbd}_{tag}.png", img))

    return demo_sheets, roster


# ---------------------------------------------------------------------------
# KHỞI TẠO TRẠNG THÁI ỨNG DỤNG
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Smart OMR — Hệ thống Chấm thi Trắc nghiệm", layout="wide")
inject_theme_css()

st.markdown(
    """
    <div class="app-hero">
        <span class="app-hero-badge">OpenCV · Computer Vision · Smart OMR</span>
        <h1>Hệ thống Chấm thi Trắc nghiệm Thông minh (Smart OMR)</h1>
        <p>Tạo phiếu chuẩn A4 có mốc định vị Fiducial · Chống bóng đổ & tự xoay 360° · Quét phiếu đáp án gốc · Duyệt lỗi thông minh · Phân tích đề thi chuẩn trắc nghiệm học.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "template_id" not in st.session_state:
    st.session_state["template_id"] = "20_cau"
if "answer_keys" not in st.session_state:
    st.session_state["answer_keys"] = {
        "101": _build_default_key(20, 0),
        "102": _build_default_key(20, 2),
    }
if "roster" not in st.session_state:
    st.session_state["roster"] = {}
if "batch_records" not in st.session_state:
    st.session_state["batch_records"] = []
if "current_step" not in st.session_state:
    st.session_state["current_step"] = 1
if "max_unlocked_step" not in st.session_state:
    st.session_state["max_unlocked_step"] = 1


# ---------------------------------------------------------------------------
# SIDEBAR: CẤU HÌNH TOÀN CỤC CHO SMART OMR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Cấu hình hệ thống OMR")
    templates = list_templates()
    tmpl_map = {t.display_name: t.template_id for t in templates}
    inv_tmpl_map = {t.template_id: t.display_name for t in templates}

    chosen_display = st.selectbox(
        "Mẫu phiếu trắc nghiệm",
        options=list(tmpl_map.keys()),
        index=list(tmpl_map.values()).index(st.session_state["template_id"]),
    )
    new_tmpl_id = tmpl_map[chosen_display]
    if new_tmpl_id != st.session_state["template_id"]:
        st.session_state["template_id"] = new_tmpl_id
        new_q = get_template(new_tmpl_id).num_questions
        # Tự động cập nhật độ dài đáp án mẫu nếu đang dùng độ dài cũ
        st.session_state["answer_keys"] = {
            "101": _build_default_key(new_q, 0),
            "102": _build_default_key(new_q, 2),
        }
        st.session_state["batch_records"] = []

    active_template: SheetTemplate = get_template(st.session_state["template_id"])

    score_scale = st.number_input("Thang điểm quy đổi", min_value=1.0, max_value=100.0, value=10.0, step=1.0)

    st.divider()
    st.subheader("Ngưỡng phân loại (Nâng cao)")
    low_thresh = st.slider(
        "Ngưỡng nhận tô (low_thresh)", min_value=0.08, max_value=0.40, value=0.18, step=0.01
    )
    high_thresh = st.slider(
        "Ngưỡng tô kín (high_thresh)", min_value=0.20, max_value=0.65, value=0.34, step=0.01
    )
    debug_roi = st.checkbox("Vẽ vòng ROI kiểm tra (debug)", value=False)
    unlock_all_steps = st.checkbox(
        "Mở khóa tự do cả 4 bước (Chế độ xem nhanh)",
        value=False,
        help="Bật nếu muốn nhảy nhanh tới bất kỳ bước nào khi trình diễn.",
    )

    st.divider()
    st.caption(
        f"Mẫu hiện tại: **{active_template.display_name}**\n\n"
        f"Số mã đề đã nạp: **{len(st.session_state['answer_keys'])}**\n\n"
        f"Danh sách lớp: **{len(st.session_state['roster'])}** thí sinh\n\n"
        f"Bài đã chấm hàng loạt: **{len(st.session_state['batch_records'])}**"
    )


# ---------------------------------------------------------------------------
# THANH TIẾN TRÌNH 4 BƯỚC (PROGRESS STEPPER WIZARD)
# ---------------------------------------------------------------------------
STEP_TITLES = [
    "1. Tạo & In phiếu",
    "2. Đáp án & Lớp",
    "3. Chấm & Duyệt lỗi",
    "4. Thống kê & Báo cáo",
]

# Tự động khóa lại Bước 3/4 nếu người dùng vừa xóa hết đáp án
if not st.session_state["answer_keys"] and not unlock_all_steps:
    st.session_state["max_unlocked_step"] = min(st.session_state["max_unlocked_step"], 2)
    if st.session_state["current_step"] > 2:
        st.session_state["current_step"] = 2

# Tự động mở khóa Bước 4 khi đã có kết quả chấm hàng loạt
if st.session_state["batch_records"]:
    st.session_state["max_unlocked_step"] = max(st.session_state["max_unlocked_step"], 4)

effective_max_step = 4 if unlock_all_steps else st.session_state["max_unlocked_step"]
current_step = st.session_state["current_step"]

st.progress(
    current_step / 4.0,
    text=f"Tiến trình chấm thi: Bước {current_step} / 4 — {STEP_TITLES[current_step - 1]}",
)

step_cols = st.columns(4)
for idx, title in enumerate(STEP_TITLES, start=1):
    with step_cols[idx - 1]:
        is_current = idx == current_step
        is_done = idx < current_step
        is_locked = idx > effective_max_step

        if is_done:
            btn_label = f"✓ {title}"
        elif is_current:
            btn_label = f"● {title}"
        elif is_locked:
            btn_label = f"🔒 {title}"
        else:
            btn_label = f"○ {title}"

        if st.button(
            btn_label,
            key=f"stepper_btn_{idx}",
            type="primary" if is_current else "secondary",
            disabled=is_locked,
            width="stretch",
        ):
            st.session_state["current_step"] = idx
            st.rerun()

st.divider()


# ===========================================================================
# BƯỚC 1: TẠO & IN PHIẾU CHUẨN A4
# ===========================================================================
if current_step == 1:
    st.subheader(f"Thiết kế phiếu trắc nghiệm chuẩn A4 — {active_template.display_name}")

    col_info, col_prev = st.columns([1, 1.35])
    blank_sheet = render_sheet(active_template)
    blank_png = core_ops.image_to_png_bytes(blank_sheet) or b""
    blank_pdf = export_sheet_pdf(active_template)

    with col_info:
        st.markdown(
            """
            **Cấu trúc phiếu chuẩn Smart OMR:**
            - Khổ chuẩn **A4 (1240 × 1754 px @ 150 DPI)**.
            - **4 mốc định vị Fiducial** đen đặc ở 4 góc + **1 chấm định hướng bất đối xứng** ở góc trên-trái → tự căn phối cảnh và xoay đúng chiều dù chụp ngược 180° hay xoay ngang 90°.
            - **Lưới Số báo danh (6 chữ số)** & **Mã đề thi (3 chữ số)**.
            - Đường kẻ chia nhóm mỗi 5 câu giúp thí sinh không tô nhầm hàng.
            """
        )

        st.download_button(
            "Tải phiếu mẫu dạng PDF chuẩn A4 (Sẵn sàng in)",
            data=blank_pdf,
            file_name=f"phieu_omr_{active_template.template_id}_A4.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
        st.download_button(
            "Tải phiếu mẫu dạng ảnh PNG",
            data=blank_png,
            file_name=f"phieu_omr_{active_template.template_id}.png",
            mime="image/png",
            width="stretch",
        )

        st.divider()
        st.markdown("**Tải nhanh ảnh phiếu đã tô giả lập (để test ngay):**")
        sample_key = next(iter(st.session_state["answer_keys"].values()), _build_default_key(active_template.num_questions))
        sample_code = next(iter(st.session_state["answer_keys"].keys()), "101")
        sample_ans = {i + 1: [sample_key[i]] for i in range(active_template.num_questions)}
        sample_filled = fill_synthetic_sheet(active_template, sample_ans, sbd="260101", exam_code=sample_code)
        sample_hard = _apply_shadow_gradient(cv2.rotate(sample_filled, cv2.ROTATE_180), strength=0.60)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Ảnh tô đúng 100% (sạch)",
                data=core_ops.image_to_png_bytes(sample_filled) or b"",
                file_name=f"demo_clean_{active_template.template_id}.png",
                mime="image/png",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Ảnh ngược 180° + bóng đổ",
                data=core_ops.image_to_png_bytes(sample_hard) or b"",
                file_name=f"demo_shadow_180_{active_template.template_id}.png",
                mime="image/png",
                width="stretch",
            )

    with col_prev:
        st.caption("Xem trước phiếu trắc nghiệm mẫu")
        st.image(blank_sheet, channels="BGR", width="stretch")

    st.divider()
    _, nav1_next = st.columns([2.2, 1])
    with nav1_next:
        if st.button(
            "Xác nhận mẫu phiếu & Sang Bước 2 →",
            type="primary",
            width="stretch",
            key="next_from_step1",
        ):
            st.session_state["max_unlocked_step"] = max(st.session_state["max_unlocked_step"], 2)
            st.session_state["current_step"] = 2
            st.rerun()


# ===========================================================================
# BƯỚC 2: QUẢN LÝ ĐÁP ÁN ĐA MÃ ĐỀ & DANH SÁCH LỚP
# ===========================================================================
elif current_step == 2:
    col_key_mgmt, col_roster = st.columns([1.3, 1])

    with col_key_mgmt:
        st.subheader("Quản lý Bộ đáp án theo Mã đề")

        # --- TÍNH NĂNG ĐIỂM SÁNG: QUÉT PHIẾU ĐÁP ÁN GỐC ---
        with st.expander("Quét phiếu đáp án gốc (Scan Master Key Sheet) — Không cần gõ tay!", expanded=True):
            st.caption(
                "Giáo viên chỉ cần tô đáp án đúng + Mã đề lên 1 tờ phiếu mẫu rồi tải lên đây, "
                "hệ thống sẽ tự động đọc ra chuỗi đáp án chuẩn."
            )
            master_file = st.file_uploader(
                "Tải ảnh phiếu đáp án gốc (.jpg / .png)",
                type=["jpg", "jpeg", "png"],
                key="master_key_uploader",
            )
            if master_file is not None:
                m_img = core_ops.bytes_to_image(master_file.getvalue())
                if m_img is not None:
                    m_res = omr_pipeline.extract_answer_key_from_sheet(
                        m_img, active_template, low_thresh=low_thresh, high_thresh=high_thresh
                    )
                    if not m_res["found"]:
                        st.error("Không tìm thấy 4 mốc định vị trên ảnh phiếu đáp án gốc.")
                    else:
                        mc1, mc2 = st.columns([1.2, 1])
                        with mc1:
                            st.success(
                                f"Đã quét xong trong {m_res['elapsed_ms']} ms — "
                                f"Mã đề đọc được: **{m_res['exam_code']}**"
                            )
                            scanned_code = st.text_input("Xác nhận Mã đề", value=m_res["exam_code"], key="scan_code_in")
                            scanned_key = st.text_input(
                                f"Chuỗi đáp án trích xuất ({active_template.num_questions} câu)",
                                value=m_res["answer_key"],
                                key="scan_key_in",
                            )
                            if m_res["uncertain_questions"]:
                                st.warning(f"Các câu chưa rõ (ký tự '?'): {m_res['uncertain_questions']}. Hãy sửa trực tiếp ở ô trên.")
                            if st.button("Lưu làm đáp án chuẩn cho Mã đề này", type="primary"):
                                clean_k = scanned_key.strip().upper()
                                if len(clean_k) == active_template.num_questions and all(c in "ABCD" for c in clean_k):
                                    st.session_state["answer_keys"][scanned_code.strip()] = clean_k
                                    st.success(f"Đã lưu đáp án cho Mã đề {scanned_code.strip()}!")
                                else:
                                    st.error(f"Đáp án phải có đúng {active_template.num_questions} ký tự A/B/C/D.")
                        with mc2:
                            st.image(m_res["annotated"], channels="BGR", width="stretch")

        st.markdown("#### Nhập tay / Nhập từ file CSV hoặc JSON")
        km1, km2, km3 = st.columns([0.8, 2.2, 0.8])
        with km1:
            add_code = st.text_input("Mã đề (3 số)", value="103", max_chars=6)
        with km2:
            add_key = st.text_input(
                f"Chuỗi {active_template.num_questions} đáp án (A/B/C/D)",
                value=_build_default_key(active_template.num_questions, 1),
            )
        with km3:
            st.write("")
            st.write("")
            if st.button("Thêm / Cập nhật", width="stretch"):
                ck = add_key.strip().upper().replace(" ", "")
                if len(ck) != active_template.num_questions or not all(c in "ABCD" for c in ck):
                    st.error(f"Phải đủ {active_template.num_questions} ký tự A/B/C/D.")
                else:
                    st.session_state["answer_keys"][add_code.strip()] = ck
                    st.success(f"Đã lưu Mã đề {add_code.strip()}.")

        key_file = st.file_uploader("Hoặc tải file đáp án (.csv / .json)", type=["csv", "json"], key="key_file_up")
        if key_file is not None:
            try:
                if key_file.name.endswith(".json"):
                    imported = analytics.parse_answer_keys_json(key_file.getvalue())
                else:
                    imported = analytics.parse_answer_keys_csv(key_file.getvalue())
                valid_imported = {
                    k: v for k, v in imported.items() if len(v) == active_template.num_questions
                }
                if valid_imported:
                    st.session_state["answer_keys"].update(valid_imported)
                    st.success(f"Đã nạp {len(valid_imported)} mã đề hợp lệ: {list(valid_imported.keys())}")
                else:
                    st.warning(f"Không có mã đề nào khớp độ dài {active_template.num_questions} câu.")
            except Exception as exc:
                st.error(f"Lỗi đọc file đáp án: {exc}")

        st.markdown("#### Bảng đáp án hiện có")
        if st.session_state["answer_keys"]:
            df_keys = pd.DataFrame(
                [{"Mã đề": k, "Số câu": len(v), "Đáp án": v} for k, v in st.session_state["answer_keys"].items()]
            )
            st.dataframe(df_keys, width="stretch", hide_index=True)

            del_c1, del_c2, del_c3 = st.columns([1.8, 1, 1])
            with del_c1:
                selected_to_delete = st.multiselect(
                    "Chọn 1 hoặc nhiều Mã đề để xóa",
                    options=list(st.session_state["answer_keys"].keys()),
                    placeholder="Chọn mã đề cần xóa...",
                    label_visibility="collapsed",
                    key="del_keys_multiselect",
                )
            with del_c2:
                if st.button(
                    f"Xóa đã chọn ({len(selected_to_delete)})",
                    disabled=len(selected_to_delete) == 0,
                    width="stretch",
                    key="btn_del_selected_keys",
                ):
                    for code_del in selected_to_delete:
                        st.session_state["answer_keys"].pop(code_del, None)
                    st.rerun()
            with del_c3:
                if st.button("Xóa tất cả", width="stretch", key="btn_del_all_keys"):
                    st.session_state["answer_keys"] = {}
                    st.rerun()
        else:
            st.info("Hiện chưa có bộ đáp án nào. Hãy thêm tay, nhập CSV/JSON hoặc quét phiếu đáp án gốc ở trên.")

    with col_roster:
        st.subheader("Danh sách lớp (Roster Mapping)")
        st.caption(
            "Tải lên file CSV gồm các cột: `sbd, ho_ten, lop` để tự động ghép Họ tên sinh viên "
            "vào bảng điểm và phát hiện thí sinh vắng thi."
        )
        roster_file = st.file_uploader("Tải danh sách lớp (.csv)", type=["csv"], key="roster_up")
        if roster_file is not None:
            parsed_roster = analytics.parse_roster_csv(roster_file.getvalue())
            st.session_state["roster"] = parsed_roster
            st.success(f"Đã nạp {len(parsed_roster)} thí sinh vào danh sách lớp.")

        if st.session_state["roster"]:
            df_roster = pd.DataFrame(list(st.session_state["roster"].values()))
            df_roster.columns = ["SBD", "Họ và tên", "Lớp"]
            st.dataframe(df_roster, width="stretch", hide_index=True, height=340)
            if st.button("Xóa danh sách lớp", width="stretch", key="btn_clear_roster"):
                st.session_state["roster"] = {}
                st.rerun()
        else:
            st.info("Chưa nạp danh sách lớp (tuỳ chọn — có thể nạp tự động khi bấm Demo Lớp học ở Bước 3).")

    st.divider()
    nav2_prev, _, nav2_next = st.columns([1, 1.2, 1])
    with nav2_prev:
        if st.button("← Quay lại Bước 1", width="stretch", key="prev_from_step2"):
            st.session_state["current_step"] = 1
            st.rerun()
    with nav2_next:
        has_keys = len(st.session_state["answer_keys"]) > 0
        if st.button(
            "Xác nhận Đáp án & Sang Bước 3 →",
            type="primary",
            disabled=not has_keys,
            width="stretch",
            key="next_from_step2",
        ):
            st.session_state["max_unlocked_step"] = max(st.session_state["max_unlocked_step"], 3)
            st.session_state["current_step"] = 3
            st.rerun()
        if not has_keys:
            st.caption("Cần ít nhất 1 bộ đáp án để mở khóa Bước 3.")


# ===========================================================================
# BƯỚC 3: CHẤM ĐIỂM (ĐƠN LẺ / CAMERA / A-B & HÀNG LOẠT + REVIEW QUEUE)
# ===========================================================================
elif current_step == 3:
    grade_mode = st.radio(
        "Chọn chế độ chấm bài",
        options=[
            "Chấm đơn lẻ / Camera (Có so sánh A/B & X-Ray Inspector)",
            "Chấm hàng loạt cả lớp (Batch Grading + Hàng đợi duyệt lỗi)",
        ],
        horizontal=True,
    )

    # ---------------- CHẾ ĐỘ 1: ĐƠN LẺ / CAMERA + SO SÁNH A/B ----------------
    if grade_mode.startswith("Chấm đơn lẻ"):
        src_col, opt_col = st.columns([1.4, 1])
        with src_col:
            input_src = st.radio("Nguồn ảnh bài thi", ["Tải ảnh từ máy", "Chụp trực tiếp bằng Camera"], horizontal=True)
        with opt_col:
            enable_ab = st.checkbox(
                "Bật So sánh A/B (Otsu cũ vs Smart OMR mới)",
                value=True,
                help="Hiển thị song song kết quả thuật toán cũ và mới trên cùng một ảnh.",
            )

        single_bytes = None
        single_name = "camera_capture.png"
        if input_src == "Tải ảnh từ máy":
            up_single = st.file_uploader("Tải ảnh phiếu đã tô (.jpg / .png)", type=["jpg", "jpeg", "png"], key="single_up")
            if up_single is not None:
                single_bytes = up_single.getvalue()
                single_name = up_single.name
        else:
            cam_img = st.camera_input("Đưa phiếu trắc nghiệm vào khung hình và bấm chụp")
            if cam_img is not None:
                single_bytes = cam_img.getvalue()

        if single_bytes is not None and not st.session_state["answer_keys"]:
            st.warning("Chưa có bộ đáp án nào. Hãy sang **Tab 2** để thêm, nhập CSV/JSON hoặc quét phiếu đáp án gốc trước khi chấm.")
        elif single_bytes is not None:
            bgr = core_ops.bytes_to_image(single_bytes)
            if bgr is None:
                st.error("Không thể giải mã ảnh đầu vào.")
            else:
                # Đọc trước Mã đề (không cần key) để tự chọn bộ đáp án khớp
                probe = omr_pipeline.grade_smart_sheet(
                    bgr, key=None, template=active_template, mode="smart",
                    low_thresh=low_thresh, high_thresh=high_thresh,
                )
                detected_code = probe.get("exam_code", "???")
                available_codes = list(st.session_state["answer_keys"].keys())
                default_idx = available_codes.index(detected_code) if detected_code in available_codes else 0

                chosen_code = st.selectbox(
                    f"Mã đề áp dụng chấm (Hệ thống tự đọc được: {detected_code})",
                    options=available_codes,
                    index=default_idx,
                )
                active_key = st.session_state["answer_keys"][chosen_code]

                res_smart = omr_pipeline.grade_smart_sheet(
                    bgr, key=active_key, template=active_template, mode="smart",
                    low_thresh=low_thresh, high_thresh=high_thresh,
                    score_scale=score_scale, debug=debug_roi, return_steps=True,
                )

                if not res_smart["found"]:
                    st.error("Không dò được 4 mốc định vị Fiducial ở 4 góc phiếu. Hãy chụp rõ đủ 4 góc tờ giấy.")
                    st.image(bgr, channels="BGR", width="stretch")
                else:
                    m1, m2, m3, m4, m5, m6 = st.columns(6)
                    m1.metric("Điểm quy đổi", f"{res_smart['scaled_score']} / {score_scale:g}")
                    m2.metric("Số câu đúng", f"{res_smart['score']} / {res_smart['total']}")
                    m3.metric("SBD", res_smart["sbd"])
                    m4.metric("Mã đề", res_smart["exam_code"])
                    m5.metric("Tự xoay góc", f"{res_smart['rotation_corrected']}°")
                    m6.metric("Tin cậy / Tốc độ", f"{res_smart['avg_confidence']}% · {res_smart['elapsed_ms']}ms")

                    if enable_ab:
                        res_old = omr_pipeline.grade_smart_sheet(
                            bgr, key=active_key, template=active_template, mode="baseline_otsu",
                            low_thresh=0.20, high_thresh=0.50,
                            score_scale=score_scale, debug=debug_roi, return_steps=False,
                        )
                        st.markdown("#### So sánh trực tiếp A/B: Baseline (Otsu cũ) vs Smart OMR (Mới)")
                        ab1, ab2 = st.columns(2)
                        with ab1:
                            st.warning(
                                f"**Baseline Otsu cũ:** {res_old['score']}/{res_old['total']} câu "
                                f"({res_old['scaled_score']}/{score_scale:g} điểm) · Không tự xoay"
                            )
                            st.image(res_old["annotated"], channels="BGR", width="stretch")
                        with ab2:
                            st.success(
                                f"**Smart OMR mới:** {res_smart['score']}/{res_smart['total']} câu "
                                f"({res_smart['scaled_score']}/{score_scale:g} điểm) · Tự xoay {res_smart['rotation_corrected']}°"
                            )
                            st.image(res_smart["annotated"], channels="BGR", width="stretch")
                    else:
                        c_img, c_tbl = st.columns([1.1, 1])
                        with c_img:
                            st.image(res_smart["annotated"], channels="BGR", width="stretch")
                            st.download_button(
                                "Tải ảnh bài đã chấm (.png)",
                                data=core_ops.image_to_png_bytes(res_smart["annotated"]) or b"",
                                file_name=f"graded_{Path(single_name).stem}.png",
                                mime="image/png",
                                width="stretch",
                            )
                        with c_tbl:
                            st.dataframe(
                                [
                                    {
                                        "Câu": d["cau"],
                                        "Chọn": d["chon"],
                                        "Đáp án": d["dap_an"],
                                        "Trạng thái": d["trang_thai"],
                                        "Tin cậy (%)": d["confidence"],
                                        "Cờ": d["flag"] or "-",
                                    }
                                    for d in res_smart["details"]
                                ],
                                width="stretch",
                                hide_index=True,
                                height=520,
                            )

                    # X-RAY INSPECTOR: 6 TẦNG ẢNH XỬ LÝ CV
                    if res_smart.get("steps"):
                        with st.expander("X-Ray Inspector: Xem 6 bước xử lý Computer Vision trung gian"):
                            steps = res_smart["steps"]
                            r1c1, r1c2, r1c3 = st.columns(3)
                            with r1c1:
                                st.caption("1. Dò 4 mốc Fiducial")
                                st.image(steps["markers_detected"], channels="BGR", width="stretch")
                            with r1c2:
                                st.caption(f"2. Kéo phẳng & Tự xoay ({res_smart['rotation_corrected']}°)")
                                st.image(steps["warped"], channels="BGR", width="stretch")
                            with r1c3:
                                st.caption("3. Chuẩn hoá ánh sáng (Triệt bóng đổ)")
                                st.image(steps["illumination_norm"], width="stretch")

                            r2c1, r2c2, r2c3 = st.columns(3)
                            with r2c1:
                                st.caption("4. Nhị phân thích nghi đảo màu")
                                st.image(steps["binary"], width="stretch")
                            with r2c2:
                                st.caption("5. Bản đồ nhiệt mật độ tô (Heatmap)")
                                st.image(steps["heatmap"], channels="BGR", width="stretch")
                            with r2c3:
                                st.caption("6. Kết quả khoanh chấm cuối")
                                st.image(steps["annotated"], channels="BGR", width="stretch")

    # ---------------- CHẾ ĐỘ 2: CHẤM HÀNG LOẠT + REVIEW QUEUE ----------------
    else:
        b_col1, b_col2 = st.columns([2, 1])
        with b_col1:
            batch_files = st.file_uploader(
                "Tải lên nhiều ảnh bài thi cùng lúc (.jpg / .png)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="batch_up",
            )
        with b_col2:
            st.write("")
            st.write("")
            run_demo_btn = st.button(
                "Chạy Demo Lớp học (10 bài đa điều kiện)",
                type="primary",
                width="stretch",
                help="Tự động sinh 10 bài thi gồm ảnh ngược 180°, bóng đổ, nghiêng, tô 2 ô, tô mờ & cặp nghi vấn sao chép.",
            )

        def _run_batch(named_images: List):
            records = []
            keys_dict = st.session_state["answer_keys"]
            if not keys_dict:
                st.error("Chưa có bộ đáp án nào. Hãy sang Tab 2 thêm hoặc nạp đáp án trước khi chấm hàng loạt.")
                return
            fallback_code = next(iter(keys_dict.keys()))
            prog = st.progress(0.0, text="Đang chấm bài hàng loạt...")

            for idx, (fname, bgr_img) in enumerate(named_images):
                # Chấm thử để đọc Mã đề trước
                probe = omr_pipeline.grade_smart_sheet(
                    bgr_img, key=None, template=active_template, mode="smart",
                    low_thresh=low_thresh, high_thresh=high_thresh,
                )
                code = probe.get("exam_code", "???")
                if code in keys_dict:
                    use_key = keys_dict[code]
                    key_matched = True
                else:
                    use_key = keys_dict[fallback_code]
                    key_matched = False

                res = omr_pipeline.grade_smart_sheet(
                    bgr_img, key=use_key, template=active_template, mode="smart",
                    low_thresh=low_thresh, high_thresh=high_thresh,
                    score_scale=score_scale, debug=debug_roi, return_steps=False,
                )
                res["filename"] = fname
                res["key_matched"] = key_matched
                records.append(res)
                prog.progress((idx + 1) / max(1, len(named_images)), text=f"Đã chấm {idx + 1}/{len(named_images)} bài...")

            prog.empty()
            analytics.match_roster(records, st.session_state["roster"])
            st.session_state["batch_records"] = records

        if run_demo_btn:
            demo_imgs, demo_roster = _generate_demo_classroom(active_template, st.session_state["answer_keys"])
            st.session_state["roster"] = demo_roster
            _run_batch(demo_imgs)
            st.success("Đã hoàn tất chấm thử 10 bài thi demo kèm danh sách 12 sinh viên (2 bạn vắng thi)!")

        if batch_files and st.button(f"Bắt đầu chấm {len(batch_files)} bài vừa tải lên", type="primary"):
            decoded = []
            for f in batch_files:
                im = core_ops.bytes_to_image(f.getvalue())
                if im is not None:
                    decoded.append((f.name, im))
            _run_batch(decoded)
            st.success(f"Đã chấm xong {len(decoded)} bài thi!")

        records = st.session_state["batch_records"]
        if records:
            analytics.match_roster(records, st.session_state["roster"])
            st.markdown("#### Bảng kết quả chấm hàng loạt")
            st.dataframe(
                [
                    {
                        "Tệp": r.get("filename", ""),
                        "SBD": r.get("sbd", ""),
                        "Họ tên": r.get("student_name", "-"),
                        "Mã đề": r.get("exam_code", ""),
                        "Đúng": f"{r.get('score', 0)}/{r.get('total', 0)}",
                        "Điểm": r.get("scaled_score", 0.0),
                        "Tự xoay": f"{r.get('rotation_corrected', 0)}°",
                        "Tin cậy (%)": r.get("avg_confidence", 0.0),
                        "Cần duyệt": r.get("needs_review_count", 0),
                    }
                    for r in records
                ],
                width="stretch",
                hide_index=True,
            )

            # --- HUMAN-IN-THE-LOOP REVIEW QUEUE ---
            review_items = []
            for r_idx, r in enumerate(records):
                for d in r.get("details", []):
                    if d.get("needs_review"):
                        review_items.append((r_idx, r, d))

            st.divider()
            st.markdown(f"#### Hàng đợi duyệt thông minh (Human-in-the-Loop) — {len(review_items)} câu cần xem")
            if not review_items:
                st.success("Không còn câu nào bị cảnh báo mờ / tô nhiều ô / vết tẩy!")
            else:
                for item_idx, (r_idx, r, d) in enumerate(review_items):
                    with st.container(border=True):
                        rc1, rc2, rc3 = st.columns([1.4, 1.3, 1])
                        with rc1:
                            st.markdown(
                                f"**{r.get('filename')}** · SBD: `{r.get('sbd')}` · **Câu {d['cau']}** "
                                f"(`{d['flag'] or d['trang_thai']}` · Tin cậy {d['confidence']}%)"
                            )
                            strip = omr_pipeline.crop_question_strip(r.get("warped"), active_template, d["cau"])
                            if strip is not None:
                                st.image(strip, channels="BGR", width="stretch")
                        with rc2:
                            st.caption("Mật độ tối đo được (A, B, C, D):")
                            st.write(
                                " | ".join(
                                    f"**{opt}**: {val:.2f}" for opt, val in zip(OPTIONS, d["ratios"])
                                )
                            )
                            st.caption(f"Máy đoán: `{d['chon']}` · Đáp án đúng: `{d['dap_an']}`")
                        with rc3:
                            override_choice = st.selectbox(
                                "Chọn đáp án xác nhận",
                                options=["A", "B", "C", "D", "-"],
                                index=OPTIONS.index(d["chon"]) if d["chon"] in OPTIONS else 4,
                                key=f"rev_sel_{r_idx}_{d['cau']}_{item_idx}",
                            )
                            if st.button("Xác nhận & Tính lại điểm", key=f"rev_btn_{r_idx}_{d['cau']}_{item_idx}", type="primary"):
                                analytics.apply_manual_override(r, d["cau"], override_choice, score_scale=score_scale)
                                st.rerun()

    st.divider()
    nav3_prev, _, nav3_next = st.columns([1, 1.2, 1])
    with nav3_prev:
        if st.button("← Quay lại Bước 2", width="stretch", key="prev_from_step3"):
            st.session_state["current_step"] = 2
            st.rerun()
    with nav3_next:
        has_batch = len(st.session_state["batch_records"]) > 0
        if st.button(
            "Sang Bước 4: Thống kê & Báo cáo →",
            type="primary",
            disabled=(not has_batch and not unlock_all_steps),
            width="stretch",
            key="next_from_step3",
        ):
            st.session_state["max_unlocked_step"] = 4
            st.session_state["current_step"] = 4
            st.rerun()
        if not has_batch and not unlock_all_steps:
            st.caption("Hãy chấm hàng loạt (hoặc bấm Demo Lớp học) để mở khóa Bước 4.")


# ===========================================================================
# BƯỚC 4: THỐNG KÊ LỚP, PHÂN TÍCH ĐỀ (ITEM ANALYSIS) & XUẤT BÁO CÁO
# ===========================================================================
elif current_step == 4:
    records = st.session_state["batch_records"]
    if not records:
        st.info(
            "Chưa có dữ liệu bài thi hàng loạt. Hãy sang **Tab 3 → Chấm hàng loạt** "
            "(hoặc bấm **Chạy Demo Lớp học**) để xem thống kê và xuất báo cáo."
        )
    else:
        _, absent_students, duplicate_sbds = analytics.match_roster(records, st.session_state["roster"])
        stats = analytics.compute_class_stats(records, score_scale=score_scale)
        item_analysis = analytics.compute_item_analysis(records)
        suspicious_pairs = analytics.detect_suspicious_pairs(records)

        st.subheader("Tổng quan kết quả lớp thi")
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Số bài hợp lệ", stats["count"])
        k2.metric("Điểm trung bình", f"{stats['mean']} / {score_scale:g}")
        k3.metric("Trung vị / Độ lệch", f"{stats['median']} ± {stats['std']}")
        k4.metric("Cao nhất / Thấp nhất", f"{stats['max']} / {stats['min']}")
        k5.metric("Tỉ lệ đạt (≥ 50%)", f"{stats['pass_rate']}%")
        k6.metric("Tốc độ TB", f"{stats['avg_ms']} ms/bài")

        # Biểu đồ phổ điểm & Biểu đồ độ khó câu hỏi
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("#### Phổ điểm lớp học")
            scores_list = [r["scaled_score"] for r in records if r.get("found")]
            fig, ax = plt.subplots(figsize=(6, 3.6))
            fig.patch.set_facecolor("#141923")
            ax.set_facecolor("#141923")
            ax.hist(scores_list, bins=min(10, max(5, len(scores_list))), range=(0, score_scale), color="#4c8bf5", edgecolor="#0b0e14", alpha=0.9)
            ax.axvline(stats["mean"], color="#f59e0b", linestyle="--", linewidth=1.8, label=f"TB = {stats['mean']}")
            ax.set_xlabel("Điểm quy đổi", color="#e5e7eb")
            ax.set_ylabel("Số thí sinh", color="#e5e7eb")
            ax.tick_params(colors="#cbd5e1")
            for spine in ax.spines.values():
                spine.set_color("#334155")
            ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
            st.pyplot(fig)
            plt.close(fig)

        with ch2:
            st.markdown("#### Tỉ lệ làm đúng từng câu (p-value)")
            if item_analysis:
                q_nums = [row["cau"] for row in item_analysis]
                p_pcts = [row["ti_le_dung"] for row in item_analysis]
                colors = [
                    "#ef4444" if p < 30 else ("#22c55e" if p > 85 else "#38bdf8")
                    for p in p_pcts
                ]
                fig2, ax2 = plt.subplots(figsize=(6, 3.6))
                fig2.patch.set_facecolor("#141923")
                ax2.set_facecolor("#141923")
                ax2.bar(q_nums, p_pcts, color=colors, edgecolor="#0b0e14")
                ax2.axhline(30, color="#ef4444", linestyle=":", linewidth=1, label="Ngưỡng quá khó (30%)")
                ax2.axhline(85, color="#22c55e", linestyle=":", linewidth=1, label="Ngưỡng quá dễ (85%)")
                ax2.set_ylim(0, 105)
                ax2.set_xlabel("Câu số", color="#e5e7eb")
                ax2.set_ylabel("Tỉ lệ đúng (%)", color="#e5e7eb")
                ax2.tick_params(colors="#cbd5e1")
                for spine in ax2.spines.values():
                    spine.set_color("#334155")
                ax2.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
                st.pyplot(fig2)
                plt.close(fig2)

        # Bảng Phân tích câu hỏi chuẩn Trắc nghiệm học
        st.divider()
        st.markdown("#### Phân tích chất lượng đề thi (Psychometric Item Analysis)")
        st.caption(
            "**p-value**: tỉ lệ thí sinh làm đúng. **D-index**: hiệu tỉ lệ đúng giữa nhóm 27% điểm cao nhất và 27% điểm thấp nhất "
            "(nếu **D < 0**, sinh viên giỏi lại làm sai nhiều hơn sinh viên yếu → cần kiểm tra lại đề hoặc đáp án!)."
        )
        if item_analysis:
            st.dataframe(pd.DataFrame(item_analysis), width="stretch", hide_index=True)

        # Cảnh báo nghi vấn sao chép & Thí sinh vắng thi
        c_cheat, c_absent = st.columns(2)
        with c_cheat:
            st.markdown("#### Cảnh báo trùng đáp án sai bất thường")
            if suspicious_pairs:
                st.warning(f"Phát hiện {len(suspicious_pairs)} cặp bài thi có tỉ lệ trùng câu làm sai ≥ 80%:")
                st.dataframe(pd.DataFrame(suspicious_pairs), width="stretch", hide_index=True)
            else:
                st.success("Không phát hiện cặp bài thi nào trùng đáp án sai bất thường.")

        with c_absent:
            st.markdown("#### Đối chiếu Danh sách lớp (Vắng thi / Trùng SBD)")
            if duplicate_sbds:
                st.error(f"Cảnh báo trùng SBD giữa các bài thi: {', '.join(duplicate_sbds)}")
            if absent_students:
                st.warning(f"Có {len(absent_students)} thí sinh vắng thi (có trong danh sách nhưng không có bài):")
                st.dataframe(pd.DataFrame(absent_students), width="stretch", hide_index=True)
            elif st.session_state["roster"]:
                st.success("Đầy đủ 100% thí sinh trong danh sách lớp đã có bài thi.")
            else:
                st.caption("Nạp danh sách lớp ở Tab 2 để kích hoạt kiểm tra vắng thi.")

        # Xuất báo cáo Excel / CSV / ZIP
        st.divider()
        st.markdown("#### Xuất báo cáo & Lưu trữ")
        ex1, ex2, ex3 = st.columns(3)
        csv_bytes = analytics.export_gradebook_csv(records)
        xlsx_bytes = analytics.export_gradebook_xlsx(records, item_analysis, suspicious_pairs, absent_students)
        zip_bytes = analytics.export_graded_zip(records)

        with ex1:
            if xlsx_bytes is not None:
                st.download_button(
                    "Tải Báo cáo Excel nhiều sheet (.xlsx)",
                    data=xlsx_bytes,
                    file_name="bao_cao_cham_thi_smart_omr.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    width="stretch",
                )
            else:
                st.info("Cài thêm `openpyxl` để bật xuất Excel (.xlsx).")
        with ex2:
            st.download_button(
                "Tải Bảng điểm CSV (.csv)",
                data=csv_bytes,
                file_name="bang_diem_smart_omr.csv",
                mime="text/csv",
                width="stretch",
            )
        with ex3:
            st.download_button(
                "Tải toàn bộ ảnh bài đã chấm (.zip)",
                data=zip_bytes,
                file_name="anh_bai_thi_da_cham.zip",
                mime="application/zip",
                width="stretch",
            )

    st.divider()
    nav4_prev, _, nav4_reset = st.columns([1.2, 1, 1.2])
    with nav4_prev:
        if st.button("← Quay lại Bước 3 (Chấm thêm / Duyệt lỗi)", width="stretch", key="prev_from_step4"):
            st.session_state["current_step"] = 3
            st.rerun()
    with nav4_reset:
        if st.button("Bắt đầu đợt chấm mới (Về Bước 1)", width="stretch", key="reset_to_step1"):
            st.session_state["batch_records"] = []
            st.session_state["current_step"] = 1
            st.session_state["max_unlocked_step"] = 1
            st.rerun()
