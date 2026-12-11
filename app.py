"""
app.py - Giao diện Web All-in-One Document Utility (Streamlit).

Cách chạy:
    pip install -r requirements.txt
    streamlit run app.py

Ba chức năng chính trên 3 tab:
    1. Scan tài liệu (pipelines.scanner)
    2. Smart OCR (pipelines.ocr + Tesseract)
    3. Chấm trắc nghiệm tự động OMR (pipelines.omr)
"""

import csv
import hashlib
import io
import shutil
import sys
import time
from pathlib import Path

# Console Windows dùng cp1252, in tiếng Việt sẽ vỡ -> chuyển sang UTF-8 trước.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pytesseract
import streamlit as st
from docx import Document

import core_ops
from pipelines import ocr as ocr_pipeline
from pipelines import omr as omr_pipeline
from pipelines import scanner as scanner_pipeline


def find_tesseract():
    """Tự dò xem Tesseract được cài ở đâu trên máy.

    Trả về đường dẫn tới file thực thi Tesseract, hoặc None nếu chưa tìm thấy.
    """
    exe = "tesseract.exe" if sys.platform == "win32" else "tesseract"

    candidates = [
        shutil.which(exe),
        Path("C:/Program Files/Tesseract-OCR") / exe,
        Path("C:/Program Files (x86)/Tesseract-OCR") / exe,
        Path(__file__).resolve().parent / "tesseract" / exe,
        Path(__file__).resolve().parent.parent / "Tesseract-OCR" / exe,
    ]
    for path in candidates:
        if path and Path(path).exists():
            return str(path)
    return None


def make_docx_bytes(text):
    """Đóng gói nội dung thành file Word (.docx) trong bộ nhớ, không ghi xuống đĩa."""
    doc = Document()
    doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def to_csv_bytes(lines):
    """Đóng gói từng dòng OCR thành file CSV, có BOM UTF-8 để Excel hiển thị đúng tiếng Việt."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Dong"])
    writer.writerows([[ln] for ln in lines])
    return buffer.getvalue().encode("utf-8-sig")


@st.cache_data(show_spinner="Đang đọc chữ bằng Tesseract...")
def run_ocr_cached(image_bytes, tesseract_cmd, psm, lang):
    """Chạy tiền xử lý OCR và Tesseract, cache theo đủ bộ tham số đầu vào.

    Truyền (image_bytes, tesseract_cmd, psm, lang) vào hàm cache để khi đổi
    ảnh, đường dẫn Tesseract, --psm hoặc ngôn ngữ thì cache tự làm mới đúng.
    """
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    else:
        pytesseract.pytesseract.tesseract_cmd = "tesseract"

    img = core_ops.bytes_to_image(image_bytes)
    if img is None:
        return "", 0.0

    steps = ocr_pipeline.preprocess_with_steps(img)
    start = time.perf_counter()
    text = ocr_pipeline.read_text(steps["final"], lang=lang, psm=psm)
    elapsed = time.perf_counter() - start
    return text, elapsed


def inject_theme_css():
    """Áp dụng bộ design tokens (dark, clean, WCAG 2.2 AA focus-visible) cho giao diện Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --font-primary: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif;
            --color-text-primary: oklch(0.92 0.004 286.32);
            --color-text-secondary: #ffffff;
            --color-text-tertiary: oklch(0.705 0.015 286.067);
            --color-accent: oklch(0.525 0.162 25.44);
            --color-accent-hover: oklch(0.58 0.175 25.44);
            --color-surface-base: #000000;
            --color-surface-muted: oklab(0.274 0.00165715 -0.00576662 / 0.6);
            --color-surface-raised: oklch(0.21 0.006 285.885);
            --color-border-subtle: oklch(0.37 0.013 285.805);

            --radius-sm: 2.4px;
            --radius-md: 5px;
            --radius-lg: 13.6px;
            --radius-pill: 9999px;

            --shadow-1: rgba(255, 255, 255, 0.06) 0px 1px 0px 0px inset, rgba(0, 0, 0, 0.35) 0px 8px 24px 0px;
            --shadow-2: rgba(255, 255, 255, 0.06) 0px 1px 0px 0px inset, rgba(212, 72, 72, 0.267) 0px 8px 35.6px 0px;
            --shadow-3: oklch(0.37 0.013 285.805) 0px 0px 0px 1px inset;
            --motion-fast: 180ms cubic-bezier(0.2, 0.8, 0.2, 1);
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-primary);
            background-color: var(--color-surface-base);
            color: var(--color-text-primary);
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: var(--color-surface-raised);
            border-right: 1px solid var(--color-border-subtle);
        }

        /* Hero Header */
        .app-hero {
            background: var(--color-surface-raised);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-1), var(--shadow-3);
            padding: 20px 24px;
            margin-bottom: 20px;
        }
        .app-hero-badge {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--color-text-secondary);
            background: var(--color-accent);
            padding: 4px 10px;
            border-radius: var(--radius-pill);
            margin-bottom: 10px;
        }
        .app-hero h1 {
            font-size: 28px;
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

        /* Tabs */
        [data-baseweb="tab-list"] {
            gap: 8px;
            background: var(--color-surface-raised);
            padding: 6px;
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-3);
            border-bottom: none !important;
        }
        [data-baseweb="tab"] {
            border-radius: var(--radius-md) !important;
            padding: 8px 16px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            color: var(--color-text-tertiary) !important;
            transition: background-color var(--motion-fast), color var(--motion-fast);
        }
        [data-baseweb="tab"]:hover {
            color: var(--color-text-secondary) !important;
            background: var(--color-surface-muted) !important;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            background: var(--color-accent) !important;
            color: var(--color-text-secondary) !important;
            box-shadow: var(--shadow-2);
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* File Uploader Dropzone */
        [data-testid="stFileUploaderDropzone"] {
            background: var(--color-surface-raised) !important;
            border: 1px dashed var(--color-border-subtle) !important;
            border-radius: var(--radius-lg) !important;
            padding: 16px !important;
            transition: border-color var(--motion-fast), box-shadow var(--motion-fast);
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--color-accent) !important;
            box-shadow: var(--shadow-1);
        }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            border-radius: var(--radius-md) !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            transition: all var(--motion-fast) !important;
            border: 1px solid var(--color-border-subtle) !important;
            background-color: var(--color-surface-raised) !important;
            color: var(--color-text-primary) !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--color-text-tertiary) !important;
            color: var(--color-text-secondary) !important;
            box-shadow: var(--shadow-1);
        }
        .stButton > button[kind="primary"] {
            background-color: var(--color-accent) !important;
            border-color: var(--color-accent) !important;
            color: var(--color-text-secondary) !important;
            box-shadow: var(--shadow-2) !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: var(--color-accent-hover) !important;
            border-color: var(--color-accent-hover) !important;
        }

        /* Metric cards & Expander */
        [data-testid="stMetric"] {
            background: var(--color-surface-raised);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-1), var(--shadow-3);
            padding: 12px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: var(--color-text-tertiary) !important;
            font-size: 12px !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--color-text-secondary) !important;
            font-size: 20px !important;
        }
        [data-testid="stExpander"] {
            background: var(--color-surface-raised);
            border: none !important;
            border-radius: var(--radius-lg) !important;
            box-shadow: var(--shadow-3);
        }

        /* Inputs & Textarea */
        .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
            background-color: var(--color-surface-raised) !important;
            color: var(--color-text-primary) !important;
            border-color: var(--color-border-subtle) !important;
            border-radius: var(--radius-md) !important;
        }

        /* Accessibility: WCAG 2.2 AA Focus-Visible */
        button:focus-visible, input:focus-visible, textarea:focus-visible, [tabindex]:focus-visible {
            outline: 2px solid var(--color-text-secondary) !important;
            outline-offset: 2px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# CẤU HÌNH TRANG & SIDEBAR
# ---------------------------------------------------------------------------
st.set_page_config(page_title="All-in-One Document Utility", layout="wide")
inject_theme_css()
st.markdown(
    """
    <div class="app-hero">
        <span class="app-hero-badge">OpenCV · Tesseract · Streamlit</span>
        <h1>All-in-One Document Utility</h1>
        <p>Xử lý tài liệu trực tiếp trong bộ nhớ: Kéo phẳng phối cảnh · Smart OCR · Chấm trắc nghiệm OMR.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []
if "scanned_ocr_bytes" not in st.session_state:
    st.session_state["scanned_ocr_bytes"] = None
if "scanned_ocr_name" not in st.session_state:
    st.session_state["scanned_ocr_name"] = None

detected_tesseract = find_tesseract()

with st.sidebar:
    st.header("Cấu hình Tesseract")
    tesseract_cmd = st.text_input(
        "Đường dẫn tesseract.exe",
        value=detected_tesseract or "",
        help="Đã tự động dò. Để trống = dùng lệnh 'tesseract' trong PATH.",
    )
    if not tesseract_cmd and not shutil.which("tesseract"):
        st.error("Chưa tìm thấy Tesseract trên máy này.")
        st.info(
            "Cài tại: https://github.com/tesseract-ocr/tesseract "
            "(chọn thêm gói ngôn ngữ Vietnamese `vie`), sau đó Rerun."
        )

    st.divider()
    st.markdown(
        "**Quy trình gợi ý:**\n"
        "1. Chụp tờ giấy -> kéo phẳng ở **Tab 1**.\n"
        "2. Bấm chuyển ảnh sang **Tab 2** để đọc chữ.\n"
        "3. Tải phiếu mẫu và chấm điểm ở **Tab 3**."
    )

if tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

# ---------------------------------------------------------------------------
# 3 TAB CHỨC NĂNG CHÍNH
# ---------------------------------------------------------------------------
tab_scan, tab_ocr, tab_omr = st.tabs(
    ["1. Scan tài liệu", "2. Smart OCR", "3. Chấm trắc nghiệm (OMR)"]
)


# ===========================================================================
# TAB 1: SCAN TÀI LIỆU
# ===========================================================================
with tab_scan:
    st.subheader("Quét và kéo phẳng tài liệu")
    scan_file = st.file_uploader(
        "Tải ảnh chụp tài liệu (.jpg / .jpeg / .png)",
        type=["jpg", "jpeg", "png"],
        key="scan_uploader",
    )

    c_canny, c_opt, c_block, c_val = st.columns([2, 1.4, 1, 1])
    with c_canny:
        canny_low, canny_high = st.slider(
            "Ngưỡng Canny (low, high)",
            min_value=0,
            max_value=255,
            value=(75, 200),
            step=5,
            help="Điều chỉnh ngưỡng phát hiện cạnh của tờ giấy.",
        )
    with c_opt:
        enable_binary = st.checkbox(
            "Tạo bản scan đen/trắng",
            value=True,
            help="Áp dụng ngưỡng thích nghi lên ảnh đã kéo phẳng.",
        )
    with c_block:
        scan_block = st.slider(
            "Block size (lẻ)",
            min_value=3,
            max_value=51,
            value=21,
            step=2,
            disabled=not enable_binary,
        )
    with c_val:
        scan_c = st.slider(
            "Hằng số C",
            min_value=0,
            max_value=30,
            value=10,
            step=1,
            disabled=not enable_binary,
        )

    if scan_file is None:
        st.info("Tải lên một ảnh chụp tài liệu để tự động dò 4 góc và kéo phẳng.")
    else:
        raw_scan_img = core_ops.bytes_to_image(scan_file.getvalue())
        if raw_scan_img is None:
            st.error("Không thể giải mã tệp ảnh vừa tải lên.")
        else:
            warped, binary, found = scanner_pipeline.scan(
                raw_scan_img,
                canny=(canny_low, canny_high),
                block=scan_block,
                c=scan_c,
            )

            if not found:
                st.warning(
                    "Không tìm thấy 4 góc khung tài liệu (tờ giấy cần chiếm >= 20% khung hình "
                    "và có độ tương phản với nền). Đang hiển thị ảnh gốc."
                )

            if enable_binary and found and binary is not None:
                col_orig, col_warp, col_bin = st.columns(3)
            else:
                col_orig, col_warp = st.columns(2)
                col_bin = None

            with col_orig:
                st.caption("Ảnh gốc")
                st.image(raw_scan_img, channels="BGR", width="stretch")

            with col_warp:
                st.caption("Ảnh đã kéo phẳng (Warped)" if found else "Ảnh gốc (chưa kéo phẳng)")
                st.image(warped, channels="BGR", width="stretch")

            if col_bin is not None and binary is not None:
                with col_bin:
                    st.caption("Bản scan đen/trắng (Adaptive)")
                    st.image(binary, width="stretch")

            warped_png = core_ops.image_to_png_bytes(warped) or b""
            dl1, dl2, act = st.columns(3)
            with dl1:
                st.download_button(
                    "Tải ảnh đã kéo phẳng (.png)",
                    data=warped_png,
                    file_name=f"warped_{Path(scan_file.name).stem}.png",
                    mime="image/png",
                    width="stretch",
                )
            with dl2:
                if enable_binary and binary is not None:
                    binary_png = core_ops.image_to_png_bytes(binary) or b""
                    st.download_button(
                        "Tải bản scan đen/trắng (.png)",
                        data=binary_png,
                        file_name=f"binary_{Path(scan_file.name).stem}.png",
                        mime="image/png",
                        width="stretch",
                    )
            with act:
                if st.button(
                    "Chuyển ảnh đã scan sang Smart OCR",
                    type="primary",
                    width="stretch",
                ):
                    st.session_state["scanned_ocr_bytes"] = warped_png
                    st.session_state["scanned_ocr_name"] = f"scan_{Path(scan_file.name).stem}.png"
                    st.success(
                        f"Đã lưu '{st.session_state['scanned_ocr_name']}' để dùng cho Smart OCR. "
                        "Hãy chuyển sang tab 2 và chọn nguồn 'Ảnh đã scan từ Tab 1'."
                    )


# ===========================================================================
# TAB 2: SMART OCR
# ===========================================================================
with tab_ocr:
    st.subheader("Nhận dạng văn bản thông minh (Smart OCR)")

    has_scanned = st.session_state.get("scanned_ocr_bytes") is not None
    source_options = ["Tải ảnh mới lên", "Ảnh đã scan từ Tab 1"]
    source_mode = st.radio(
        "Chọn nguồn ảnh",
        options=source_options,
        index=1 if has_scanned else 0,
        horizontal=True,
    )

    cfg1, cfg2 = st.columns(2)
    with cfg1:
        psm = st.selectbox(
            "Chế độ phân đoạn --psm",
            options=[11, 6, 3],
            help="11 = chữ rời rạc (mặc định) | 6 = khối văn bản ngay ngắn | 3 = tự động",
        )
    with cfg2:
        lang = st.text_input("Ngôn ngữ (-l)", value="vie").strip() or "vie"

    ocr_bytes = None
    ocr_name = None

    if source_mode == "Tải ảnh mới lên":
        ocr_file = st.file_uploader(
            "Tải ảnh cần OCR (.jpg / .jpeg / .png)",
            type=["jpg", "jpeg", "png"],
            key="ocr_uploader",
        )
        if ocr_file is not None:
            ocr_bytes = ocr_file.getvalue()
            ocr_name = ocr_file.name
    else:
        if has_scanned:
            ocr_bytes = st.session_state["scanned_ocr_bytes"]
            ocr_name = st.session_state.get("scanned_ocr_name") or "scanned_document.png"
            st.info(f"Đang sử dụng ảnh đã scan từ Tab 1: **{ocr_name}**")
        else:
            st.info(
                "Chưa có ảnh từ Tab 1. Hãy tải ảnh ở Tab 1 và bấm "
                "**'Chuyển ảnh đã scan sang Smart OCR'** hoặc chọn 'Tải ảnh mới lên'."
            )

    if ocr_bytes is not None:
        raw_ocr_img = core_ops.bytes_to_image(ocr_bytes)
        if raw_ocr_img is None:
            st.error("Không thể giải mã ảnh đầu vào cho OCR.")
        else:
            steps = ocr_pipeline.preprocess_with_steps(raw_ocr_img)
            ocr_error = None
            text = ""
            elapsed = 0.0

            try:
                text, elapsed = run_ocr_cached(ocr_bytes, tesseract_cmd, psm, lang)
            except pytesseract.TesseractNotFoundError:
                ocr_error = (
                    "Không tìm thấy Tesseract OCR. Hãy kiểm tra đường dẫn ở thanh bên trái "
                    "hoặc cài đặt Tesseract kèm gói ngôn ngữ `vie`."
                )
            except Exception as exc:
                ocr_error = f"Lỗi khi chạy Tesseract OCR: {exc}"

            col_left, col_right = st.columns(2)
            with col_left:
                st.caption("Ảnh đầu vào")
                st.image(steps["original"], channels="BGR", width="stretch")
            with col_right:
                st.caption("Ảnh nhị phân đầu ra (Final)")
                st.image(steps["final"], width="stretch")

            with st.expander("Xem các bước tiền xử lý trung gian"):
                s1, s2, s3, s4 = st.columns(4)
                with s1:
                    st.caption("1. Khử nhiễu & CLAHE (denoised)")
                    st.image(steps["denoised"], width="stretch")
                with s2:
                    st.caption("2. Nhị phân hoá (binary)")
                    st.image(steps["binary"], width="stretch")
                with s3:
                    st.caption("3. Chỉnh nghiêng (deskewed)")
                    st.image(steps["deskewed"], width="stretch")
                with s4:
                    st.caption("4. Chuẩn hoá cỡ chữ (final)")
                    st.image(steps["final"], width="stretch")

            if ocr_error:
                st.error(ocr_error)
            else:
                digest = hashlib.md5(ocr_bytes).hexdigest()[:10]
                text_key = f"ocr_text_{ocr_name}_{digest}_{psm}_{lang}"
                if text_key not in st.session_state:
                    st.session_state[text_key] = text

                edited_text = st.text_area(
                    "Nội dung trích xuất (có thể chỉnh sửa trực tiếp)",
                    height=260,
                    key=text_key,
                )

                words = edited_text.split()
                lines = [ln for ln in edited_text.splitlines() if ln.strip()]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Ký tự", len(edited_text))
                m2.metric("Từ", len(words))
                m3.metric("Dòng", len(lines))
                m4.metric("Thời gian OCR", f"{elapsed:.2f}s")

                b1, b2, b3 = st.columns(3)
                b1.download_button(
                    "Tải .txt",
                    data=edited_text.encode("utf-8"),
                    file_name="ket_qua_ocr.txt",
                    mime="text/plain",
                    width="stretch",
                )
                b2.download_button(
                    "Tải .docx",
                    data=make_docx_bytes(edited_text),
                    file_name="ket_qua_ocr.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )
                b3.download_button(
                    "Tải .csv",
                    data=to_csv_bytes(lines),
                    file_name="ket_qua_ocr.csv",
                    mime="text/csv",
                    width="stretch",
                )

                h_raw, w_raw = raw_ocr_img.shape[:2]
                if not any(item["Tệp"] == ocr_name for item in st.session_state.history):
                    st.session_state.history.insert(
                        0,
                        {
                            "Tệp": ocr_name,
                            "Kích thước": f"{w_raw} × {h_raw}",
                            "Ký tự OCR": len(text),
                            "Thời gian (s)": round(elapsed, 2),
                        },
                    )

    st.divider()
    st.markdown("#### Lịch sử OCR trong phiên làm việc")
    if st.session_state.history:
        st.dataframe(st.session_state.history, width="stretch", hide_index=True)
    else:
        st.caption("Chưa có ảnh nào được OCR trong phiên hiện tại.")


# ===========================================================================
# TAB 3: CHẤM TRẮC NGHIỆM (OMR)
# ===========================================================================
with tab_omr:
    st.subheader("Chấm phiếu trắc nghiệm tự động (OMR - 10 câu)")

    blank_sheet = omr_pipeline.make_sheet()
    blank_sheet_png = core_ops.image_to_png_bytes(blank_sheet) or b""

    top_dl, top_preview = st.columns([1, 2])
    with top_dl:
        st.download_button(
            "Tải phiếu trắc nghiệm mẫu (.png)",
            data=blank_sheet_png,
            file_name="phieu_trac_nghiem_mau.png",
            mime="image/png",
            width="stretch",
        )
    with top_preview:
        with st.expander("Xem trước phiếu mẫu"):
            st.image(blank_sheet, channels="BGR", width="stretch")

    st.divider()

    k_col, l_col, h_col, d_col = st.columns([1.6, 1, 1, 1])
    with k_col:
        raw_key = st.text_input(
            "Đáp án đúng (10 ký tự A/B/C/D)",
            value="ABCDABCDAB",
            max_chars=10,
            help="Nhập liền 10 ký tự thuộc tập A, B, C, D.",
        )
    with l_col:
        low_thresh = st.slider(
            "Ngưỡng dưới (low_thresh)",
            min_value=0.05,
            max_value=0.50,
            value=0.20,
            step=0.01,
        )
    with h_col:
        high_thresh = st.slider(
            "Ngưỡng trên (high_thresh)",
            min_value=0.20,
            max_value=0.90,
            value=0.50,
            step=0.01,
        )
    with d_col:
        st.write("")
        st.write("")
        debug_roi = st.checkbox("Hiện khung ROI (debug)", value=False)

    answer_key = raw_key.strip().upper()
    key_valid = len(answer_key) == 10 and all(ch in "ABCD" for ch in answer_key)
    if not key_valid:
        st.error("Chuỗi đáp án không hợp lệ: phải có đúng 10 ký tự và chỉ gồm A, B, C, D.")

    if low_thresh >= high_thresh:
        st.warning("`low_thresh` đang lớn hơn hoặc bằng `high_thresh`; nên giữ low < high.")

    omr_file = st.file_uploader(
        "Tải ảnh phiếu trắc nghiệm đã tô (.jpg / .jpeg / .png)",
        type=["jpg", "jpeg", "png"],
        key="omr_uploader",
    )

    if omr_file is None:
        st.info("Tải ảnh phiếu đã tô lên để chấm điểm tự động.")
    elif key_valid:
        omr_img = core_ops.bytes_to_image(omr_file.getvalue())
        if omr_img is None:
            st.error("Không thể giải mã ảnh phiếu trắc nghiệm.")
        else:
            result = omr_pipeline.grade_sheet(
                omr_img,
                answer_key,
                low_thresh=low_thresh,
                high_thresh=high_thresh,
                debug=debug_roi,
            )

            if not result["found"]:
                st.warning(
                    "Không tìm thấy khung đen của phiếu trắc nghiệm. "
                    "Hãy đảm bảo toàn bộ khung chữ nhật nằm gọn trong ảnh."
                )
                st.image(result["annotated"], channels="BGR", width="stretch")
            else:
                details = result["details"]
                correct_cnt = sum(1 for d in details if d["trang_thai"] == "correct")
                wrong_cnt = sum(1 for d in details if d["trang_thai"] == "wrong")
                blank_cnt = sum(1 for d in details if d["trang_thai"] == "blank")
                other_cnt = len(details) - correct_cnt - wrong_cnt - blank_cnt

                s1, s2, s3, s4, s5 = st.columns(5)
                s1.metric("Điểm số", f"{result['score']}/{result['total']}")
                s2.metric("Đúng", correct_cnt)
                s3.metric("Sai", wrong_cnt)
                s4.metric("Bỏ trống", blank_cnt)
                s5.metric("Tô mờ / nhiều ô", other_cnt)

                res_img_col, res_tbl_col = st.columns([1.1, 1])
                with res_img_col:
                    st.caption("Ảnh kết quả chấm")
                    st.image(result["annotated"], channels="BGR", width="stretch")
                    annotated_png = core_ops.image_to_png_bytes(result["annotated"]) or b""
                    st.download_button(
                        "Tải ảnh kết quả chấm (.png)",
                        data=annotated_png,
                        file_name=f"omr_graded_{Path(omr_file.name).stem}.png",
                        mime="image/png",
                        width="stretch",
                    )

                with res_tbl_col:
                    st.caption("Chi tiết từng câu")
                    table_rows = [
                        {
                            "Câu": d["cau"],
                            "Chọn": d["chon"],
                            "Đáp án": d["dap_an"],
                            "Trạng thái": d["trang_thai"],
                            "Tỉ lệ tô (A, B, C, D)": ", ".join(
                                f"{opt}:{ratio:.2f}"
                                for opt, ratio in zip(["A", "B", "C", "D"], d["ratios"])
                            ),
                        }
                        for d in details
                    ]
                    st.dataframe(table_rows, width="stretch", hide_index=True)
