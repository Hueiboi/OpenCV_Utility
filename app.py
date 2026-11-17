"""
app.py - Giao diện Web cho công cụ OCR (Streamlit).

Cách chạy:
    pip install streamlit python-docx
    streamlit run app.py

Luồng hoạt động:
    Upload ảnh -> OpenCV pipeline làm sạch -> Tesseract đọc chữ -> xuất .txt / .docx
"""

import sys
import io
import csv
import time
import shutil
import tempfile
from pathlib import Path

# Console Windows dùng cp1252, in tiếng Việt sẽ vỡ -> chuyển sang UTF-8 trước.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import pytesseract
import streamlit as st
from docx import Document

from pre_processing import pipeline_preprocessing


def find_tesseract():
    """Tự dò xem Tesseract được cài ở đâu trên máy.

    Lý do cần hàm này: nếu hardcode đường dẫn kiểu
    r"D:\\...\\Tesseract-OCR\\tesseract.exe" thì app chỉ chạy được đúng trên máy
    của tác giả. Người khác tải app về sẽ gặp lỗi ngay, dù máy họ đã cài
    Tesseract đúng cách ở một vị trí khác.

    Cách tự dò theo thứ tự từ phổ biến nhất:
      1. Trong PATH - đây là nơi Tesseract nằm khi deploy lên server/cloud,
         nên nếu deploy được thì hàm này tự hoạt động mà không cần sửa code.
      2. Vài vị trí cài đặt mặc định trên Windows.
      3. Thư mục con cạnh file app.py (trường hợp đóng gói Tesseract vào dự án).

    Trả về đường dẫn, hoặc None nếu máy chưa cài Tesseract.
    """
    exe = "tesseract.exe" if sys.platform == "win32" else "tesseract"

    candidates = [
        shutil.which(exe),                                  # đã cài vào PATH
        Path("C:/Program Files/Tesseract-OCR") / exe,
        Path("C:/Program Files (x86)/Tesseract-OCR") / exe,
        Path(__file__).resolve().parent / "tesseract" / exe,
        Path(__file__).resolve().parent.parent / "Tesseract-OCR" / exe,
    ]
    for path in candidates:
        if path and Path(path).exists():
            return str(path)
    return None


# ---------------------------------------------------------------------------
# CẤU HÌNH TRANG
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Utility OCR Tool", layout="wide")
st.title("Utility OCR Tool")
st.caption("Tiền xử lý ảnh bằng OpenCV + nhận dạng chữ bằng Tesseract")

# Sidebar: toàn bộ tham số nằm ở đây để không rối phần nội dung chính.
detected = find_tesseract()

with st.sidebar:
    st.header("Cấu hình")
    TESSRACT_CMD = st.text_input(
        "Đường dẫn tesseract.exe",
        value=detected or "",
        help="Đã tự động dò. Để trống = dùng bản trong PATH.",
    )
    PSM = st.selectbox("Chế độ phân đoạn --psm", [11, 6, 3],
                       help="11 = chữ rời rạc (mặc định) | 6 = khối văn bản ngay ngắn | 3 = tự động")
    LANG = st.text_input("Ngôn ngữ", value="vie")

    # Báo rõ ngay trên giao diện thay vì để người dùng bấm Run rồi mới thấy lỗi.
    if not TESSRACT_CMD:
        st.error("Chưa tìm thấy Tesseract trên máy này.")
        st.info("Cài tại: https://github.com/tesseract-ocr/tesseract "
                "(chọn bản có ngôn ngữ Vietnamese), rồi bấm Rerun ở góc trên.")

# Chỉ đường cho pytesseract. Để trống thì pytesseract tự gọi lệnh "tesseract" trong PATH.
if TESSRACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSRACT_CMD

OCR_CONFIG = f"--oem 3 --psm {PSM} -l {LANG} --dpi 300"


# ---------------------------------------------------------------------------
# HÀM XỬ LÝ
# ---------------------------------------------------------------------------
def run_pipeline(image_bytes):
    """Chạy pipeline OpenCV trên dữ liệu bytes của ảnh vừa upload.

    OpenCV đọc ảnh từ ĐƯỜNG DẪN, còn Streamlit đưa cho ta dữ liệu bytes trong bộ
    nhớ. Nên phải ghi tạm ra file, chạy xong thì xoá ngay để không để lại file rác.
    """
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    try:
        return pipeline_preprocessing(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@st.cache_data(show_spinner="Đang đọc chữ...")
def process_image(image_bytes):
    """Đọc chữ trên ảnh đã qua pipeline.

    Streamlit chỉ cache được dữ liệu dạng text/số, không cache được ảnh numpy,
    nên ở đây chỉ trả về kết quả OCR (text) - phần hiển thị ảnh sẽ tính lại.
    """
    _, processed = run_pipeline(image_bytes)
    return pytesseract.image_to_string(processed, config=OCR_CONFIG)


def make_docx_bytes(text):
    """Đóng gói nội dung thành file Word trong bộ nhớ, không ghi xuống đĩa."""
    doc = Document()
    doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def png_bytes(img):
    """Nén ảnh numpy thành dữ liệu PNG để tải về (không ghi file tạm ra đĩa)."""
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def to_csv_bytes(lines):
    """Đóng gói từng dòng OCR thành file CSV, giữ nguyên tiếng Việt khi mở Excel."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Dong"])
    writer.writerows([[ln] for ln in lines])
    # Xuất kèm BOM (utf-8-sig) vì Excel mặc định đọc file txt là ANSI,
    # không có BOM thì tiếng Việt hiện thành ký tự lỗi.
    return buffer.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------------------
# KHU VỰC CHÍNH
# ---------------------------------------------------------------------------
st.divider()

uploaded = st.file_uploader(
    "Tải ảnh lên (.jpg / .jpeg / .png)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is None:
    st.info("Chọn một ảnh để bắt đầu. Ảnh sẽ được xử lý hoàn toàn trên máy của bạn.")
    st.stop()

# Gộp 3 nhóm chức năng vào tab để trang gọn, không phải cuộn dài.
tab_pipe, tab_result, tab_history = st.tabs(
    ["1. Tiền xử lý ảnh", "2. Kết quả OCR", "3. Lịch sử"]
)

# --- Chạy pipeline và OCR đúng 1 lần, dùng chung cho mọi tab ----------------
with st.spinner("Đang xử lý..."):
    raw_img, processed_img = run_pipeline(uploaded.getvalue())
    start = time.perf_counter()
    text = process_image(uploaded.getvalue())
    elapsed = time.perf_counter() - start

# --- Tab 1: so sánh ảnh trước / sau -----------------------------------------
with tab_pipe:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Ảnh Gốc Upload")
        st.image(uploaded, width="stretch")
    with col2:
        st.subheader("Ảnh Sau Tiền Xử Lý")
        # Ảnh sau pipeline là ảnh nhị phân nền trắng - chữ đen, hiển thị trực tiếp.
        st.image(processed_img, width="stretch")

    # Con số cho thấy pipeline đã làm gì với ảnh, dán vào báo cáo rất tiện.
    h_raw, w_raw = raw_img.shape[:2]
    h_new, w_new = processed_img.shape[:2]
    m1, m2, m3 = st.columns(3)
    m1.metric("Kích thước gốc", f"{w_raw} × {h_raw} px")
    m2.metric("Kích thước sau xử lý", f"{w_new} × {h_new} px")
    m3.metric("Trạng thái", "Nhị phân", help="Ảnh chỉ còn 2 màu: nền trắng 255 và chữ đen 0")

    st.download_button("Tải ảnh đã xử lý", data=png_bytes(processed_img),
                       file_name="anh_da_xu_ly.png", mime="image/png")

# --- Tab 2: kết quả OCR + xuất file ----------------------------------------
with tab_result:
    # Đặt khoá riêng cho mỗi ảnh: đổi ảnh thì text_area đổi theo, còn sửa chữ
    # thì không bị mất khi Streamlit rerun.
    text_key = f"text_{uploaded.name}_{uploaded.size}"
    if text_key not in st.session_state:
        st.session_state[text_key] = text

    edited_text = st.text_area(
        "Nội dung trích xuất (sửa được trực tiếp tại đây)",
        height=280, key=text_key,
    )

    # Thống kê nhỏ cho vui và dùng để kiểm tra nhanh chất lượng OCR.
    words = edited_text.split()
    lines = [ln for ln in edited_text.splitlines() if ln.strip()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ký tự", len(edited_text))
    c2.metric("Từ", len(words))
    c3.metric("Dòng", len(lines))
    c4.metric("Thời gian OCR", f"{elapsed:.2f}s")

    b1, b2, b3 = st.columns(3)
    b1.download_button("Tải .txt", data=edited_text,
                       file_name="ket_qua_ocr.txt", mime="text/plain")
    b2.download_button("Tải .docx", data=make_docx_bytes(edited_text),
                       file_name="ket_qua_ocr.docx",
                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    b3.download_button("Tải .csv", data=to_csv_bytes(lines),
                       file_name="ket_qua_ocr.csv", mime="text/csv")

# --- Tab 3: lịch sử các ảnh đã xử lý trong phiên làm việc ------------------
with tab_history:
    if "history" not in st.session_state:
        st.session_state.history = []

    # Chỉ ghi 1 lần cho mỗi ảnh (dùng tên làm khoá).
    if uploaded.name not in st.session_state.history:
        st.session_state.history.insert(0, {
            "Tệp": uploaded.name,
            "Kích thước": f"{w_raw} × {h_raw}",
            "Ký tự OCR": len(text),
            "Thời gian (s)": round(elapsed, 2),
        })

    st.dataframe(st.session_state.history, width="stretch", hide_index=True)
    st.caption("Lịch sử chỉ tồn tại trong phiên làm việc hiện tại, không lưu xuống đĩa.")