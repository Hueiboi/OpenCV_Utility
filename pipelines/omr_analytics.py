"""
pipelines/omr_analytics.py - Xử lý chấm hàng loạt, khớp danh sách lớp,
phân tích đề thi chuẩn trắc nghiệm học (Psychometric Item Analysis),
phát hiện nghi vấn trùng bài và xuất báo cáo Excel/CSV/ZIP.
"""

import csv
import io
import json
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np

import core_ops
from pipelines.omr_template import OPTIONS


# ============================================================================
# 1. NẠP DỮ LIỆU ĐÁP ÁN ĐA MÃ ĐỀ & DANH SÁCH LỚP (ROSTER)
# ============================================================================
def parse_answer_keys_csv(raw_bytes: bytes) -> Dict[str, str]:
    """Đọc bảng đáp án từ file CSV (cột: ma_de, dap_an)."""
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    keys: Dict[str, str] = {}
    for row in reader:
        if len(row) < 2:
            continue
        code = row[0].strip()
        ans = row[1].strip().upper().replace(" ", "")
        if not code or code.lower() in {"ma_de", "made", "exam_code", "code", "mã đề"}:
            continue
        if ans and all(ch in "ABCD" for ch in ans):
            keys[code] = ans
    return keys


def parse_answer_keys_json(raw_bytes: bytes) -> Dict[str, str]:
    """Đọc bảng đáp án từ file JSON dạng {"101": "ABCD...", "102": "..."}."""
    data = json.loads(raw_bytes.decode("utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("File JSON đáp án phải là object dạng {'101': 'ABCD...'}.")
    keys: Dict[str, str] = {}
    for code, ans in data.items():
        clean_ans = str(ans).strip().upper().replace(" ", "")
        if clean_ans and all(ch in "ABCD" for ch in clean_ans):
            keys[str(code).strip()] = clean_ans
    return keys


def parse_roster_csv(raw_bytes: bytes) -> Dict[str, Dict[str, str]]:
    """Đọc danh sách lớp từ CSV (cột: sbd, ho_ten, [lop])."""
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    roster: Dict[str, Dict[str, str]] = {}
    for row in reader:
        if len(row) < 2:
            continue
        sbd = row[0].strip()
        name = row[1].strip()
        cls_name = row[2].strip() if len(row) >= 3 else ""
        if not sbd or sbd.lower() in {"sbd", "mssv", "id", "so_bao_danh", "số báo danh"}:
            continue
        roster[sbd] = {"sbd": sbd, "ho_ten": name, "lop": cls_name}
    return roster


# ============================================================================
# 2. HUMAN-IN-THE-LOOP: DUYỆT TAY & CẬP NHẬT ĐIỂM
# ============================================================================
def apply_manual_override(
    record: Dict,
    question_number: int,
    new_choice: str,
    score_scale: float = 10.0,
) -> Dict:
    """Cập nhật lựa chọn của 1 câu sau khi giảng viên duyệt tay và tính lại điểm."""
    new_choice = new_choice.strip().upper()
    score = 0
    review_cnt = 0

    for d in record["details"]:
        if d["cau"] == question_number:
            d["chon"] = new_choice
            d["needs_review"] = False
            d["flag"] = "manual_verified"
            d["confidence"] = 100.0
            if new_choice == "-":
                d["trang_thai"] = "blank"
            elif new_choice == d["dap_an"]:
                d["trang_thai"] = "correct"
            else:
                d["trang_thai"] = "wrong"

        if d["trang_thai"] == "correct":
            score += 1
        if d.get("needs_review"):
            review_cnt += 1

    total = max(1, record["total"])
    record["score"] = score
    record["scaled_score"] = round((score / total) * score_scale, 2)
    record["needs_review_count"] = (
        review_cnt
        + (0 if record.get("sbd_valid", True) else 1)
        + (0 if record.get("exam_code_valid", True) else 1)
    )
    return record


def update_record_metadata(
    record: Dict,
    new_sbd: Optional[str] = None,
    new_exam_code: Optional[str] = None,
    answer_keys: Optional[Dict[str, str]] = None,
    score_scale: float = 10.0,
) -> Dict:
    """Cập nhật SBD hoặc Mã đề sau khi giảng viên sửa tay; tự chấm lại nếu đổi Mã đề."""
    if new_sbd is not None:
        clean_sbd = new_sbd.strip()
        record["sbd"] = clean_sbd
        record["sbd_valid"] = clean_sbd.isdigit() and len(clean_sbd) == 6

    if new_exam_code is not None:
        clean_code = new_exam_code.strip()
        record["exam_code"] = clean_code
        record["exam_code_valid"] = clean_code.isdigit() and len(clean_code) == 3

        if answer_keys and clean_code in answer_keys:
            key = answer_keys[clean_code]
            score = 0
            for idx, d in enumerate(record["details"]):
                if idx < len(key):
                    d["dap_an"] = key[idx]
                    if d["chon"] in OPTIONS:
                        d["trang_thai"] = "correct" if d["chon"] == key[idx] else "wrong"
                    if d["trang_thai"] == "correct":
                        score += 1
            record["score"] = score
            record["scaled_score"] = round((score / max(1, record["total"])) * score_scale, 2)
            record["key_matched"] = True

    review_q = sum(1 for d in record.get("details", []) if d.get("needs_review"))
    record["needs_review_count"] = (
        review_q
        + (0 if record.get("sbd_valid", True) else 1)
        + (0 if record.get("exam_code_valid", True) else 1)
    )
    return record


# ============================================================================
# 3. KHỚP DANH SÁCH LỚP (ROSTER MAPPING)
# ============================================================================
def match_roster(
    records: List[Dict], roster: Dict[str, Dict[str, str]]
) -> Tuple[List[Dict], List[Dict[str, str]], List[str]]:
    """Đối chiếu SBD đọc được với danh sách lớp.

    Returns:
        (enriched_records, absent_students, duplicate_sbds)
    """
    seen_counts: Dict[str, int] = {}
    for rec in records:
        sbd = rec.get("sbd", "")
        if sbd and "?" not in sbd:
            seen_counts[sbd] = seen_counts.get(sbd, 0) + 1

    duplicate_sbds = sorted([s for s, c in seen_counts.items() if c > 1])

    for rec in records:
        sbd = rec.get("sbd", "")
        if not roster:
            rec["student_name"] = "-"
            rec["student_class"] = "-"
            rec["roster_status"] = "no_roster"
        elif "?" in sbd or not sbd:
            rec["student_name"] = "(Lỗi SBD)"
            rec["student_class"] = "-"
            rec["roster_status"] = "invalid_sbd"
        elif sbd in roster:
            rec["student_name"] = roster[sbd]["ho_ten"]
            rec["student_class"] = roster[sbd].get("lop", "")
            rec["roster_status"] = "matched"
        else:
            rec["student_name"] = "(Không có trong DS)"
            rec["student_class"] = "-"
            rec["roster_status"] = "unknown_sbd"

    present_sbds = {rec.get("sbd") for rec in records if rec.get("sbd")}
    absent_students = [info for sbd, info in roster.items() if sbd not in present_sbds]
    return records, absent_students, duplicate_sbds


# ============================================================================
# 4. THỐNG KÊ LỚP & PHÂN TÍCH ĐỀ CHUẨN TRẮC NGHIỆM HỌC (ITEM ANALYSIS)
# ============================================================================
def compute_class_stats(records: List[Dict], score_scale: float = 10.0) -> Dict:
    """Tính các chỉ số thống kê tổng quan của cả lớp."""
    valid = [r for r in records if r.get("found") and r.get("key_matched", True)]
    if not valid:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "pass_rate": 0.0,
            "avg_confidence": 0.0,
            "avg_ms": 0.0,
        }

    scores = np.array([r["scaled_score"] for r in valid], dtype=float)
    pass_thresh = score_scale * 0.5
    return {
        "count": len(valid),
        "mean": round(float(np.mean(scores)), 2),
        "median": round(float(np.median(scores)), 2),
        "std": round(float(np.std(scores)), 2),
        "min": round(float(np.min(scores)), 2),
        "max": round(float(np.max(scores)), 2),
        "pass_rate": round(float(np.mean(scores >= pass_thresh) * 100.0), 1),
        "avg_confidence": round(float(np.mean([r.get("avg_confidence", 0.0) for r in valid])), 1),
        "avg_ms": round(float(np.mean([r.get("elapsed_ms", 0.0) for r in valid])), 1),
    }


def compute_item_analysis(records: List[Dict]) -> List[Dict]:
    """Phân tích câu hỏi chuẩn trắc nghiệm học (Psychometric Item Analysis).

    Tính cho từng câu:
    - p-value (Độ khó = tỉ lệ trả lời đúng).
    - D-index (Độ phân biệt = tỉ lệ đúng nhóm top 27% − tỉ lệ đúng nhóm bottom 27%).
    - Phân bố lựa chọn A / B / C / D / Trống / Khác.
    - Cảnh báo nếu D-index < 0 (có thể đáp án bị sai hoặc câu hỏi gây hiểu lầm).
    """
    valid = [r for r in records if r.get("found") and r.get("key_matched", True) and r.get("details")]
    if not valid:
        return []

    num_q = len(valid[0]["details"])
    n = len(valid)

    # Sắp bài thi theo điểm giảm dần để tách nhóm 27% cao nhất & 27% thấp nhất
    sorted_recs = sorted(valid, key=lambda r: r["scaled_score"], reverse=True)
    group_k = max(1, int(round(n * 0.27))) if n >= 4 else 0
    top_group = sorted_recs[:group_k] if group_k > 0 else []
    bot_group = sorted_recs[-group_k:] if group_k > 0 else []

    analysis: List[Dict] = []
    for q_idx in range(num_q):
        q_num = q_idx + 1
        correct_cnt = 0
        counts = {"A": 0, "B": 0, "C": 0, "D": 0, "Trống": 0, "Lỗi": 0}

        for rec in valid:
            d = rec["details"][q_idx]
            if d["trang_thai"] == "correct":
                correct_cnt += 1
            ch = d["chon"]
            if ch in OPTIONS:
                counts[ch] += 1
            elif ch == "-":
                counts["Trống"] += 1
            else:
                counts["Lỗi"] += 1

        p_val = correct_cnt / n
        if p_val > 0.85:
            diff_label = "Quá dễ"
        elif p_val < 0.30:
            diff_label = "Quá khó"
        else:
            diff_label = "Vừa sức"

        if group_k > 0:
            p_top = sum(1 for r in top_group if r["details"][q_idx]["trang_thai"] == "correct") / group_k
            p_bot = sum(1 for r in bot_group if r["details"][q_idx]["trang_thai"] == "correct") / group_k
            d_index = round(p_top - p_bot, 2)
        else:
            d_index = None

        suspect_key = d_index is not None and d_index < 0.0
        analysis.append({
            "cau": q_num,
            "ti_le_dung": round(p_val * 100.0, 1),
            "p_value": round(p_val, 3),
            "do_kho": diff_label,
            "d_index": d_index,
            "canh_bao_de": "Nghi lỗi đề / đáp án (D < 0)" if suspect_key else "Bình thường",
            "A": counts["A"],
            "B": counts["B"],
            "C": counts["C"],
            "D": counts["D"],
            "Trong": counts["Trống"],
            "Loi": counts["Lỗi"],
        })

    return analysis


# ============================================================================
# 5. PHÁT HIỆN NGHI VẤN SAO CHÉP (WRONG-ANSWER SIMILARITY)
# ============================================================================
def detect_suspicious_pairs(
    records: List[Dict],
    min_shared_wrong: int = 3,
    similarity_thresh: float = 0.80,
) -> List[Dict]:
    """So sánh các cặp bài thi cùng Mã đề để phát hiện trùng đáp án sai bất thường.

    Cơ sở thống kê: hai thí sinh giỏi có thể trùng nhiều câu đúng là bình thường,
    nhưng trùng >= 80% các câu làm SAI (cùng chọn đúng 1 phương án sai) là dấu hiệu bất thường.
    """
    valid = [r for r in records if r.get("found") and r.get("key_matched", True) and r.get("details")]
    flags: List[Dict] = []

    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            r1, r2 = valid[i], valid[j]
            if r1.get("exam_code") != r2.get("exam_code"):
                continue

            d1, d2 = r1["details"], r2["details"]
            if len(d1) != len(d2):
                continue

            both_wrong = 0
            same_wrong = 0
            same_total = 0

            for q1, q2 in zip(d1, d2):
                if q1["chon"] == q2["chon"] and q1["chon"] in OPTIONS:
                    same_total += 1
                if q1["trang_thai"] == "wrong" and q2["trang_thai"] == "wrong":
                    both_wrong += 1
                    if q1["chon"] == q2["chon"]:
                        same_wrong += 1

            if both_wrong >= min_shared_wrong:
                wrong_sim = same_wrong / both_wrong
                if wrong_sim >= similarity_thresh:
                    flags.append({
                        "ma_de": r1.get("exam_code", "-"),
                        "bai_1": f"{r1.get('sbd', '?')} ({r1.get('filename', '')})",
                        "bai_2": f"{r2.get('sbd', '?')} ({r2.get('filename', '')})",
                        "so_cau_cung_sai": both_wrong,
                        "trung_phuong_an_sai": same_wrong,
                        "ti_le_trung_sai_pct": round(wrong_sim * 100.0, 1),
                        "ti_le_trung_tong_pct": round((same_total / max(1, len(d1))) * 100.0, 1),
                    })

    return sorted(flags, key=lambda x: x["ti_le_trung_sai_pct"], reverse=True)


# ============================================================================
# 6. XUẤT BÁO CÁO (CSV, EXCEL .XLSX, ZIP ẢNH ĐÃ CHẤM)
# ============================================================================
def export_gradebook_csv(records: List[Dict]) -> bytes:
    """Xuất bảng điểm lớp dạng CSV (UTF-8 with BOM để mở tiếng Việt chuẩn trên Excel)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    header = [
        "STT", "Tệp ảnh", "SBD", "Họ và tên", "Lớp", "Mã đề",
        "Số câu đúng", "Tổng số câu", "Điểm quy đổi",
        "Độ tin cậy TB (%)", "Cần duyệt", "Thời gian (ms)",
    ]
    writer.writerow(header)
    for idx, r in enumerate(records, start=1):
        writer.writerow([
            idx,
            r.get("filename", ""),
            r.get("sbd", ""),
            r.get("student_name", "-"),
            r.get("student_class", "-"),
            r.get("exam_code", ""),
            r.get("score", 0),
            r.get("total", 0),
            r.get("scaled_score", 0.0),
            r.get("avg_confidence", 0.0),
            r.get("needs_review_count", 0),
            r.get("elapsed_ms", 0.0),
        ])
    return buf.getvalue().encode("utf-8-sig")


def export_gradebook_xlsx(
    records: List[Dict],
    item_analysis: Optional[List[Dict]] = None,
    suspicious_pairs: Optional[List[Dict]] = None,
    absent_students: Optional[List[Dict[str, str]]] = None,
) -> Optional[bytes]:
    """Xuất báo cáo tổng hợp nhiều sheet dạng Excel (.xlsx) nếu có openpyxl."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
    except ImportError:
        return None

    wb = Workbook()
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)

    def _style_header(ws):
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font

    # Sheet 1: Bảng điểm lớp
    ws1 = wb.active
    ws1.title = "Bang_Diem"
    ws1.append([
        "STT", "Tệp ảnh", "SBD", "Họ và tên", "Lớp", "Mã đề",
        "Số câu đúng", "Tổng số câu", "Điểm quy đổi",
        "Độ tin cậy TB (%)", "Cần duyệt", "Trạng thái DS", "Thời gian (ms)",
    ])
    for idx, r in enumerate(records, start=1):
        ws1.append([
            idx,
            r.get("filename", ""),
            r.get("sbd", ""),
            r.get("student_name", "-"),
            r.get("student_class", "-"),
            r.get("exam_code", ""),
            r.get("score", 0),
            r.get("total", 0),
            r.get("scaled_score", 0.0),
            r.get("avg_confidence", 0.0),
            r.get("needs_review_count", 0),
            r.get("roster_status", "-"),
            r.get("elapsed_ms", 0.0),
        ])
    _style_header(ws1)

    # Sheet 2: Phân tích câu hỏi (Item Analysis)
    if item_analysis:
        ws2 = wb.create_sheet("Phan_Tich_Cau_Hoi")
        ws2.append([
            "Câu", "Tỉ lệ đúng (%)", "p-value", "Độ khó",
            "D-index", "Cảnh báo đề", "A", "B", "C", "D", "Trống", "Lỗi",
        ])
        for row in item_analysis:
            ws2.append([
                row["cau"], row["ti_le_dung"], row["p_value"], row["do_kho"],
                row["d_index"] if row["d_index"] is not None else "-",
                row["canh_bao_de"], row["A"], row["B"], row["C"], row["D"],
                row["Trong"], row["Loi"],
            ])
        _style_header(ws2)

    # Sheet 3: Cảnh báo trùng bài
    if suspicious_pairs:
        ws3 = wb.create_sheet("Canh_Bao_Sao_Chep")
        ws3.append([
            "Mã đề", "Bài thi 1", "Bài thi 2",
            "Số câu cùng sai", "Trùng phương án sai",
            "Tỉ lệ trùng sai (%)", "Tỉ lệ trùng tổng (%)",
        ])
        for p in suspicious_pairs:
            ws3.append([
                p["ma_de"], p["bai_1"], p["bai_2"],
                p["so_cau_cung_sai"], p["trung_phuong_an_sai"],
                p["ti_le_trung_sai_pct"], p["ti_le_trung_tong_pct"],
            ])
        _style_header(ws3)

    # Sheet 4: Thí sinh vắng thi
    if absent_students:
        ws4 = wb.create_sheet("Vang_Thi")
        ws4.append(["SBD", "Họ và tên", "Lớp"])
        for st_info in absent_students:
            ws4.append([st_info["sbd"], st_info["ho_ten"], st_info.get("lop", "")])
        _style_header(ws4)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def export_graded_zip(records: List[Dict]) -> bytes:
    """Đóng gói toàn bộ ảnh bài thi đã khoanh chấm điểm thành 1 file ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, r in enumerate(records, start=1):
            annotated = r.get("annotated")
            if annotated is None:
                continue
            png_bytes = core_ops.image_to_png_bytes(annotated)
            if png_bytes:
                sbd = r.get("sbd", f"bai_{idx}").replace("?", "X")
                code = r.get("exam_code", "000").replace("?", "X")
                zf.writestr(f"{idx:02d}_SBD_{sbd}_MaDe_{code}.png", png_bytes)
    return buf.getvalue()
