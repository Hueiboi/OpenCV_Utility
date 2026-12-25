"""Bộ kiểm thử toàn diện cho hệ thống Smart OMR (Template, CV, Analytics)."""

import unittest
import cv2
import numpy as np

from pipelines import omr, omr_analytics as analytics
from pipelines.omr_template import (
    OPTIONS,
    export_sheet_pdf,
    fill_synthetic_sheet,
    get_template,
    render_sheet,
)


def _apply_shadow(img: np.ndarray, strength: float = 0.60) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.linspace(1.0 - strength, 1.0, w, dtype=np.float32)
    y = np.linspace(1.0 - strength * 0.4, 1.0, h, dtype=np.float32)
    mask = np.outer(y, x)[:, :, None]
    return np.clip(img.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def _apply_perspective(img: np.ndarray, tilt: float = 0.045) -> np.ndarray:
    h, w = img.shape[:2]
    pad = 80
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dx, dy = int(w * tilt), int(h * tilt * 0.6)
    dst = np.array(
        [[pad + dx, pad + dy], [pad + w - dx, pad], [pad + w, pad + h - dy], [pad, pad + h]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, M, (w + 2 * pad, h + 2 * pad), borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 45, 55)
    )


class TestSmartOMR(unittest.TestCase):
    def test_all_templates_render_pdf_and_clean_grade(self):
        for tid in ("10_cau", "20_cau", "40_cau", "50_cau"):
            tmpl = get_template(tid)
            blank = render_sheet(tmpl)
            self.assertEqual(blank.shape, (1754, 1240, 3))

            pdf_bytes = export_sheet_pdf(tmpl)
            self.assertTrue(pdf_bytes.startswith(b"%PDF"))

            key = "".join(OPTIONS[i % 4] for i in range(tmpl.num_questions))
            answers = {i + 1: [key[i]] for i in range(tmpl.num_questions)}
            filled = fill_synthetic_sheet(tmpl, answers, sbd="260123", exam_code="305")

            res = omr.grade_smart_sheet(filled, key=key, template=tmpl, mode="smart")
            self.assertTrue(res["found"], f"Failed to find fiducials for {tid}")
            self.assertEqual(res["score"], tmpl.num_questions, f"Wrong score for {tid}")
            self.assertEqual(res["sbd"], "260123")
            self.assertEqual(res["exam_code"], "305")
            self.assertTrue(res["sbd_valid"])
            self.assertTrue(res["exam_code_valid"])

    def test_auto_orientation_90_180_270(self):
        tmpl = get_template("20_cau")
        key = "ABCDABCDABCDABCDABCD"
        answers = {i + 1: [key[i]] for i in range(20)}
        filled = fill_synthetic_sheet(tmpl, answers, sbd="987654", exam_code="202")

        for rot_code, label in (
            (cv2.ROTATE_90_CLOCKWISE, "90"),
            (cv2.ROTATE_180, "180"),
            (cv2.ROTATE_90_COUNTERCLOCKWISE, "270"),
        ):
            rotated = cv2.rotate(filled, rot_code)
            res = omr.grade_smart_sheet(rotated, key=key, template=tmpl, mode="smart")
            self.assertTrue(res["found"], f"Not found at rotation {label}")
            self.assertEqual(res["score"], 20, f"Wrong score at rotation {label}")
            self.assertEqual(res["sbd"], "987654")
            self.assertEqual(res["exam_code"], "202")

    def test_shadow_and_perspective_robustness(self):
        tmpl = get_template("20_cau")
        key = "DCBADCBADCBADCBADCBA"
        answers = {i + 1: [key[i]] for i in range(20)}
        filled = fill_synthetic_sheet(tmpl, answers, sbd="112233", exam_code="101")

        shadowed = _apply_shadow(filled, strength=0.62)
        res_shadow = omr.grade_smart_sheet(shadowed, key=key, template=tmpl, mode="smart")
        self.assertTrue(res_shadow["found"])
        self.assertEqual(res_shadow["score"], 20)

        tilted = _apply_perspective(filled, tilt=0.045)
        res_tilt = omr.grade_smart_sheet(tilted, key=key, template=tmpl, mode="smart")
        self.assertTrue(res_tilt["found"])
        self.assertEqual(res_tilt["score"], 20)

    def test_anomalies_blank_multiple_faint_and_master_key(self):
        tmpl = get_template("10_cau")
        key = "ABCDABCDAB"
        answers = {i + 1: [key[i]] for i in range(10)}
        answers[2] = []             # blank
        answers[3] = ["A", "C"]     # multiple
        faint_map = {4: 182}        # faint pencil mark

        sheet = fill_synthetic_sheet(tmpl, answers, sbd="555555", exam_code="101", faint_questions=faint_map)
        res = omr.grade_smart_sheet(sheet, key=key, template=tmpl, mode="smart", return_steps=True)
        self.assertTrue(res["found"])
        self.assertEqual(res["details"][1]["trang_thai"], "blank")
        self.assertEqual(res["details"][2]["trang_thai"], "multiple")
        self.assertTrue(res["details"][2]["needs_review"])
        self.assertIn(res["details"][3]["trang_thai"], ("faint", "correct"))
        self.assertIn("heatmap", res["steps"])

        # Kiểm thử cắt strip zoom cận cảnh cho Review Queue
        strip = omr.crop_question_strip(res["warped"], tmpl, 3)
        self.assertIsNotNone(strip)
        self.assertGreater(strip.shape[0], 20)

        # Kiểm thử Quét phiếu đáp án gốc (Master Key Sheet)
        master_ans = {i + 1: [key[i]] for i in range(10)}
        master_img = fill_synthetic_sheet(tmpl, master_ans, sbd="000000", exam_code="777")
        extracted = omr.extract_answer_key_from_sheet(master_img, tmpl)
        self.assertTrue(extracted["found"])
        self.assertEqual(extracted["exam_code"], "777")
        self.assertEqual(extracted["answer_key"], key)

    def test_analytics_roster_override_item_analysis_and_similarity(self):
        tmpl = get_template("10_cau")
        key = "ABCDABCDAB"

        # Tạo 4 bài thi giả lập (2 bài sai giống hệt nhau để test similarity)
        specs = [
            ("100001", {i + 1: [key[i]] for i in range(10)}),
            ("100002", {i + 1: [key[i]] if i >= 4 else [OPTIONS[(OPTIONS.index(key[i]) + 1) % 4]] for i in range(10)}),
            ("100003", {i + 1: [key[i]] if i >= 4 else [OPTIONS[(OPTIONS.index(key[i]) + 1) % 4]] for i in range(10)}),
            ("100004", {i + 1: [key[i]] if i >= 2 else [OPTIONS[(OPTIONS.index(key[i]) + 2) % 4]] for i in range(10)}),
        ]
        records = []
        for sbd, ans in specs:
            img = fill_synthetic_sheet(tmpl, ans, sbd=sbd, exam_code="101")
            rec = omr.grade_smart_sheet(img, key=key, template=tmpl, mode="smart")
            rec["filename"] = f"{sbd}.png"
            rec["key_matched"] = True
            records.append(rec)

        roster = {
            "100001": {"sbd": "100001", "ho_ten": "Nguyen A", "lop": "K20"},
            "100002": {"sbd": "100002", "ho_ten": "Tran B", "lop": "K20"},
            "100005": {"sbd": "100005", "ho_ten": "Le Vang", "lop": "K20"},
        }
        _, absent, dup = analytics.match_roster(records, roster)
        self.assertEqual(len(absent), 1)
        self.assertEqual(absent[0]["sbd"], "100005")
        self.assertEqual(dup, [])
        self.assertEqual(records[0]["student_name"], "Nguyen A")

        # Item analysis & Suspicious pairs
        items = analytics.compute_item_analysis(records)
        self.assertEqual(len(items), 10)
        self.assertIsNotNone(items[0]["d_index"])

        pairs = analytics.detect_suspicious_pairs(records, min_shared_wrong=3, similarity_thresh=0.80)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["ti_le_trung_sai_pct"], 100.0)

        # Manual override
        old_score = records[1]["score"]
        analytics.apply_manual_override(records[1], 1, key[0], score_scale=10.0)
        self.assertEqual(records[1]["score"], old_score + 1)

        # CSV & ZIP export
        csv_bytes = analytics.export_gradebook_csv(records)
        self.assertIn("100001", csv_bytes.decode("utf-8-sig"))
        zip_bytes = analytics.export_graded_zip(records)
        self.assertTrue(zip_bytes.startswith(b"PK"))


if __name__ == "__main__":
    unittest.main()
