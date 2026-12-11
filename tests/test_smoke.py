"""Smoke tests cho 3 pipeline cốt lõi (chạy bằng python -m unittest)."""

import unittest
import cv2
import numpy as np

from pipelines.scanner import scan
from pipelines.ocr import preprocess
from pipelines.omr import make_sheet, grade_sheet, ROW_Y0, ROW_DY, COL_X, BUBBLE_R


class TestPipelines(unittest.TestCase):
    def test_scanner_synthetic_and_blank(self):
        blank = np.zeros((300, 300, 3), dtype=np.uint8)
        _, bin_blank, found_blank = scan(blank)
        self.assertFalse(found_blank)
        self.assertIsNone(bin_blank)

        scene = np.zeros((600, 800, 3), dtype=np.uint8)
        pts = np.array([[150, 100], [650, 120], [680, 500], [120, 480]], dtype=np.int32)
        cv2.fillPoly(scene, [pts], (255, 255, 255))
        warped, binary, found = scan(scene)
        self.assertTrue(found)
        self.assertEqual(warped.ndim, 3)
        self.assertEqual(binary.ndim, 2)

    def test_ocr_preprocess_output(self):
        img = np.full((120, 400, 3), 255, dtype=np.uint8)
        cv2.putText(img, "TEST OCR", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        binary = preprocess(img)
        self.assertEqual(binary.ndim, 2)
        self.assertTrue(set(np.unique(binary)).issubset({0, 255}))

    def test_omr_blank_and_filled(self):
        sheet = make_sheet()
        key = "ABCDABCDAB"

        res_blank = grade_sheet(sheet, key)
        self.assertTrue(res_blank["found"])
        self.assertEqual(res_blank["score"], 0)

        filled = sheet.copy()
        for i, ans in enumerate(key):
            cx = COL_X["ABCD".index(ans)]
            cy = ROW_Y0 + i * ROW_DY
            cv2.circle(filled, (cx, cy), BUBBLE_R - 1, (0, 0, 0), -1)

        res_full = grade_sheet(filled, key)
        self.assertTrue(res_full["found"])
        self.assertEqual(res_full["score"], 10)


if __name__ == "__main__":
    unittest.main()
