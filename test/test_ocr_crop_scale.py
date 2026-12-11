"""MangaOCR crops come from a finer raster than the 850 px detection raster (OCR_CROP_SCALE)."""
import os
import tempfile
import unittest
from unittest import mock

import cv2
import fitz
import numpy as np

import helpers  # noqa: F401
from core import extractor as ex
from test_model_opt import FakeDetector


class FakeOcr:
    is_onnx = True

    def __init__(self):
        self.sizes = []

    def batch(self, images):
        self.sizes += [im.size for im in images]
        return ["こんにちは世界"] * len(images)

    def __call__(self, image):
        return self.batch([image])[0]


def scanned_pdf():
    """One 600 x 850 pt page that is a picture (so the extractor takes the OCR path)."""
    path = os.path.join(tempfile.mkdtemp(prefix="mt_pdf_"), "page.pdf")
    img = np.full((850, 600, 3), 255, dtype=np.uint8)
    cv2.putText(img, "TEXT", (220, 420), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    doc = fitz.open()
    page = doc.new_page(width=600, height=850)
    page.insert_image(page.rect, stream=cv2.imencode(".png", img)[1].tobytes())
    doc.save(path)
    doc.close()
    return path


class OcrCropScaleTests(unittest.TestCase):
    BOX = (300, 400, 100, 200)          # detector box on the 850 px raster: centre x, centre y, width, height

    def crop_size(self, scale):
        pdf, ocr = scanned_pdf(), FakeOcr()
        # the fake detector works on a 1024 x 1024 letterbox of the 600 x 850 raster
        s = min(1024 / 600, 1024 / 850)
        dx, dy = (1024 - int(600 * s)) // 2, (1024 - int(850 * s)) // 2
        cx, cy, w, h = self.BOX
        det = FakeDetector(1024, 1024, box=(cx * s + dx, cy * s + dy, w * s, h * s), providers=("FakeGPU",))
        with mock.patch.object(ex, "OCR_CROP_SCALE", scale), \
                mock.patch.object(ex, "_get_comic_detector", return_value=det), \
                mock.patch.object(ex, "_get_manga_ocr", return_value=ocr), \
                mock.patch.object(ex, "_manga_gpu_worker", return_value=None), \
                mock.patch.object(ex, "_get_paddle_ocr", return_value=None):
            page = ex.PDFLayoutExtractor(pdf)._extract_single_page(pdf, 1, "Japanese")
            region = ex.ocr_region(pdf, 1, page["blocks"][0]["bbox"], "Japanese")
        self.assertEqual(region, "こんにちは世界")
        return page, ocr.sizes

    def test_crops_are_finer_but_boxes_do_not_move(self):
        page1, sizes1 = self.crop_size(1.0)
        page2, sizes2 = self.crop_size(2.0)
        self.assertEqual(page1["blocks"][0]["bbox"], page2["blocks"][0]["bbox"], "box coordinates stay in PDF points")
        (w1, h1), (w2, h2) = sizes1[0], sizes2[0]
        self.assertLessEqual(abs(w1 - 116), 3)                       # 100 px box + 8 px padding on each side
        self.assertLessEqual(abs(h1 - 216), 3)
        self.assertLessEqual(abs(w2 - 2 * w1), 3)
        self.assertLessEqual(abs(h2 - 2 * h1), 3)
        # the box editor's re-OCR (ocr_region) uses the same finer raster
        self.assertLessEqual(abs(sizes2[1][0] - 2 * sizes1[1][0]), 3)

    def test_default_is_two(self):
        self.assertGreaterEqual(ex.OCR_CROP_SCALE, 1.0)
        if "OCR_CROP_SCALE" not in os.environ:
            self.assertEqual(ex.OCR_CROP_SCALE, 2.0)


if __name__ == "__main__":
    unittest.main()
