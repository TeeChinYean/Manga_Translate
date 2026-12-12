"""Pages with nothing to draw are passed through: original page in the PDF, original picture in the ZIP."""
import io
import os
import tempfile
import unittest
import zipfile

import cv2
import fitz
import numpy as np

import helpers  # noqa: F401

try:
    import main
except Exception:                                                    # pragma: no cover
    main = None


def jpeg_bytes(seed=0, h=850, w=600):
    img = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def make_pdf():
    """p1 one full-page JPEG; p2 JPEG + digital text; p3 two pictures; p4 a picture on half the page; p5 text only."""
    path = os.path.join(tempfile.mkdtemp(prefix="mt_pass_"), "book.pdf")
    doc = fitz.open()
    jpg = jpeg_bytes(1)
    doc.new_page(width=600, height=850).insert_image(fitz.Rect(0, 0, 600, 850), stream=jpg)
    p2 = doc.new_page(width=600, height=850)
    p2.insert_image(p2.rect, stream=jpeg_bytes(2))
    p2.insert_text((50, 100), "digital text")
    p3 = doc.new_page(width=600, height=850)
    p3.insert_image(fitz.Rect(0, 0, 600, 425), stream=jpeg_bytes(3, 425))
    p3.insert_image(fitz.Rect(0, 425, 600, 850), stream=jpeg_bytes(4, 425))
    doc.new_page(width=600, height=850).insert_image(fitz.Rect(0, 0, 600, 425), stream=jpeg_bytes(5, 425))
    doc.new_page(width=600, height=850).insert_text((50, 100), "only text")
    doc.save(path)
    doc.close()
    return path, jpg


@unittest.skipIf(main is None, "needs the app dependencies (uv sync)")
class PassthroughTests(unittest.TestCase):
    def test_page_has_translation(self):
        page = {"page_num": 3, "blocks": [{"id": 1}, {"id": 2}]}
        self.assertFalse(main.page_has_translation(page, {}))
        self.assertFalse(main.page_has_translation(page, {(3, 1): "  ", (4, 1): "别的页"}))
        self.assertTrue(main.page_has_translation(page, {(3, 2): "你好"}))
        self.assertFalse(main.page_has_translation({"page_num": 3, "blocks": []}, {(3, 1): "你好"}))

    def test_original_picture_only_for_a_plain_scanned_page(self):
        path, jpg = make_pdf()
        doc = fitz.open(path)
        try:
            data, ext = main.original_page_image(doc, 1)
            self.assertEqual((data, ext), (jpg, "jpg"), "the embedded JPEG comes back byte for byte")
            for page_num, why in ((2, "has digital text"), (3, "two pictures"), (4, "picture covers half the page"), (5, "no picture")):
                self.assertIsNone(main.original_page_image(doc, page_num), why)
        finally:
            doc.close()

    def test_zip_has_every_page(self):
        path, jpg = make_pdf()
        tmp = os.path.dirname(path)
        rendered = os.path.join(tmp, "page_2.jpg")
        with open(rendered, "wb") as f:
            f.write(jpeg_bytes(9))
        extra = os.path.join(tmp, "script.xlsx")
        open(extra, "wb").close()
        out = os.path.join(tmp, "out.zip")
        main.write_result_zip(out, path, 5, {2: rendered}, passthrough={1, 5}, extras=[extra, None, os.path.join(tmp, "missing.json")])
        with zipfile.ZipFile(out) as z:
            self.assertEqual(sorted(z.namelist()), ["page_001.jpg", "page_002.jpg", "page_005.jpg", "script.xlsx"])
            self.assertEqual(z.read("page_001.jpg"), jpg, "untouched page: its own picture, not a re-encoded one")
            raster = cv2.imdecode(np.frombuffer(z.read("page_005.jpg"), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(raster.shape[0], 1600, "a page that is not one picture is rasterised like a rendered page")
        # pages 3 and 4 were outside the task (neither rendered nor passed through): not in the archive, as before

    def test_no_passthrough_needs_no_pdf(self):
        tmp = tempfile.mkdtemp(prefix="mt_pass_")
        rendered = os.path.join(tmp, "p.jpg")
        with open(rendered, "wb") as f:
            f.write(jpeg_bytes(7))
        out = os.path.join(tmp, "out.zip")
        main.write_result_zip(out, os.path.join(tmp, "gone.pdf"), 2, {1: rendered})
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.namelist(), ["page_001.jpg"])


if __name__ == "__main__":
    unittest.main()
