"""core.extract_cache: a second run of the same PDF with the same models and settings does not
detect / OCR again, and anything that could change the result starts a new cache."""
import glob
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import helpers  # noqa: F401
from core import extract_cache as xc
from core import extractor as ex

PAGE = {"page_num": 3, "page_width": 595.2756, "page_height": 846.077,
        "blocks": [{"id": 1, "text": "今日は「春」だ！", "bbox": [1.5, 2.25, 30.0, 40.0], "lines_bboxes": [[1.5, 2.25, 30.0, 40.0]],
                    "font_size": 12.0, "font_name": "Helvetica", "color": (0.0, 0.0, 0.0), "ocr_engine": "MangaOCR"}],
        "_text_mask_png": bytes(range(256)) * 40}
PDFS = sorted(glob.glob(os.path.join(helpers.REPO, "..", "*第5巻.pdf")))


class CacheDirTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="mt_xcache_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.pdf = os.path.join(self.dir, "book.pdf")
        with open(self.pdf, "wb") as f:
            f.write(b"%PDF-1.4 one book")
        for patch in (mock.patch.dict(os.environ, {"EXTRACT_CACHE": "1"}), mock.patch.object(xc, "CACHE_DIR", os.path.join(self.dir, "cache")),
                      mock.patch.dict(xc._OPEN, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)

    def files(self):
        return sorted(glob.glob(os.path.join(xc.CACHE_DIR, "*.jsonl")))


class PageCacheTests(CacheDirTest):
    def test_page_comes_back_exactly_and_as_a_fresh_copy(self):
        cache = xc.open_cache(self.pdf, {"lang": "Japanese"})
        self.assertIsNone(cache.get(3))
        self.assertTrue(cache.put(3, PAGE))
        got = cache.get(3)
        self.assertEqual(got, PAGE)
        self.assertIsInstance(got["blocks"][0]["color"], tuple)
        self.assertIsInstance(got["_text_mask_png"], bytes)
        got["blocks"][0]["translated_text"] = "改过"
        self.assertNotIn("translated_text", cache.get(3)["blocks"][0], "what a job adds later never reaches the cache")
        xc._OPEN.clear()                                              # the next start of the app
        self.assertEqual(xc.open_cache(self.pdf, {"lang": "Japanese"}).get(3), PAGE)
        self.assertEqual(len(self.files()), 1, "one file per volume")

    def test_same_content_under_another_name_is_the_same_book(self):
        xc.open_cache(self.pdf, {"a": 1}).put(3, PAGE)
        copy = os.path.join(self.dir, "upload_1234.pdf")
        shutil.copy(self.pdf, copy)
        self.assertEqual(xc.open_cache(copy, {"a": 1}).get(3), PAGE)
        with open(copy, "ab") as f:
            f.write(b" second edition")
        self.assertIsNone(xc.open_cache(copy, {"a": 1}).get(3), "other content: other cache")
        self.assertIsNone(xc.open_cache(self.pdf, {"a": 2}).get(3), "other settings: other cache")

    def test_cut_off_or_damaged_lines_are_extracted_again(self):
        cache = xc.open_cache(self.pdf, {})
        cache.put(1, dict(PAGE, page_num=1))
        cache.put(2, dict(PAGE, page_num=2))
        with open(cache.path, "a", encoding="utf-8") as f:
            f.write('4\t{"page_num": 4, "blocks": [')                 # the app was closed while writing
        with open(cache.path, "r+", encoding="utf-8") as f:
            text = f.read()
            f.seek(0)
            f.write(text.replace('2\t{"page_num":2', '2\t{"page_num":7', 1))
        xc._OPEN.clear()
        cache = xc.open_cache(self.pdf, {})
        self.assertEqual(cache.get(1)["page_num"], 1)
        self.assertIsNone(cache.get(2), "a line that holds another page is not trusted")
        self.assertIsNone(cache.get(4))
        self.assertTrue(cache.put(4, dict(PAGE, page_num=4)))
        xc._OPEN.clear()
        self.assertEqual(xc.open_cache(self.pdf, {}).get(4)["page_num"], 4, "writing goes on after a cut-off line")

    def test_switched_off_and_unknown_values(self):
        with mock.patch.dict(os.environ, {"EXTRACT_CACHE": "0"}):
            self.assertIsNone(xc.open_cache(self.pdf, {}))
        cache = xc.open_cache(self.pdf, {})
        self.assertFalse(cache.put(5, {"page_num": 5, "thing": object()}), "not kept, and no exception")
        self.assertIsNone(cache.get(5))
        self.assertIsNone(xc.open_cache(os.path.join(self.dir, "missing.pdf"), {}), "no PDF: no cache, no exception")

    def test_oldest_volumes_are_dropped_when_the_folder_is_full(self):
        paths = []
        for n in range(3):
            pdf = os.path.join(self.dir, f"v{n}.pdf")
            with open(pdf, "wb") as f:
                f.write(b"volume %d" % n)
            cache = xc.open_cache(pdf, {})
            cache.put(1, dict(PAGE, page_num=1))
            os.utime(cache.path, (1000 + n, 1000 + n))               # v0 was used longest ago
            paths.append(cache.path)
        size = os.path.getsize(paths[0])
        self.assertEqual(xc.prune(limit=2 * size + 10), 1)
        self.assertEqual(self.files(), sorted(paths[1:]))
        self.assertEqual(xc.prune(limit=0, keep=paths[2]), 1, "the volume in use stays")
        self.assertEqual(self.files(), [paths[2]])

    def test_pages_from_several_threads(self):
        cache = xc.open_cache(self.pdf, {})
        threads = [threading.Thread(target=cache.put, args=(n, dict(PAGE, page_num=n))) for n in range(1, 25)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        xc._OPEN.clear()
        again = xc.open_cache(self.pdf, {})
        self.assertEqual([again.get(n)["page_num"] for n in range(1, 25)], list(range(1, 25)))


class Counting(ex.PDFLayoutExtractor):
    calls = []

    def __init__(self, pdf):
        self.pdf_path, self.num_pages, self.failed_pages = pdf, 9, []
        self._page_caches, self.cached_pages = {}, 0

    def _extract_page_now(self, pdf_path, page_num, source_lang="Japanese"):
        Counting.calls.append(("full", page_num, source_lang))
        if page_num == 9:
            raise RuntimeError("bad page")
        return dict(PAGE, page_num=page_num)

    def _text_mask_page_now(self, pdf_path, page_num):
        Counting.calls.append(("mask", page_num))
        return {"page_num": page_num, "blocks": [], "page_width": 1.0, "page_height": 2.0, "_text_mask_png": b"png"}


class ExtractorCacheTests(CacheDirTest):
    def setUp(self):
        super().setUp()
        Counting.calls = []

    def run_pages(self, pages=(1, 2), lang="Japanese"):
        extractor = Counting(self.pdf)
        return [extractor._extract_single_page(self.pdf, p, lang) for p in pages], extractor

    def test_second_run_does_not_extract_again(self):
        first, _ = self.run_pages()
        second, extractor = self.run_pages()
        self.assertEqual(first, second)
        self.assertEqual(len(Counting.calls), 2)
        self.assertEqual(extractor.cached_pages, 2)
        self.run_pages(pages=(2, 3))
        self.assertEqual(Counting.calls[-1], ("full", 3, "Japanese"), "only the new page is extracted")

    def test_what_changes_the_result_starts_a_new_cache(self):
        self.run_pages()
        self.run_pages(lang="English")
        self.assertEqual(len(Counting.calls), 4, "another language")
        with mock.patch.object(ex, "OCR_CROP_SCALE", ex.OCR_CROP_SCALE + 1):
            self.run_pages()
        self.assertEqual(len(Counting.calls), 6, "another crop resolution")
        with mock.patch.dict(os.environ, {"MANGA_OCR_BEAMS": "4"}):
            self.run_pages()
        self.assertEqual(len(Counting.calls), 8, "another decoding setting")
        with mock.patch.dict(ex._CACHE_CODE, {"digest": "edited"}):
            self.run_pages()
        self.assertEqual(len(Counting.calls), 10, "the extraction code was edited")
        with mock.patch.dict(os.environ, {"MANGA_OCR_THREADS": "3", "EXTRACT_WORKERS": "2", "DETECTOR_DEVICE": "cpu"}):
            self.run_pages()
        self.assertEqual(len(Counting.calls), 10, "thread counts and devices do not change the result")

    def test_mask_only_pages_have_their_own_cache(self):
        extractor = Counting(self.pdf)
        extractor._text_mask_single_page(self.pdf, 1)
        extractor._extract_single_page(self.pdf, 1)
        Counting(self.pdf)._text_mask_single_page(self.pdf, 1)
        self.assertEqual(Counting.calls, [("mask", 1), ("full", 1, "Japanese")])

    def test_failed_page_is_not_kept_and_switch_off_works(self):
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                Counting(self.pdf)._extract_single_page(self.pdf, 9)
        self.assertEqual(len(Counting.calls), 2)
        with mock.patch.dict(os.environ, {"EXTRACT_CACHE": "0"}):
            self.run_pages()
            self.run_pages()
        self.assertEqual(len(Counting.calls), 6)
        self.assertEqual(self.files(), [], "nothing is written while it is off")

    def test_settings_name_the_models_and_the_result_settings_only(self):
        settings = ex._cache_settings("Japanese", False)
        self.assertIn("MANGA_OCR_BEAMS", settings["env"])
        self.assertIn("MANGA_OCR_INT8", settings["env"])
        for name in settings["env"]:
            self.assertFalse(any(part in name for part in ("THREADS", "WORKERS", "DEVICE", "CACHE")), name)
        self.assertEqual(len(settings["code"]), 40)


@unittest.skipUnless(PDFS and ex._get_comic_detector() is not None, "test PDF or detector model missing")
class RealPageTests(CacheDirTest):
    def test_real_page_is_the_same_from_the_cache(self):
        pdf = PDFS[0]
        first = ex.PDFLayoutExtractor(pdf)._extract_single_page(pdf, 12, "Japanese")
        with mock.patch.object(ex.PDFLayoutExtractor, "_extract_page_now", side_effect=AssertionError("extracted again")):
            second_extractor = ex.PDFLayoutExtractor(pdf)
            second = second_extractor._extract_single_page(pdf, 12, "Japanese")
        self.assertEqual(first, second)
        self.assertGreater(len(first["blocks"]), 3)
        self.assertEqual(second_extractor.cached_pages, 1)
        self.assertLess(os.path.getsize(self.files()[0]), 400_000, "about the size of the page's text mask")


if __name__ == "__main__":
    unittest.main()
