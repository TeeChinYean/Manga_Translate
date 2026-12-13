"""Stream extraction hands the pages on in reading order, whatever order they finish in."""
import asyncio
import time
import unittest
from unittest import mock

import helpers  # noqa: F401
from core import extractor as ex


class Extractor(ex.PDFLayoutExtractor):
    def __init__(self, seconds, fail=()):
        self.pdf_path, self.num_pages, self.failed_pages = "x.pdf", len(seconds), []
        self.seconds, self.fail, self.started = seconds, set(fail), []

    def _extract_single_page(self, pdf_path, page_num, source_lang="Japanese"):
        self.started.append(page_num)
        time.sleep(self.seconds[page_num - 1])
        if page_num in self.fail:
            raise RuntimeError("bad page")
        return {"page_num": page_num, "blocks": []}

    _text_mask_single_page = _extract_single_page


def collect(extractor, workers, stop_after=None, **kw):
    async def run():
        out = []
        stream = extractor.extract_layout_stream(**kw)
        async for page in stream:
            out.append(page["page_num"])
            if stop_after and len(out) >= stop_after:
                await stream.aclose()
                break
        return out
    with mock.patch.object(ex, "EXTRACT_WORKERS", workers):
        return asyncio.run(run())


class ExtractOrderTests(unittest.TestCase):
    SLOW_FIRST = [0.08, 0.01, 0.06, 0.01, 0.05, 0.01, 0.01, 0.04, 0.01]      # page 1 finishes after page 2 ...

    def test_reading_order_with_one_worker_and_with_several(self):
        for workers in (1, 2, 4):
            extractor = Extractor(self.SLOW_FIRST)
            self.assertEqual(collect(extractor, workers), list(range(1, 10)), workers)
            if workers == 1:
                self.assertEqual(extractor.started, list(range(1, 10)), "one worker also starts them in order")

    def test_selected_pages_and_mask_only(self):
        extractor = Extractor(self.SLOW_FIRST)
        self.assertEqual(collect(extractor, 2, page_range_list=[7, 2, 9, 4, 5], mask_only=True), [2, 4, 5, 7, 9])

    def test_failed_page_is_reported_and_the_rest_keeps_its_order(self):
        extractor = Extractor(self.SLOW_FIRST, fail={3})
        self.assertEqual(collect(extractor, 2), [1, 2, 4, 5, 6, 7, 8, 9])
        self.assertEqual([p for p, _ in extractor.failed_pages], [3])

    def test_a_page_is_not_held_back_by_later_pages(self):
        extractor = Extractor([0.01, 0.01, 0.01, 0.6])

        async def third_page_after():
            t, n = time.time(), 0
            async for _ in extractor.extract_layout_stream():
                n += 1
                if n == 3:
                    return time.time() - t

        with mock.patch.object(ex, "EXTRACT_WORKERS", 4):
            self.assertLess(asyncio.run(third_page_after()), 0.3, "pages 1-3 are handed on while page 4 still runs")

    def test_cancelled_job_does_not_start_the_waiting_pages(self):
        extractor = Extractor([0.02] * 8)
        self.assertEqual(collect(extractor, 1, stop_after=1), [1])
        self.assertLessEqual(len(extractor.started), 2, "only the page that was already running")


if __name__ == "__main__":
    unittest.main()
