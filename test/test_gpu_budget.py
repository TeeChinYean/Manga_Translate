"""GPU placement next to the LLM on a 4 GB card (~585 MB free)."""
import os
import unittest
from unittest import mock

import helpers  # noqa: F401
from core import gpu_budget as gb


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.p = mock.patch.dict(gb.MODEL_VRAM_MB, dict(gb.DEFAULT_MODEL_VRAM_MB))
        self.p.start()

    def tearDown(self):
        self.p.stop()

    def plan(self, free, **env):
        with mock.patch.dict(os.environ, env):
            return gb.plan_placement({"comic_detector": True, "manga_ocr": True, "paddle_ocr": True}, free_mb=free)

    def test_cpu_mode_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EXTRACT_DEVICE", None)
            self.assertEqual(self.plan(2000)["manga_ocr"], "cpu")

    def test_manga_ocr_fits_next_to_llm(self):
        p = self.plan(452, EXTRACT_DEVICE="auto")        # measured free next to the Q5 MTP LLM (2026-12-10)
        self.assertEqual(p["manga_ocr"], "gpu")
        self.assertEqual(p["comic_detector"], "cpu")       # ~700 MB: does not fit

    def test_nothing_when_too_little(self):
        p = self.plan(250, EXTRACT_DEVICE="auto")
        self.assertEqual({p[m] for m in ("comic_detector", "manga_ocr", "paddle_ocr")}, {"cpu"})


if __name__ == "__main__":
    unittest.main()
