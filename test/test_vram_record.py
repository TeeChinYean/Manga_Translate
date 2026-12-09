"""B29 baseline: VRAM measured after a fresh llama-server start; lowest value kept per setup."""
import os
import tempfile
import unittest
from unittest import mock

import helpers  # noqa: F401

try:
    from core import engine, llama_local
except ImportError:
    engine = None


@unittest.skipIf(engine is None, "needs httpx")
class VramRecordTests(unittest.TestCase):
    def setUp(self):
        self.f = os.path.join(tempfile.mkdtemp(), "llm_vram_best.json")
        self.p = mock.patch.object(engine, "_LLM_VRAM_FILE", self.f)
        self.p.start()
        os.environ.pop("LLM_EXPECTED_VRAM_MB", None)

    def tearDown(self):
        self.p.stop()

    def test_keeps_lowest(self):
        with mock.patch.object(llama_local, "config_key", return_value="k1"):
            engine.record_llm_vram(3300)
            engine.record_llm_vram(3900)          # restart with LaMa on the GPU: too high
            self.assertEqual(engine._llm_expected_mb(), 3300)
            engine.record_llm_vram(3100)
            self.assertEqual(engine._llm_expected_mb(), 3100)

    def test_other_setup_ignored(self):
        with mock.patch.object(llama_local, "config_key", return_value="k1"):
            engine.record_llm_vram(3300)
        with mock.patch.object(llama_local, "config_key", return_value="k2"):
            self.assertIsNone(engine._llm_expected_mb())
            engine.record_llm_vram(3500)          # new setup: new baseline even if higher
            self.assertEqual(engine._llm_expected_mb(), 3500)

    def test_evicted_check_uses_record(self):
        with mock.patch.object(llama_local, "config_key", return_value="k1"):
            engine.record_llm_vram(3200)
            self.assertTrue(engine.llm_vram_evicted(used_mb=2300))
            self.assertFalse(engine.llm_vram_evicted(used_mb=3150))


if __name__ == "__main__":
    unittest.main()
