"""ONNX MangaOCR that fails on the GPU provider moves to CPU instead of disappearing."""
import unittest
from unittest import mock

import helpers  # noqa: F401

try:
    from core import extractor as ex, manga_ocr_onnx
except ImportError:
    ex = None


class FakeOcr:
    def __init__(self, providers):
        if "FakeGPU" in providers:
            raise RuntimeError("DirectML: node not supported")
        self.providers = providers
        self.is_onnx = True

    def batch(self, images):
        return [""] * len(images)


@unittest.skipIf(ex is None, "needs the app dependencies")
class GpuFallbackTests(unittest.TestCase):
    def test_gpu_failure_goes_to_cpu(self):
        with mock.patch.object(ex, "_ort_gpu_provider", return_value="FakeGPU"), \
             mock.patch.object(ex, "_device_for", return_value="gpu"), \
             mock.patch.object(manga_ocr_onnx, "MangaOcrOnnx", FakeOcr), \
             mock.patch.object(ex, "_measure_gpu_cost", side_effect=lambda n, f: f()), \
             mock.patch.dict(ex._PLACEMENT, {"manga_ocr": "gpu"}):
            ex._MANGA_OCR_INSTANCE = None
            ex._load_manga_onnx()
            self.assertEqual(ex._MANGA_OCR_INSTANCE.providers, ["CPUExecutionProvider"])
            self.assertEqual(ex._PLACEMENT["manga_ocr"], "cpu")
        ex._MANGA_OCR_INSTANCE = None


if __name__ == "__main__":
    unittest.main()
