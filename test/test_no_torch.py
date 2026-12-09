"""The app must import and pick ONNX models when PyTorch is not installed."""
import os
import subprocess
import sys
import unittest

from helpers import REPO

CODE = r"""
import sys
sys.modules["torch"] = None          # any 'import torch' now raises ImportError
sys.path.insert(0, "pdf_translate")
import os; os.chdir("pdf_translate")
import main
from core import extractor as ex, manga_ocr_onnx
ex.prepare_extract_devices()
if manga_ocr_onnx.available():
    assert getattr(ex._get_manga_ocr(), "is_onnx", False), "ONNX MangaOCR not used"
print("NO_TORCH_OK")
"""


class NoTorchTests(unittest.TestCase):
    def test_imports_without_torch(self):
        try:
            import fastapi  # noqa: F401
        except ImportError:
            self.skipTest("needs the app dependencies (uv sync)")
        r = subprocess.run([sys.executable, "-c", CODE], cwd=REPO, capture_output=True, text=True,
                           timeout=170, env={**os.environ, "EXTRACT_DEVICE": "cpu"})
        self.assertIn("NO_TORCH_OK", r.stdout, r.stderr[-2000:])

    def test_pyproject_has_no_torch_in_main_deps(self):
        src = open(os.path.join(REPO, "pyproject.toml"), encoding="utf-8").read()
        main_deps = src.split("[project.optional-dependencies]")[0]
        self.assertNotIn('"torch', main_deps)
        self.assertIn("override-dependencies", src)


if __name__ == "__main__":
    unittest.main()
