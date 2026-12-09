"""main.py logs INFO (placement, timings) to the console and to data/app.log."""
import os
import subprocess
import sys
import unittest

from helpers import REPO

CODE = r"""
import logging, os, sys
sys.path.insert(0, "."); import main
from logging.handlers import RotatingFileHandler
root = logging.getLogger()
assert root.level == logging.INFO, root.level
assert any(isinstance(h, RotatingFileHandler) for h in root.handlers)
print("LOG_OK")
"""


class LoggingTests(unittest.TestCase):
    def test_info_level_and_file(self):
        try:
            import fastapi  # noqa: F401
        except ImportError:
            self.skipTest("needs the app dependencies (uv sync)")
        cwd = os.path.join(REPO, "pdf_translate")
        r = subprocess.run([sys.executable, "-c", CODE], cwd=cwd, capture_output=True, text=True, timeout=170)
        self.assertIn("LOG_OK", r.stdout, r.stderr[-1500:])


if __name__ == "__main__":
    unittest.main()
