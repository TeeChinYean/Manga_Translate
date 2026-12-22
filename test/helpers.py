"""Shared test helpers: put pdf_translate/ on sys.path and make a fake repo layout."""
import os
import sys
import tempfile

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "pdf_translate"))
# tests that import main.py must not write into the real data/app.log
os.environ.setdefault("APP_LOG", os.path.join(tempfile.gettempdir(), "manga_translate_test_app.log"))
# the same result on every computer: no model moves to an integrated GPU unless a test asks for it
os.environ.setdefault("DETECTOR_DEVICE", "cpu")
os.environ.setdefault("OCR_ENCODER_DEVICE", "cpu")
# and no test reads or writes the real extraction cache
os.environ.setdefault("EXTRACT_CACHE", "0")


def fake_repo(files):
    """Create a temp dir with the given relative files (empty). Returns its path."""
    root = tempfile.mkdtemp(prefix="mt_test_")
    for rel in files:
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
    return root
