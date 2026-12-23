"""Shared fixtures for the test/ suite. Run everything with:  .venv/bin/python -m pytest test -q"""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(REPO, "pdf_translate")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)


@pytest.fixture(scope="session")
def app_dir():
    return APP_DIR


@pytest.fixture(scope="session")
def main_module():
    import main
    return main


@pytest.fixture(scope="session")
def client(main_module):
    from fastapi.testclient import TestClient
    return TestClient(main_module.app)   # no "with": startup model preloading is not run


CJK_FONT = next((p for p in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                             "C:\\Windows\\Fonts\\msyh.ttc") if os.path.exists(p)), "")


def make_manga_pdf(path):
    """One B5-ish page: three white bubbles with Japanese text + one screentone panel with text.
    Returns (pdf_path, page_data) in the extractor's format (bbox in PDF points)."""
    import pymupdf as fitz
    doc = fitz.open()
    page = doc.new_page(width=515, height=728)
    # screentone panel (textured background -> LaMa route)
    for x in range(260, 500, 6):
        for y in range(420, 700, 6):
            page.draw_circle((x, y), 1.4, color=(0.35, 0.35, 0.35), fill=(0.35, 0.35, 0.35))
    bubbles = [(30, 40, 150, 200), (300, 60, 470, 190), (40, 420, 190, 620)]
    blocks = []
    for i, (x0, y0, x1, y1) in enumerate(bubbles):
        page.draw_oval(fitz.Rect(x0 - 12, y0 - 12, x1 + 12, y1 + 12), color=(0, 0, 0), fill=(1, 1, 1), width=1.5)
        page.insert_textbox(fitz.Rect(x0, y0, x1, y1), "これはテストのセリフです！", fontsize=16,
                            fontfile=CJK_FONT or None, fontname="cjk" if CJK_FONT else "helv")
        blocks.append({"id": i, "bbox": [x0, y0, x1, y1], "text": "これはテストのセリフです！"})
    tx = (300, 470, 450, 560)
    page.insert_textbox(fitz.Rect(*tx), "ドドドド", fontsize=22, fontfile=CJK_FONT or None,
                        fontname="cjk" if CJK_FONT else "helv")
    blocks.append({"id": 3, "bbox": list(tx), "text": "ドドドド"})
    doc.save(path)
    doc.close()
    return path, {"page_num": 1, "blocks": blocks}


@pytest.fixture()
def manga_pdf(tmp_path):
    return make_manga_pdf(str(tmp_path / "manga.pdf"))
