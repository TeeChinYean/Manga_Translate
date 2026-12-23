"""P3 in the real worker (stub extractor + stub LLM): in 'overlap' mode pages are erased while
translation is still running, and the output PDF is identical to the old order."""
import asyncio
import copy
import os
import shutil
import time
import uuid

import pymupdf as fitz
import numpy as np
import pytest

from conftest import make_manga_pdf

N_PAGES = 3


def make_book(path):
    one, page_data = make_manga_pdf(path + ".one.pdf")
    doc = fitz.open()
    for _ in range(N_PAGES):
        doc.insert_pdf(fitz.open(one))
    doc.save(path)
    pages = []
    for n in range(1, N_PAGES + 1):
        pd = copy.deepcopy(page_data)
        pd["page_num"] = n
        pages.append(pd)
    return path, pages


def run_worker(main, monkeypatch, tmp_path, pages, erase_ahead, llm_delay):
    from core import extractor, engine

    class StubExtractor:
        def __init__(self, path):
            self.failed_pages = []

        async def extract_layout_stream(self, page_range_list=None, source_lang="Japanese", mask_only=False):
            for pd in pages:
                if page_range_list and pd["page_num"] not in page_range_list:
                    continue
                await asyncio.sleep(0.05)
                yield copy.deepcopy(pd)

    class StubEngine:
        def translate_batch(self, blocks, source_lang="Japanese", target_lang="", context_chunk_size=12, extra_hint=""):
            time.sleep(llm_delay)
            out = []
            for b in blocks:
                t = "" if b.get("id_in_page") == 1 else f"译文{b['page_num']}"
                b["translated_text"] = t
                out.append(t)
            return out, {"time_breakdown": {}}

    monkeypatch.setattr(main, "PDFLayoutExtractor", StubExtractor)
    monkeypatch.setattr(main, "translation_engine", StubEngine())
    monkeypatch.setattr(main, "apply_language_check", lambda *a, **k: [])
    monkeypatch.setattr(main, "ERASE_AHEAD", erase_ahead)
    monkeypatch.setattr(engine, "ensure_turbovec_llm_ready", lambda *a, **k: True)
    monkeypatch.setattr(engine, "set_active_series", lambda *a, **k: "")   # no terms/<series>.json in the repo
    monkeypatch.setattr(extractor, "prepare_extract_devices", lambda: {})
    monkeypatch.setattr(extractor, "unload_models", lambda: [])
    monkeypatch.setattr(extractor, "start_manga_gpu_worker", lambda *a, **k: None)
    for pd in pages:
        for b in pd["blocks"]:
            b["id_in_page"] = b["id"]      # block 1 of every page stays untranslated

    src = str(tmp_path / f"job_{erase_ahead}.pdf")
    shutil.copy(str(tmp_path / "book.pdf"), src)
    task_id = f"t{int(erase_ahead)}-{uuid.uuid4().hex[:8]}"   # unique: status_db is shared
    task = {"task_id": task_id, "pdf_path": src, "source_lang": "Japanese", "target_lang": "Simplified Chinese",
            "filename": "book.pdf", "page_range": "", "pipeline_mode": "auto", "context_chunk_size": 12,
            "translate_batch_lines": 4, "corrections": None, "text_direction": "auto", "font_name": ""}

    async def go():
        worker = asyncio.ensure_future(main.translation_worker())
        await main.translation_queue.put(task)
        for _ in range(1200):
            st = main.status_db.get(task_id, {})
            if st.get("status") in ("complete", "failed"):
                break
            await asyncio.sleep(0.1)
        worker.cancel()
        return main.status_db[task_id]

    main.translation_queue = asyncio.Queue()
    return asyncio.run(go())


def pages_of(status, main):
    name = status["download_url"].rsplit("/", 1)[-1]
    doc = fitz.open(os.path.join(main.STATIC_DIR, name))
    return [np.frombuffer(p.get_pixmap().samples, dtype=np.uint8) for p in doc]


def test_overlap_erases_during_translation_and_output_is_unchanged(main_module, monkeypatch, tmp_path):
    main = main_module
    from conftest import CJK_FONT
    if CJK_FONT:
        monkeypatch.setenv("MANGA_FONT", CJK_FONT)
    make_book(str(tmp_path / "book.pdf"))
    _, pages = make_book(str(tmp_path / "book.pdf"))

    new = run_worker(main, monkeypatch, tmp_path, pages, True, llm_delay=1.5)
    assert new["status"] == "complete", new
    times = new["metrics"]["stage_times"]
    assert "erase_ahead_done" in times and times["erase_ahead_done"] <= times["translate_done"], times
    new_pages = pages_of(new, main)

    old = run_worker(main, monkeypatch, tmp_path, pages, False, llm_delay=1.5)
    assert old["status"] == "complete", old
    assert "erase_ahead_done" not in old["metrics"]["stage_times"]
    old_pages = pages_of(old, main)
    print("\nSTAGES new", times, "\nSTAGES old", old["metrics"]["stage_times"])
    assert len(new_pages) == len(old_pages) == N_PAGES
    for a, b in zip(new_pages, old_pages):
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 3
