"""P4: a box-editor re-render that only changes text / font / size / direction re-letters the
kept erased page instead of erasing again, with the same result as a full render."""
import asyncio
import copy
import os
import shutil
import uuid

import numpy as np
import pytest
from PIL import Image

from test_p3_erase_split import TMAP, full_render, load, run
from test_p3_pipeline import make_book, run_worker, pages_of


@pytest.fixture()
def setup(manga_pdf, tmp_path, monkeypatch):
    import pymupdf as fitz
    from conftest import CJK_FONT
    if CJK_FONT:
        monkeypatch.setenv("MANGA_FONT", CJK_FONT)
    from core import renderer as R
    pdf, page_data = manga_pdf
    return R, pdf, fitz.open(pdf)[0], page_data, tmp_path


def first_run(R, pdf, page, pd, d):
    r = R.PDFLayoutRenderer(pdf, text_direction="auto")
    full_render(r, page, pd, TMAP, d)
    return r.erased_meta[1]


def test_reletter_from_cache_equals_full_render(setup):
    R, pdf, page, pd, tmp = setup
    cached = first_run(R, pdf, page, pd, tmp / "first")
    new_text = dict(TMAP)
    new_text[(1, 0)] = "改过的台词，长一点看看换行"
    pd2 = copy.deepcopy(pd)
    pd2["blocks"][2]["direction"] = "horizontal"          # per-box override from the editor
    pd2["blocks"][0]["bbox"] = [v + 0.3 for v in pd2["blocks"][0]["bbox"]]   # editor round trip
    r2 = R.PDFLayoutRenderer(pdf, text_direction="auto")
    erased = r2.erased_from_cache(cached, pd2)
    assert erased is not None
    os.makedirs(tmp / "re", exist_ok=True)
    out = run(r2.letter_page(erased, page, new_text, str(tmp / "re")))
    pd3 = copy.deepcopy(pd)
    pd3["blocks"][2]["direction"] = "horizontal"
    ref = full_render(R.PDFLayoutRenderer(pdf, text_direction="auto"), page, pd3, new_text, tmp / "ref")
    assert np.abs(load(out) - load(ref)).max() == 0


@pytest.mark.parametrize("change", ["moved", "deleted", "params", "file_gone"])
def test_cache_not_used_when_erase_would_differ(setup, change):
    R, pdf, page, pd, tmp = setup
    cached = first_run(R, pdf, page, pd, tmp / "first")
    pd2 = copy.deepcopy(pd)
    r2 = R.PDFLayoutRenderer(pdf, text_direction="auto")
    if change == "moved":
        pd2["blocks"][1]["bbox"][0] += 5
    elif change == "deleted":
        del pd2["blocks"][1]
    elif change == "params":
        r2 = R.PDFLayoutRenderer(pdf, text_direction="auto", ink_thresh=80)
    else:
        os.remove(cached["path"])
    assert r2.erased_from_cache(cached, pd2) is None


def test_newly_translated_box_falls_back_to_full_render(setup):
    R, pdf, page, pd, tmp = setup
    tmap = {k: v for k, v in TMAP.items() if k != (1, 2)}
    r = R.PDFLayoutRenderer(pdf, text_direction="auto")
    full_render(r, page, pd, tmap, tmp / "first")          # block 2 was not erased then (flushes too)
    erased = R.PDFLayoutRenderer(pdf, text_direction="auto").erased_from_cache(r.erased_meta[1], pd)
    os.makedirs(tmp / "re", exist_ok=True)
    assert run(R.PDFLayoutRenderer(pdf).letter_page(erased, page, TMAP, str(tmp / "re"))) is None


def test_store_last_result_keeps_erased_pages(main_module, tmp_path, monkeypatch):
    main = main_module
    monkeypatch.setattr(main, "LAST_RESULT_DIR", str(tmp_path / "last"))
    jpg, png = tmp_path / "p.jpg", tmp_path / "e.png"
    Image.new("RGB", (8, 8)).save(jpg)
    Image.new("RGB", (8, 8)).save(png)
    main.store_last_result("t1", {1: str(jpg)}, {1: {"page": 1}}, {1: {"path": str(png), "blocks": [], "regions": {}, "params": (1,)}})
    kept = main.last_result["erased"][1]
    assert kept["path"].startswith(str(tmp_path / "last" / "t1")) and os.path.exists(kept["path"])
    main.drop_last_result()
    assert not os.path.exists(kept["path"])


def test_editor_rerender_in_worker_reuses_erase(main_module, monkeypatch, tmp_path):
    """Normal run, then a box-editor run that only changes one translation: the edited page is
    re-lettered without new masks / inpainting, and looks like a full re-render."""
    main = main_module
    from conftest import CJK_FONT
    if CJK_FONT:
        monkeypatch.setenv("MANGA_FONT", CJK_FONT)
    monkeypatch.setattr(main, "LAST_RESULT_DIR", str(tmp_path / "last"))
    _, pages = make_book(str(tmp_path / "book.pdf"))
    first = run_worker(main, monkeypatch, tmp_path, pages, True, llm_delay=0.0)
    assert first["status"] == "complete", first
    assert set(main.last_result["erased"]) == {1, 2, 3}

    rows = {2: [{"id": b["id"], "bbox": list(b["bbox"]), "raw": b["text"],
                 "text": ("全新的译文" if b["id"] == 0 else ("" if b["id"] == 1 else "译文2"))}
                for b in pages[1]["blocks"]]}

    def edit_task(task_id, base):
        src = str(tmp_path / f"{task_id}.pdf")
        shutil.copy(str(tmp_path / "book.pdf"), src)
        return {"task_id": task_id, "pdf_path": src, "source_lang": "Japanese", "target_lang": "Simplified Chinese",
                "filename": "book.pdf", "page_range": "2", "pipeline_mode": "serial", "context_chunk_size": 12,
                "translate_batch_lines": 4, "corrections": copy.deepcopy(rows), "base_task_id": base,
                "text_direction": "auto", "font_name": ""}

    async def go(task):
        worker = asyncio.ensure_future(main.translation_worker())
        await main.translation_queue.put(task)
        for _ in range(1200):
            if main.status_db.get(task["task_id"], {}).get("status") in ("complete", "failed"):
                break
            await asyncio.sleep(0.1)
        worker.cancel()
        return main.status_db[task["task_id"]]

    main.translation_queue = asyncio.Queue()
    edited = asyncio.run(go(edit_task("e1-" + uuid.uuid4().hex[:8], first_task_id(main))))
    assert edited["status"] == "complete", edited
    rb = edited["metrics"].get("render_breakdown") or {}
    assert "masks" not in rb and "lama_page" not in rb and "telea" not in rb, rb   # nothing erased again
    reused = pages_of(edited, main)

    main.last_result["erased"].clear()                       # same edit, but without the cache
    main.translation_queue = asyncio.Queue()
    full = asyncio.run(go(edit_task("e2-" + uuid.uuid4().hex[:8], first_task_id(main))))
    assert full["status"] == "complete", full
    assert "masks" in (full["metrics"].get("render_breakdown") or {})
    for a, b in zip(reused, pages_of(full, main)):
        assert np.abs(a.astype(int) - b.astype(int)).max() <= 3


def first_task_id(main):
    return main.last_result["task_id"]
