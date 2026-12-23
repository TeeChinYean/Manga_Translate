"""D1-D4: less data moved per task.
D2 page JPEGs stored (not deflated) in the ZIP; D4 the upload's MD5 is used, no second read;
D3 the source PDF is kept with the last result, so the box editor and its re-render upload nothing."""
import asyncio
import hashlib
import io
import os
import zipfile

import pytest

from conftest import CJK_FONT
from test_p3_pipeline import make_book, run_worker


@pytest.fixture(scope="module")
def finished(main_module, tmp_path_factory):
    """One real worker run (stub extractor + stub LLM) whose task carries a sentinel MD5."""
    main = main_module
    mp = pytest.MonkeyPatch()
    if CJK_FONT:
        mp.setenv("MANGA_FONT", CJK_FONT)
    tmp = tmp_path_factory.mktemp("dm")
    book, pages = make_book(str(tmp / "book.pdf"))
    real_put = asyncio.Queue.put

    async def put_with_md5(self, item):     # D4: the worker must take the MD5 from the task
        if isinstance(item, dict) and "pdf_path" in item:   # only the task, not the worker's own queues
            item["pdf_md5"] = "sentinel-md5"
        return await real_put(self, item)
    mp.setattr(asyncio.Queue, "put", put_with_md5)
    status = run_worker(main, mp, tmp, pages, True, llm_delay=0.2)
    mp.undo()
    yield main, status, book


def test_zip_stores_page_jpegs_without_deflate(finished):
    main, status, _ = finished
    assert status["status"] == "complete", status
    name = status["download_zip_url"].rsplit("/", 1)[-1]
    with zipfile.ZipFile(os.path.join(main.STATIC_DIR, name)) as z:
        pages = [i for i in z.infolist() if i.filename.startswith("page_")]
        assert pages and all(i.compress_type == zipfile.ZIP_STORED for i in pages)


def test_worker_uses_the_md5_from_the_upload(finished):
    main, status, _ = finished
    assert main.last_result["pdf_md5"] == "sentinel-md5"


def test_source_pdf_is_kept_with_the_result(finished):
    main, status, book = finished
    kept = main.last_result["source_pdf"]
    assert os.path.exists(kept) and os.path.dirname(kept) == main.last_result["dir"]
    assert open(kept, "rb").read() == open(book, "rb").read()
    assert main.kept_source_pdf(main.last_result["task_id"]) == kept
    assert main.kept_source_pdf("other-task") == ""


def test_upload_hashes_the_bytes_it_received(main_module, client, manga_pdf):
    main = main_module
    path, _ = manga_pdf
    data = open(path, "rb").read()
    main.translation_queue = asyncio.Queue()
    r = client.post("/api/v1/translate/upload", files={"file": ("m.pdf", data, "application/pdf")},
                    data={"source_lang": "Japanese"})
    assert r.status_code == 200, r.text
    task = main.translation_queue.get_nowait()
    assert task["pdf_md5"] == hashlib.md5(data).hexdigest()
    os.remove(task["pdf_path"])


def test_editor_opens_without_uploading(finished, client):
    main, _, book = finished
    tid = main.last_result["task_id"]
    r = client.post("/api/v1/edit/open", data={"task_id": tid})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["base_available"] and body["total_pages"] == 3
    assert client.get(f"/api/v1/edit/{body['edit_id']}/page/1").status_code == 200
    client.delete(f"/api/v1/edit/{body['edit_id']}")
    assert os.path.exists(main.last_result["source_pdf"])      # closing the editor keeps the result
    assert client.post("/api/v1/edit/open", data={"task_id": "gone"}).status_code == 409
    with open(book, "rb") as f:                                 # sending the file still works
        r = client.post("/api/v1/edit/open", files={"file": ("book.pdf", f, "application/pdf")},
                        data={"task_id": "gone"})
    assert r.status_code == 200 and not r.json()["base_available"]
    client.delete(f"/api/v1/edit/{r.json()['edit_id']}")


def test_rerender_reuses_the_kept_pdf(finished, client):
    main, _, book = finished
    tid = main.last_result["task_id"]
    main.translation_queue = asyncio.Queue()
    corr = '{"pages": {"1": [{"id": 0, "text": "改", "bbox": [30, 40, 150, 200]}]}}'
    r = client.post("/api/v1/translate/upload",
                    data={"source_lang": "Japanese", "corrections_json": corr, "base_task_id": tid})
    assert r.status_code == 200, r.text
    task = main.translation_queue.get_nowait()
    assert task["base_task_id"] == tid and task["filename"] == "book.pdf"
    assert task["pdf_md5"] == "sentinel-md5"
    assert open(task["pdf_path"], "rb").read() == open(book, "rb").read()
    os.remove(task["pdf_path"])                               # the worker's clean-up ...
    assert os.path.exists(main.last_result["source_pdf"])     # ... leaves the kept PDF alone


def test_upload_without_file_needs_a_kept_result(finished, client):
    main, _, _ = finished
    corr = '{"pages": {"1": [{"id": 0, "text": "改", "bbox": [30, 40, 150, 200]}]}}'
    assert client.post("/api/v1/translate/upload", data={"source_lang": "Japanese"}).status_code == 400
    r = client.post("/api/v1/translate/upload",
                    data={"source_lang": "Japanese", "corrections_json": corr, "base_task_id": "gone"})
    assert r.status_code == 409


def test_page_skips_the_file_only_for_a_kept_result(app_dir):
    html = open(os.path.join(app_dir, "templates", "index.html"), encoding="utf-8").read()
    assert "if (!extraFields.base_task_id) formData.append('file', selectedFile);" in html
    assert "if (res.status === 409) res = await openEditor(true);" in html
