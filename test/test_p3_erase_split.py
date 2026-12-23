"""P3: a page can be erased before its translation exists, then lettered; the result matches
the one-shot render, and a guessed block that stays untranslated looks like the source again."""
import asyncio
import os

import numpy as np
import pytest
from PIL import Image

TMAP = {(1, 0): "这是测试台词", (1, 1): "你好啊", (1, 2): "再见", (1, 3): "轰轰轰"}


@pytest.fixture()
def setup(manga_pdf, tmp_path, monkeypatch):
    import pymupdf as fitz
    from conftest import CJK_FONT
    if CJK_FONT:
        monkeypatch.setenv("MANGA_FONT", CJK_FONT)
    from core import renderer as R
    pdf, page_data = manga_pdf
    doc = fitz.open(pdf)
    return R, R.PDFLayoutRenderer(pdf, text_direction="auto"), doc[0], page_data, tmp_path


def run(coro):
    return asyncio.run(coro)


def load(path):
    return np.array(Image.open(path).convert("RGB")).astype(int)


def full_render(r, page, pd, tmap, d):
    os.makedirs(d, exist_ok=True)

    async def go():
        out = await r.render_single_page_to_temp(pd, page, tmap, str(d), asyncio.Semaphore(1))
        await r.flush_erased()      # erased PNG is written in the background (D1)
        return out
    return run(go())


def ahead_render(r, page, pd, tmap, d, erase_ids, keep_healed=True):
    os.makedirs(d, exist_ok=True)

    async def go():
        erased = await r.erase_page(pd, page, {}, asyncio.Semaphore(1), erase_ids=set(erase_ids),
                                    save_dir=str(d), keep_original=False, keep_healed=keep_healed)
        out = await r.letter_page(erased, page, tmap, str(d))
        await r.flush_erased()
        return out
    return run(go())


def test_erase_ahead_equals_full_render(setup):
    R, r, page, pd, tmp = setup
    full = load(full_render(r, page, pd, TMAP, tmp / "full"))
    ahead = load(ahead_render(r, page, pd, TMAP, tmp / "ahead", {0, 1, 2, 3}))
    assert np.abs(full - ahead).max() == 0
    original = load(full_render(r, page, pd, {}, tmp / "orig"))
    assert np.abs(full - original).max() > 50          # something was really erased and drawn


def test_untranslated_guess_is_put_back(setup):
    R, r, page, pd, tmp = setup
    tmap = {k: v for k, v in TMAP.items() if k != (1, 1)}
    ahead = load(ahead_render(r, page, pd, tmap, tmp / "ahead", {0, 1, 2, 3}))
    full = load(full_render(r, page, pd, tmap, tmp / "full"))       # block 1 never erased
    original = load(full_render(r, page, pd, {}, tmp / "orig"))
    scale = full.shape[0] / 728.0
    x0, y0, x1, y1 = [int(v * scale) for v in pd["blocks"][1]["bbox"]]
    inner = (slice(y0 + 8, y1 - 8), slice(x0 + 8, x1 - 8))
    assert np.abs(ahead[inner] - original[inner]).max() <= 2       # looks like the source again
    far = np.ones(full.shape[:2], dtype=bool)
    far[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = False
    assert np.abs(ahead[far] - full[far]).max() <= 2               # rest of the page unchanged


def test_incomplete_guess_falls_back(setup):
    R, r, page, pd, tmp = setup
    assert ahead_render(r, page, pd, TMAP, tmp / "ahead", {0, 2, 3}) is None   # block 1 translated, not erased


def test_nothing_translated_saves_the_source(setup):
    R, r, page, pd, tmp = setup
    ahead = load(ahead_render(r, page, pd, {}, tmp / "ahead", {0, 1, 2, 3}))
    original = load(full_render(r, page, pd, {}, tmp / "orig"))
    assert np.abs(ahead - original).max() == 0


def test_full_render_leaves_erased_png_for_reuse(setup):
    R, r, page, pd, tmp = setup
    full_render(r, page, pd, TMAP, tmp / "full")
    assert os.path.exists(tmp / "full" / "erased_1.png")


def test_cpu_only_lama_uses_the_cpu_session(monkeypatch):
    from core import renderer as R
    used = []
    monkeypatch.setattr(R, "_get_lama_session", lambda: used.append("main") or None)
    monkeypatch.setattr(R, "_get_lama_cpu_session", lambda: used.append("cpu") or None)
    img = Image.new("RGB", (64, 64), "white")
    mask = Image.new("L", (64, 64), 0)
    R._lama_inpaint(img, mask, True)
    R._lama_inpaint(img, mask)
    assert used == ["cpu", "main"]


@pytest.mark.parametrize("lang", ["Japanese", "English", "Korean"])
@pytest.mark.parametrize("text", ["こんにちは", "ドーン!!", "…", "!!", "", "  ", "ab", "1", "12", "a", "は", "はい", "ㅋㅋ", "Hey!"])
def test_will_translate_matches_translate_batch(monkeypatch, text, lang):
    from core import engine as e
    monkeypatch.setattr(e, "llm_available", lambda *a, **k: True)
    monkeypatch.setattr(e, "_google_translate_one", lambda *a, **k: "译文")
    monkeypatch.setattr(e, "_call_turbovec_llm", lambda p, timeout=0, tag="": {
        "choices": [{"message": {"content": '{"1": "译文"}'}}]})
    monkeypatch.setattr(e, "_polish_batch_dialogues_json", lambda tasks: {})
    from core import local_translator as lt
    monkeypatch.setattr(lt, "get_local_translator", lambda: type("T", (), {"translate_batch": lambda self, t: ["译文" if x.strip() else "" for x in t]})())
    results, _ = e.HighPerformanceTranslationEngine().translate_batch([{"text": text}], source_lang=lang)
    if not e.will_translate(text, lang):
        assert results == [""]      # never erased -> must never come back translated


def test_low_ram_path_reads_the_png_back_with_the_same_result(setup):
    R, r, page, pd, tmp = setup
    in_ram = load(ahead_render(r, page, pd, TMAP, tmp / "ram", {0, 1, 2, 3}, keep_healed=True))
    on_disk = load(ahead_render(r, page, pd, TMAP, tmp / "disk", {0, 1, 2, 3}, keep_healed=False))
    assert np.abs(in_ram - on_disk).max() == 0


def test_png_write_does_not_block_lettering(setup, monkeypatch):
    """D1: with the erased image in memory, letter_page() finishes while the PNG is still being written."""
    import threading
    R, r, page, pd, tmp = setup
    gate = threading.Event()
    real = R._save_erased_png
    monkeypatch.setattr(R, "_save_erased_png", lambda img, path: (gate.wait(10), real(img, path)))
    os.makedirs(tmp / "d", exist_ok=True)

    async def go():
        out = await r.render_single_page_to_temp(pd, page, TMAP, str(tmp / "d"), asyncio.Semaphore(1))
        done_before_png = os.path.exists(out) and not os.path.exists(tmp / "d" / "erased_1.png")
        gate.set()
        await r.flush_erased()
        return done_before_png
    assert run(go())
    assert os.path.exists(tmp / "d" / "erased_1.png")


def test_no_png_when_result_is_not_kept(setup):
    R, r, page, pd, tmp = setup
    os.makedirs(tmp / "d", exist_ok=True)
    run(r.render_single_page_to_temp(pd, page, TMAP, str(tmp / "d"), asyncio.Semaphore(1), keep_erased=False))
    assert not os.path.exists(tmp / "d" / "erased_1.png") and 1 not in r.erased_meta
