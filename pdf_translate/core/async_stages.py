#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deadlock-safe 3-stage async pipeline runner (extract -> translate -> render).

Why this exists (BUG.md B1):
    The previous inline implementation used bounded queues with plain
    `await queue.put(...)`. When a downstream stage died, the upstream stage
    blocked forever on a full queue, `asyncio.gather` never returned, and the
    single global task worker was stuck until the server restarted.

Guarantees:
    * Any stage error sets a shared abort event; every blocking put/get races
      against that event, so no stage can wait forever.
    * The first error is re-raised to the caller after all stages exit.
    * Cooperative cancellation via `is_cancelled()` stops all stages cleanly.
    * Dependency-free (stdlib asyncio only) so it can be unit tested anywhere.
"""

import asyncio
from typing import Any, AsyncIterator, Awaitable, Callable, Optional, Union

_DONE = object()


class PipelineCancelled(Exception):
    """Raised when `is_cancelled()` became true while the pipeline was running."""


async def _race(awaitable: Awaitable, abort: asyncio.Event):
    """Await `awaitable` unless `abort` fires first. Returns (ok, result)."""
    op = asyncio.ensure_future(awaitable)
    stop = asyncio.ensure_future(abort.wait())
    try:
        await asyncio.wait({op, stop}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop.cancel()
    if op.done() and not op.cancelled():
        return True, op.result()
    op.cancel()
    return False, None


async def run_three_stage_pipeline(
    source: AsyncIterator[Any],
    translate_page: Callable[[Any], Awaitable[Optional[Any]]],
    render_page: Callable[[Any], Awaitable[None]],
    is_cancelled: Callable[[], bool] = lambda: False,
    queue_size: int = 3,
    hold_render_until_source_done: bool = False,
    on_source_done: Optional[Callable[[], Awaitable[None]]] = None,
    translate_batch: Optional[Callable[[list], Awaitable[list]]] = None,
    batch_lines: int = 0,
    page_lines: Callable[[Any], int] = lambda page: 1,
    render_concurrency: int = 1,
    hold_render_until_translate_done: Union[bool, Callable[[], bool]] = False,
    translate_concurrency: int = 1,
) -> None:
    """
    Run producer -> translator -> renderer concurrently with bounded queues.

    - `source`: async iterator of pages (the producer).
    - `translate_page(page)`: returns the page to render, or None to skip rendering
      (e.g. page restored from cache).
    - `render_page(page)`: renders one page.

    - `hold_render_until_source_done`: "overlap" mode. Rendering starts only after the
      producer is exhausted and `on_source_done()` (e.g. unload OCR models) has finished;
      translation keeps running the whole time. The translated queue is unbounded in this
      mode so translation never waits for the (not yet started) renderer.

    - `translate_batch(pages) -> pages_to_render` + `batch_lines`: buffer extracted pages until
      they hold >= batch_lines lines (page_lines(page) each) or extraction ends, then translate
      them in ONE call, so the LLM sees dialogue across pages. Used instead of translate_page.

    - `render_concurrency`: number of pages rendered at the same time (renderer workers).

    - `translate_concurrency`: translation calls in flight at the same time (one per LLM server
      slot). Calls start in reading order; their pages reach the renderer as each call finishes.
      1 = one call at a time, the next pages are only taken when it is done.

    - `hold_render_until_translate_done`: rendering starts only after ALL translation finished
      (extract + translate still overlap). For GPU LaMa: it must not share the 4 GB card with
      the LLM while the LLM is still translating (B28). The translated queue is unbounded.
      May be a (blocking) callable: it is evaluated once, in a thread, after the producer is
      done and `on_source_done()` has run; False then releases rendering at once (e.g. the GPU
      has room for LaMa next to the fixed-size LLM once the OCR models are unloaded).

    Raises the first stage exception, or PipelineCancelled if cancelled.
    """
    abort = asyncio.Event()
    errors: list = []
    # overlap: extraction must never wait for translation. With a bounded queue a slow LLM batch
    # (~10 s) blocked the producer after `queue_size` pages, so fast (GPU OCR) extraction was
    # held to the translation pace and the OCR child stayed alive longer (30 p: extract_done
    # 61.5 s serial vs 114.8 s overlap). Pages are small dicts, so unbounded is fine.
    q_extracted: asyncio.Queue = asyncio.Queue(maxsize=0 if hold_render_until_source_done else queue_size)
    hold_translate = callable(hold_render_until_translate_done) or bool(hold_render_until_translate_done)
    hold_any = hold_render_until_source_done or hold_translate
    # While rendering is held the translated queue must be unbounded (the renderer is not
    # consuming yet). Once rendering runs, put() throttles the translator in the app layer so
    # the LLM idles and yields the GPU to LaMa (see put()).
    q_translated: asyncio.Queue = asyncio.Queue(maxsize=0 if hold_any else queue_size)
    render_gate = asyncio.Event()
    if not hold_render_until_source_done:
        render_gate.set()
    translate_gate = asyncio.Event()
    if not hold_translate:
        translate_gate.set()
    state = {"cancelled": False}

    def fail(exc: BaseException):
        errors.append(exc)
        abort.set()

    def check_cancel() -> bool:
        if is_cancelled():
            state["cancelled"] = True
            abort.set()
        return abort.is_set()

    async def put(q: asyncio.Queue, item) -> bool:
        if abort.is_set():
            return False
        # 如果是翻译队列，且开启了阶段挂起(overlap/serial)，当挂起结束(render_gate.is_set)后，
        # 我们手动在应用层限流（哪怕底层队列是无界的），从而强制大模型阻塞并让出 GPU 给 LaMa。
        # Not when hold_translate: the renderer then waits for ALL translation, so throttling
        # the translator here would deadlock.
        if q is q_translated and hold_any and not hold_translate and render_gate.is_set():
            while q.qsize() >= queue_size:
                await asyncio.sleep(0.1)
                if abort.is_set():
                    return False
        ok, _ = await _race(q.put(item), abort)
        return ok

    async def get(q: asyncio.Queue):
        if abort.is_set():
            return _DONE
        ok, item = await _race(q.get(), abort)
        return item if ok else _DONE

    async def producer():
        try:
            async for page in source:
                if check_cancel():
                    break
                if not await put(q_extracted, page):
                    break
        except Exception as ex:
            fail(ex)
        finally:
            aclose = getattr(source, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass
            await put(q_extracted, _DONE)
            if on_source_done is not None and not abort.is_set():
                try:
                    await on_source_done()
                except Exception as ex:
                    fail(ex)
            if callable(hold_render_until_translate_done) and not abort.is_set():
                try:
                    if not await asyncio.to_thread(hold_render_until_translate_done):
                        translate_gate.set()
                except Exception as ex:
                    fail(ex)
            render_gate.set()

    batched = translate_batch is not None and batch_lines > 0
    in_flight: set = set()
    max_in_flight = max(1, int(translate_concurrency))

    async def translate_call(pages: list) -> bool:
        """One translation call; False = the pipeline is stopping."""
        outs = await translate_batch(pages) if batched else [await translate_page(pages[0])]
        for out in outs:
            if out is not None and not await put(q_translated, out):
                return False
        return True

    async def wait_for_room(until: int) -> bool:
        """Wait until at most `until` calls are in flight; a failed call raises here."""
        nonlocal in_flight
        while len(in_flight) > until:
            finished, in_flight = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
            if not all([t.result() for t in finished]):
                return False
        return True

    async def translator():
        try:
            buf, lines = [], 0
            while True:
                # no page is taken while every slot is busy: extraction keeps its back-pressure
                if not await wait_for_room(max_in_flight - 1):
                    break
                page = await get(q_extracted)
                done = page is _DONE
                if check_cancel():
                    break
                if not done:
                    buf.append(page)
                    lines += max(0, int(page_lines(page))) if batched else 0
                if buf and (done or not batched or lines >= batch_lines):
                    in_flight.add(asyncio.ensure_future(translate_call(buf)))
                    buf, lines = [], 0
                if done:
                    await wait_for_room(0)
                    break
        except Exception as ex:
            fail(ex)
        finally:
            if in_flight:      # stopping early: let the running calls end, as a single call always did
                await asyncio.gather(*in_flight, return_exceptions=True)
            await put(q_translated, _DONE)
            translate_gate.set()

    async def renderer():
        try:
            await _race(render_gate.wait(), abort)
            await _race(translate_gate.wait(), abort)
            while True:
                page = await get(q_translated)
                if page is _DONE:
                    # Hand the end marker on to the next renderer worker
                    await put(q_translated, _DONE)
                    break
                if check_cancel():
                    break
                await render_page(page)
        except Exception as ex:
            fail(ex)

    workers = [renderer() for _ in range(max(1, int(render_concurrency)))]
    await asyncio.gather(producer(), translator(), *workers)

    if errors:
        raise errors[0]
    if state["cancelled"]:
        raise PipelineCancelled("Task cancelled by user.")
