#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One CPU plan for the whole app, so the models do not fight over the same cores.

Before: detector and MangaOCR each took every physical core (ONNX Runtime's default), two pages
were extracted at once, LaMa added up to 3 runs x 4 threads and OpenCV used every logical CPU.
Measured on the 6-core / 12-thread laptop (2026-12-12): every model ran at less than half of
its stand-alone speed (detector 1.45 s per page instead of ~0.6 s, MangaOCR 0.33 s per box
instead of ~0.12 s, LaMa 3.1 s per call and 49 s waiting).

The plan gives each part a fixed share of the logical CPUs, minus a small reserve for the web
server, PyMuPDF, OpenCV, llama-server's driver thread and the rest of the computer, so the busy
threads never outnumber the CPUs. (Counting physical cores only was tried on a 2-core / 4-thread
VM: 2 + 1 threads 48.6 s, 3 + 1 threads 40.3 s, old defaults 41.0 s. The hyper-threads are worth using.)

    extraction   detector and MangaOCR never run together (model_gate), so they share
                 `extract_threads`. Two pages are still prepared at once: while one page is in
                 a model, the other one is rasterised, cropped and post-processed (that part is
                 single-threaded Python and would otherwise leave the model threads idle).
                 Measured on the 12-CPU laptop, 25 pages, 3 runs each: strictly one page at a
                 time 69.3 / 72.4 / 71.7 s, old defaults 70.4 / 64.3 / 69.4 s.
    LaMa         one run with `lama_threads` threads while pages are still being extracted;
                 `lama_parallel` runs once extraction is done
    OpenCV       `cv_threads`

CPU_BUDGET=0 switches the plan off (the old defaults). An explicit setting (DETECTOR_THREADS,
MANGA_OCR_THREADS, LAMA_THREADS, LAMA_PARALLEL, EXTRACT_WORKERS ...) always wins over the plan.
"""
import contextlib
import os
import threading

_MODEL_GATE = threading.Lock()


def model_gate():
    """Held while an extraction model (detector or MangaOCR) runs: one at a time, each with the
    whole extraction share. A no-op when the plan is switched off."""
    return _MODEL_GATE if enabled() else contextlib.nullcontext()


def enabled() -> bool:
    return os.getenv("CPU_BUDGET", "1") != "0"


def logical_cpus() -> int:
    return max(1, os.cpu_count() or 1)


def plan(cpus: int = None) -> dict:
    """Thread shares for `cpus` logical CPUs (default: this machine)."""
    n = max(1, int(cpus or logical_cpus()))
    reserve = 2 if n >= 8 else 0                # left free for everything that is not a model
    budget = max(1, n - reserve)
    lama = max(1, budget // 3)                  # 12 CPUs -> 3, 8 -> 2, 4 -> 1
    extract = max(1, budget - lama)             # 12 CPUs -> 7, 8 -> 4, 4 -> 3
    return {
        "cpus": n,
        "budget": budget,
        "extract_threads": extract,
        "extract_workers": 2 if n >= 4 else 1,
        "lama_threads": lama,
        # concurrent runs share one thread pool: N runs use N + (lama_threads - 1) threads
        "lama_parallel": max(1, min(3, budget - (lama - 1))),
        "lama_parallel_while_extracting": 1,
        "cv_threads": 2 if n >= 4 else 1,
    }


def share(name: str, legacy):
    """The plan's value for `name`, or `legacy` when the plan is switched off."""
    return plan()[name] if enabled() else legacy
