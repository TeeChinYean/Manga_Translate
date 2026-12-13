#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
⚡ ANTIGRAVITY - LaMa Inpainting PDF Renderer (V3 - Native Async & Correct API)
Pipeline per page:
  1. Render PDF page to high-res image (via PyMuPDF)
  2. Build text mask from block bboxes
  3. Run LaMa neural inpainting natively with correct InpainterConfig parameters
  4. Overlay translated CJK text with adaptive font size
  5. Embed the rendered image back as a PDF page
"""

import os
import re
import sys
import asyncio
import threading
import time
import cv2
import numpy as np
import logging
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

_LAMA_SESSION_LOCK = threading.Lock()
_LAMA_SESSION = None

# ── LaMa CPU parallelism ──────────────────────────────────────────────────────
# ORT InferenceSession.run is thread-safe; more concurrent runs with fewer threads each
# beat one run with many threads (LaMa's FFT/conv ops scale poorly with intra-op threads).
# Measured (scratch/lama_speed_test.py, 12 logical CPUs, 512x512, output identical):
#   1x12 5.71s/crop, 1x6 4.75, 2x3 3.78 (old default), 2x6 3.22, 3x4 2.22 (x1.70)
# Graph optimisation level made no gain on CPU (basic/extended ~equal, all slower): keep DISABLE_ALL.
def _default_lama_layout(cpu: int):
    """(parallel runs, intra-op threads per run) using all logical CPUs."""
    parallel = 3 if cpu >= 12 else (2 if cpu >= 6 else 1)
    return parallel, max(1, cpu // parallel)


_CPU = os.cpu_count() or 4
_DEF_PAR, _DEF_THR = _default_lama_layout(_CPU)
from core import cpu_budget as _cpu_budget
if _cpu_budget.enabled():
    # one CPU plan for detector / MangaOCR / LaMa (core.cpu_budget): LaMa keeps to its share
    _DEF_PAR, _DEF_THR = _cpu_budget.plan()["lama_parallel"], _cpu_budget.plan()["lama_threads"]
LAMA_PARALLEL = max(1, int(os.getenv("LAMA_PARALLEL", str(_DEF_PAR))))
LAMA_THREADS = max(1, int(os.getenv("LAMA_THREADS", str(_DEF_THR if "LAMA_PARALLEL" not in os.environ
                                                         else max(1, _CPU // LAMA_PARALLEL)))))
_LAMA_RUN_SEM = threading.BoundedSemaphore(LAMA_PARALLEL)
# 'stream' mode renders while OCR still runs: both are CPU-bound. While extraction is active
# only LAMA_PARALLEL_WHILE_EXTRACTING LaMa runs at once (default half), so OCR keeps its cores.
LAMA_PARALLEL_WHILE_EXTRACTING = max(1, int(os.getenv("LAMA_PARALLEL_WHILE_EXTRACTING",
                                                      str(_cpu_budget.share("lama_parallel_while_extracting",
                                                                            max(1, LAMA_PARALLEL // 2))))))
_LAMA_SHARE_SEM = threading.BoundedSemaphore(LAMA_PARALLEL_WHILE_EXTRACTING)
_EXTRACTING = threading.Event()


def _lama_slot():
    """One LaMa run slot: LAMA_PARALLEL at once, fewer while OCR runs beside it."""
    from contextlib import ExitStack
    stack = ExitStack()
    if _EXTRACTING.is_set():
        stack.enter_context(_LAMA_SHARE_SEM)
    stack.enter_context(_LAMA_RUN_SEM)
    return stack


def set_lama_layout(parallel=None, threads=None, while_extracting=None) -> dict:
    """Change the LaMa CPU layout at run time (tuning endpoint). Takes effect for the next task;
    the session is rebuilt when `threads` changes (caller unloads it)."""
    global LAMA_PARALLEL, LAMA_THREADS, LAMA_PARALLEL_WHILE_EXTRACTING, _LAMA_RUN_SEM, _LAMA_SHARE_SEM
    if parallel is not None:
        LAMA_PARALLEL = max(1, int(parallel))
        _LAMA_RUN_SEM = threading.BoundedSemaphore(LAMA_PARALLEL)
    if threads is not None:
        LAMA_THREADS = max(1, int(threads))
    if while_extracting is not None:
        LAMA_PARALLEL_WHILE_EXTRACTING = max(1, int(while_extracting))
        _LAMA_SHARE_SEM = threading.BoundedSemaphore(LAMA_PARALLEL_WHILE_EXTRACTING)
    return {"lama_parallel": LAMA_PARALLEL, "lama_threads": LAMA_THREADS,
            "lama_parallel_while_extracting": LAMA_PARALLEL_WHILE_EXTRACTING}


def set_extracting(active: bool, spare_cpu: bool = False):
    """Tell LaMa that OCR is running at the same time (stream mode): share the CPU.
    spare_cpu: the detector is not on the CPU (DETECTOR_DEVICE adapter), so one more LaMa run
    fits beside the OCR (RTX 3050 laptop, 25 pages: 58.3 s with 1 run, 53.9 s with 2)."""
    global _LAMA_SHARE_SEM
    if active:
        runs = min(LAMA_PARALLEL, LAMA_PARALLEL_WHILE_EXTRACTING + (1 if spare_cpu else 0))
        _LAMA_SHARE_SEM = threading.BoundedSemaphore(max(1, runs))      # no LaMa runs yet: safe to replace
        _EXTRACTING.set()
    else:
        _EXTRACTING.clear()
LAMA_PREMASK = os.getenv("LAMA_PREMASK", "1") != "0"

# ── Render timing breakdown (where does rendering time go?) ───────────────────
_RENDER_STATS = {}
_RENDER_STATS_LOCK = threading.Lock()


def _rstat(tag: str, seconds: float, n: int = 1):
    with _RENDER_STATS_LOCK:
        e = _RENDER_STATS.setdefault(tag, {"calls": 0, "seconds": 0.0})
        e["calls"] += n
        e["seconds"] = round(e["seconds"] + seconds, 2)


def reset_render_stats():
    with _RENDER_STATS_LOCK:
        _RENDER_STATS.clear()


def get_render_stats() -> dict:
    with _RENDER_STATS_LOCK:
        out = {k: dict(v) for k, v in _RENDER_STATS.items()}
    out["_config"] = {"cpu": _CPU, "lama_parallel": LAMA_PARALLEL, "lama_threads": LAMA_THREADS,
                      "lama_parallel_while_extracting": LAMA_PARALLEL_WHILE_EXTRACTING}
    return out

def preload_lama():
    """Load the LaMa session ahead of rendering (e.g. while the LLM translates on GPU and the
    CPU is idle). A cold load inside rendering stalls the other pages' mask building."""
    return _get_lama_session() is not None


# ── LaMa backend (ONNX CPU = default; torch big-lama on CUDA = opt-in) ──────────
# Measured (scratch/gpu_ocr_lama_check.py, RTX 3050 4 GB): ONNX CPU 6.1-7.0 s/window vs torch
# CUDA 0.39-0.41 s/window (x15-17), +~600 MB VRAM, fits next to the LLM (3121 -> 3824 MB).
# Output differs from lama.onnx pixel-wise (PSNR median 20.8 dB) but side-by-side images
# (scratch/lama_gpu_compare) look equal or cleaner (fewer ghost strokes). Default "auto": torch
# CUDA when a CUDA PyTorch + big-lama.pt are present, else ONNX CPU. LAMA_BACKEND=onnx forces CPU.
LAMA_BACKEND = os.getenv("LAMA_BACKEND", "auto").strip().lower()
_LAMA_TORCH_PATHS = [
    os.getenv("LAMA_TORCH_PATH", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "models", "big-lama.pt"),
    os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints", "big-lama.pt"),
]


# ONNX CPU model choice (scratch/lama_matrix.py, 8 windows, i5 CPU, LLM stopped):
#   lama.onnx (old export)      5.19 s/window  (baseline)
#   lama_fp32.onnx (Carve)      2.84 s/window  x1.83, same big-lama weights as big-lama.pt
#   lama-manga.onnx             2.93 s/window  manga-trained, different look (opt-in)
# DirectML fails on all three; ONNX CUDA is 0.29 s/window but +1109 MB VRAM (too big next to
# the LLM on 4 GB), so GPU stays on the torch child. LAMA_ONNX_MODEL=<file in data/models/onnx>.
_LAMA_ONNX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "models", "onnx")
# lama_dyn.onnx (optimize_models.py): the same graph with a free input size, so a small region
# runs in a small window instead of always 512x512. LAMA_DYNAMIC=0 ignores it.
LAMA_DYNAMIC = os.getenv("LAMA_DYNAMIC", "1") != "0"
_LAMA_ONNX_CANDIDATES = (["lama_dyn.onnx"] if LAMA_DYNAMIC else []) + ["lama_fp32.onnx", "lama.onnx"]


def _lama_onnx_path():
    """Env LAMA_ONNX_MODEL (name or path) wins, else the first existing candidate."""
    env = os.getenv("LAMA_ONNX_MODEL", "").strip()
    if env:
        p = env if os.path.isabs(env) else os.path.join(_LAMA_ONNX_DIR, env)
        return p if os.path.exists(p) else None
    for name in _LAMA_ONNX_CANDIDATES:
        p = os.path.join(_LAMA_ONNX_DIR, name)
        if os.path.exists(p):
            return p
    return None


class _OnnxLamaSession:
    """Wraps any LaMa ONNX export behind the l_image_/l_mask_ -> 0..255 interface:
    maps input names (image/mask vs l_image_/l_mask_) and rescales 0..1 outputs."""

    def __init__(self, sess):
        self.sess = sess
        ins = sess.get_inputs()
        img = next((i for i in ins if len(i.shape) > 1 and i.shape[1] == 3), ins[0])
        msk = next(i for i in ins if i is not img)
        self.img_name, self.mask_name = img.name, msk.name
        # free height / width (lama_dyn.onnx): windows smaller than 512 are allowed
        self.dynamic = len(img.shape) == 4 and not isinstance(img.shape[2], int) and not isinstance(img.shape[3], int)

    def run(self, output_names, feeds):
        y = self.sess.run(output_names, {self.img_name: feeds["l_image_"],
                                         self.mask_name: feeds["l_mask_"]})[0]
        if y.max() <= 1.5:
            y = y * 255.0
        return [y]


class _TorchLamaSession:
    """big-lama TorchScript on CUDA behind the onnxruntime `run()` interface used by
    _lama_inpaint_crop: feeds l_image_ [1,3,H,W] 0..1 and l_mask_ [1,1,H,W] {0,1}, returns
    [array 1x3xHxW in 0..255]."""

    def __init__(self, path, device):
        import torch
        self.torch = torch
        self.device = device
        self.model = torch.jit.load(path, map_location=device).eval()
        self.lock = threading.Lock()   # one GPU, one stream: serialise calls

    def run(self, _outputs, feeds):
        torch = self.torch
        with self.lock, torch.inference_mode():
            img = torch.from_numpy(feeds["l_image_"]).to(self.device)
            mask = torch.from_numpy(feeds["l_mask_"]).to(self.device)
            out = self.model(img, mask)
            return [(out.clamp(0, 1) * 255.0).float().cpu().numpy()]


def lama_uses_gpu() -> bool:
    """True when rendering will run LaMa on the GPU (torch CUDA backend usable). Cheap check,
    does not load the model. On a 4 GB card the LLM and GPU LaMa must not be resident together
    during translation (measured: LLM 11 s -> 45.6 s when they were, B28)."""
    if LAMA_BACKEND not in ("torch", "auto"):
        return False
    if isinstance(_LAMA_SESSION, (_TorchLamaSession, _SubprocLamaSession)):
        return True
    from core.hardware import cpu_only_forced
    if cpu_only_forced():
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
    except Exception:
        return False
    return any(p and os.path.exists(p) for p in _LAMA_TORCH_PATHS)


class _SubprocLamaSession:
    """big-lama on CUDA in a child process (core/lama_worker.py) behind the onnxruntime
    `run()` interface. close() ends the child, which frees ALL of its VRAM (B29)."""

    def __init__(self, path, start_timeout: float = 120.0):
        import multiprocessing as mp
        from core.lama_worker import worker_main
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker_main, args=(child, path), daemon=True)
        self.proc.start()
        self.lock = threading.Lock()
        if not self.conn.poll(start_timeout):
            self.close()
            raise RuntimeError("LaMa GPU worker did not start in time")
        kind, info = self.conn.recv()
        if kind != "ready":
            self.close()
            raise RuntimeError(f"LaMa GPU worker failed: {info}")
        self.info = info

    def run(self, _outputs, feeds):
        with self.lock:
            self.conn.send(("run", feeds["l_image_"], feeds["l_mask_"]))
            kind, payload = self.conn.recv()
        if kind != "ok":
            raise RuntimeError(f"LaMa GPU worker: {payload}")
        return [payload]

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass
        try:
            self.proc.join(10)
            if self.proc.is_alive():
                self.proc.kill()
        except Exception:
            pass


LAMA_INPROC = os.getenv("LAMA_INPROC", "0") == "1"   # 1 = old in-process CUDA (keeps VRAM, see B29)


def _load_torch_lama():
    try:
        import torch
    except ImportError:
        logger.info("[LaMa] PyTorch not installed -> ONNX on the CPU")
        return None
    try:
        if not torch.cuda.is_available():
            logger.info("[LaMa] LAMA_BACKEND=torch but CUDA is not available -> ONNX CPU")
            return None
        path = next((p for p in _LAMA_TORCH_PATHS if p and os.path.exists(p)), None)
        if path is None:
            logger.info("[LaMa] big-lama.pt not found (set LAMA_TORCH_PATH) -> ONNX CPU")
            return None
        t0 = time.time()
        if LAMA_INPROC:
            sess = _TorchLamaSession(path, torch.device("cuda"))
        else:
            sess = _SubprocLamaSession(path)
        _rstat("lama_load", time.time() - t0, n=0)
        logger.info(f"[LaMa] big-lama on CUDA ({'in-process' if LAMA_INPROC else 'child process'}) "
                    f"ready in {time.time() - t0:.1f}s from {path}")
        return sess
    except Exception as e:
        logger.warning(f"[LaMa] torch backend failed ({e}) -> ONNX CPU")
        return None


def _get_lama_session():
    """Singleton LaMa session: torch CUDA when LAMA_BACKEND=torch works, else lama.onnx on CPU
    (ORT_DISABLE_ALL for FFC stability)."""
    global _LAMA_SESSION
    if _LAMA_SESSION is None and LAMA_BACKEND in ("torch", "auto"):
        with _LAMA_SESSION_LOCK:
            if _LAMA_SESSION is None:
                _LAMA_SESSION = _load_torch_lama()
    if _LAMA_SESSION is None:
        with _LAMA_SESSION_LOCK:
            if _LAMA_SESSION is None:
                try:
                    import onnxruntime as ort
                    model_path = _lama_onnx_path() or os.path.join(_LAMA_ONNX_DIR, "lama.onnx")
                    if os.path.exists(model_path):
                        opts = ort.SessionOptions()
                        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                        opts.intra_op_num_threads = LAMA_THREADS
                        from core.hardware import ort_quiet_threads
                        ort_quiet_threads(opts)
                        # LaMa runs on CPU to guarantee FFC DFT node numerical stability
                        t_load = time.time()
                        _LAMA_SESSION = _OnnxLamaSession(ort.InferenceSession(
                            model_path, sess_options=opts, providers=['CPUExecutionProvider']))
                        _rstat("lama_load", time.time() - t_load, n=0)
                        logger.info(f"[LaMa] Loaded {os.path.basename(model_path)} on CPU with ORT_DISABLE_ALL")
                    else:
                        logger.info(f"[LaMa] Model not found at {model_path}, using Telea diffusion fallback.")
                except Exception as e:
                    logger.warning(f"[LaMa] Failed to load LaMa session: {e}")
                    _LAMA_SESSION = None
    return _LAMA_SESSION

# ── Font config ────────────────────────────────────────────────────────────────
# Manga lettering is a regular/medium weight, not bold: Chinese scanlations typically use
# 方正/汉仪 rounded or 黑体 faces at the original glyph size. Priority:
#   1. env MANGA_FONT=<path>
#   2. first .ttf/.otf/.ttc dropped into pdf_translate/fonts/ (e.g. 汉仪中圆, 方正准圆, 思源黑体 Medium)
#   3. system regular-weight CJK fonts (bold faces last)
_FONTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
_FONT_PATHS = [
    # Linux CJK fonts
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    # Windows CJK fonts (regular weights first)
    "C:\\Windows\\Fonts\\msyh.ttc",
    "C:\\Windows\\Fonts\\Deng.ttf",
    "C:\\Windows\\Fonts\\simhei.ttf",
    # macOS CJK fonts
    "/System/Library/Fonts/PingFang.ttc",
    # Bold faces only as a last resort
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "C:\\Windows\\Fonts\\msyhbd.ttc",
    "/Library/Fonts/Arial Unicode.ttf"
]


def _pick_font_path():
    env = os.getenv("MANGA_FONT")
    if env and os.path.exists(env):
        return env
    try:
        custom = sorted(f for f in os.listdir(_FONTS_DIR) if f.lower().endswith((".ttf", ".otf", ".ttc")))
        if custom:
            return os.path.join(_FONTS_DIR, custom[0])
    except OSError:
        pass
    return next((p for p in _FONT_PATHS if os.path.exists(p)), None)


_FONT_PATH = _pick_font_path()

# FreeType font objects are cached and shared; serialize text drawing across threads.
_DRAW_LOCK = threading.Lock()


def _save_jpeg(img: Image.Image, path: str):
    img.save(path, format="JPEG", quality=80, optimize=True)

def unload_models():
    """Cleans up memory/cache if needed."""
    global _LAMA_SESSION
    with _LAMA_SESSION_LOCK:
        if _LAMA_SESSION is not None:
            if hasattr(_LAMA_SESSION, "close"):
                _LAMA_SESSION.close()   # GPU child process exits -> its VRAM is released (B29)
            del _LAMA_SESSION
            _LAMA_SESSION = None
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():  # never create a CUDA context here (B29)
            torch.cuda.empty_cache()
    except Exception:
        pass


# ── Helpers ────────────────────────────────────────────────────────────────────
def _sample_bg(img: Image.Image, x0, y0, x1, y1) -> tuple:
    W, H = img.size
    pts = [
        (x0 - 4, y0 - 4), (x1 + 4, y0 - 4),
        (x0 - 4, y1 + 4), (x1 + 4, y1 + 4),
        ((x0 + x1) // 2, y0 - 4), ((x0 + x1) // 2, y1 + 4),
        (x0 - 4, (y0 + y1) // 2), (x1 + 4, (y0 + y1) // 2),
    ]
    colors = []
    for px, py in pts:
        cx = max(0, min(W - 1, int(px)))
        cy = max(0, min(H - 1, int(py)))
        colors.append(img.getpixel((cx, cy)))
    r = int(sum(c[0] for c in colors) / len(colors))
    g = int(sum(c[1] for c in colors) / len(colors))
    b = int(sum(c[2] for c in colors) / len(colors))
    return (r, g, b)


def _contrast_color(bg: tuple) -> str:
    lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    return "black" if lum > 127 else "white"


def _lum(c) -> float:
    if isinstance(c, str):
        return 255.0 if c == "white" else 0.0
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


# ── Text ink colour (colour manga) ────────────────────────────────────────────
INK_MIN_CHROMA = 40        # max(rgb)-min(rgb) below this = black / grey / white ink -> keep black/white logic
INK_MIN_PIXELS = 30        # fewer text pixels than this: not enough to trust a colour
INK_MIN_CONTRAST = 50      # |lum(ink) - lum(repainted bg)| below this -> unreadable, fall back to black/white
INK_SPLIT_DIST = 80        # two ink clusters this far apart = fill + outline
INK_BLEND_DIST = 45        # outline must be this far off the bg->fill line (else it is just anti-aliasing)


def _sample_text_ink(crop_rgb: np.ndarray, text_mask: np.ndarray):
    """Colour of the ORIGINAL lettering in one block: (fill_rgb, outline_rgb or None), or None
    when the ink is achromatic (black / grey / white manga text keeps the black/white logic).

    text_mask: the block's erase mask (glyphs + dilation, so it also holds some background).
    Pixels far from the background colour are the ink; if they form two distinct colours
    (e.g. yellow letters with a black rim) the one inside the eroded mask is the fill."""
    m = text_mask > 0
    if crop_rgb.size == 0 or m.shape != crop_rgb.shape[:2] or int(m.sum()) < INK_MIN_PIXELS:
        return None
    bg_px = crop_rgb[~m]
    if bg_px.shape[0] < INK_MIN_PIXELS:
        return None
    bg = np.median(bg_px, axis=0).astype(np.float32)
    px = crop_rgb[m].astype(np.float32)
    dist = np.linalg.norm(px - bg, axis=1)
    # ink = clearly away from the background; relative to the farthest ink so a dark rim
    # around bright letters (both far from bg) is kept, anti-aliased edges are dropped
    core_sel = dist >= max(40.0, 0.45 * float(np.percentile(dist, 95)))
    core = px[core_sel]
    if core.shape[0] < INK_MIN_PIXELS:
        return None

    fill, outline = np.median(core, axis=0), None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(core, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    counts = np.bincount(labels, minlength=2)
    if np.linalg.norm(centers[0] - centers[1]) >= INK_SPLIT_DIST and counts.min() >= INK_MIN_PIXELS // 2:
        # fill = cluster deeper inside the strokes (larger distance to the mask edge);
        # the outline sits on the edge
        depth = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).ravel()[np.flatnonzero(m.ravel())[core_sel]]
        f = int(np.argmax([float(depth[labels == k].mean()) for k in (0, 1)]))
        cand_fill, cand_out = centers[f], centers[1 - f]
        # an anti-aliased blend of fill and background lies on the bg->fill segment: not an outline
        seg = cand_fill - bg
        t = float(np.clip(np.dot(cand_out - bg, seg) / max(1e-6, float(np.dot(seg, seg))), 0.0, 1.0))
        off_line = float(np.linalg.norm(cand_out - (bg + t * seg)))
        if off_line >= INK_BLEND_DIST:
            fill, outline = cand_fill, cand_out

    fill_t = tuple(int(v) for v in np.clip(fill, 0, 255))
    if max(fill_t) - min(fill_t) < INK_MIN_CHROMA:
        return None
    outline_t = tuple(int(v) for v in np.clip(outline, 0, 255)) if outline is not None else None
    return fill_t, outline_t


def _pick_text_colors(healed, box, block, style, fs):
    """(fill, stroke_fill, stroke_width) for one translated block."""
    px0, py0, px1, py1 = box
    ink = style.get("ink")
    if ink:
        fill, outline = ink
        bg = _sample_bg(healed, px0, py0, px1, py1)
        if outline is not None or abs(_lum(fill) - _lum(bg)) >= INK_MIN_CONTRAST:
            st_fill = outline if outline is not None else ("black" if _lum(fill) > 127 else "white")
            st_width = max(1, int(fs / 14)) if (outline is not None or not style.get("clean_bg")) else 0
            return fill, st_fill, st_width

    orig_color = block.get("color", None)
    if orig_color and isinstance(orig_color, (list, tuple)) and len(orig_color) == 3:
        r = int(orig_color[0] * 255)
        g = int(orig_color[1] * 255)
        b_ch = int(orig_color[2] * 255)
        if _lum((r, g, b_ch)) > 230:
            fg = _contrast_color(_sample_bg(healed, px0, py0, px1, py1))
        else:
            fg = (r, g, b_ch)
    else:
        fg = _contrast_color(_sample_bg(healed, px0, py0, px1, py1))
    st_fill = "black" if _lum(fg) > 127 else "white"
    # Clean bubble: plain lettering like the original (an outline makes it look
    # bold). Over artwork / tone: keep a thin rim for legibility.
    st_width = 0 if style.get("clean_bg") else max(1, int(fs / 14))
    return fg, st_fill, st_width


def _wrap_cjk(text: str, font, max_w: int) -> list:
    """Wrap to `max_w`. A line break typed by the user (box editor) starts a new line."""
    paragraphs = [p for p in re.split(r"\r\n|\r|\n", text or "") if p.strip()]
    if len(paragraphs) > 1:
        return [ln for p in paragraphs for ln in _wrap_cjk(p, font, max_w)]
    text = paragraphs[0] if paragraphs else (text or "").strip("\r\n")
    CLOSING_PUNCT = {')', ']', '}', '>', '）', '】', '〉', '｝', '，', '。', '、', '；', '：', '？', '！', '”', '’'}
    lines, curr = [], ""
    for ch in text:
        test = curr + ch
        try:
            tw = font.getbbox(test)[2] - font.getbbox(test)[0]
        except Exception:
            tw = len(test) * 14
        if tw > max_w and curr:
            # If the current character is a closing punctuation, keep it on the current line to avoid orphan punctuation
            if ch in CLOSING_PUNCT:
                curr = test
            else:
                lines.append(curr)
                curr = ch
        else:
            curr = test
    if curr:
        lines.append(curr)
    return lines or [text]


from functools import lru_cache

@lru_cache(maxsize=256)
def _get_font(fs: int, path: str = ""):
    """Font of `fs` px. `path` is a font file chosen by the user; "" = the default (automatic) font."""
    try:
        p = path or _FONT_PATH
        return ImageFont.truetype(p, fs) if p else ImageFont.load_default()
    except Exception:
        return ImageFont.load_default()

def _best_font(text: str, box_w: int, box_h: int, font_scale: float = 1.0, max_size: int = 0,
               min_size: int = 10, font_path: str = ""):
    """
    Largest font that fits the box. `max_size` (original glyph size, px) caps it so the
    translation matches the source lettering instead of filling the bubble with huge text.
    """
    # Calculate usable area with 15% padding to prevent text from touching the borders
    pad_w = int(box_w * 0.15)
    pad_h = int(box_h * 0.15)
    usable_w = max(box_w - pad_w, 20)
    usable_h = max(box_h - pad_h, 20)
    
    text_len = max(len(text), 1)
    
    # Estimate max font size based on area (fs * fs * 1.25 * len <= w * h)
    import math
    estimated_max_fs = int(math.sqrt((usable_w * usable_h) / (text_len * 1.25)))
    max_fs = min(int(estimated_max_fs * 1.5), usable_w, usable_h, 120)
    if max_size and max_size > 0:
        max_fs = min(max_fs, int(max_size))
    min_fs = max(6, int(min_size))
    
    if max_fs <= min_fs:
        font = _get_font(min_fs, font_path)
        return font, _wrap_cjk(text, font, usable_w), min_fs
        
    low = min_fs
    high = max_fs
    best_font = _get_font(min_fs, font_path)
    best_lines = _wrap_cjk(text, best_font, usable_w)
    best_fs = min_fs
    
    # Binary search: O(log N) iterations (~7 steps) instead of O(N) linear decrements (~150 steps)
    while low <= high:
        mid = (low + high) // 2
        font = _get_font(mid, font_path)
        lines = _wrap_cjk(text, font, usable_w)
        line_height = mid * 1.25
        total_h = len(lines) * line_height
        
        fits = False
        if total_h <= usable_h:
            max_line_w = 0
            for line in lines:
                try:
                    lw = font.getbbox(line)[2] - font.getbbox(line)[0]
                except Exception:
                    lw = len(line) * mid
                if lw > max_line_w:
                    max_line_w = lw
            if max_line_w <= usable_w + 5:
                fits = True
                
        if fits:
            best_font = font
            best_lines = lines
            best_fs = mid
            low = mid + 1  # try a larger font
        else:
            high = mid - 1 # shrink font
            
    if abs(font_scale - 1.0) > 0.01:
        scaled_fs = max(8, min(120, int(best_fs * font_scale)))
        if max_size and max_size > 0:
            scaled_fs = min(scaled_fs, int(max_size))  # the user scale must not undo the cap
        scaled_font = _get_font(scaled_fs, font_path)
        scaled_lines = _wrap_cjk(text, scaled_font, usable_w)
        return scaled_font, scaled_lines, scaled_fs

    return best_font, best_lines, best_fs


# ── Vertical lettering (top -> bottom, columns left -> right) ─────────────────────────────
V_PITCH = 1.1            # distance between two characters of a column, in font sizes
V_COL = 1.25             # column width, in font sizes (same as the horizontal line height)
V_CLOSING = set("，。、；：！？）】〉》」』”’．,.!?)")           # must not start a column
V_SHIFT = set("，。、．,.")                                   # small marks sit at the upper right of the cell
AUTO_VERTICAL_RATIO = 1.0   # direction "auto", fallback: a source box at least this many times taller than wide -> vertical
TEXT_DIRECTIONS = ("horizontal", "vertical", "vertical_rtl", "auto")   # keep in sync with core.document_skill.DIRECTIONS
ORIENT_CLEAR_RATIO = 1.5   # ink extent at least this many times longer along one axis: a single line / column
ORIENT_GAP_RATIO = 1.5     # near-square ink: the axis with the clearly wider gaps separates the lines / columns
V_ROTATE = set("（）()《》〈〉「」『』【】“”‘’—―…⋯～~-ー[]<>")   # rotated 90 degrees clockwise, like vertical typesetting


def _vertical_columns(text: str, per_col: int) -> list:
    """Split text into columns of at most `per_col` characters. A typed line break starts a new column;
    closing punctuation is pulled up to the end of the previous column instead of starting one."""
    paras = [p.strip() for p in re.split(r"\r\n|\r|\n", text or "") if p.strip()]
    cols = []
    for para in paras:
        cur, s = [], para
        while s:
            if cur and s[0] in V_CLOSING:      # would start a column: hang it at the end of the previous one
                cur[-1] += s[0]
                s = s[1:]
                continue
            cur.append(s[:per_col])
            s = s[per_col:]
        cols.extend(cur)
    return cols or [""]


def _best_font_vertical(text: str, box_w: int, box_h: int, font_scale: float = 1.0, max_size: int = 0,
                        min_size: int = 10, font_path: str = ""):
    """Vertical counterpart of _best_font: (font, columns, font size). Columns run left -> right."""
    import math
    usable_w = max(box_w - int(box_w * 0.15), 20)
    usable_h = max(box_h - int(box_h * 0.15), 20)
    n = max(len(re.sub(r"\s", "", text or "")), 1)
    est = int(math.sqrt((usable_w * usable_h) / (n * V_COL * V_PITCH)))
    max_fs = min(int(est * 1.5), usable_w, usable_h, 120)
    if max_size and max_size > 0:
        max_fs = min(max_fs, int(max_size))
    min_fs = max(6, int(min_size))

    def layout(fs):
        per_col = max(1, int(usable_h // (fs * V_PITCH)))
        cols = _vertical_columns(text, per_col)
        fits = (len(cols) * fs * V_COL <= usable_w + 5
                and max(len(c) for c in cols) * fs * V_PITCH <= usable_h + fs * V_PITCH)   # +1 cell: pulled-up mark
        return cols, fits

    best_fs = min_fs
    best_cols, _ = layout(min_fs)
    low, high = min_fs, max_fs
    while low <= high:
        mid = (low + high) // 2
        cols, fits = layout(mid)
        if fits:
            best_fs, best_cols, low = mid, cols, mid + 1
        else:
            high = mid - 1
    if abs(font_scale - 1.0) > 0.01:
        fs = max(8, min(120, int(best_fs * font_scale)))
        if max_size and max_size > 0:
            fs = min(fs, int(max_size))
        return _get_font(fs, font_path), layout(fs)[0], fs
    return _get_font(best_fs, font_path), best_cols, best_fs


def _draw_vertical_text(img, cols, font, fs, left, top, fill, stroke_width, stroke_fill):
    """Draw the columns of `_best_font_vertical` into `img` (in place)."""
    draw = ImageDraw.Draw(img)
    pitch, colw = fs * V_PITCH, fs * V_COL
    for ci, col in enumerate(cols):
        cx0 = left + ci * colw
        for ri, ch in enumerate(col):
            if ch.isspace():
                continue
            cy0 = top + ri * pitch
            try:
                bb = font.getbbox(ch)
            except Exception:
                bb = (0, 0, fs, fs)
            gw, gh = bb[2] - bb[0], bb[3] - bb[1]
            if ch in V_ROTATE:
                try:
                    size = int(fs * 2)
                    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                    ImageDraw.Draw(layer).text((size / 2, size / 2), ch, fill=fill, font=font, anchor="mm",
                                               stroke_width=stroke_width, stroke_fill=stroke_fill)
                    layer = layer.rotate(-90)
                    img.paste(layer.convert("RGB"), (int(cx0 + colw / 2 - size / 2), int(cy0 + pitch / 2 - size / 2)),
                              layer.split()[3])
                    continue
                except Exception:
                    pass    # bitmap fonts have no anchors: draw it upright
            if ch in V_SHIFT:
                x, y = cx0 + colw * 0.5 + fs * 0.05 - bb[0], cy0 + fs * 0.05 - bb[1]
            else:
                x, y = cx0 + (colw - gw) / 2 - bb[0], cy0 + (pitch - gh) / 2 - bb[1]
            draw.text((x, y), ch, fill=fill, font=font, stroke_width=stroke_width, stroke_fill=stroke_fill)


# ── Typesetting helpers (BUG.md B21) ──────────────────────────────────────────
MIN_FONT_PX = 9          # smallest lettering (was 10; text now gets more room first)
TYPESET_MAX_TRIES = 30   # overlap-shrink attempts per block
PAGE_GLYPH_CAP = 1.6     # font <= 1.6 x the page's median original glyph size
PAGE_GLYPH_FLOOR = 0.8   # the size cap is at least 0.8 x the page's median glyph size
GROW_STEP = 4            # px per growth step of a draw box inside a clean bubble
GROW_MAX = 1.8           # a draw box may grow to at most 1.8x its width / height
GROW_WHITE = 235         # strip pixels at least this bright count as bubble interior
GROW_SHARE = 0.97        # a strip is taken if >=97% of it is bubble interior


def _rects_overlap(a, b, gap: float = 2.0) -> bool:
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def _nested_duplicates(boxes, thresh: float = 0.6) -> set:
    """Indexes of boxes lying >= `thresh` of their area inside a larger box of the same page."""
    area = lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    out = set()
    for i, b in enumerate(boxes):
        ab = area(b)
        if ab == 0:
            continue
        for j, o in enumerate(boxes):
            if i == j or area(o) <= ab:
                continue
            ix = max(0, min(b[2], o[2]) - max(b[0], o[0]))
            iy = max(0, min(b[3], o[3]) - max(b[1], o[1]))
            if ix * iy >= thresh * ab:
                out.add(i)
                break
    return out


BUBBLE_WHITE = 225       # bubble interior after inpainting (text removed) is at least this bright
BUBBLE_BOX_WHITE = 0.85  # >=85% of the (inpainted) text box must be interior -> text sits in a bubble
BUBBLE_SEARCH = 1.5      # search window = text box grown by 1.5x its longer side on each side
BUBBLE_MAX_AREA = 40.0   # interior larger than 40x the text box = open white area, not a bubble
BUBBLE_MARGIN = 0.07     # keep text 7% of the bubble size away from its outline
BUBBLE_MAX_FONT_PX = 72  # hard ceiling for bubble text


def _bubble_rects(gray: np.ndarray, box, others=()):
    """Candidate typesetting rectangles inside the speech bubble around `box`, or None when
    the text is not inside a closed bubble (artwork, open white panel) -> caller keeps the
    old logic (BUG.md B25).

    1. the text box (already inpainted) must be almost all bubble-white;
    2. the white connected region under it must be closed: it may not touch the search
       window border or be huge compared with the text (open page / white panel);
    3. the region (holes filled) is eroded by a margin; rectangles of several heights around
       the text centre are fitted inside it, avoiding other blocks."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    if float((gray[y0:y1, x0:x1] >= BUBBLE_WHITE).mean()) < BUBBLE_BOX_WHITE:
        return None
    bw, bh = x1 - x0, y1 - y0
    reach = int(BUBBLE_SEARCH * max(bw, bh))   # a narrow column still needs a wide window
    X0, Y0 = max(0, x0 - reach), max(0, y0 - reach)
    X1, Y1 = min(W, x1 + reach), min(H, y1 + reach)
    white = (gray[Y0:Y1, X0:X1] >= BUBBLE_WHITE).astype(np.uint8)
    # the (inpainted) text box itself counts as interior even where a few grey pixels remain
    white[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white, 4)
    lab = int(np.bincount(labels[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0].ravel()).argmax())
    if lab == 0:
        return None
    rx, ry, rw, rh, area = stats[lab]
    wh, ww = white.shape[:2]
    touches = (rx == 0 and X0 > 0) or (ry == 0 and Y0 > 0) or (rx + rw == ww and X1 < W) or (ry + rh == wh and Y1 < H)
    if touches or area > BUBBLE_MAX_AREA * bw * bh:
        return None  # open white area (no outline around the text): not a bubble
    region = (labels == lab).astype(np.uint8) * 255
    # fill holes (leftover specks inside the bubble)
    inv = cv2.bitwise_not(region)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats((inv > 0).astype(np.uint8), 4)
    for i in range(1, n2):
        x, y, w, h, _a = st2[i]
        if x > 0 and y > 0 and x + w < ww and y + h < wh:
            region[lab2 == i] = 255
    m = max(3, int(BUBBLE_MARGIN * min(rw, rh)))
    inner = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))) > 0
    # Candidate rectangles centred on the text: for each height, the widest rectangle whose
    # every row stays inside the eroded interior. The caller keeps the one giving the
    # largest font (a tall column and a wide ellipse want different shapes).
    others_local = [(o[0] - X0, o[1] - Y0, o[2] - X0, o[3] - Y0) for o in others]
    cx = (x0 + x1) // 2 - X0
    cy = (y0 + y1) // 2 - Y0
    if not inner[cy, cx]:
        ys, xs = np.nonzero(inner)
        if ys.size == 0:
            return None
        k = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        cy, cx = int(ys[k]), int(xs[k])
    col = inner[:, cx]
    # per row: the inside run through column cx (vectorised)
    left_part = ~inner[:, :cx][:, ::-1]            # False = inside, walking left from cx-1
    has_l = left_part.any(axis=1)
    row_l = np.where(has_l, cx - np.argmax(left_part, axis=1), 0).astype(np.int32)
    right_part = ~inner[:, cx:]                    # walking right from cx
    has_r = right_part.any(axis=1)
    row_r = np.where(has_r, cx + np.argmax(right_part, axis=1), ww).astype(np.int32)
    top, bot = cy, cy
    while top > 0 and col[top - 1]:
        top -= 1
    while bot + 1 < wh and col[bot + 1]:
        bot += 1
    cands = []
    full = bot - top + 1
    for frac in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0):
        h = max(8, int(full * frac))
        a0 = max(top, cy - h // 2)
        a1 = min(bot + 1, a0 + h)
        if a1 - a0 < 8:
            continue
        l, r = int(row_l[a0:a1].max()), int(row_r[a0:a1].min())
        if r - l < 8:
            continue
        rect = (l, a0, r, a1)
        if any(_rects_overlap(rect, o, gap=0) for o in others_local):
            continue
        cands.append((l + X0, a0 + Y0, r + X0, a1 + Y0))
    return cands or None


def _grow_box_in_clean(gray: np.ndarray, box, others, max_factor: float = GROW_MAX):
    """Grow a draw box side by side over the white interior of its bubble (after inpainting),
    stopping at the bubble outline, the growth limit, or another block's box."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = box
    max_w = int((x1 - x0) * max_factor)
    max_h = int((y1 - y0) * max_factor)
    s = GROW_STEP
    grew = True
    while grew:
        grew = False
        for side in ("l", "r", "t", "b"):
            nx0, ny0, nx1, ny1 = x0, y0, x1, y1
            if side == "l":
                nx0 = x0 - s; strip = gray[y0:y1, max(0, nx0):x0]
            elif side == "r":
                nx1 = x1 + s; strip = gray[y0:y1, x1:min(W, nx1)]
            elif side == "t":
                ny0 = y0 - s; strip = gray[max(0, ny0):y0, x0:x1]
            else:
                ny1 = y1 + s; strip = gray[y1:min(H, ny1), x0:x1]
            if nx0 < 0 or ny0 < 0 or nx1 > W or ny1 > H or strip.size == 0:
                continue
            if nx1 - nx0 > max_w or ny1 - ny0 > max_h:
                continue
            if float((strip >= GROW_WHITE).mean()) < GROW_SHARE:
                continue
            if any(_rects_overlap((nx0, ny0, nx1, ny1), o, gap=0) for o in others):
                continue
            x0, y0, x1, y1 = nx0, ny0, nx1, ny1
            grew = True
    return x0, y0, x1, y1


TELEA_FLAT_FILL = os.getenv("TELEA_FLAT_FILL", "1") != "0"   # 0 = Telea for every glyph (old behaviour)


def _fast_telea_inpaint(img_pil: Image.Image, mask_pil: Image.Image) -> Image.Image:
    """
    Lightning-fast, texture-preserving inpainting using OpenCV Telea diffusion.
    - Zero heavy neural dependencies
    - <15ms execution time
    - Flawlessly diffuses screentones, line art, shading, and background textures
    """
    img_np = np.array(img_pil.convert("RGB"))
    mask_np = np.array(mask_pil.convert("L"))
    
    # Threshold mask to strictly 0 or 255
    _, mask_bin = cv2.threshold(mask_np, 10, 255, cv2.THRESH_BINARY)
    if np.count_nonzero(mask_bin) == 0:
        return img_pil

    if TELEA_FLAT_FILL:
        # Glyphs lying in flat white (a balloon) or flat black need no diffusion: paint them
        # with the surrounding colour. Telea's time grows with the masked area, and most text is
        # in white balloons (25 pages, 4 CPU cores: Telea 3.85 s -> see FEATURES.md).
        mask_bin = _flat_fill_holes(img_np, mask_bin, stat="telea_flat_fill")
        if np.count_nonzero(mask_bin) == 0:
            return Image.fromarray(img_np)

    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(img_bgr, mask_bin, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
    inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(inpainted_rgb)


LAMA_SIZE = 512          # input size of lama.onnx (largest window side with lama_dyn.onnx)
# lama_dyn.onnx only: smallest window side. LaMa was trained on 256x256 crops; cost grows with
# the window area (4 CPU cores: 512x512 2.7 s, 384x384 1.5 s, 256x256 0.7 s). 512 = old windows.
LAMA_MIN_SIDE = min(LAMA_SIZE, max(128, int(os.getenv("LAMA_MIN_SIDE", "256"))))
LAMA_SIDE_STEP = 32      # window sides are multiples of this (the model needs multiples of 8)
LAMA_CONTEXT_PAD = 48   # surrounding context (px) given to LaMa around each masked region
LAMA_MERGE_PX = 24      # strokes closer than this are treated as one region
LAMA_MAX_GROUP = 768    # max side of a merged crop; >512 is downscaled uniformly (<=1.5x). Fewer LaMa calls.


def _lama_regions(mask_bin: np.ndarray, img_w: int, img_h: int) -> list:
    """
    Group masked pixels into crop boxes (x0, y0, x1, y1) for LaMa.
    Nearby regions are greedily merged while the merged box still fits in
    LAMA_MAX_GROUP (<=1.5x uniform downscale); larger regions stay alone and
    are downscaled uniformly (aspect ratio preserved). Each LaMa call costs
    ~5-10s on CPU, so fewer calls matter (BUG.md B12).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (LAMA_MERGE_PX, LAMA_MERGE_PX))
    merged = cv2.dilate((mask_bin > 0).astype(np.uint8), kernel)
    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    boxes = []
    for i in range(1, n):
        x, y, w, h = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])
        boxes.append((
            max(0, x - LAMA_CONTEXT_PAD), max(0, y - LAMA_CONTEXT_PAD),
            min(img_w, x + w + LAMA_CONTEXT_PAD), min(img_h, y + h + LAMA_CONTEXT_PAD),
        ))
    boxes.sort(key=lambda b: (b[1], b[0]))

    groups = []
    for b in boxes:
        for gi, g in enumerate(groups):
            u = (min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3]))
            if max(u[2] - u[0], u[3] - u[1]) <= LAMA_MAX_GROUP:
                groups[gi] = u
                break
        else:
            groups.append(b)
    return groups


def _expand_to_window(x0: int, y0: int, x1: int, y1: int, img_w: int, img_h: int) -> tuple:
    """
    Grow a box smaller than LAMA_SIZE into a LAMA_SIZE window centered on it
    (clamped to the image), so LaMa runs at native resolution with more context.
    """
    def grow(a0, a1, limit):
        size = min(LAMA_SIZE, limit)
        if a1 - a0 >= size:
            return a0, a1
        c = (a0 + a1) // 2
        n0 = max(0, min(c - size // 2, limit - size))
        return n0, n0 + size
    x0, x1 = grow(x0, x1, img_w)
    y0, y1 = grow(y0, y1, img_h)
    return x0, y0, x1, y1


def _lama_plan(x0: int, y0: int, x1: int, y1: int, img_w: int, img_h: int) -> tuple:
    """
    Window for one region with lama_dyn.onnx: (x0, y0, x1, y1, model_w, model_h).
    A region up to LAMA_SIZE keeps its resolution; each window side is the region side, at least
    LAMA_MIN_SIDE, rounded up to LAMA_SIDE_STEP. A larger region is scaled down uniformly so its
    long side is LAMA_SIZE (as before), and the window is no longer padded to a square.
    """
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    s = min(1.0, LAMA_SIZE / max(bw, bh))

    def side(b, limit):
        t = int(np.ceil(max(LAMA_MIN_SIDE, b * s) / LAMA_SIDE_STEP)) * LAMA_SIDE_STEP
        t = min(LAMA_SIZE, t)
        return t, min(limit, int(round(t / s)))          # model pixels, image pixels

    def place(a0, a1, size, limit):
        n0 = max(0, min((a0 + a1) // 2 - size // 2, limit - size))
        return n0, n0 + size

    tw, ww = side(bw, img_w)
    th, wh = side(bh, img_h)
    wx0, wx1 = place(x0, x1, ww, img_w)
    wy0, wy1 = place(y0, y1, wh, img_h)
    return wx0, wy0, wx1, wy1, tw, th


def _lama_inpaint_window(session, crop_rgb: np.ndarray, crop_mask: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Run LaMa (free input size) on one window at tw x th model pixels, then undo the fit."""
    h, w = crop_rgb.shape[:2]
    if (w, h) == (tw, th):
        img_in, mask_in, fit = crop_rgb, crop_mask, "same"
    elif w <= tw and h <= th:
        # page smaller than the window: mirror the border, never stretch
        img_in = cv2.copyMakeBorder(crop_rgb, 0, th - h, 0, tw - w, cv2.BORDER_REFLECT_101)
        mask_in = cv2.copyMakeBorder(crop_mask, 0, th - h, 0, tw - w, cv2.BORDER_CONSTANT, value=0)
        fit = "pad"
    else:
        img_in = cv2.resize(crop_rgb, (tw, th), interpolation=cv2.INTER_AREA)
        mask_in = cv2.resize(crop_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        fit = "scale"
    out = _lama_run(session, img_in, mask_in)
    if fit == "pad":
        return out[:h, :w]
    if fit == "scale":
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


def _lama_inpaint_crop(session, crop_rgb: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
    """Run LaMa on one crop: pad to square (reflect), uniform resize to LAMA_SIZE, then undo."""
    h, w = crop_rgb.shape[:2]
    side = max(h, w)
    pad_b, pad_r = side - h, side - w
    sq_img = cv2.copyMakeBorder(crop_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101) if (pad_b or pad_r) else crop_rgb
    sq_mask = cv2.copyMakeBorder(crop_mask, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0) if (pad_b or pad_r) else crop_mask

    if side != LAMA_SIZE:
        interp = cv2.INTER_AREA if side > LAMA_SIZE else cv2.INTER_CUBIC
        img_in = cv2.resize(sq_img, (LAMA_SIZE, LAMA_SIZE), interpolation=interp)
        mask_in = cv2.resize(sq_mask, (LAMA_SIZE, LAMA_SIZE), interpolation=cv2.INTER_NEAREST)
    else:
        img_in, mask_in = sq_img, sq_mask
    out = _lama_run(session, img_in, mask_in)

    if side != LAMA_SIZE:
        interp = cv2.INTER_CUBIC if side > LAMA_SIZE else cv2.INTER_AREA
        out = cv2.resize(out, (side, side), interpolation=interp)
    return out[:h, :w]


def _lama_run(session, img_in: np.ndarray, mask_in: np.ndarray) -> np.ndarray:
    """One LaMa call on a prepared window (uint8 HxWx3 + uint8 HxW mask) -> uint8 HxWx3."""
    mask_in = cv2.dilate(mask_in, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)

    lama_mask_in = (mask_in > 0).astype(np.float32)[None, None, ...]
    lama_img_in = (img_in.astype(np.float32) / 255.0).transpose((2, 0, 1))[None, ...]
    if LAMA_PREMASK:
        # LaMa is trained on img * (1 - mask). If the exported graph does not blank the hole
        # itself, the original glyphs / white rim under the mask leak into the output
        # (ghost strokes, white blobs: BUG.md B20). No-op if the graph already does it.
        lama_img_in = lama_img_in * (1.0 - lama_mask_in)
    t_wait = time.time()
    with _lama_slot():
        t_run = time.time()
        lama_out = session.run(None, {'l_image_': lama_img_in, 'l_mask_': lama_mask_in})[0]
        _rstat("lama_run", time.time() - t_run)
    _rstat("lama_wait", t_run - t_wait, n=0)
    return np.clip(lama_out[0].transpose((1, 2, 0)), 0, 255).astype(np.uint8)


FLAT_RING_PX = 5        # ring just outside a hole used to test for a flat background
FLAT_TOL = 14           # ring pixels within +-14 gray levels of the median count as "same colour"
FLAT_SHARE_MIN = 0.90   # >=90% of the ring is that colour (a balloon outline touching the ring is ok)
FLAT_WHITE_MIN = 235    # flat white balloon / page
FLAT_BLACK_MAX = 25     # flat black area


def _flat_fill_holes(img: np.ndarray, mask_bin: np.ndarray, stat: str = "lama_flat_fill") -> np.ndarray:
    """Fill (in place) mask components whose surrounding ring is flat white or flat black with
    the ring's median colour; return the mask with those components removed."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask_bin > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask_bin
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    H, W = mask_bin.shape[:2]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FLAT_RING_PX + 1, 2 * FLAT_RING_PX + 1))
    out = mask_bin.copy()
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        X0, Y0 = max(0, x - FLAT_RING_PX - 1), max(0, y - FLAT_RING_PX - 1)
        X1, Y1 = min(W, x + w + FLAT_RING_PX + 1), min(H, y + h + FLAT_RING_PX + 1)
        comp = (labels[Y0:Y1, X0:X1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, k) > 0) & (mask_bin[Y0:Y1, X0:X1] == 0)
        vals = gray[Y0:Y1, X0:X1][ring]
        if vals.size < 20:
            continue
        med = float(np.median(vals))
        if float((np.abs(vals.astype(np.int16) - med) <= FLAT_TOL).mean()) < FLAT_SHARE_MIN:
            continue
        if FLAT_BLACK_MAX < med < FLAT_WHITE_MIN:
            continue
        colour = np.median(img[Y0:Y1, X0:X1][ring], axis=0).astype(np.uint8)
        sel = comp > 0
        img[Y0:Y1, X0:X1][sel] = colour
        out[Y0:Y1, X0:X1][sel] = 0
        _rstat(stat, 0.0)
    return out


# Measured p153 (dark halftone gradient): LaMa hole ~50 levels lighter than its ring = visible blob
LAMA_SANITY_DIFF = 30   # hole mean vs ring median (gray levels) beyond this = LaMa failed there
TEXTURE_BLUR = 7        # low-pass kernel separating tone texture (halftone dots) from shading
TEXTURE_CLIP = 2.0      # clip copied texture to 2x the ring's texture std (drops art line edges)
FILL_PICK_MARGIN = 4.0  # the alternative fill must beat LaMa's score by this much
# Off by default: on real pages (第３巻 p150/p153) the Telea+texture fill copied hair / art
# strips into holes more often than it fixed LaMa's noisy fills. Opt in with FILL_PICK=1.
FILL_PICK = os.getenv("FILL_PICK", "0") == "1"


def _implausible_holes(img: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """uint8 mask of the components whose filled result is far off the surrounding brightness."""
    bad = np.zeros(mask_bin.shape, np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask_bin > 0).astype(np.uint8), 8)
    if n <= 1:
        return bad
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    H, W = mask_bin.shape[:2]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FLAT_RING_PX + 1, 2 * FLAT_RING_PX + 1))
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        X0, Y0 = max(0, x - FLAT_RING_PX - 1), max(0, y - FLAT_RING_PX - 1)
        X1, Y1 = min(W, x + w + FLAT_RING_PX + 1), min(H, y + h + FLAT_RING_PX + 1)
        comp = labels[Y0:Y1, X0:X1] == i
        ring = (cv2.dilate(comp.astype(np.uint8), k) > 0) & (mask_bin[Y0:Y1, X0:X1] == 0)
        g = gray[Y0:Y1, X0:X1]
        if ring.sum() < 20:
            continue
        if abs(float(g[comp].mean()) - float(np.median(g[ring]))) > LAMA_SANITY_DIFF:
            bad[Y0:Y1, X0:X1][comp] = 255
            _rstat("lama_sanity_telea", 0.0)
    return bad


def _transfer_texture(smooth: np.ndarray, original: np.ndarray, holes: np.ndarray, all_masks: np.ndarray) -> np.ndarray:
    """Telea gives the right shading but no screentone. Add back the tone texture (original minus
    its low-pass) copied from an unmasked patch next to each hole, so the fill does not read as a
    flat smudge on halftone. The patch with the texture strength closest to the hole's ring is
    used, and the texture is clipped to that strength so art lines are not copied in."""
    out = smooth.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats((holes > 0).astype(np.uint8), 8)
    if n <= 1:
        return out
    orig = original.astype(np.int16)
    tex = orig - cv2.GaussianBlur(original, (TEXTURE_BLUR, TEXTURE_BLUR), 0).astype(np.int16)
    tex_g = tex.mean(axis=2) if tex.ndim == 3 else tex
    H, W = holes.shape[:2]
    kr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FLAT_RING_PX + 7, 2 * FLAT_RING_PX + 7))
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        comp = labels[y:y + h, x:x + w] == i
        pad = FLAT_RING_PX + 4
        X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        cz = labels[Y0:Y1, X0:X1] == i
        ring = (cv2.dilate(cz.astype(np.uint8), kr) > 0) & (all_masks[Y0:Y1, X0:X1] == 0)
        if ring.sum() < 20:
            continue
        ring_std = float(tex_g[Y0:Y1, X0:X1][ring].std())
        if ring_std < 2.0:
            continue  # flat surroundings: nothing to add
        best, best_d = None, None
        for dx, dy in ((-(w + 8), 0), (w + 8, 0), (0, -(h + 8)), (0, h + 8),
                       (-(w // 2 + 8), 0), (w // 2 + 8, 0), (0, -(h // 2 + 8)), (0, h // 2 + 8)):
            sx, sy = x + dx, y + dy
            if sx < 0 or sy < 0 or sx + w > W or sy + h > H:
                continue
            if np.any(all_masks[sy:sy + h, sx:sx + w][comp]):
                continue
            d = abs(float(tex_g[sy:sy + h, sx:sx + w][comp].std()) - ring_std)
            if best is None or d < best_d:
                best, best_d = (sx, sy), d
        if best is None:
            continue
        sx, sy = best
        lim = int(round(TEXTURE_CLIP * ring_std))
        patch = np.clip(tex[sy:sy + h, sx:sx + w], -lim, lim)
        region = out[y:y + h, x:x + w].astype(np.int16)
        region[comp] = np.clip(region[comp] + patch[comp], 0, 255)
        out[y:y + h, x:x + w] = region.astype(np.uint8)
    return out


def _fill_score(gray: np.ndarray, hp: np.ndarray, comp: np.ndarray, ring: np.ndarray) -> float:
    """How far a filled hole is from its surroundings: brightness + texture-strength mismatch."""
    return abs(float(gray[comp].mean()) - float(np.median(gray[ring]))) + \
        abs(float(hp[comp].std()) - float(hp[ring].std()))


def _pick_better_fill(lama: np.ndarray, alt: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """Per hole, keep the LaMa fill unless the alternative fill scores clearly better."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask_bin > 0).astype(np.uint8), 8)
    if n <= 1:
        return lama
    out = lama.copy()
    H, W = mask_bin.shape[:2]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FLAT_RING_PX + 7, 2 * FLAT_RING_PX + 7))
    gl, ga = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) for im in (lama, alt))
    hpl = gl - cv2.GaussianBlur(gl, (TEXTURE_BLUR, TEXTURE_BLUR), 0)
    hpa = ga - cv2.GaussianBlur(ga, (TEXTURE_BLUR, TEXTURE_BLUR), 0)
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        pad = FLAT_RING_PX + 4
        X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        comp = labels[Y0:Y1, X0:X1] == i
        ring = (cv2.dilate(comp.astype(np.uint8), k) > 0) & (mask_bin[Y0:Y1, X0:X1] == 0)
        if ring.sum() < 20:
            continue
        sl = _fill_score(gl[Y0:Y1, X0:X1], hpl[Y0:Y1, X0:X1], comp, ring)
        sa = _fill_score(ga[Y0:Y1, X0:X1], hpa[Y0:Y1, X0:X1], comp, ring)
        if sa + FILL_PICK_MARGIN < sl:
            out[Y0:Y1, X0:X1][comp] = alt[Y0:Y1, X0:X1][comp]
            _rstat("fill_alt_texture", 0.0)
    return out


def _lama_inpaint(img_pil: Image.Image, mask_pil: Image.Image) -> Image.Image:
    """
    High-fidelity neural inpainting using LaMa ONNX (Fast Fourier Convolutions).
    Runs per masked region crop (not the whole page), so small bubbles are
    processed at native resolution without aspect distortion (BUG.md B2).
    Falls back gracefully to OpenCV Telea if LaMa is unavailable.
    """
    session = _get_lama_session()
    if session is None:
        return _fast_telea_inpaint(img_pil, mask_pil)

    try:
        img_np = np.array(img_pil.convert("RGB"))
        mask_np = np.array(mask_pil.convert("L"))

        _, mask_bin = cv2.threshold(mask_np, 10, 255, cv2.THRESH_BINARY)
        if np.count_nonzero(mask_bin) == 0:
            return img_pil

        h, w = img_np.shape[:2]
        result = img_np.copy()
        dynamic = bool(getattr(session, "dynamic", False))
        windows, sizes = [], {}
        for (x0, y0, x1, y1) in _lama_regions(mask_bin, w, h):
            if dynamic:
                x0, y0, x1, y1, tw, th = _lama_plan(x0, y0, x1, y1, w, h)
                sizes[(x0, y0, x1, y1)] = (tw, th)
            else:
                x0, y0, x1, y1 = _expand_to_window(x0, y0, x1, y1, w, h)
            if np.any(mask_bin[y0:y1, x0:x1]):
                windows.append((x0, y0, x1, y1))

        # Holes inside a flat white (balloon) or flat black area: fill with that colour.
        # LaMa on a big hole in flat white leaves faint ghost strokes (BUG.md B20) and costs a call.
        mask_bin = _flat_fill_holes(result, mask_bin)
        windows = [w_ for w_ in windows if np.any(mask_bin[w_[1]:w_[3], w_[0]:w_[2]])]

        def _heal(win):
            x0, y0, x1, y1 = win
            # Input = original pixels; every masked pixel in the window is inpainted anyway.
            if dynamic:
                return _lama_inpaint_window(session, img_np[y0:y1, x0:x1], mask_bin[y0:y1, x0:x1], *sizes[win])
            return _lama_inpaint_crop(session, img_np[y0:y1, x0:x1], mask_bin[y0:y1, x0:x1])

        # Regions of one page run concurrently (bounded globally by _LAMA_RUN_SEM), so a page
        # with 3 regions no longer takes 3 sequential LaMa calls while other cores sit idle.
        if len(windows) > 1 and LAMA_PARALLEL > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(len(windows), LAMA_PARALLEL)) as ex:
                healed_all = list(ex.map(_heal, windows))
        else:
            healed_all = [_heal(win) for win in windows]

        for (x0, y0, x1, y1), healed in zip(windows, healed_all):
            # Only replace masked pixels; everything else stays bit-exact original.
            sel = mask_bin[y0:y1, x0:x1] > 0
            result[y0:y1, x0:x1][sel] = healed[sel]
        # LaMa sometimes fills a hole far brighter/darker than everything around it (white blob
        # on a dark tone, BUG.md B20): redo those holes with Telea (smooth, surroundings only).
        # Second candidate per hole: Telea shading + neighbouring tone texture. Keep whichever
        # matches the hole's surroundings better (LaMa fails on dark halftone gradients: B20).
        if FILL_PICK and np.any(mask_bin):
            smooth = np.array(_fast_telea_inpaint(Image.fromarray(img_np), Image.fromarray(mask_bin)))
            alt = _transfer_texture(smooth, img_np, mask_bin, mask_bin)
            result = _pick_better_fill(result, alt, mask_bin)
        return Image.fromarray(result)
    except Exception as e:
        logger.warning(f"[LaMa] Inference error, falling back to Telea: {e}")
        return _fast_telea_inpaint(img_pil, mask_pil)


RING_PAD = 8             # px ring outside the text box used to judge the background
RING_WHITE_MIN = 0.92    # clean bubble: >=92% of ring pixels are white ...
RING_MID_MAX = 0.08      # ... and <=8% are mid-tone (screentone / shading)


def _ring_is_textured(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int, pad: int = RING_PAD) -> bool:
    """
    Decide Telea vs LaMa from a thin ring *outside* the text box (BUG.md B11/B12).
    Text boxes are tight, so the box border itself crosses glyph strokes and looks
    "textured" even inside a clean white bubble; the outer ring does not.
    """
    H, W = gray.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    region = gray[Y0:Y1, X0:X1]
    ring = np.ones(region.shape, dtype=bool)
    ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    vals = region[ring]
    if vals.size < 16:
        return True
    white = float((vals >= 200).mean())
    mid = float(((vals > 60) & (vals < 200)).mean())
    return white < RING_WHITE_MIN or mid > RING_MID_MAX


# Interior test (measured on 第5巻 p1-12): clean narration boxes 0.90-1.00 white / <=0.08 mid,
# text over artwork / tone <=0.76 white. Thresholds sit in that gap.
INTERIOR_WHITE_MIN = 0.85   # >=85% of the non-glyph pixels inside the box are light (>=180) ...
INTERIOR_MID_MAX = 0.12     # ... <=12% mid-tone (60..180) ...
INTERIOR_DARK_MAX = 0.05    # ... and <=5% dark (<=60): hatching/art lines push this up


def _route_textured(gray: np.ndarray, crop_rgb: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                    **mask_params) -> bool:
    """
    Telea (clean) vs LaMa (textured) routing for one text box (BUG.md B12/B14).
    1. Outer ring clean -> clean bubble.
    2. Ring touches art or a frame line -> look INSIDE the box: remove the glyph strokes and
       check what is left. Narration boxes with a black frame are white inside and must use
       Telea (LaMa invents grey streaks there). Text over artwork leaves art pixels -> LaMa.
    """
    if not _ring_is_textured(gray, x0, y0, x1, y1):
        return False
    core_mask = _create_stroke_mask(crop_rgb, textured=False, **mask_params)[0]
    glyphs = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=3) > 0
    inner = gray[y0:y1, x0:x1][~glyphs]
    if inner.size < 50:
        return True
    light = float((inner >= 180).mean())
    mid = float(((inner > 60) & (inner < 180)).mean())
    dark = float((inner <= 60).mean())
    clean = light >= INTERIOR_WHITE_MIN and mid <= INTERIOR_MID_MAX and dark <= INTERIOR_DARK_MAX
    return not clean


def _create_stroke_mask(crop_rgb: np.ndarray, ink_thresh: int = 95, dilate_iter: int = 2, max_stroke_ratio: float = 0.35,
                        textured: bool = None) -> tuple:
    """
    Extracts precise text stroke contours (glyph pixels) instead of a blunt rectangle.
    Suppresses manga halftone/screentone noise and completely eliminates ghost character edges.
    Parameters allow real-time tuning from the sidebar:
      - ink_thresh: strictly filters glyph ink (default 95, range 50-160)
      - dilate_iter: stroke dilation radius (default 2, range 1-4)
      - max_stroke_ratio: protection ratio to avoid removing artwork/hair (default 0.35, range 0.15-0.50)
    Returns: (mask_np, bg_val)
    """
    h, w = crop_rgb.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((h, w), dtype=np.uint8), 255.0, False
        
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    
    # 1. Edge/Border background estimation using median and variance (robust against bubble line intersection)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_val = float(np.median(border))
    bg_std = float(np.std(border))
    # True if the border region is dark or has screentone/halftone/texture variance
    is_textured = (bg_val < 170) or (bg_std > 22.0)
    if textured is not None:
        # Caller measured the surroundings of the box (see _ring_is_textured); trust it.
        is_textured = bool(textured)
    
    # 2. Suppress halftone screentone dots and mosquito noise
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    if bg_val >= 160:
        # Light background (speech bubble or bright scene)
        # Real text ink is distinctly darker than background; clamp to ink_thresh to prevent grabbing skin/clothing/lace
        thresh_val = min(bg_val - 45, float(ink_thresh))
        mask = (blurred < thresh_val).astype(np.uint8) * 255
    elif bg_val <= 90:
        # Dark background (night scene, black bubble, dark panel)
        # Real text ink is distinctly lighter than background
        thresh_val = max(bg_val + 45, float(255 - ink_thresh))
        mask = (blurred > thresh_val).astype(np.uint8) * 255
    else:
        # Midtone background (shading, textured drawing)
        # Use Otsu on the contrast to cleanly separate glyphs from screentones
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = otsu

    # 3. Filter out isolated tiny dots (halftone speckles < 4px)
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, clean_kernel)
    
    # 4. Dilate text strokes with dilate_iter iterations (3x3 ellipse) to safely cover anti-aliased character edges
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(cleaned_mask, dilate_kernel, iterations=max(1, int(dilate_iter)))
    
    stroke_ratio = np.count_nonzero(dilated) / float(h * w)
    
    # Protection against grabbing artwork/lace/hair:
    # Text in bubbles rarely exceeds max_stroke_ratio of box area.
    # If stroke_ratio > max_stroke_ratio, strictly clamp to deep black ink (< 60)
    if stroke_ratio > float(max_stroke_ratio):
        strict_mask = (blurred < 60).astype(np.uint8) * 255
        strict_cleaned = cv2.morphologyEx(strict_mask, cv2.MORPH_OPEN, clean_kernel)
        dilated = cv2.dilate(strict_cleaned, dilate_kernel, iterations=1)
        stroke_ratio = np.count_nonzero(dilated) / float(h * w)

    final_mask = dilated if (0.005 <= stroke_ratio <= 0.85) else mask
    if is_textured:
        final_mask = _add_outline_halo(final_mask, blurred, glyph_is_dark=(bg_val > 90))
    return final_mask, bg_val, is_textured


HALO_LIGHT_MIN = 180   # halo pixels around dark glyphs must be at least this bright
HALO_DARK_MAX = 75     # halo pixels around light glyphs must be at most this dark
HALO_BAND_PX = 6       # band beyond the halo radius used to tell a thin rim from a white balloon
HALO_PAPER_MIN = 245   # paper white
HALO_PAPER_SHARE = 0.6 # band >60% paper white -> balloon, no halo


def _add_outline_halo(glyph_mask: np.ndarray, gray: np.ndarray, glyph_is_dark: bool) -> np.ndarray:
    """
    Outlined lettering over artwork (e.g. black glyphs with a thick white rim, or
    white glyphs with a black rim) leaves the rim behind when only the glyph core is
    masked; the inpainter then redraws the glyph from the rim silhouette (BUG.md B11).
    Add the opposite-polarity rim that directly surrounds the glyph strokes.
    """
    h, w = glyph_mask.shape[:2]
    if not np.any(glyph_mask):
        return glyph_mask
    radius = int(np.clip(round(0.06 * min(h, w)), 3, 10))
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    near_glyph = cv2.dilate(glyph_mask, ring_kernel) > 0
    rim_color = (gray >= HALO_LIGHT_MIN) if glyph_is_dark else (gray <= HALO_DARK_MAX)
    if glyph_is_dark:
        # A rim is thin. If the band just beyond the halo radius is still paper-white, the glyphs
        # sit in a white balloon: the "halo" would swallow the whole balloon and turn a
        # glyph-sized hole into a balloon-sized one that LaMa fills with ghost strokes (B20).
        band_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (radius + HALO_BAND_PX) + 1,) * 2)
        band = (cv2.dilate(glyph_mask, band_k) > 0) & ~near_glyph
        if band.any() and float((gray[band] >= HALO_PAPER_MIN).mean()) > HALO_PAPER_SHARE:
            return glyph_mask
    halo = (near_glyph & rim_color).astype(np.uint8) * 255
    combined = cv2.bitwise_or(glyph_mask, halo)
    return cv2.dilate(combined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)


# ── Detector text mask (BUG.md B15) ──────────────────────────────────────────
SEG_THRESH = 96          # uint8 seg value (0-255) counted as text
SEG_LINK_PX = 7          # join furigana / punctuation to their column before selecting
SEG_GROW_PX = 3          # cover anti-aliased glyph edges (the grey "ghost" after Telea)


def _page_text_mask(page_data: dict, width: int, height: int):
    """Decode the page-level CTD segmentation (if the extractor stored one) at render size."""
    png = page_data.get("_text_mask_png")
    if not png:
        return None
    try:
        seg = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None
    if seg is None:
        return None
    if seg.shape[:2] != (height, width):
        seg = cv2.resize(seg, (width, height), interpolation=cv2.INTER_LINEAR)
    return seg >= SEG_THRESH


def _block_seg_mask(seg: np.ndarray, x0: int, y0: int, x1: int, y1: int, pad: int):
    """
    Text pixels that belong to this block: seg components (after linking nearby strokes) that
    touch the box, searched in the box grown by `pad` so furigana just outside is included.
    Returns (rx0, ry0, rx1, ry1, uint8 mask) or None.
    """
    H, W = seg.shape
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    region = seg[ry0:ry1, rx0:rx1]
    if not region.any():
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SEG_LINK_PX + 1, 2 * SEG_LINK_PX + 1))
    linked = cv2.dilate(region.astype(np.uint8), k)
    n, labels = cv2.connectedComponents(linked, connectivity=8)
    inside = labels[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0]
    keep = np.unique(inside[inside > 0])
    if keep.size == 0:
        return None
    sel = np.isin(labels, keep) & region
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SEG_GROW_PX + 1, 2 * SEG_GROW_PX + 1))
    return rx0, ry0, rx1, ry1, cv2.dilate(sel.astype(np.uint8) * 255, grow)


SEG_GATE_PX = 10         # stroke pixels further than this from detected text are not text


def _gate_by_seg(stroke_mask: np.ndarray, seg: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """
    Drop stroke-mask pixels that are not near detected text (BUG.md B16). The radius keeps
    the outline/halo of lettering (B11 halo is 3-10px) but excludes artwork lines that just
    happen to fall inside a loose text box.
    """
    near = seg[y0:y1, x0:x1].astype(np.uint8)
    if not near.any():
        return stroke_mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SEG_GATE_PX + 1, 2 * SEG_GATE_PX + 1))
    near = cv2.dilate(near, k) > 0
    return np.where(near, stroke_mask, 0).astype(stroke_mask.dtype)


DRAW_BOX_MIN_COVER = 0.4   # use the tight text box only if it keeps >=40% of the detector box


def _text_draw_box(seg, x0: int, y0: int, x1: int, y1: int):
    """
    Where to typeset the translation: the tight bounding box of detected text inside the
    detector box. A loose box that also covers artwork (e.g. two scrolls + the pattern
    between them) otherwise puts the new text on top of the art (BUG.md B16).
    """
    if seg is None:
        return x0, y0, x1, y1
    ys, xs = np.nonzero(seg[y0:y1, x0:x1])
    if ys.size == 0:
        return x0, y0, x1, y1
    tx0, ty0, tx1, ty1 = x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1
    if (tx1 - tx0) * (ty1 - ty0) < DRAW_BOX_MIN_COVER * (x1 - x0) * (y1 - y0):
        return x0, y0, x1, y1
    return tx0, ty0, tx1, ty1


def _max_gap(profile) -> int:
    """Longest run of empty rows / columns strictly between the first and the last inked one."""
    idx = np.flatnonzero(profile)
    if len(idx) < 2:
        return 0
    return int(np.diff(idx).max()) - 1


def _source_orientation(seg, x0: int, y0: int, x1: int, y1: int):
    """
    How the ORIGINAL lettering runs inside a box, from the detector's text mask: "vertical"
    (characters top -> bottom in columns), "horizontal" (lines), or None when it cannot tell
    (a single character, no mask). A clearly tall / wide ink extent is a single column / line;
    near-square ink is a multi-column or multi-line block, where the gaps between columns /
    lines are wider than the gaps between characters.
    """
    if seg is None:
        return None
    region = np.asarray(seg[y0:y1, x0:x1]) > 0
    if region.sum() < 30:
        return None
    cols, rows = region.sum(axis=0) >= 2, region.sum(axis=1) >= 2      # ignore single-pixel specks
    xs, ys = np.flatnonzero(cols), np.flatnonzero(rows)
    if len(xs) == 0 or len(ys) == 0:
        return None
    tw, th = int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)
    if th >= ORIENT_CLEAR_RATIO * tw:
        return "vertical"
    if tw >= ORIENT_CLEAR_RATIO * th:
        return "horizontal"
    gx, gy = _max_gap(cols), _max_gap(rows)        # gx: between columns, gy: between lines
    if gx >= 3 and gx >= ORIENT_GAP_RATIO * gy:
        return "vertical"
    if gy >= 3 and gy >= ORIENT_GAP_RATIO * gx:
        return "horizontal"
    return None


GLYPH_SIZE_FACTOR = 1.05   # translated font size <= 1.05 x original glyph size


def _estimate_glyph_px(seg, x0: int, y0: int, x1: int, y1: int) -> int:
    """
    Original lettering size inside a box, from the detector's text mask: vertical text ->
    median column width, horizontal -> median line height. 0 if unknown.
    """
    if seg is None:
        return 0
    region = seg[y0:y1, x0:x1]
    if region.sum() < 30:
        return 0
    vertical = (y1 - y0) >= (x1 - x0)
    profile = region.any(axis=0 if vertical else 1)
    runs, n = [], 0
    for v in profile:
        if v:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    runs = [r for r in runs if r >= 6]   # drop furigana / punctuation slivers
    if not runs:
        return 0
    # Furigana columns and partial columns pull the median down (B21: tiny text in big
    # bubbles): keep only runs at least 60% of the widest, then take their median.
    top = max(runs)
    main = [r for r in runs if r >= 0.6 * top]
    return int(np.median(main))


# ── Outlined lettering over artwork (white rim around dark glyphs) ────────────
# The rim of "背景文字" often extends OUTSIDE the tight text box, so the per-box stroke mask
# never reaches it: the leftover white rim then (a) makes the ring test call the box "clean"
# -> Telea smears white, or (b) sits on the LaMa mask border -> LaMa propagates white inward.
# Fix: grow the glyph silhouette through connected bright pixels (the rim), judge the
# background on a ring around that silhouette, and mask glyph + rim + AA fringe.
RIM_LIGHT_MIN = 170        # rim pixels are at least this bright
RIM_RING_PX = 6            # background ring width around the silhouette
RIM_RING_MID_MIN = 0.15    # ring is art/screentone if >=15% mid-tone ...
RIM_RING_DARK_MIN = 0.30   # ... or >=30% dark (dark scene); thin bubble lines stay below
RIM_MIN_RATIO = 0.3        # rim area must be >=30% of glyph area (really outlined text)
RIM_EXTRA_STEPS = 8        # extra growth steps used to tell a thin rim from a white area
RIM_STILL_GROWING = 0.5    # >50% more bright pixels in those steps -> not a rim


BUBBLE_GUARD = os.getenv("BUBBLE_GUARD", "1") != "0"   # 0 = old behaviour (rim logic may erase a balloon)
PRE_BUBBLE_WHITE = 200      # balloon interior before inpainting (balloons on black pages are light grey)
PRE_BUBBLE_BOX_WHITE = 0.6  # >=60% of the non-glyph pixels of the text box are interior
PRE_BUBBLE_SOLID = 0.85     # interior area / convex hull area: a balloon is a compact shape
PRE_BUBBLE_LINE = 0.85      # >=85% of the interior's edge has a dark outline within 3 px
PRE_BUBBLE_DARK = 110       # outline pixels are darker than this (thin grey outlines: a 3x3 mean misses them)
PRE_BUBBLE_MARGIN = 0.2     # the interior reaches at least 0.2 glyph sizes away from the glyphs (a rim hugs them)


def _closed_bubble(gray: np.ndarray, seg: np.ndarray, x0: int, y0: int, x1: int, y1: int, glyph_px: int = 0) -> bool:
    """True when the text of this box sits in a closed speech balloon: a compact light region
    with a dark outline all around it. Such a balloon must never be taken for the white rim of
    outlined lettering: the rim logic then erases the whole balloon and LaMa paints artwork
    texture where the balloon was (25 pages of vol. 5: 9 of 14 'outlined' boxes were balloons).
    Measured on those 14 boxes: balloons solidity 0.88-0.98, outline 0.90-1.0, margin 0.26-0.49;
    outlined lettering was either not closed or had solidity 0.65 and margin 0.09."""
    if seg is None:
        return False
    H, W = gray.shape[:2]
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4:
        return False
    reach = int(BUBBLE_SEARCH * max(bw, bh))
    X0, Y0, X1, Y1 = max(0, x0 - reach), max(0, y0 - reach), min(W, x1 + reach), min(H, y1 + reach)
    g = gray[Y0:Y1, X0:X1]
    by0, by1, bx0, bx1 = y0 - Y0, y1 - Y0, x0 - X0, x1 - X0
    glyph = cv2.dilate((seg[Y0:Y1, X0:X1] > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    near_box = np.zeros(g.shape, dtype=np.uint8)
    near_box[max(0, by0 - 6):by1 + 6, max(0, bx0 - 6):bx1 + 6] = 1
    glyph &= near_box
    light = g >= PRE_BUBBLE_WHITE
    not_glyph = glyph[by0:by1, bx0:bx1] == 0
    if not not_glyph.any() or float(light[by0:by1, bx0:bx1][not_glyph].mean()) < PRE_BUBBLE_BOX_WHITE:
        return False
    white = (light | (glyph > 0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white, 4)
    lab = int(np.bincount(labels[by0:by1, bx0:bx1].ravel()).argmax())
    if lab == 0:
        return False
    rx, ry, rw, rh, area = stats[lab]
    wh, ww = white.shape[:2]
    touches = (rx == 0 and X0 > 0) or (ry == 0 and Y0 > 0) or (rx + rw == ww and X1 < W) or (ry + rh == wh and Y1 < H)
    if touches or area > BUBBLE_MAX_AREA * bw * bh:
        return False                     # open white area, not a balloon
    cnts, _ = cv2.findContours((labels == lab).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < PRE_BUBBLE_SOLID * max(1.0, cv2.contourArea(cv2.convexHull(c))):
        return False                     # ragged shape: merged letter rims, artwork
    filled = np.zeros(g.shape, dtype=np.uint8)
    cv2.drawContours(filled, [c], -1, 1, -1)
    edge = (cv2.dilate(filled, np.ones((3, 3), np.uint8)) > 0) & (filled == 0)
    if not edge.any():
        return False
    dark_near = cv2.dilate((g < PRE_BUBBLE_DARK).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    if float(dark_near[edge].mean()) < PRE_BUBBLE_LINE:
        return False                     # nothing dark around it: white shape on a smooth tone
    # a rim follows the glyphs closely; a balloon leaves room around the text
    dist = cv2.distanceTransform((glyph == 0).astype(np.uint8), cv2.DIST_L2, 3)
    size = glyph_px or max(8, min(bw, bh) // 2)
    return float(np.percentile(dist[labels == lab], 95)) >= PRE_BUBBLE_MARGIN * size


def _outlined_text_mask(gray: np.ndarray, seg: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                        glyph_px: int = 0):
    """(X0, Y0, X1, Y1, uint8 mask) covering glyph + white rim when this box is outlined
    lettering over artwork; None otherwise (plain bubble text, no seg, no rim)."""
    if seg is None:
        return None
    H, W = gray.shape[:2]
    rr = int(np.clip(round(0.3 * glyph_px) if glyph_px else 10, 4, 16))
    pad = rr + RIM_RING_PX + 4
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    g = gray[Y0:Y1, X0:X1]
    near_box = np.zeros(g.shape, dtype=bool)
    near_box[max(0, y0 - Y0 - 6):y1 - Y0 + 6, max(0, x0 - X0 - 6):x1 - X0 + 6] = True
    glyph = (seg[Y0:Y1, X0:X1] & near_box).astype(np.uint8)
    if int(glyph.sum()) < 20:
        return None
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    glyph = cv2.dilate(glyph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))  # bridge AA edge
    passable = ((g >= RIM_LIGHT_MIN) | (glyph > 0)).astype(np.uint8)
    sil = glyph.copy()
    for _ in range(rr):  # geodesic growth: only through bright pixels connected to the glyphs
        grown = cv2.dilate(sil, k3) & passable
        if np.array_equal(grown, sil):
            break
        sil = grown
    sil_b = sil > 0
    rim = int(np.count_nonzero(sil_b & (glyph == 0)))
    if rim < RIM_MIN_RATIO * int(np.count_nonzero(glyph)):
        return None
    kr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RIM_RING_PX + 1, 2 * RIM_RING_PX + 1))
    ring = (cv2.dilate(sil, kr) > 0) & ~sil_b
    vals = g[ring]
    if vals.size < 16:
        return None
    mid = float(((vals > 60) & (vals < 200)).mean())
    dark = float((vals <= 60).mean())
    if mid < RIM_RING_MID_MIN and dark < RIM_RING_DARK_MIN:
        return None  # silhouette sits in a clean area (speech bubble): keep the normal path
    # A rim is THIN: growth must stop by itself. If the bright area keeps growing it is a white
    # balloon or white artwork (hair, clothes), not a rim -> leave it to the normal path.
    more = sil.copy()
    for _ in range(RIM_EXTRA_STEPS):
        more = cv2.dilate(more, k3) & passable
    if int(np.count_nonzero(more)) - int(np.count_nonzero(sil)) > RIM_STILL_GROWING * rim:
        return None
    mask = cv2.dilate(sil * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))  # + AA fringe
    return X0, Y0, X1, Y1, mask


LAMA_CLOSE_PX = 4        # closing radius for LaMa holes (joins strokes of one text column)
LAMA_POCKET_MAX = 4000   # enclosed pockets up to this area (px) are filled; bigger = real artwork


def _solidify_holes(mask: np.ndarray) -> np.ndarray:
    """Make each LaMa hole solid: close small gaps between strokes and fill enclosed pockets.
    Original pixels left inside a glyph-shaped mask (counters, gaps between strokes) keep the
    glyph structure visible to LaMa, which then redraws faint ghost strokes (BUG.md B20)."""
    if not np.any(mask):
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * LAMA_CLOSE_PX + 1, 2 * LAMA_CLOSE_PX + 1))
    closed = cv2.morphologyEx((mask > 0).astype(np.uint8) * 255, cv2.MORPH_CLOSE, k)
    # Fill pockets: background components that do not touch the image border
    h, w = closed.shape[:2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((closed == 0).astype(np.uint8), 4)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if x > 0 and y > 0 and x + bw < w and y + bh < h and area <= LAMA_POCKET_MAX:
            closed[labels == i] = 255
    return closed


PEEL_MAX_STEPS = 12      # max px a LaMa hole is grown over a bright rim remnant on its border
PEEL_RING_DARK = 170     # only for holes whose surroundings (6px out) are darker than this


def _peel_bright_border(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Grow each hole over the bright rim remnant still touching it (outlined lettering whose
    rim reaches beyond every per-box estimate). Telea/LaMa copy the border colour inward, so a
    white border on a dark tone becomes a white blob (BUG.md B20). A remnant is thin: if the
    bright area keeps growing, it is white artwork and the hole is left as is."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask
    H, W = mask.shape[:2]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k6 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    out = mask.copy()
    pad = PEEL_MAX_STEPS + 8
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        comp = (labels[Y0:Y1, X0:X1] == i).astype(np.uint8)
        g = gray[Y0:Y1, X0:X1]
        bright = (g >= RIM_LIGHT_MIN).astype(np.uint8)
        grown = comp.copy()
        for _ in range(PEEL_MAX_STEPS):
            nxt = grown | (cv2.dilate(grown, k3) & bright)
            if np.array_equal(nxt, grown):
                break
            grown = nxt
        added = int(grown.sum()) - int(comp.sum())
        if added <= 0:
            continue
        still = grown | (cv2.dilate(grown, k3) & bright)
        for _ in range(RIM_EXTRA_STEPS - 1):
            still = still | (cv2.dilate(still, k3) & bright)
        if int(still.sum()) - int(grown.sum()) > RIM_STILL_GROWING * added:
            continue  # bright area continues: white artwork, not a rim remnant
        ring = (cv2.dilate(grown, k6) > 0) & (grown == 0)
        if ring.sum() < 20 or float(np.median(g[ring])) >= PEEL_RING_DARK:
            continue  # surroundings are light anyway (bubble): nothing to fix
        grown = cv2.dilate(grown, k3)
        out[Y0:Y1, X0:X1] = np.maximum(out[Y0:Y1, X0:X1], grown * 255)
        _rstat("peel_rim", 0.0)
    return out


def _merge_into(target: np.ndarray, x0: int, y0: int, x1: int, y1: int, mask: np.ndarray):
    target[y0:y1, x0:x1] = np.maximum(target[y0:y1, x0:x1], mask)


# ── Main Renderer Class ────────────────────────────────────────────────────────
# Bump whenever rendering output changes, so page JPEG caches from older logic are not reused.
RENDER_CACHE_VERSION = "2026-12-12-telea-flat-fill"


class PDFLayoutRenderer:
    def cache_filename(self, page_num: int) -> str:
        """Cache file for a rendered page; depends on tuning params + renderer version (BUG.md B9)."""
        import hashlib
        key = f"{RENDER_CACHE_VERSION}|{self.ink_thresh}|{self.dilate_iter}|{self.max_stroke_ratio:.3f}|{self.font_scale:.3f}|{self.text_direction}|{self.font_path}"
        return f"page_{page_num}_{hashlib.sha1(key.encode()).hexdigest()[:10]}.jpg"

    def __init__(self, original_pdf_path=None, output_pdf_path=None,
                 ink_thresh: int = 95, dilate_iter: int = 2,
                 max_stroke_ratio: float = 0.35, font_scale: float = 1.0, text_direction: str = "horizontal",
                 font_path: str = ""):
        self.font_path = font_path or ""      # "" = automatic; a per-box `font` id (box editor) wins
        self.text_direction = text_direction if text_direction in TEXT_DIRECTIONS else "horizontal"
        self.original_pdf_path = original_pdf_path
        self.output_pdf_path = output_pdf_path or (original_pdf_path.replace(".pdf", "_translated.pdf") if original_pdf_path else None)
        self.ink_thresh = int(ink_thresh)
        self.dilate_iter = int(dilate_iter)
        self.max_stroke_ratio = float(max_stroke_ratio)
        self.font_scale = float(font_scale)

    # ── Page rendering ──────────────────────────────────────────────────────
    # Heavy CPU work (mask building, Telea, text drawing, JPEG encode) runs in worker
    # threads so the event loop (SSE progress, extraction/translation stages) stays
    # responsive (BUG.md B3). Only rasterization stays on the calling thread because
    # the fitz.Page / Document is shared and PyMuPDF is not thread-safe.

    @staticmethod
    def _rasterize(src_page):
        TARGET_HEIGHT = 1600.0
        scale = min(2.0, TARGET_HEIGHT / max(1.0, float(src_page.rect.height)))
        pix = src_page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return img, scale

    def _build_masks(self, img, scale, page_data, translated_text_map):
        """Build Telea / LaMa masks and the list of blocks to draw (thread-safe, pure numpy)."""
        page_num = page_data["page_num"]
        img_np = np.array(img)
        gray_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        seg_full = _page_text_mask(page_data, img.width, img.height)
        seg_pad = max(12, int(0.02 * img.height))
        telea_mask_np = np.zeros((img.height, img.width), dtype=np.uint8)
        lama_mask_np = np.zeros((img.height, img.width), dtype=np.uint8)
        has_telea_masks = False
        has_lama_masks = False
        blocks_to_render = []

        for block in page_data["blocks"]:
            block_id = block["id"]
            translated = translated_text_map.get((page_num, block_id), "").strip()
            if not translated:
                continue

            bx0, by0, bx1, by1 = block["bbox"]
            px0 = max(0, min(img.width - 1, int(bx0 * scale)))
            py0 = max(0, min(img.height - 1, int(by0 * scale)))
            px1 = max(0, min(img.width, int(bx1 * scale)))
            py1 = max(0, min(img.height, int(by1 * scale)))
            if px1 <= px0 or py1 <= py0:
                continue

            crop_rgb = img_np[py0:py1, px0:px1]
            mask_res = _create_stroke_mask(
                crop_rgb,
                ink_thresh=self.ink_thresh,
                dilate_iter=self.dilate_iter,
                max_stroke_ratio=self.max_stroke_ratio,
                textured=_route_textured(gray_np, crop_rgb, px0, py0, px1, py1,
                                         ink_thresh=self.ink_thresh, dilate_iter=self.dilate_iter,
                                         max_stroke_ratio=self.max_stroke_ratio)
            )
            stroke_mask = mask_res[0]
            bg_val = mask_res[1]
            is_textured = mask_res[2] if len(mask_res) > 2 else (bg_val < 170)

            # Smart Routing:
            # - Clean/white bubble: Telea (<15ms, perfectly sharp, zero downsample blur)
            # - Textured/screentone/dark scene: LaMa neural inpainting
            glyph_px = _estimate_glyph_px(seg_full, px0, py0, px1, py1)
            in_bubble = BUBBLE_GUARD and _closed_bubble(gray_np, seg_full, px0, py0, px1, py1, glyph_px)
            if in_bubble:
                # text in a closed balloon: erase the glyphs only (Telea), keep the balloon
                outlined = None
                if is_textured:
                    is_textured = False
                    stroke_mask = _create_stroke_mask(crop_rgb, ink_thresh=self.ink_thresh, dilate_iter=self.dilate_iter,
                                                      max_stroke_ratio=self.max_stroke_ratio, textured=False)[0]
                _rstat("bubble_kept", 0.0)
            else:
                outlined = _outlined_text_mask(gray_np, seg_full, px0, py0, px1, py1, glyph_px)
            if outlined is not None:
                is_textured = True   # rim-aware ring says artwork -> LaMa, never Telea
            target = lama_mask_np if is_textured else telea_mask_np
            if outlined is not None:
                _merge_into(target, *outlined)
            bm = _block_seg_mask(seg_full, px0, py0, px1, py1, seg_pad) if seg_full is not None else None
            if bm is not None:
                # Detector text mask: whole glyphs incl. anti-aliased edges + furigana (B15).
                # Only keep stroke pixels near detected text: a box that overlaps artwork
                # otherwise erases the art's dark lines too (white patch over patterns).
                stroke_mask = _gate_by_seg(stroke_mask, seg_full, px0, py0, px1, py1)
                _merge_into(target, *bm)
            _merge_into(target, px0, py0, px1, py1, stroke_mask)
            if is_textured:
                has_lama_masks = True
            else:
                has_telea_masks = True

            dx0, dy0, dx1, dy1 = _text_draw_box(seg_full, px0, py0, px1, py1)
            style = {"glyph_px": glyph_px, "clean_bg": not is_textured, "scale": scale,
                     "orient": _source_orientation(seg_full, px0, py0, px1, py1),
                     "ink": _sample_text_ink(crop_rgb, target[py0:py1, px0:px1])}
            blocks_to_render.append((dx0, dy0, dx1, dy1, translated, block, style))

        if has_lama_masks:
            lama_mask_np = _solidify_holes(_peel_bright_border(gray_np, lama_mask_np))
        return {
            "blocks": blocks_to_render,
            "telea_mask": telea_mask_np if has_telea_masks else None,
            "lama_mask": lama_mask_np if has_lama_masks else None,
        }

    def _layout_translations(self, healed, blocks_to_render):
        """Plan font size + position for every block of a page (BUG.md B21):
        1. clean bubbles: grow the draw box over the white bubble interior (Chinese is written
           horizontally and usually needs more room than the Japanese column box);
        2. cap every size by the original glyph size and by the page's typical size, so a
           block with an unknown glyph size cannot come out huge;
        3. shrink blocks whose text would overlap text already placed on the page."""
        gray = np.array(healed.convert("L"))
        H, W = gray.shape[:2]
        boxes = [tuple(int(v) for v in it[:4]) for it in blocks_to_render]
        sizes = [int((it[6] if len(it) > 6 else {}).get("glyph_px") or 0) for it in blocks_to_render]
        known = [g for g in sizes if g > 0]
        page_glyph = int(np.median(known)) if known else 0
        plans, placed = [], []
        # Boxes the user drew / moved / re-typed in the box editor are always drawn (B38)
        orients = [(it[6] if len(it) > 6 else {}).get("orient") for it in blocks_to_render]
        n_v, n_h = orients.count("vertical"), orients.count("horizontal")
        page_prior = "vertical" if n_v > n_h else "horizontal" if n_h > n_v else None   # for boxes the mask can't tell
        dup = {i for i in _nested_duplicates(boxes) if not blocks_to_render[i][5].get("user_edited")}
        for idx, item in enumerate(blocks_to_render):
            if idx in dup:
                _rstat("typeset_skipped_nested", 0.0)
                continue  # same text read twice (small box inside a bigger one): draw once (B22)
            px0, py0, px1, py1, translated, block = item[:6]
            style = item[6] if len(item) > 6 else {}
            others = [bx for j, bx in enumerate(boxes) if j != idx and j not in dup]
            resolved = self._resolve_direction(block, (px0, py0, px1, py1), orients[idx], page_prior)
            vertical, rtl = resolved != "horizontal", resolved == "vertical_rtl"
            fp = self._font_for(block)
            fit = _best_font_vertical if vertical else _best_font
            if style.get("bubble"):      # bubble known from an earlier render (font-size preview)
                cands = [tuple(int(v) for v in style["bubble"])]
            else:
                cands = _bubble_rects(gray, (px0, py0, px1, py1), others) if style.get("clean_bg") else None
            scale = style.get("scale") or 0
            forced_pt = float(block.get("font_size_pt") or 0)       # size chosen by the user in the box editor
            forced_px = int(round(forced_pt * scale)) if forced_pt > 0 and scale else 0
            bubble = None
            if cands:
                # Speech bubble found: typeset in the bubble interior and let the font grow as
                # large as fits (B25). No bubble (text on artwork): unchanged.
                best_fs = -1
                for c in cands:
                    _f, _l, fs_c = fit(translated, c[2] - c[0], c[3] - c[1], font_scale=self.font_scale,
                                       max_size=BUBBLE_MAX_FONT_PX, min_size=MIN_FONT_PX, font_path=fp)
                    if fs_c > best_fs:
                        best_fs, bubble = fs_c, c
                px0, py0, px1, py1 = bubble
                _rstat("typeset_bubble", 0.0)
            bw, bh = max(px1 - px0, 1), max(py1 - py0, 1)
            glyph_px = sizes[idx]
            cap = int(glyph_px * GLYPH_SIZE_FACTOR) if glyph_px else 0
            if bubble is not None:
                cap = BUBBLE_MAX_FONT_PX
            elif page_glyph:
                # One page is lettered at one size: keep each block within 0.8x..1.6x of the
                # page's typical size (a bad per-block estimate made text tiny or huge).
                page_cap = int(page_glyph * PAGE_GLYPH_CAP)
                page_floor = int(page_glyph * PAGE_GLYPH_FLOOR)
                cap = min(max(cap, page_floor), page_cap) if cap else page_cap
            for _attempt in range(TYPESET_MAX_TRIES):
                if forced_px:
                    font, lines, fs = fit(translated, bw, bh, font_scale=1.0, max_size=forced_px, min_size=forced_px,
                                          font_path=fp)
                else:
                    font, lines, fs = fit(translated, bw, bh, font_scale=self.font_scale,
                                          max_size=cap, min_size=MIN_FONT_PX, font_path=fp)
                if rtl:
                    lines = lines[::-1]   # first column at the right, like the original manga
                if vertical:   # columns left -> right, characters top -> bottom
                    colw, pitch = fs * V_COL, fs * V_PITCH
                    total_w, total_h = len(lines) * colw, max(len(c) for c in lines) * pitch
                    widths = [colw] * len(lines)
                    left = px0 + (bw - total_w) / 2 if total_w <= bw else px0
                    top = py0 + (bh - total_h) / 2 if total_h <= bh else py0
                    rect = (left, top, left + total_w, top + total_h)
                else:
                    lh = fs * 1.25
                    total_h = len(lines) * lh
                    widths = []
                    for line in lines:
                        try:
                            widths.append(font.getbbox(line)[2] - font.getbbox(line)[0])
                        except Exception:
                            widths.append(len(line) * fs * 0.9)
                    top = py0 + (bh - total_h) / 2
                    if total_h > bh:
                        top = py0  # overflowing text grows downward, never above the bubble
                    rect = (px0 + (bw - max(widths)) / 2, top, px0 + (bw + max(widths)) / 2, top + total_h)
                clash = any(_rects_overlap(rect, r) for r in placed)
                if not clash or fs <= MIN_FONT_PX or forced_px:   # a size the user chose is never shrunk
                    break
                cap = max(MIN_FONT_PX, fs - 2)   # strictly shrinking; bounded loop (never hangs)
                _rstat("typeset_shrunk_for_overlap", 0.0)
            placed.append(rect)
            if scale:      # what the box editor shows: the size this box is drawn at (PDF points) and its inputs
                block["fs_pt"] = forced_pt if forced_px else round(fs / scale, 1)
                block["glyph_pt"] = round(sizes[idx] / scale, 2) if sizes[idx] else 0
                block["bubble_pt"] = [round(v / scale, 1) for v in bubble] if bubble is not None else None
            if vertical:
                style = dict(style, vertical=True, vleft=left)
            plans.append((px0, py0, bw, bh, translated, block, style, font, lines, fs, widths, top))
        return plans

    def _font_for(self, block) -> str:
        """Font file for a box: its own choice from the box editor, else the task's font ("" = automatic)."""
        from core.fonts import resolve_font
        return resolve_font(block.get("font")) or self.font_path

    def _resolve_direction(self, block, box=None, orient=None, prior=None) -> str:
        """
        "horizontal", "vertical" (columns left -> right) or "vertical_rtl" (columns right -> left).
        A per-box direction (box editor) wins over the task's default. "auto" follows how the ORIGINAL
        text runs: the detector's mask (`orient`), else the page's majority, else the source box's shape
        (taller than wide = vertical).
        """
        direction = block.get("direction") or self.text_direction
        if direction != "auto":
            return direction if direction in TEXT_DIRECTIONS else "horizontal"
        found = orient or prior
        if found is None and box:
            found = "vertical" if (box[3] - box[1]) >= AUTO_VERTICAL_RATIO * (box[2] - box[0]) else "horizontal"
        return "vertical" if found == "vertical" else "horizontal"

    def _is_vertical(self, block, box=None, orient=None, prior=None) -> bool:
        return self._resolve_direction(block, box, orient, prior) != "horizontal"

    def _draw_translations(self, healed, blocks_to_render):
        """Draw translated CJK text into `healed` in place (shared by page render and preview)."""
        with _DRAW_LOCK:
            plans = self._layout_translations(healed, blocks_to_render)
            draw = ImageDraw.Draw(healed)
            for (px0, py0, bw, bh, translated, block, style, font, lines, fs, widths, top) in plans:
                px1, py1 = px0 + bw, py0 + bh
                fg, st_fill, st_width = _pick_text_colors(healed, (px0, py0, px1, py1), block, style, fs)

                if style.get("vertical"):
                    _draw_vertical_text(healed, lines, font, fs, style["vleft"], top, fg, st_width, st_fill)
                    continue
                lh = fs * 1.25
                curr_y = top
                for line, lw in zip(lines, widths):
                    curr_x = px0 + (bw - lw) / 2
                    draw.text((curr_x, curr_y), line, fill=fg, font=font,
                              stroke_width=st_width, stroke_fill=st_fill)
                    curr_y += lh
        return healed

    async def render_single_page_to_temp(self, page_data, src_page, translated_text_map, temp_dir, sem):
        """
        Renders a single page using high-fidelity inpainting and CJK text layout, saving it to a temp JPEG file.
        Returns the path to the temp JPEG file.
        """
        page_num = page_data["page_num"]
        t_page = time.time()
        t = time.time()
        img, scale = self._rasterize(src_page)
        _rstat("rasterize", time.time() - t)
        t = time.time()
        prep = await asyncio.to_thread(self._build_masks, img, scale, page_data, translated_text_map)
        _rstat("masks", time.time() - t)
        temp_path = os.path.join(temp_dir, f"page_{page_num}.jpg")

        if not prep["blocks"]:
            await asyncio.to_thread(_save_jpeg, img, temp_path)
            _rstat("page_total", time.time() - t_page)
            return temp_path

        healed = img
        if prep["telea_mask"] is not None:
            t = time.time()
            healed = await asyncio.to_thread(_fast_telea_inpaint, healed, Image.fromarray(prep["telea_mask"]))
            _rstat("telea", time.time() - t)
        if prep["lama_mask"] is not None:
            # Neural LaMa inpainting only for textured / dark regions (bounded by sem)
            t = time.time()
            async with sem:
                healed = await asyncio.to_thread(_lama_inpaint, healed, Image.fromarray(prep["lama_mask"]))
            _rstat("lama_page", time.time() - t)

        def _finish():
            self._draw_translations(healed, prep["blocks"])
            _save_jpeg(healed, temp_path)

        t = time.time()
        await asyncio.to_thread(_finish)
        _rstat("draw_save", time.time() - t)
        _rstat("page_total", time.time() - t_page)
        return temp_path

    def render_preview_images(self, page_data, src_page, translated_text_map):
        """
        Renders preview images for interactive sidebar tuning:
        Returns base64 data URLs for:
        - original: high-res original page
        - mask: translucent magenta mask overlay on original page
        - result: inpainted and translated CJK text overlay
        """
        import io
        import base64

        TARGET_HEIGHT = 1600.0
        SCALE = min(2.0, TARGET_HEIGHT / max(1.0, float(src_page.rect.height)))

        # 1. Render page to image
        mat = fitz.Matrix(SCALE, SCALE)
        pix = src_page.get_pixmap(matrix=mat, alpha=False)
        orig_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img_np = np.array(orig_img)
        gray_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        seg_full = _page_text_mask(page_data, orig_img.width, orig_img.height)
        seg_pad = max(12, int(0.02 * orig_img.height))

        # 2. Build precision mask
        mask_np = np.zeros((orig_img.height, orig_img.width), dtype=np.uint8)
        blocks_to_render = []
        page_num = page_data.get("page_num", 1)

        for block in page_data.get("blocks", []):
            block_id = block["id"]
            translated = translated_text_map.get((page_num, block_id), "").strip()
            # If no translation in map yet, use block's translated text or original text as preview placeholder
            if not translated:
                translated = block.get("translated_text", "").strip() or block.get("text", "").strip()
            if not translated:
                continue

            bx0, by0, bx1, by1 = block["bbox"]
            px0 = max(0, min(orig_img.width - 1, int(bx0 * SCALE)))
            py0 = max(0, min(orig_img.height - 1, int(by0 * SCALE)))
            px1 = max(0, min(orig_img.width, int(bx1 * SCALE)))
            py1 = max(0, min(orig_img.height, int(by1 * SCALE)))

            if px1 <= px0 or py1 <= py0:
                continue

            crop_rgb = img_np[py0:py1, px0:px1]
            mask_res = _create_stroke_mask(
                crop_rgb,
                ink_thresh=self.ink_thresh,
                dilate_iter=self.dilate_iter,
                max_stroke_ratio=self.max_stroke_ratio,
                textured=_route_textured(gray_np, crop_rgb, px0, py0, px1, py1,
                                         ink_thresh=self.ink_thresh, dilate_iter=self.dilate_iter,
                                         max_stroke_ratio=self.max_stroke_ratio)
            )
            stroke_mask = mask_res[0]
            bg_val = mask_res[1]
            is_textured = mask_res[2] if len(mask_res) > 2 else (bg_val < 170)
            glyph_px = _estimate_glyph_px(seg_full, px0, py0, px1, py1)
            outlined = _outlined_text_mask(gray_np, seg_full, px0, py0, px1, py1, glyph_px)
            if outlined is not None:
                is_textured = True
                _merge_into(mask_np, *outlined)

            bm = _block_seg_mask(seg_full, px0, py0, px1, py1, seg_pad) if seg_full is not None else None
            if bm is not None:
                stroke_mask = _gate_by_seg(stroke_mask, seg_full, px0, py0, px1, py1)
                _merge_into(mask_np, *bm)
            mask_np[py0:py1, px0:px1] = np.maximum(mask_np[py0:py1, px0:px1], stroke_mask)
            dx0, dy0, dx1, dy1 = _text_draw_box(seg_full, px0, py0, px1, py1)
            style = {"glyph_px": glyph_px, "clean_bg": not is_textured, "scale": SCALE,
                     "orient": _source_orientation(seg_full, px0, py0, px1, py1),
                     "ink": _sample_text_ink(crop_rgb, mask_np[py0:py1, px0:px1])}
            blocks_to_render.append((dx0, dy0, dx1, dy1, translated, block, style))

        # 3. Create Mask Overlay visualization (Hot magenta / crimson highlight on original image)
        mask_vis = img_np.copy()
        mask_bool = mask_np > 0
        if np.any(mask_bool):
            # Blend original with translucent vivid crimson (RGB 255, 30, 90)
            overlay_color = np.array([255, 30, 90], dtype=np.float32)
            mask_vis[mask_bool] = (0.35 * mask_vis[mask_bool].astype(np.float32) + 0.65 * overlay_color).astype(np.uint8)
        mask_img = Image.fromarray(mask_vis)

        # 4. Inpaint with Smart Hybrid Inpainting
        if np.any(mask_bool):
            healed = _lama_inpaint(orig_img, Image.fromarray(mask_np))
        else:
            healed = Image.fromarray(img_np)

        # 5. Draw CJK text
        self._draw_translations(healed, blocks_to_render)

        def img_to_b64(pil_im, quality=80):
            buf = io.BytesIO()
            pil_im.save(buf, format="JPEG", quality=quality, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "original": img_to_b64(orig_img, 75),
            "mask": img_to_b64(mask_img, 80),
            "result": img_to_b64(healed, 85),
            "blocks_count": len(blocks_to_render)
        }

    async def render_translated_pdf(self, layout_data, translated_text_map, progress_callback=None):
        """
        Renders PDF pages concurrently to a temp folder and assembles them in order.
        """
        import asyncio
        import tempfile
        import shutil

        src_doc = fitz.open(self.original_pdf_path)
        total_pages = len(layout_data)
        
        # Create a temp directory for page JPEGs
        temp_dir = tempfile.mkdtemp(prefix="pdf_render_")
        
        sem = asyncio.Semaphore(1)
        progress_count = 0
        progress_lock = asyncio.Lock()
        
        async def process_single_page(page_data):
            nonlocal progress_count
            page_num = page_data["page_num"]
            src_page = src_doc[page_num - 1]
            
            temp_path = await self.render_single_page_to_temp(
                page_data=page_data,
                src_page=src_page,
                translated_text_map=translated_text_map,
                temp_dir=temp_dir,
                sem=sem
            )
            
            async with progress_lock:
                progress_count += 1
                if progress_callback:
                    progress_callback(progress_count, total_pages)
            
            return page_num, temp_path

        # Run all pages concurrently
        tasks = [process_single_page(pd) for pd in layout_data]
        results = await asyncio.gather(*tasks)
        temp_paths = dict(results)

        # Assemble the final PDF in order
        out_doc = fitz.open()
        for page_num in range(1, total_pages + 1):
            src_page = src_doc[page_num - 1]
            out_page = out_doc.new_page(
                width=src_page.rect.width,
                height=src_page.rect.height
            )
            if page_num in temp_paths and os.path.exists(temp_paths[page_num]):
                out_page.insert_image(out_page.rect, filename=temp_paths[page_num])

        src_doc.close()
        out_doc.save(self.output_pdf_path, garbage=4, deflate=True)
        out_doc.close()
        
        # Clean up temp files
        shutil.rmtree(temp_dir, ignore_errors=True)
        
        print(f"[✓] LaMa Render Complete: {self.output_pdf_path}")
        return self.output_pdf_path


def _embed_image_on_page(page: fitz.Page, img: Image.Image):
    """Insert a PIL image to fill an entire fitz page using JPEG to save space and time."""
    import io
    buf = io.BytesIO()
    # Convert to RGB if it has an alpha channel, JPEG doesn't support RGBA
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    buf.seek(0)
    img.save(buf, format="JPEG", quality=80, optimize=True)
    buf.seek(0)
    page.insert_image(page.rect, stream=buf.read())
