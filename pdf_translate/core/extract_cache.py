"""Extraction results kept between runs: boxes, OCR text and the text mask of every page.

Detection + OCR are most of the work on a first run (2026-12-13, 100 pages with much text:
about 217 s of 235 s). They give the same result again as long as the PDF, the models, the
settings and the extraction code are the same, so a second run of the same volume (after a
glossary edit, a different page range, a cancelled job) reads them from here instead.

One file per PDF and settings:  data/extract_cache/<pdf md5>.<settings>.jsonl
  one JSON line per page, appended when the page is done; a half-written last line is ignored.
  One file per volume, not one per page: the project often lives in a synced folder (OneDrive).
EXTRACT_CACHE=0 switches it off. EXTRACT_CACHE_MAX_MB (default 400) bounds the folder: the files
that were not used for the longest time go first.
"""
import base64
import hashlib
import json
import logging
import os
import threading

logger = logging.getLogger(__name__)
VERSION = 1
CACHE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "extract_cache"))
_OPEN = {}                      # file path -> PageCache
_OPEN_LOCK = threading.Lock()
_DIGESTS = {}                   # (path, size, mtime) -> md5 of the file


def enabled() -> bool:
    return os.getenv("EXTRACT_CACHE", "1").strip().lower() not in ("0", "off", "false", "no")


def max_bytes() -> int:
    try:
        return max(0, int(float(os.getenv("EXTRACT_CACHE_MAX_MB", "400")) * 1024 * 1024))
    except ValueError:
        return 400 * 1024 * 1024


def file_digest(path: str) -> str:
    """md5 of the file content (uploads get a new name every time; the content is what counts)."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _DIGESTS:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _DIGESTS[key] = h.hexdigest()
    return _DIGESTS[key]


def signature(settings: dict) -> str:
    """Short hash of everything besides the PDF that decides the result."""
    return hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _encode(value):
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(v) for v in value]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):                       # numpy scalar
        return value.item()
    raise TypeError(f"cannot keep a {type(value).__name__} in the extraction cache")


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        if len(value) == 1 and "__tuple__" in value:
            return tuple(_decode(v) for v in value["__tuple__"])
        if len(value) == 1 and "__bytes__" in value:
            return base64.b64decode(value["__bytes__"])
        return {k: _decode(v) for k, v in value.items()}
    return value


class PageCache:
    """The pages of one PDF + settings. get() returns a fresh copy every time."""

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.lines = {}             # page number -> JSON text of the result
        self.hits = 0
        self.cut_off = False        # the file ends in the middle of a line (the app was closed while writing)
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    self.cut_off = not line.endswith("\n")
                    try:
                        page, text = line.split("\t", 1)
                        if not self.cut_off:
                            self.lines[int(page)] = text      # a later line for the same page replaces an earlier one
                    except ValueError:
                        continue
            os.utime(path, None)                         # used now: last to be pruned
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning(f"[ExtractCache] cannot read {os.path.basename(path)}: {e}")

    def get(self, page: int):
        with self.lock:
            text = self.lines.get(int(page))
        if text is None:
            return None
        try:
            result = _decode(json.loads(text))
            if not isinstance(result, dict) or result.get("page_num") != int(page):
                raise ValueError("not the page that was asked for")
        except Exception as e:
            logger.warning(f"[ExtractCache] page {page} unreadable ({e}); it is extracted again")
            with self.lock:
                self.lines.pop(int(page), None)
            return None
        with self.lock:
            self.hits += 1
        return result

    def put(self, page: int, result: dict) -> bool:
        try:
            text = json.dumps(_encode(result), ensure_ascii=False, separators=(",", ":")) + "\n"
            with self.lock:
                if int(page) in self.lines:
                    return True
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(("\n" if self.cut_off else "") + f"{int(page)}\t{text}")
                self.cut_off = False
                self.lines[int(page)] = text
            return True
        except Exception as e:
            logger.warning(f"[ExtractCache] page {page} not kept ({e})")
            return False


def open_cache(pdf_path: str, settings: dict, cache_dir: str = None):
    """PageCache for this PDF and settings, or None when the cache is off / unusable."""
    if not enabled():
        return None
    try:
        cache_dir = cache_dir or CACHE_DIR
        path = os.path.join(cache_dir, f"{file_digest(pdf_path)}.{signature(settings)}.jsonl")
        with _OPEN_LOCK:
            if path not in _OPEN:
                for gone in _prune_files(cache_dir, keep=path, limit=max_bytes()):
                    _OPEN.pop(gone, None)
                if len(_OPEN) >= 4:                      # a few volumes at most stay in memory
                    _OPEN.pop(next(iter(_OPEN)))
                _OPEN[path] = PageCache(path)
            return _OPEN[path]
    except Exception as e:
        logger.warning(f"[ExtractCache] off for this job ({e})")
        return None


def _prune_files(cache_dir: str, keep: str, limit: int) -> list:
    try:
        files = []
        for entry in os.scandir(cache_dir):
            if entry.is_file() and entry.name.endswith(".jsonl"):
                st = entry.stat()
                files.append((st.st_mtime, st.st_size, entry.path))
    except OSError:
        return []
    total, removed = sum(f[1] for f in files), []
    for _mtime, size, path in sorted(files):
        if total <= limit:
            break
        if os.path.abspath(path) == os.path.abspath(keep):
            continue
        try:
            os.remove(path)
            total -= size
            removed.append(path)
        except OSError:
            pass
    return removed


def prune(cache_dir: str = None, keep: str = "", limit: int = None) -> int:
    """Delete the least recently used cache files until the folder fits the limit. Returns how many."""
    removed = _prune_files(cache_dir or CACHE_DIR, keep, max_bytes() if limit is None else limit)
    with _OPEN_LOCK:
        for path in removed:
            _OPEN.pop(path, None)
    return len(removed)
