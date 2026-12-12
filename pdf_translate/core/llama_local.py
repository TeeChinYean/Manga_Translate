"""Start llama.cpp's llama-server directly (no Docker).

Looks for:
  binary : env LLAMA_SERVER_BIN, else <repo>/llama/**/llama-server(.exe), else PATH
  model  : env LLAMA_MODEL_PATH, else <repo>/models/*.gguf (one with MTP layers first, mmproj skipped)
Env:
  LLAMA_KV_TYPE  q8_0 (default) 8-bit KV cache; f16 = llama.cpp default
  LLAMA_MTP      auto (default: on when the GGUF has MTP/NextN layers) | 1 | 0
  LLAMA_ARGS     extra llama-server flags
If the server dies while starting with MTP on, it is started again once without MTP.
"""
import glob
import logging
import os
import shlex
import shutil
import struct
import subprocess
import threading

logger = logging.getLogger(__name__)

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LLAMA_PORT = 18089
EXE = "llama-server.exe" if os.name == "nt" else "llama-server"
MTP_FALLBACK_WINDOW_S = 180     # an exit within this time after start counts as "failed to start"
_STOPPED_ON_PURPOSE = {"n": 0}  # bumped by note_stop(): a kill is not a failed MTP start


def note_stop():
    """Call before killing llama-server on purpose (B29 restart) so no MTP fallback is started."""
    _STOPPED_ON_PURPOSE["n"] += 1


def find_llama_server(repo_dir: str = REPO_DIR):
    env = os.getenv("LLAMA_SERVER_BIN")
    if env:
        return env if os.path.isfile(env) else None
    hits = sorted(glob.glob(os.path.join(repo_dir, "llama", "**", EXE), recursive=True))
    if hits:
        return hits[0]
    return shutil.which("llama-server")


def find_model(repo_dir: str = REPO_DIR):
    env = os.getenv("LLAMA_MODEL_PATH")
    if env:
        return env if os.path.isfile(env) else None
    hits = [p for p in sorted(glob.glob(os.path.join(repo_dir, "models", "*.gguf")))
            if "mmproj" not in os.path.basename(p).lower()]
    # a model with MTP layers first (read from the file; the name may not say "MTP")
    hits.sort(key=lambda p: gguf_nextn_layers(p) == 0)
    return hits[0] if hits else None


# ── GGUF metadata (only the key/value header is read) ─────────────────────────
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _read_value(f, vtype):
    if vtype in _SCALAR:
        fmt = _SCALAR[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:                                   # string
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")
    if vtype == 9:                                   # array: skip items, keep nothing
        itype, n = struct.unpack("<IQ", f.read(12))
        if itype in _SCALAR:
            f.seek(n * struct.calcsize(_SCALAR[itype]), 1)
        else:
            for _ in range(n):
                _read_value(f, itype)
        return None
    raise ValueError(f"unknown GGUF value type {vtype}")


def gguf_nextn_layers(path: str) -> int:
    """Number of MTP (NextN) layers in a GGUF (key '<arch>.nextn_predict_layers'); 0 if none/unreadable."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return 0
            _version, _tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                klen = struct.unpack("<Q", f.read(8))[0]
                key = f.read(klen).decode("utf-8", "replace")
                vtype = struct.unpack("<I", f.read(4))[0]
                val = _read_value(f, vtype)
                if key.endswith(".nextn_predict_layers"):
                    return int(val or 0)
    except Exception as e:
        logger.debug(f"[llama.cpp] GGUF read failed for {path}: {e}")
    return 0


def mtp_wanted(model: str) -> bool:
    mode = os.getenv("LLAMA_MTP", "auto").strip().lower()
    if mode in ("0", "off", "false", "no"):
        return False
    if mode in ("1", "on", "true", "yes"):
        return True
    return gguf_nextn_layers(model) > 0


def kv_args(kv_type: str):
    """KV cache type: q8_0 (default) halves KV VRAM vs f16; quantized V needs flash attention.
    LLAMA_KV_TYPE=f16 restores llama.cpp's default."""
    if not kv_type or kv_type.lower() == "f16":
        return []
    return ["--flash-attn", "on", "--cache-type-k", kv_type, "--cache-type-v", kv_type]


def build_cmd(binary: str, model: str, ctx: int, cpu_only: bool = False, extra: str = "",
              kv_type: str = "q8_0", mtp: bool = False):
    # long flag names only: current llama.cpp dropped some short ones (-ngl)
    cmd = [binary, "--model", model,
           "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
           "--ctx-size", str(ctx),
           "--parallel", str(llm_slots()),   # one slot per translation batch in flight
           "--n-gpu-layers", "0" if cpu_only else "99",
           "--load-mode", "none"]            # no mmap: weights go to VRAM without a mapped RAM copy
                                             # (llama.cpp b13xxx removed --no-mmap)
    cmd += kv_args(kv_type)
    if mtp:
        cmd += ["--spec-type", "draft-mtp"]  # speculative decoding with the model's own MTP head
    if extra:
        cmd += shlex.split(extra, posix=os.name != "nt")
    return cmd


def llm_slots() -> int:
    """llama-server request slots = translation batches in flight (LLAMA_SLOTS).
    Default 2 with a GPU: two batches decoded together give 1.6-1.7x the tokens per second
    (RTX 3050, 2026-12-12: 25 pages 72.2 s -> 54.9 s, +48 MB VRAM). 1 on the CPU, where two
    requests only share the same cores. The context (--ctx-size) is divided between the slots."""
    default = 1
    try:
        from core.hardware import gpu_available
        default = 2 if gpu_available() else 1          # False with CPU_ONLY=1
    except Exception:
        pass
    try:
        return max(1, min(4, int(os.getenv("LLAMA_SLOTS", "") or default)))
    except ValueError:
        return default


def _cpu_only() -> bool:
    return os.getenv("CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on")


def config_key(ctx: int) -> str:
    """Identifies the server setup; a VRAM measurement is only valid for the same key."""
    model = find_model() or ""
    return "|".join([os.path.basename(model), str(ctx), os.getenv("LLAMA_KV_TYPE", "q8_0"),
                     "mtp" if model and mtp_wanted(model) else "nomtp", "cpu" if _cpu_only() else "gpu"]
                    + ([f"slots{llm_slots()}"] if llm_slots() != 1 else []))


def _spawn(cmd, log_path):
    flags = 0x00000200 | 0x00000008 if os.name == "nt" else 0   # new process group | detached
    if os.name == "nt" and os.getenv("LLAMA_PRIORITY", "above").strip().lower() != "normal":
        # The GPU does the work, but one CPU thread has to feed it. When detector / OCR / LaMa
        # keep every core busy that thread waits its turn and the GPU idles (2026-12-10 log:
        # 28 ms per token during a job, 15 ms when idle). Above-normal priority lets it go first.
        flags |= 0x00008000                                      # ABOVE_NORMAL_PRIORITY_CLASS
    log = open(log_path, "ab")
    try:
        return subprocess.Popen(cmd, cwd=os.path.dirname(cmd[0]) or None, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, creationflags=flags, close_fds=True)
    finally:
        log.close()


def _mtp_fallback(proc, cmd_no_mtp, log_path, window_s):
    """If the MTP server exits while starting, start it again without MTP (once)."""
    stops = _STOPPED_ON_PURPOSE["n"]
    try:
        code = proc.wait(timeout=window_s)
    except subprocess.TimeoutExpired:
        return
    if _STOPPED_ON_PURPOSE["n"] != stops:
        return                              # killed by this app (restart), not a failed start
    logger.warning(f"[llama.cpp] server with MTP exited (code {code}) while starting: "
                   f"restarting without MTP (set LLAMA_MTP=0 to skip MTP)")
    try:
        _spawn(cmd_no_mtp, log_path)
    except Exception as e:
        logger.warning(f"[llama.cpp] restart without MTP failed: {e}")


def launch(ctx: int, log_path: str, fallback_window_s: float = MTP_FALLBACK_WINDOW_S) -> bool:
    """Start llama-server in the background. Returns False when binary or model is missing."""
    binary, model = find_llama_server(), find_model()
    if not binary or not model:
        logger.warning(f"[llama.cpp] not started: llama-server={binary or 'NOT FOUND'}, "
                       f"model={model or 'NOT FOUND'} (run setup_llama.ps1)")
        return False
    mtp = mtp_wanted(model)
    args = dict(cpu_only=_cpu_only(), extra=os.getenv("LLAMA_ARGS", ""),
                kv_type=os.getenv("LLAMA_KV_TYPE", "q8_0"))
    cmd = build_cmd(binary, model, ctx, mtp=mtp, **args)
    logger.info(f"[llama.cpp] starting: {' '.join(cmd)}  (log: {log_path})")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    try:
        proc = _spawn(cmd, log_path)
    except Exception as e:
        logger.warning(f"[llama.cpp] failed to start: {e}")
        return False
    if mtp:
        threading.Thread(target=_mtp_fallback, daemon=True,
                         args=(proc, build_cmd(binary, model, ctx, mtp=False, **args), log_path,
                               fallback_window_s)).start()
    return True
