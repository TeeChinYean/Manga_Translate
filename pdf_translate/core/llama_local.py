"""Start llama.cpp's llama-server directly (no Docker, no qwen_turbovec_rag).

Looks for:
  binary : env LLAMA_SERVER_BIN, else <repo>/llama/**/llama-server(.exe), else PATH
  model  : env LLAMA_MODEL_PATH, else the first *.gguf in <repo>/models/ (mmproj files skipped)
KV cache is 8-bit (q8_0) by default; env LLAMA_KV_TYPE=f16 turns it off.
Extra server flags can be added with env LLAMA_ARGS.
"""
import glob
import logging
import os
import shlex
import shutil
import subprocess

logger = logging.getLogger(__name__)

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LLAMA_PORT = 18089
EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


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
    return hits[0] if hits else None


def kv_args(kv_type: str):
    """KV cache type: q8_0 (default) halves KV VRAM vs f16; quantized V needs flash attention.
    LLAMA_KV_TYPE=f16 restores llama.cpp's default."""
    if not kv_type or kv_type.lower() == "f16":
        return []
    return ["--flash-attn", "on", "--cache-type-k", kv_type, "--cache-type-v", kv_type]


def build_cmd(binary: str, model: str, ctx: int, cpu_only: bool = False, extra: str = "",
              kv_type: str = "q8_0"):
    cmd = [binary, "-m", model,
           "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
           "-c", str(ctx),
           "-np", "1",                       # one slot: the app sends one request at a time
           "-ngl", "0" if cpu_only else "99",
           "--no-mmap"]                      # weights go to VRAM without a mapped RAM copy
    cmd += kv_args(kv_type)
    if extra:
        cmd += shlex.split(extra, posix=os.name != "nt")
    return cmd


def launch(ctx: int, log_path: str) -> bool:
    """Start llama-server in the background. Returns False when binary or model is missing."""
    binary, model = find_llama_server(), find_model()
    if not binary or not model:
        logger.warning(f"[llama.cpp] not started: llama-server={binary or 'NOT FOUND'}, "
                       f"model={model or 'NOT FOUND'} (run setup_llama.ps1)")
        return False
    cmd = build_cmd(binary, model, ctx, cpu_only=os.getenv("CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"),
                    extra=os.getenv("LLAMA_ARGS", ""), kv_type=os.getenv("LLAMA_KV_TYPE", "q8_0"))
    logger.info(f"[llama.cpp] starting: {' '.join(cmd)}  (log: {log_path})")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    flags = 0x00000200 | 0x00000008 if os.name == "nt" else 0   # new process group | detached
    try:
        with open(log_path, "ab") as log:
            subprocess.Popen(cmd, cwd=os.path.dirname(binary), stdin=subprocess.DEVNULL,
                             stdout=log, stderr=log, creationflags=flags, close_fds=True)
    except Exception as e:
        logger.warning(f"[llama.cpp] failed to start: {e}")
        return False
    return True
