#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Is there a GPU at all?  One answer for the whole app, so a machine without a GPU runs everything
on the CPU (ONNX LaMa, CPU MangaOCR / detector / RapidOCR, no GPU child processes, no VRAM probes)
instead of trying each GPU path and failing over one by one.

Checked in this order (first hit wins):
  1. CPU_ONLY=1 / true / yes     -> no GPU (manual switch, works on any machine)
  2. torch.cuda.is_available()   -> GPU (live check, cheap; also what tests fake)
  3. nvidia-smi -L               -> GPU (NVIDIA driver present; result cached)
  4. Windows: a real video adapter + onnxruntime DirectML -> GPU (AMD / Intel; result cached)
Nothing found -> CPU.
"""

import os
import re
import subprocess
import threading

_LOCK = threading.RLock()     # re-entrant: one cached probe reads another (adapter list)
_PROBED = {}          # cached results of the slow probes: {"nvidia": name|None, "windows": name|None}

_FAKE_ADAPTERS = ("microsoft basic", "remote", "virtual", "parsec", "displaylink", "citrix", "vmware",
                  "hyper-v", "indirect")


def ort_threads(opts, env_name: str, planned: int = 0):
    """Intra-op thread count of one model: the environment variable when set (> 0), else
    `planned` (its share in core.cpu_budget), else ORT decides."""
    try:
        n = int(os.getenv(env_name, "0") or 0)
    except ValueError:
        n = 0
    n = n if n > 0 else int(planned or 0)
    if n > 0:
        opts.intra_op_num_threads = n
    return opts


def ort_quiet_threads(opts):
    """Make an ONNX Runtime session's worker threads sleep, not spin, while they wait for work.
    Detector, MangaOCR and LaMa run at the same time (stream mode, parallel LaMa runs); spinning
    threads then take CPU from each other. Measured 2026-12-11 on 4 cores, LaMa next to
    detector + OCR: spinning 7.3 LaMa runs + 12.2 pages per minute, not spinning 10.7 + 18.7.
    A model running alone loses up to ~15% (LaMa 2.95 s -> 3.44 s). ORT_SPIN=1 keeps spinning."""
    if os.getenv("ORT_SPIN", "0") != "1":
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass
    return opts


def cpu_only_forced() -> bool:
    return os.getenv("CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on")


def _probe_nvidia_smi():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=3)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    m = re.search(r"GPU \d+:\s*([^(\n]+)", out.stdout or "")
    return m.group(1).strip() if m else None


def _probe_windows_adapters():
    """Names of the real (non-virtual) video adapters when onnxruntime can use DirectML, else []."""
    if os.name != "nt":
        return []
    try:
        import onnxruntime as ort
        if "DmlExecutionProvider" not in ort.get_available_providers():
            return []
        ps = "(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join '|'"
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=8)
    except Exception:
        return []
    names = [name.strip() for name in (out.stdout or "").strip().split("|")]
    return [name for name in names if name and not any(f in name.lower() for f in _FAKE_ADAPTERS)]


def _probe_windows_adapter():
    """Name of a real (non-virtual) video adapter when onnxruntime can use DirectML, else None."""
    return (_cached("adapters", _probe_windows_adapters) or [None])[0]


def nvidia_lists_process(pid: int = None):
    """True / False: nvidia-smi shows this process on the NVIDIA card; None when it cannot tell.
    A DirectML session on the card shows up here even when the card is full and the session's
    memory went to shared memory, where a free-memory reading does not move."""
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    if out.returncode != 0 or "Processes" not in (out.stdout or ""):
        return None
    table = out.stdout.split("Processes", 1)[1]
    return re.search(rf"(?<=\s){int(pid or os.getpid())}(?=\s)", table) is not None


def integrated_gpu() -> str:
    """Name of the second video adapter of a laptop (integrated graphics next to an NVIDIA
    card) when onnxruntime can reach it through DirectML, else "". The NVIDIA card is full with
    the LLM; this one is idle and takes its memory from system RAM."""
    if cpu_only_forced():
        return ""
    names = _cached("adapters", _probe_windows_adapters) or []
    others = [n for n in names if "nvidia" not in n.lower()]
    return others[0] if others and len(others) < len(names) else ""


def _cached(key, fn):
    with _LOCK:
        if key not in _PROBED:
            _PROBED[key] = fn()
        return _PROBED[key]


def _torch_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


torch_cuda_available = _torch_cuda      # PyTorch is optional: False when it is not installed


def torch_empty_cache():
    """Release cached CUDA memory when PyTorch is installed and already using CUDA (no-op otherwise)."""
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():  # never create a CUDA context (B29)
            torch.cuda.empty_cache()
    except Exception:
        pass


def gpu_info() -> dict:
    """{"gpu": bool, "source": str, "name": str}"""
    if cpu_only_forced():
        return {"gpu": False, "source": "CPU_ONLY=1", "name": ""}
    if _torch_cuda():
        return {"gpu": True, "source": "torch.cuda", "name": ""}
    name = _cached("nvidia", _probe_nvidia_smi)
    if name:
        return {"gpu": True, "source": "nvidia-smi", "name": name}
    name = _cached("windows", _probe_windows_adapter)
    if name:
        return {"gpu": True, "source": "windows+directml", "name": name}
    return {"gpu": False, "source": "no GPU detected", "name": ""}


def gpu_available() -> bool:
    return gpu_info()["gpu"]


def reset_cache() -> None:
    with _LOCK:
        _PROBED.clear()


def describe() -> str:
    i = gpu_info()
    if i["gpu"]:
        return f"GPU available ({i['source']}{': ' + i['name'] if i['name'] else ''})"
    return f"no GPU -> everything runs on the CPU ({i['source']})"
