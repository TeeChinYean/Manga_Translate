"""Child process that runs ONNX models on a DirectML adapter (a laptop's idle integrated GPU).

Why a child process: DirectML is not equally stable on every driver. On 2026-12-13 a benchmark
process died without any error message while the OCR encoder ran on the adapter. Here such a
crash ends only this process: core.offload sees the closed pipe and the web app carries on with
its own CPU session.

Started by core.offload.AdapterWorker. Messages over a multiprocessing.connection pipe:
  ("load", key, [model paths], device, input name, probe array, batch sizes)
        every path is loaded and timed with the probe; the fastest one whose output matches the
        first path (the reference) is kept and run once per batch size, so that no shape is
        compiled in the middle of a job             -> ("ok", {"model", "seconds", "provider", ...})
  ("run", key, input name, array, chunk sizes)      -> ("ok", first output, seconds)
  ("unload", key)                                   -> ("ok", None)
  ("ping",)                                         -> ("ok", pid)
  None                                              -> exit
An error inside a request answers ("err", text) and the process keeps running.
device: "igpu" (DirectML's low-power adapter) | "dml:<index>" | "cpu" (tests).
"""
import os
import sys
import time

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

import numpy as np  # noqa: E402

SAME_OUTPUT_COSINE = 0.999      # a faster copy (fp16) must give the reference output
PROBE_RUNS = 3


def provider(device: str):
    device = (device or "").strip().lower()
    if device == "cpu":
        return "CPUExecutionProvider"
    if device.startswith("dml:") and device[4:].isdigit():
        return ("DmlExecutionProvider", {"device_id": int(device[4:])})
    if device == "igpu":
        return ("DmlExecutionProvider", {"performance_preference": "minimum_power", "device_filter": "gpu"})
    raise ValueError(f"unknown device {device!r}")


def open_session(path: str, device: str):
    import onnxruntime as ort
    entry = provider(device)
    opts = ort.SessionOptions()
    if entry == "CPUExecutionProvider":
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(path, opts, providers=[entry])
    else:
        opts.enable_mem_pattern = False                       # DirectML needs both
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess = ort.InferenceSession(path, opts, providers=[entry, "CPUExecutionProvider"])
        if sess.get_providers()[:1] != ["DmlExecutionProvider"]:
            raise RuntimeError(f"DirectML not used ({sess.get_providers()})")
    return sess


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / den if den else 0.0


def run_chunks(sess, name: str, array, sizes):
    """Run `array` in chunks whose sizes come from `sizes` (largest first), so the adapter only
    ever sees a few batch shapes (each new shape is compiled once)."""
    sizes = sorted({int(s) for s in sizes if int(s) > 0} | {1}, reverse=True)
    out, i, n = [], 0, len(array)
    while i < n:
        size = next(s for s in sizes if s <= n - i)
        out.append(sess.run(None, {name: array[i:i + size]})[0])
        i += size
    return np.concatenate(out) if len(out) > 1 else out[0]


def load(sessions, key, paths, device, name, probe, sizes=()):
    from core.hardware import nvidia_lists_process
    listed_before = nvidia_lists_process()
    tried, best, reference = {}, None, None
    for path in paths:
        label = os.path.basename(path)
        try:
            sess = open_session(path, device)
            t = time.perf_counter()
            out = sess.run(None, {name: probe})[0]            # first run: the adapter compiles the graph
            first = time.perf_counter() - t
            times = []
            for _ in range(PROBE_RUNS):
                t = time.perf_counter()
                out = sess.run(None, {name: probe})[0]
                times.append(time.perf_counter() - t)
            seconds = sorted(times)[len(times) // 2]
            if reference is None:
                reference = out
            same = cosine(out, reference)
            tried[label] = {"seconds": round(seconds, 4), "first": round(first, 3), "cosine": round(same, 5)}
            if same >= SAME_OUTPUT_COSINE and (best is None or seconds < best[2]):
                best = (label, sess, seconds)
        except Exception as e:
            tried[label] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    if best is None:
        raise RuntimeError(f"no model could be used: {tried}")
    if entry_is_dml(device) and listed_before is False and nvidia_lists_process():
        raise RuntimeError("the session runs on the main GPU (nvidia-smi lists this process)")
    for size in sorted({int(s) for s in sizes if int(s) > 0} - {len(probe)}):
        best[1].run(None, {name: np.zeros((size,) + probe.shape[1:], dtype=probe.dtype)})
    sessions[key] = best[1]
    return {"model": best[0], "seconds": round(best[2], 4), "items": int(len(probe)), "tried": tried,
            "provider": best[1].get_providers()[0], "pid": os.getpid()}


def entry_is_dml(device: str) -> bool:
    return provider(device) != "CPUExecutionProvider"


def handle(sessions, msg):
    kind = msg[0]
    if kind == "ping":
        return os.getpid()
    if kind == "load":
        _, key, paths, device, name, probe, sizes = msg
        sessions.pop(key, None)
        return load(sessions, key, list(paths), device, name, np.asarray(probe), sizes)
    if kind == "run":
        _, key, name, array, sizes = msg
        t = time.perf_counter()
        out = run_chunks(sessions[key], name, np.asarray(array), sizes)
        return out, time.perf_counter() - t
    if kind == "unload":
        sessions.pop(msg[1], None)
        return None
    if kind == "sleep" and os.getenv("ADAPTER_WORKER_TEST") == "1":      # tests: a worker that stops answering
        time.sleep(float(msg[1]))
        return None
    raise ValueError(f"unknown request {kind!r}")


def main() -> int:
    from multiprocessing.connection import Client
    conn = Client(os.environ["ADAPTER_WORKER_ADDRESS"], authkey=bytes.fromhex(os.environ["ADAPTER_WORKER_KEY"]))
    sessions = {}
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break                                              # the web app is gone
        if msg is None:
            break
        try:
            reply = handle(sessions, msg)
            reply = ("ok",) + (reply if isinstance(reply, tuple) else (reply,))
        except Exception as e:
            reply = ("err", f"{type(e).__name__}: {str(e)[:400]}")
        try:
            conn.send(reply)
        except (EOFError, OSError):
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
