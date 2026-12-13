"""Run a model on the idle integrated GPU instead of the CPU, without betting the job on it.

The MangaOCR encoder is most of the OCR time, and OCR is most of the extraction time on pages
with much text. On the CPU it shares the cores with LaMa, rendering and the LLM's feeder thread
(measured 2026-12-13: 112 ms per text box alone, 196 ms inside a job). The integrated GPU of a
laptop is idle meanwhile.

How it is kept safe (none of this could be tried on DirectML while it was written):
  * the adapter session lives in a child process (core.adapter_worker): a driver crash ends the
    child, not the web app;
  * every request has a time limit; a worker that stops answering is killed;
  * "shadow" phase first: the CPU result is used, the adapter runs the same crops beside it and
    both results and both times are compared. Only when the output matches and the adapter is
    clearly faster under the real load does the encoder move over;
  * any later failure puts the encoder back on the CPU session for the rest of the run.
OCR_ENCODER_DEVICE: auto (default: only with a second, non-NVIDIA adapter) | cpu | igpu | dml:<n>.
"""
import logging
import os
import subprocess
import sys
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)
_HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_SCRIPT = os.path.join(_HERE, "adapter_worker.py")
WORKER_LOG = os.path.normpath(os.path.join(_HERE, "..", "data", "adapter_worker.log"))
START_TIMEOUT_S = 45.0
LOAD_TIMEOUT_S = 180.0          # two model copies are loaded, compiled and timed
RUN_TIMEOUT_S = 20.0


class AdapterWorker:
    """The child process and its pipe. One request at a time; a request that gets no answer in
    time kills the child."""

    def __init__(self, start_timeout: float = START_TIMEOUT_S, extra_env=None):
        from multiprocessing.connection import Listener
        key = os.urandom(16)
        self.lock = threading.Lock()
        self.conn = None
        self.listener = Listener(authkey=key)                 # named pipe on Windows, unix socket elsewhere
        env = dict(os.environ, ADAPTER_WORKER_ADDRESS=str(self.listener.address), ADAPTER_WORKER_KEY=key.hex(),
                   PYTHONIOENCODING="utf-8")
        env.update(extra_env or {})
        try:
            os.makedirs(os.path.dirname(WORKER_LOG), exist_ok=True)
            mode = "wb" if os.path.isfile(WORKER_LOG) and os.path.getsize(WORKER_LOG) > 1_000_000 else "ab"
            log = open(WORKER_LOG, mode)
        except OSError:
            log = subprocess.DEVNULL
        self.proc = None
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-X", "faulthandler", WORKER_SCRIPT], env=env, cwd=os.path.dirname(_HERE),
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=0x08000000 if os.name == "nt" else 0)          # CREATE_NO_WINDOW
        except Exception:
            self._kill()
            raise
        finally:
            if log is not subprocess.DEVNULL:
                log.close()
        box = {}

        def accept():
            try:
                box["conn"] = self.listener.accept()
            except Exception as e:
                box["error"] = e
        waiter = threading.Thread(target=accept, daemon=True)
        waiter.start()
        waiter.join(start_timeout)
        if "conn" not in box:
            self._kill()
            raise RuntimeError(f"adapter worker did not connect ({box.get('error') or 'timeout'})")
        self.conn = box["conn"]

    def alive(self) -> bool:
        return self.conn is not None and self.proc is not None and self.proc.poll() is None

    def request(self, msg, timeout: float = RUN_TIMEOUT_S):
        """Send one request and return its answer (a tuple). Raises when the worker reports an
        error (it stays up), stops answering or has died (it is killed)."""
        with self.lock:
            if not self.alive():
                raise RuntimeError("adapter worker is not running")
            box = {}

            def io():
                try:
                    self.conn.send(msg)
                    box["reply"] = self.conn.recv()
                except Exception as e:
                    box["error"] = e
            worker = threading.Thread(target=io, daemon=True)
            worker.start()
            worker.join(timeout)
            if worker.is_alive():
                self._kill()
                worker.join(2)
                raise TimeoutError(f"adapter worker gave no answer in {timeout:.0f} s")
            if "error" in box:
                self._kill()
                raise RuntimeError(f"adapter worker died ({type(box['error']).__name__}: {box['error']})")
        reply = box["reply"]
        if not isinstance(reply, tuple) or not reply or reply[0] != "ok":
            raise RuntimeError(str(reply[1] if isinstance(reply, tuple) and len(reply) > 1 else reply))
        return reply[1:]

    def _kill(self):
        try:
            if self.proc is not None:
                self.proc.kill()
        except Exception:
            pass
        for closable in (self.conn, self.listener):
            try:
                if closable is not None:
                    closable.close()
            except Exception:
                pass
        self.conn = None

    def close(self):
        with self.lock:
            try:
                if self.alive():
                    self.conn.send(None)
                    self.proc.wait(5)
            except Exception:
                pass
            self._kill()


def cosine_rows(a, b):
    """Cosine similarity of each row of a with the same row of b (0 for a row with nan / inf)."""
    a = np.asarray(a, np.float64).reshape(len(a), -1)
    b = np.asarray(b, np.float64).reshape(len(b), -1)
    if a.shape != b.shape:
        return np.zeros(len(a))
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(den > 0, (a * b).sum(1) / den, 0.0)
    return np.where(np.isfinite(cos), cos, 0.0)


class EncoderOffload:
    """states: starting -> shadow -> remote, or -> off (with `reason`) from anywhere."""
    COSINE_MIN = 0.90          # int8 on the CPU against the full-precision model: 0.97+ on real crops
    SHADOW_ITEMS = 24          # crops in the comparison window
    SHADOW_CALLS = 3
    SHADOW_MAX_ITEMS = 300     # still not faster after this many crops: stay on the CPU
    FASTER = 0.90              # adapter time per crop must be below this share of the CPU time
    SLOW_FACTOR = 1.5          # in use: slower than the measured CPU time by this factor -> back to the CPU
    SLOW_CALLS = 8
    CHUNKS = (8, 4, 2, 1)

    def __init__(self, paths, device: str, name: str = "pixel_values", probe=None, worker_factory=AdapterWorker,
                 label: str = "MangaOCR encoder", start: bool = True):
        self.paths, self.device, self.name, self.label = list(paths), device, name, label
        self.key = "encoder"
        self.probe = probe
        self.worker_factory = worker_factory
        self.worker = None
        self.state, self.reason, self.info = "starting", "", {}
        self.lock = threading.Lock()                  # state changes
        self.shadow_busy = threading.Lock()
        self.shadow = {"items": 0, "calls": 0, "local_s": 0.0, "remote_s": 0.0, "cosine_min": 1.0}
        self.recent = []                              # (crops, cpu seconds, adapter seconds) of the last shadow calls
        self.used = {"items": 0, "calls": 0, "seconds": 0.0, "slow": 0}
        self.local_per_item = None
        if start:
            threading.Thread(target=self._start, daemon=True).start()

    # ── life cycle ──
    def _load(self, paths):
        worker = self.worker_factory()
        with self.lock:
            if self.state != "starting":              # closed meanwhile
                worker.close()
                return None
            self.worker = worker
        info, = worker.request(("load", self.key, paths, self.device, self.name, self.probe, self.CHUNKS),
                               timeout=LOAD_TIMEOUT_S)
        return info

    def _start(self):
        try:
            try:
                info = self._load(self.paths)
            except Exception as e:
                if len(self.paths) < 2:
                    raise
                # a faster copy (fp16) may be what broke the child: once more with the reference model only
                logger.warning(f"[Adapter] {self.label}: loading with the extra model copies failed ({e}); "
                               f"trying {os.path.basename(self.paths[0])} alone")
                with self.lock:
                    worker, self.worker = self.worker, None
                if worker is not None:
                    worker.close()
                info = self._load(self.paths[:1])
            if info is None:
                return
            with self.lock:
                if self.state == "starting":
                    self.info, self.state = info, "shadow"
            logger.info(f"[Adapter] {self.label}: {info.get('model')} loaded on {info.get('provider')} "
                        f"({1000 * info.get('seconds', 0) / max(1, info.get('items', 1)):.0f} ms per crop when idle); "
                        f"comparing with the CPU on the first crops. tried: {info.get('tried')}")
        except Exception as e:
            self._off(f"could not start ({e})")

    def _off(self, reason: str):
        with self.lock:
            if self.state == "off":
                return
            self.state, self.reason = "off", reason
            worker, self.worker = self.worker, None
        logger.warning(f"[Adapter] {self.label} stays on the CPU: {reason}")
        if worker is not None:
            threading.Thread(target=worker.close, daemon=True).start()

    def close(self):
        """Models are unloaded: end the child without a warning."""
        with self.lock:
            if self.state != "off":
                self.state, self.reason = "off", "closed"
            worker, self.worker = self.worker, None
        if worker is not None:
            threading.Thread(target=worker.close, daemon=True).start()

    def status(self) -> dict:
        s, u = self.shadow, self.used
        return {"state": self.state, "reason": self.reason, "model": self.info.get("model"), "device": self.device,
                "shadow_crops": s["items"],
                "cpu_ms_per_crop": round(1000 * s["local_s"] / s["items"], 1) if s["items"] else None,
                "adapter_ms_per_crop_shadow": round(1000 * s["remote_s"] / s["items"], 1) if s["items"] else None,
                "adapter_ms_per_crop": round(1000 * u["seconds"] / u["items"], 1) if u["items"] else None,
                "crops_on_adapter": u["items"]}

    # ── use ──
    def _remote(self, x):
        worker = self.worker
        if worker is None:
            raise RuntimeError("adapter worker is gone")
        t = time.perf_counter()
        out, _inside = worker.request(("run", self.key, self.name, x, self.CHUNKS), timeout=RUN_TIMEOUT_S + 2.0 * len(x))
        out = np.asarray(out, dtype=np.float32)
        if len(out) != len(x) or not np.isfinite(out).all():
            raise RuntimeError("adapter returned a wrong or non-finite result")
        return out, time.perf_counter() - t

    def encode(self, x, local):
        """Encoder output for the crops `x`; `local(x)` is the CPU path and always works."""
        if self.state == "remote":
            try:
                out, seconds = self._remote(x)
                self._used(len(x), seconds)
                return out
            except Exception as e:
                self._off(f"failed while in use ({e})")
        t = time.perf_counter()
        out = local(x)
        seconds = time.perf_counter() - t
        if self.state == "shadow" and self.shadow_busy.acquire(blocking=False):
            threading.Thread(target=self._shadow, args=(x, out, seconds), daemon=True).start()
        return out

    def _used(self, items: int, seconds: float):
        u = self.used
        u["items"] += items
        u["calls"] += 1
        u["seconds"] += seconds
        if self.local_per_item and seconds / max(1, items) > self.SLOW_FACTOR * self.local_per_item:
            u["slow"] += 1
            if u["slow"] >= self.SLOW_CALLS:
                self._off(f"became slow ({1000 * seconds / max(1, items):.0f} ms per crop, "
                          f"CPU was {1000 * self.local_per_item:.0f} ms)")
        else:
            u["slow"] = 0

    def _shadow(self, x, local_out, local_seconds):
        """Beside the CPU run: the same crops on the adapter, compared and timed."""
        try:
            remote_out, remote_seconds = self._remote(x)
            cos = float(cosine_rows(remote_out, local_out).min())
            s = self.shadow
            s["items"] += len(x)
            s["calls"] += 1
            s["local_s"] += local_seconds
            s["remote_s"] += remote_seconds
            s["cosine_min"] = min(s["cosine_min"], cos)
            if cos < self.COSINE_MIN:
                return self._off(f"its output differs from the CPU output (cosine {cos:.3f})")
            # The decision looks at the latest crops only: the first pages of a job are extracted
            # while nothing else uses the CPU yet, later ones next to LaMa and rendering.
            self.recent.append((len(x), local_seconds, remote_seconds))
            while len(self.recent) > self.SHADOW_CALLS and sum(r[0] for r in self.recent[1:]) >= self.SHADOW_ITEMS:
                self.recent.pop(0)
            items = sum(r[0] for r in self.recent)
            if items >= self.SHADOW_ITEMS and len(self.recent) >= self.SHADOW_CALLS:
                local_ms = 1000 * sum(r[1] for r in self.recent) / items
                remote_ms = 1000 * sum(r[2] for r in self.recent) / items
                if remote_ms <= self.FASTER * local_ms:
                    with self.lock:
                        if self.state == "shadow":
                            self.local_per_item = local_ms / 1000
                            self.state = "remote"
                    logger.info(f"[Adapter] {self.label} moves to the adapter: {remote_ms:.0f} ms per crop there, "
                                f"{local_ms:.0f} ms on the CPU ({s['items']} crops compared, cosine >= {s['cosine_min']:.3f})")
                elif s["items"] >= self.SHADOW_MAX_ITEMS:
                    self._off(f"not faster here ({remote_ms:.0f} ms per crop on the adapter, {local_ms:.0f} ms on the CPU, "
                              f"{s['items']} crops compared)")
        except Exception as e:
            self._off(f"failed in the comparison ({e})")
        finally:
            self.shadow_busy.release()


def encoder_device() -> str:
    """Device for the MangaOCR encoder from OCR_ENCODER_DEVICE, "" = stay on the CPU."""
    want = os.getenv("OCR_ENCODER_DEVICE", "auto").strip().lower()
    if want in ("", "cpu", "0", "off"):
        return ""
    try:
        import onnxruntime as ort
        if "DmlExecutionProvider" not in ort.get_available_providers():
            return ""
    except Exception:
        return ""
    if want.startswith("dml:") and want[4:].isdigit():
        return want
    from core.hardware import integrated_gpu
    return "igpu" if want in ("auto", "igpu") and integrated_gpu() else ""


def manga_encoder(model_dir: str):
    """EncoderOffload for the MangaOCR encoder in `model_dir`, or None when it is not wanted."""
    device = encoder_device()
    reference = os.path.join(model_dir, "encoder_model.onnx")
    if not device or not os.path.isfile(reference):
        return None
    half = os.path.join(model_dir, "encoder_model_fp16.onnx")          # optimize_models.py; must match the reference
    paths = [reference] + ([half] if os.path.isfile(half) else [])
    probe = np.random.default_rng(0).standard_normal((4, 3, 224, 224)).astype(np.float32)
    return EncoderOffload(paths, device, probe=probe)
