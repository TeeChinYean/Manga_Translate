"""Speed changes of 2026-12-10: stream rendering with CPU LaMa, CPU sharing, download cleanup."""
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import helpers  # noqa: F401

try:
    import main
    from core import renderer
except ImportError:
    main = None


@unittest.skipIf(main is None, "needs the app dependencies (uv sync)")
class ModeTests(unittest.TestCase):
    def test_auto_streams_with_cpu_lama(self):
        self.assertEqual(main.resolve_pipeline_mode("auto", 25, lama_gpu=False), "stream")
        self.assertEqual(main.resolve_pipeline_mode("stream", 25, lama_gpu=False), "stream")

    def test_gpu_lama_keeps_user_rule(self):
        self.assertEqual(main.resolve_pipeline_mode("auto", 25, lama_gpu=True), "overlap")

    def test_explicit_modes_kept(self):
        for m in ("serial", "overlap", "overlap_render"):
            self.assertEqual(main.resolve_pipeline_mode(m, 25, lama_gpu=False), m)


@unittest.skipIf(main is None, "needs the app dependencies (uv sync)")
class LamaShareTests(unittest.TestCase):
    def _max_parallel(self, extracting):
        renderer.set_extracting(extracting)
        cur = peak = 0
        lock = threading.Lock()

        def job():
            nonlocal cur, peak
            with renderer._lama_slot():
                with lock:
                    cur += 1
                    peak = max(peak, cur)
                time.sleep(0.05)
                with lock:
                    cur -= 1
        ts = [threading.Thread(target=job) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        renderer.set_extracting(False)
        return peak

    def test_fewer_lama_runs_while_extracting(self):
        self.assertEqual(self._max_parallel(False), renderer.LAMA_PARALLEL)
        self.assertEqual(self._max_parallel(True), renderer.LAMA_PARALLEL_WHILE_EXTRACTING)


@unittest.skipIf(main is None, "needs the app dependencies (uv sync)")
class DownloadCleanupTests(unittest.TestCase):
    def test_retry_when_file_in_use(self):
        path = os.path.join(tempfile.mkdtemp(), "out.pdf")
        open(path, "w").close()
        real = os.unlink
        calls = {"n": 0}

        def busy_once(p):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError(32, "The process cannot access the file")
            real(p)
        with mock.patch.object(main, "REMOVE_RETRY_S", 0.05), mock.patch.object(main.os, "unlink", busy_once):
            main._remove_quietly(path)
            main._remove_quietly(path)          # second request while pending: ignored
            time.sleep(0.4)
        self.assertFalse(os.path.exists(path))
        self.assertEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
