"""core.offload: the OCR encoder on the integrated GPU, in a child process, only after it proved
itself beside the CPU. The child runs on the CPU provider here (no DirectML on the test machine)."""
import base64
import glob
import os
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

import helpers  # noqa: F401
from core import adapter_worker, offload

# y = x + x for x of shape [n, 4]
DOUBLE = base64.b64decode("CAg6PwoOCgF4CgF4EgF5IgNBZGQSAXRaFAoBeBIPCg0IARIJCgMSAW4KAggEYhQKAXkSDwoNCAESCQoDEgFuCgIIBEIECgAQDQ==")
MODEL_DIR = os.path.join(helpers.REPO, "pdf_translate", "data", "models", "manga-ocr-onnx")
CROPS = sorted(glob.glob(os.path.join(helpers.REPO, "pdf_translate", "data", "bench", "crop_*.png")))


def wait_for(condition, seconds=5.0):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class FakeWorker:
    """Stands in for the child process: answers like core.adapter_worker."""

    def __init__(self, remote=lambda x: x * 1.0, seconds=0.0, fail_load=False):
        self.remote, self.seconds, self.fail_load = remote, seconds, fail_load
        self.runs, self.closed, self.fail_run = 0, False, False

    def request(self, msg, timeout=0):
        if msg[0] == "load":
            if self.fail_load:
                raise RuntimeError("no model could be used")
            return ({"model": "encoder_model.onnx", "seconds": 0.01, "items": 4, "provider": "Fake", "tried": {}},)
        self.runs += 1
        if self.fail_run:
            raise RuntimeError("adapter worker died (EOFError)")
        time.sleep(self.seconds)
        return self.remote(msg[3]), self.seconds

    def close(self):
        self.closed = True


class DecisionTests(unittest.TestCase):
    def make(self, worker, local_seconds=0.02, **settings):
        self.worker = worker
        off = offload.EncoderOffload(["encoder_model.onnx"], "igpu", worker_factory=lambda: worker, start=False)
        for k, v in settings.items():
            setattr(off, k, v)
        self.local_calls = 0

        def local(x):
            self.local_calls += 1
            time.sleep(local_seconds)
            return x * 2.0
        self.local = local
        return off

    def feed(self, off, calls, crops=8):
        out = None
        for _ in range(calls):
            out = off.encode(np.ones((crops, 3), np.float32), self.local)
            wait_for(lambda: not off.shadow_busy.locked())
        return out

    def test_cpu_result_until_the_adapter_proved_faster_then_the_adapter(self):
        off = self.make(FakeWorker(remote=lambda x: x * 2.0 + 1e-4))
        self.assertEqual(off.state, "starting")
        self.assertTrue((off.encode(np.ones((8, 3), np.float32), self.local) == 2.0).all(), "usable before the child is up")
        off._start()
        self.assertEqual(off.state, "shadow")
        out = self.feed(off, 2)
        self.assertEqual(off.state, "shadow", "two calls are not enough")
        self.assertTrue((out == 2.0).all(), "shadow: the CPU result is the one that is used")
        self.feed(off, 1)
        self.assertEqual(off.state, "remote")
        calls = self.local_calls
        out = self.feed(off, 3)
        self.assertEqual(self.local_calls, calls, "the CPU encoder is not run any more")
        self.assertTrue(np.allclose(out, 2.0001))
        status = off.status()
        self.assertEqual((status["state"], status["crops_on_adapter"], status["shadow_crops"]), ("remote", 24, 24))

    def test_not_faster_means_cpu_after_a_generous_number_of_crops(self):
        off = self.make(FakeWorker(remote=lambda x: x * 2.0, seconds=0.03), local_seconds=0.02, SHADOW_MAX_ITEMS=48)
        off._start()
        self.feed(off, 5)
        self.assertEqual(off.state, "shadow", "not decided against it early")
        self.feed(off, 1)
        self.assertEqual(off.state, "off")
        self.assertIn("not faster", off.reason)
        self.assertTrue(wait_for(lambda: self.worker.closed), "the child is ended")

    def test_decision_follows_the_recent_crops(self):
        """First pages: idle CPU, the adapter does not win. Later the CPU is shared and it does."""
        off = self.make(FakeWorker(remote=lambda x: x * 2.0, seconds=0.03), local_seconds=0.02)
        off._start()
        self.feed(off, 4)
        self.assertEqual(off.state, "shadow")

        def slower_cpu(x):
            time.sleep(0.08)
            return x * 2.0
        self.local = slower_cpu
        self.feed(off, 4)
        self.assertEqual(off.state, "remote")

    def test_different_output_is_refused(self):
        off = self.make(FakeWorker(remote=lambda x: -x))
        off._start()
        self.feed(off, 1)
        self.assertEqual(off.state, "off")
        self.assertIn("differs", off.reason)

    def test_nan_from_the_adapter_is_refused(self):
        off = self.make(FakeWorker(remote=lambda x: x * np.nan))
        off._start()
        self.feed(off, 1)
        self.assertEqual(off.state, "off")

    def test_failure_while_in_use_falls_back_at_once(self):
        off = self.make(FakeWorker(remote=lambda x: x * 2.0))
        off._start()
        self.feed(off, 3)
        self.assertEqual(off.state, "remote")
        self.worker.fail_run = True
        out = off.encode(np.ones((8, 3), np.float32), self.local)
        self.assertTrue((out == 2.0).all(), "the same call is answered by the CPU")
        self.assertEqual(off.state, "off")
        self.assertIn("failed while in use", off.reason)
        calls = self.worker.runs
        off.encode(np.ones((8, 3), np.float32), self.local)
        self.assertEqual(self.worker.runs, calls, "not tried again")

    def test_adapter_that_became_slow_is_left(self):
        off = self.make(FakeWorker(remote=lambda x: x * 2.0), SLOW_CALLS=3)
        off._start()
        self.feed(off, 3)
        self.assertEqual(off.state, "remote")
        self.worker.seconds = 0.2
        self.feed(off, 3)
        self.assertEqual(off.state, "off")
        self.assertIn("became slow", off.reason)

    def test_comparison_does_not_hold_up_the_job(self):
        off = self.make(FakeWorker(remote=lambda x: x * 2.0, seconds=0.4), local_seconds=0.0)
        off._start()
        t = time.time()
        for _ in range(5):
            off.encode(np.ones((8, 3), np.float32), self.local)
        self.assertLess(time.time() - t, 0.3, "encode returns while the adapter is still busy")
        self.assertEqual(self.worker.runs, 1, "one comparison at a time; the others are skipped")
        wait_for(lambda: not off.shadow_busy.locked())

    def test_extra_model_copy_that_breaks_the_child_is_left_out(self):
        class BreaksOnCopies(FakeWorker):
            def request(self, msg, timeout=0):
                if msg[0] == "load" and len(msg[2]) > 1:
                    raise RuntimeError("adapter worker died (EOFError)")
                return super().request(msg, timeout)
        workers = []

        def factory():
            workers.append(BreaksOnCopies())
            return workers[-1]
        off = offload.EncoderOffload(["encoder_model.onnx", "encoder_model_fp16.onnx"], "igpu", worker_factory=factory, start=False)
        off._start()
        self.assertEqual(off.state, "shadow", off.reason)
        self.assertEqual(len(workers), 2, "a fresh child for the second try")
        self.assertTrue(workers[0].closed)

    def test_child_that_cannot_start_and_close(self):
        off = self.make(FakeWorker(fail_load=True))
        off._start()
        self.assertEqual(off.state, "off")
        self.assertIn("could not start", off.reason)
        self.assertTrue((self.feed(off, 1) == 2.0).all())

        def no_child():
            raise OSError("cannot create process")
        off = offload.EncoderOffload(["m.onnx"], "igpu", worker_factory=no_child, start=False)
        off._start()
        self.assertEqual(off.state, "off")

        off = self.make(FakeWorker())
        off._start()
        off.close()
        self.assertEqual((off.state, off.reason), ("off", "closed"))
        self.assertTrue(wait_for(lambda: self.worker.closed))


class DeviceSettingTests(unittest.TestCase):
    def device(self, value, integrated="AMD Radeon(TM) Graphics", providers=("DmlExecutionProvider", "CPUExecutionProvider")):
        env = {k: v for k, v in os.environ.items() if k != "OCR_ENCODER_DEVICE"}
        if value is not None:
            env["OCR_ENCODER_DEVICE"] = value
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("core.hardware.integrated_gpu", return_value=integrated), \
                mock.patch("onnxruntime.get_available_providers", return_value=list(providers)):
            return offload.encoder_device()

    def test_only_with_a_second_adapter_and_directml(self):
        self.assertEqual(self.device(None), "igpu")
        self.assertEqual(self.device("auto"), "igpu")
        self.assertEqual(self.device("dml:0"), "dml:0")
        self.assertEqual(self.device("cpu"), "")
        self.assertEqual(self.device("auto", integrated=""), "")
        self.assertEqual(self.device("igpu", providers=["CPUExecutionProvider"]), "")
        self.assertEqual(self.device("dml:x"), "")

    def test_no_offload_object_when_not_wanted(self):
        with mock.patch.object(offload, "encoder_device", return_value=""):
            self.assertIsNone(offload.manga_encoder(MODEL_DIR))
        with mock.patch.object(offload, "encoder_device", return_value="igpu"):
            self.assertIsNone(offload.manga_encoder(tempfile.gettempdir()), "model files missing")


class WorkerProcessTests(unittest.TestCase):
    """The real child process, on the CPU provider."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="mt_offload_")
        self.paths = []
        for name in ("a.onnx", "b.onnx"):
            self.paths.append(os.path.join(self.dir, name))
            with open(self.paths[-1], "wb") as f:
                f.write(DOUBLE)
        self.worker = offload.AdapterWorker(extra_env={"ADAPTER_WORKER_TEST": "1"})
        self.addCleanup(self.worker.close)

    def load(self):
        probe = np.ones((4, 4), np.float32)
        info, = self.worker.request(("load", "k", self.paths, "cpu", "x", probe, (8, 4, 2, 1)), timeout=60)
        return info

    def test_load_run_and_errors(self):
        pid, = self.worker.request(("ping",))
        self.assertEqual(pid, self.worker.proc.pid)
        info = self.load()
        self.assertIn(info["model"], ("a.onnx", "b.onnx"))
        self.assertEqual(info["provider"], "CPUExecutionProvider")
        self.assertEqual(set(info["tried"]), {"a.onnx", "b.onnx"})
        x = np.arange(44, dtype=np.float32).reshape(11, 4)                 # 11 = 8 + 2 + 1
        out, seconds = self.worker.request(("run", "k", "x", x, (8, 4, 2, 1)))
        self.assertTrue(np.array_equal(out, x * 2), "rows come back in their order")
        self.assertGreaterEqual(seconds, 0)
        with self.assertRaisesRegex(RuntimeError, "KeyError"):
            self.worker.request(("run", "missing", "x", x, (1,)))
        self.assertTrue(self.worker.alive(), "an error inside a request does not end the child")
        self.worker.request(("unload", "k"))
        with self.assertRaises(RuntimeError):
            self.worker.request(("run", "k", "x", x, (1,)))

    def test_broken_model_file_is_skipped_or_reported(self):
        with open(self.paths[1], "wb") as f:
            f.write(b"not a model")
        info = self.load()
        self.assertEqual(info["model"], "a.onnx")
        self.assertIn("error", info["tried"]["b.onnx"])
        with open(self.paths[0], "wb") as f:
            f.write(b"not a model")
        with self.assertRaisesRegex(RuntimeError, "no model could be used"):
            self.load()

    def test_child_that_stops_answering_is_killed(self):
        t = time.time()
        with self.assertRaises(TimeoutError):
            self.worker.request(("sleep", 30), timeout=0.5)
        self.assertLess(time.time() - t, 5)
        self.assertFalse(self.worker.alive())
        with self.assertRaisesRegex(RuntimeError, "not running"):
            self.worker.request(("ping",))

    def test_child_that_died_is_noticed(self):
        self.worker.proc.kill()
        self.worker.proc.wait(5)
        with self.assertRaises(RuntimeError):
            self.worker.request(("ping",), timeout=5)
        self.assertFalse(self.worker.alive())

    def test_close_ends_the_process(self):
        proc = self.worker.proc
        self.worker.close()
        self.assertIsNotNone(proc.poll())

    def test_encoder_offload_over_the_real_child(self):
        off = offload.EncoderOffload(self.paths, "cpu", name="x", probe=np.ones((4, 4), np.float32),
                                     worker_factory=lambda: self.worker, start=False)
        off._start()
        self.assertEqual(off.state, "shadow", off.reason)

        def local(x):
            time.sleep(0.05)
            return x * 2.0
        for _ in range(4):
            off.encode(np.ones((8, 4), np.float32), local)
            wait_for(lambda: not off.shadow_busy.locked())
        self.assertEqual(off.state, "remote", off.reason)
        x = np.arange(20, dtype=np.float32).reshape(5, 4)
        self.assertTrue(np.array_equal(off.encode(x, local), x * 2))
        self.worker.proc.kill()
        self.assertTrue(np.array_equal(off.encode(x, local), x * 2), "the dead child costs one fallback, not the job")
        self.assertEqual(off.state, "off")


class WorkerHelperTests(unittest.TestCase):
    def test_devices_and_chunks(self):
        self.assertEqual(adapter_worker.provider("cpu"), "CPUExecutionProvider")
        self.assertEqual(adapter_worker.provider("dml:1"), ("DmlExecutionProvider", {"device_id": 1}))
        self.assertEqual(adapter_worker.provider("igpu")[1]["performance_preference"], "minimum_power")
        with self.assertRaises(ValueError):
            adapter_worker.provider("gpu")
        seen = []

        class Session:
            def run(self, names, feeds):
                seen.append(len(feeds["x"]))
                return [feeds["x"] + 1]
        x = np.arange(13, dtype=np.float32).reshape(13, 1)
        self.assertTrue(np.array_equal(adapter_worker.run_chunks(Session(), "x", x, (8, 4, 2, 1)), x + 1))
        self.assertEqual(seen, [8, 4, 1])
        self.assertAlmostEqual(adapter_worker.cosine(np.ones(4), np.ones(4)), 1.0)
        self.assertEqual(adapter_worker.cosine(np.ones(4), np.array([1, np.nan, 1, 1])), 0.0)


@unittest.skipUnless(os.path.isfile(os.path.join(MODEL_DIR, "encoder_model.onnx")) and len(CROPS) >= 16,
                     "MangaOCR model or bench crops missing")
class RealEncoderTests(unittest.TestCase):
    def test_manga_ocr_with_the_encoder_in_the_child(self):
        """Full-precision encoder in the child (CPU provider), int8 decoder here: the same text as
        the all-CPU model for nearly every crop, and the child's hidden states are the model's."""
        from PIL import Image
        from core.manga_ocr_onnx import MangaOcrOnnx
        crops = [Image.open(p).convert("RGB") for p in CROPS[:16]]
        with mock.patch.object(offload, "manga_encoder", return_value=None):
            plain = MangaOcrOnnx()
        expected = plain.batch(crops)

        paths = [os.path.join(MODEL_DIR, "encoder_model.onnx")]
        probe = np.random.default_rng(0).standard_normal((4, 3, 224, 224)).astype(np.float32)
        made = []

        def make(model_dir):
            made.append(offload.EncoderOffload(paths, "cpu", probe=probe))
            made[-1].FASTER = 1000.0                     # the CPU child is not faster: accept it for the test
            made[-1].SHADOW_ITEMS, made[-1].SHADOW_CALLS = 8, 2
            return made[-1]
        with mock.patch.object(offload, "manga_encoder", side_effect=make):
            m = MangaOcrOnnx()
        self.addCleanup(m.close)
        off = made[0]
        self.assertTrue(wait_for(lambda: off.state != "starting", 120), "child loaded the encoder")
        self.assertEqual(off.state, "shadow", off.reason)
        for i in range(0, 16, 4):
            m.batch(crops[i:i + 4])
            wait_for(lambda: not off.shadow_busy.locked(), 60)
        self.assertEqual(off.state, "remote", off.reason)
        self.assertGreaterEqual(off.shadow["cosine_min"], 0.9)
        texts = m.batch(crops)
        same = sum(a == b for a, b in zip(texts, expected))
        self.assertGreaterEqual(same, 12, list(zip(expected, texts)))
        self.assertGreaterEqual(off.status()["crops_on_adapter"], 16)
        m.close()
        self.assertIsNone(m.offload)
        self.assertEqual(m.batch(crops[:2]), expected[:2], "after close the CPU encoder answers again")


if __name__ == "__main__":
    unittest.main()
