"""DETECTOR_DEVICE: the text detector on the idle integrated GPU, with the CPU as the safe fallback."""
import os
import unittest
from unittest import mock

import numpy as np

import helpers  # noqa: F401
from core import extractor as ex, gpu_budget, hardware

DML = "DmlExecutionProvider"
MODEL = os.path.join(ex._DETECTOR_DIR, "comic-text-detector.onnx")


class FakeSession:
    def __init__(self, providers=(DML, "CPUExecutionProvider"), fail=False):
        self.providers, self.fail, self.runs = list(providers), fail, 0

    def get_providers(self):
        return self.providers

    def get_inputs(self):
        return [mock.Mock(shape=[1, 3, 1024, 768])]

    def run(self, names, feed):
        self.runs += 1
        if self.fail:
            raise RuntimeError("device removed")
        return []


class FakeOrt:
    """Stands in for onnxruntime when a session is opened on the adapter."""
    ExecutionMode = mock.Mock(ORT_SEQUENTIAL="sequential")

    def __init__(self, session):
        self.session, self.opened = session, []

    def SessionOptions(self):
        return mock.Mock()

    def InferenceSession(self, path, opts, providers):
        self.opened.append((path, opts, providers))
        return self.session


class AdapterChoiceTests(unittest.TestCase):
    def adapters(self, names, cpu_only=""):
        hardware.reset_cache()
        self.addCleanup(hardware.reset_cache)
        with mock.patch.object(hardware, "_probe_windows_adapters", return_value=names), \
                mock.patch.dict(os.environ, {"CPU_ONLY": cpu_only}):
            return hardware.integrated_gpu()

    def test_integrated_gpu_only_next_to_an_nvidia_card(self):
        self.assertEqual(self.adapters(["NVIDIA GeForce RTX 3050 Laptop GPU", "AMD Radeon(TM) Graphics"]), "AMD Radeon(TM) Graphics")
        self.assertEqual(self.adapters(["NVIDIA GeForce RTX 3050 Laptop GPU"]), "", "nothing idle")
        self.assertEqual(self.adapters(["AMD Radeon(TM) Graphics"]), "", "the only GPU may be the one the LLM uses")
        self.assertEqual(self.adapters([]), "")
        self.assertEqual(self.adapters(["NVIDIA GeForce RTX 3050 Laptop GPU", "AMD Radeon(TM) Graphics"], cpu_only="1"), "")

    def choice(self, device, integrated="AMD Radeon(TM) Graphics", providers=(DML, "CPUExecutionProvider")):
        env = {k: v for k, v in os.environ.items() if k != "DETECTOR_DEVICE"}
        if device is not None:
            env["DETECTOR_DEVICE"] = device
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("core.hardware.integrated_gpu", return_value=integrated), \
                mock.patch("onnxruntime.get_available_providers", return_value=list(providers)):
            return ex._detector_adapter()

    def test_setting(self):
        low_power = (DML, {"performance_preference": "minimum_power", "device_filter": "gpu"})
        self.assertEqual(self.choice("igpu"), low_power)
        self.assertEqual(self.choice("auto"), low_power)
        self.assertIsNone(self.choice("auto", integrated=""), "auto without a second adapter is the CPU")
        self.assertEqual(ex.DETECTOR_DEVICE_DEFAULT, "auto")
        self.assertEqual(self.choice("IGPU "), low_power)
        self.assertEqual(self.choice("dml:1"), (DML, {"device_id": 1}))
        self.assertIsNone(self.choice("cpu"))
        self.assertIsNone(self.choice("igpu", integrated=""), "no second adapter")
        self.assertIsNone(self.choice("igpu", providers=["CPUExecutionProvider"]), "onnxruntime without DirectML")
        self.assertIsNone(self.choice("dml:x"))
        self.assertEqual(self.choice(None), self.choice(ex.DETECTOR_DEVICE_DEFAULT))
        with mock.patch.dict(ex._DETECTOR_ADAPTER, {"failed": True}):
            self.assertIsNone(self.choice("igpu"), "it failed in this run: not tried again")


class AdapterSessionTests(unittest.TestCase):
    ENTRY = (DML, {"performance_preference": "minimum_power", "device_filter": "gpu"})

    def open(self, session, free=(600, 600), listed=(None, None)):
        ort = FakeOrt(session)
        with mock.patch.object(gpu_budget, "free_vram_mb", side_effect=[(mb, "test") for mb in free]), \
                mock.patch("core.hardware.nvidia_lists_process", side_effect=list(listed)):
            return ex._detector_on_adapter(ort, "model.onnx", self.ENTRY), ort

    def test_opened_with_directml_settings_and_warmed_up(self):
        session = FakeSession()
        got, ort = self.open(session)
        self.assertIs(got, session)
        path, opts, providers = ort.opened[0]
        self.assertEqual(providers, [self.ENTRY, "CPUExecutionProvider"])
        self.assertIs(opts.enable_mem_pattern, False)
        self.assertEqual(opts.execution_mode, "sequential")
        self.assertEqual(session.runs, 1, "first run happens at load time, not on the first page")

    def test_refused_when_directml_is_not_used_or_the_llm_card_was_taken(self):
        with self.assertRaisesRegex(RuntimeError, "DirectML not used"):
            self.open(FakeSession(providers=["CPUExecutionProvider"]))
        with self.assertRaisesRegex(RuntimeError, "main GPU"):
            self.open(FakeSession(), free=(600, 250))
        with self.assertRaisesRegex(RuntimeError, "nvidia-smi lists this process"):
            self.open(FakeSession(), listed=(False, True))    # a full card: free memory does not move, the list does
        self.open(FakeSession(), listed=(False, False))
        self.open(FakeSession(), listed=(True, True))         # it was there before, for another reason
        self.open(FakeSession(), free=(600, 560))             # small changes are noise
        self.open(FakeSession(), free=(None, None))           # no NVIDIA card to watch


class NvidiaListTests(unittest.TestCase):
    TABLE = """| NVIDIA-SMI 591.44   Driver Version: 591.44   CUDA Version: 13.0 |
|   0  NVIDIA GeForce RTX 3050 ...  WDDM  |   00000000:01:00.0 Off |   N/A |
| N/A   55C    P0   27W /  60W |    3559MiB /   4096MiB |     41%      Default |
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|    0   N/A  N/A     21480      C   ...Translate\\llama\\llama-server.exe  N/A      |
|    0   N/A  N/A      4096    C+G   ...\\.venv\\Scripts\\python.exe       N/A      |
"""

    def listed(self, pid, stdout=TABLE, code=0):
        with mock.patch.object(hardware.subprocess, "run", return_value=mock.Mock(returncode=code, stdout=stdout)):
            return hardware.nvidia_lists_process(pid)

    def test_reads_the_process_table_only(self):
        self.assertIs(self.listed(21480), True)
        self.assertIs(self.listed(4096), True)
        self.assertIs(self.listed(3559), False, "a memory figure above the table is not a process")
        self.assertIs(self.listed(2148), False, "part of another process id")
        self.assertIsNone(self.listed(1, code=9))
        self.assertIsNone(self.listed(1, stdout="NVIDIA-SMI has failed"))
        with mock.patch.object(hardware.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(hardware.nvidia_lists_process(1))


class LamaShareTests(unittest.TestCase):
    def test_one_more_lama_run_beside_the_ocr_when_the_detector_left_the_cpu(self):
        from core import renderer as R
        self.addCleanup(R.set_extracting, False)
        with mock.patch.object(R, "LAMA_PARALLEL", 3), mock.patch.object(R, "LAMA_PARALLEL_WHILE_EXTRACTING", 1):
            for spare, runs in ((False, 1), (True, 2)):
                R.set_extracting(True, spare_cpu=spare)
                self.assertEqual(R._LAMA_SHARE_SEM._value, runs)
        with mock.patch.object(R, "LAMA_PARALLEL", 1), mock.patch.object(R, "LAMA_PARALLEL_WHILE_EXTRACTING", 1):
            R.set_extracting(True, spare_cpu=True)
            self.assertEqual(R._LAMA_SHARE_SEM._value, 1, "never more than LaMa runs in total")


@unittest.skipUnless(os.path.isfile(MODEL), "detector model not downloaded")
class FallbackTests(unittest.TestCase):
    def setUp(self):
        on_cpu = mock.patch.dict(os.environ, {"DETECTOR_DEVICE": "cpu"})      # whatever this computer has
        on_cpu.start()
        self.addCleanup(on_cpu.stop)
        self.addCleanup(ex.unload_models, True)
        ex.unload_models(True)
        self.page = np.full((1100, 780, 3), 255, dtype=np.uint8)

    def test_adapter_that_cannot_be_opened_means_cpu(self):
        with mock.patch.dict(os.environ, {"DETECTOR_DEVICE": "igpu"}), \
                mock.patch.object(ex, "_detector_adapter", return_value=AdapterSessionTests.ENTRY), \
                mock.patch.object(ex, "_detector_on_adapter", side_effect=RuntimeError("no such adapter")):
            session = ex._get_comic_detector()
        self.assertEqual(session.get_providers()[0], "CPUExecutionProvider")
        self.assertIsNone(ex._DETECTOR_ADAPTER["entry"])

    def test_failure_while_running_moves_the_detector_to_the_cpu(self):
        broken = FakeSession(fail=True)
        ex._COMIC_DETECTOR_SESSION = broken
        ex._DETECTOR_ADAPTER.update(entry=AdapterSessionTests.ENTRY, failed=False)
        seg = []
        with mock.patch.dict(os.environ, {"DETECTOR_DEVICE": "dml:0"}), \
                mock.patch.object(ex, "_rect_detector", side_effect=lambda h, w, default: default):
            boxes = ex._detect_with_comic_detector(self.page, broken, out_seg=seg)
            self.assertEqual(boxes, [], "the blank page was still processed")
            self.assertEqual(len(seg), 1)
            self.assertEqual(ex._COMIC_DETECTOR_SESSION.get_providers()[0], "CPUExecutionProvider")
            self.assertTrue(ex._DETECTOR_ADAPTER["failed"])
            with mock.patch("onnxruntime.get_available_providers", return_value=[DML]):
                self.assertIsNone(ex._detector_adapter())
        ex.unload_models(True)
        self.assertFalse(ex._DETECTOR_ADAPTER["failed"], "a reload may try the adapter again")

    def test_cpu_gate_is_only_taken_on_the_cpu(self):
        self.assertFalse(ex.detector_on_adapter())
        session = ex._get_comic_detector()
        with mock.patch.dict(ex._DETECTOR_ADAPTER, {"entry": AdapterSessionTests.ENTRY}):
            self.assertTrue(ex.detector_on_adapter())
        with mock.patch.object(ex._cpu_budget, "model_gate", wraps=ex._cpu_budget.model_gate) as gate:
            ex._run_comic_detector(self.page, session)
            self.assertEqual(gate.call_count, 1)
            with mock.patch.dict(ex._DETECTOR_ADAPTER, {"entry": AdapterSessionTests.ENTRY}):
                ex._run_comic_detector(self.page, session)
            self.assertEqual(gate.call_count, 1, "on the adapter the detector does not wait for the OCR")


if __name__ == "__main__":
    unittest.main()
