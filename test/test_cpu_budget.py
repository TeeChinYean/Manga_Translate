"""One CPU plan: detector / MangaOCR / LaMa get fixed shares of the physical cores."""
import os
import unittest
from unittest import mock

import helpers  # noqa: F401
from core import cpu_budget, hardware, llama_local


class PlanTests(unittest.TestCase):
    def test_twelve_thread_laptop_and_small_machines(self):
        p = cpu_budget.plan(12)
        self.assertEqual((p["extract_threads"], p["lama_threads"], p["extract_workers"]), (7, 3, 1))
        self.assertEqual((p["lama_parallel"], p["lama_parallel_while_extracting"], p["cv_threads"]), (3, 1, 2))
        self.assertEqual((cpu_budget.plan(4)["extract_threads"], cpu_budget.plan(4)["lama_threads"]), (3, 1))
        self.assertEqual((cpu_budget.plan(8)["extract_threads"], cpu_budget.plan(8)["lama_threads"]), (4, 2))

    def test_never_more_threads_than_cpus(self):
        for cpus in range(2, 65):
            p = cpu_budget.plan(cpus)
            # while pages are extracted: detector or MangaOCR (never both) + one LaMa run
            self.assertLessEqual(p["extract_threads"] + p["lama_threads"] * p["lama_parallel_while_extracting"], p["budget"], cpus)
            # after extraction: concurrent LaMa runs share one pool
            self.assertLessEqual(p["lama_parallel"] + p["lama_threads"] - 1, p["budget"], cpus)
            self.assertLessEqual(p["budget"], cpus)
            self.assertGreaterEqual(p["extract_threads"], p["lama_threads"], "extraction is the slow path: it gets the larger share")
        self.assertEqual(cpu_budget.plan(1)["extract_threads"], 1)

    def test_switch_and_overrides(self):
        with mock.patch.dict(os.environ, {"CPU_BUDGET": "0"}):
            self.assertFalse(cpu_budget.enabled())
            self.assertEqual(cpu_budget.share("extract_workers", 2), 2)
        with mock.patch.dict(os.environ, {"CPU_BUDGET": "1"}):
            self.assertEqual(cpu_budget.share("extract_workers", 2), 1)

        class Opts:
            intra_op_num_threads = 0
        with mock.patch.dict(os.environ, {"X_THREADS": ""}):
            self.assertEqual(hardware.ort_threads(Opts(), "X_THREADS", planned=4).intra_op_num_threads, 4)
            self.assertEqual(hardware.ort_threads(Opts(), "X_THREADS").intra_op_num_threads, 0)
        with mock.patch.dict(os.environ, {"X_THREADS": "3"}):
            self.assertEqual(hardware.ort_threads(Opts(), "X_THREADS", planned=4).intra_op_num_threads, 3, "explicit setting wins")

    def test_models_use_their_share(self):
        import onnxruntime as ort
        from core import extractor as ex
        with mock.patch.dict(os.environ, {"CPU_BUDGET": "1", "DETECTOR_THREADS": ""}), \
                mock.patch.object(cpu_budget, "logical_cpus", return_value=12):
            self.assertEqual(ex._detector_options(ort).intra_op_num_threads, 7)
        with mock.patch.dict(os.environ, {"CPU_BUDGET": "0", "DETECTOR_THREADS": ""}):
            self.assertEqual(ex._detector_options(ort).intra_op_num_threads, 0)


class LlamaPriorityTests(unittest.TestCase):
    def flags(self, env):
        with mock.patch.dict(os.environ, env), mock.patch.object(llama_local.os, "name", "nt"), \
                mock.patch.object(llama_local.subprocess, "Popen") as popen, \
                mock.patch("builtins.open", mock.mock_open()):
            llama_local._spawn(["llama-server"], "x.log")
        return popen.call_args.kwargs["creationflags"]

    def test_llama_server_runs_above_normal_on_windows(self):
        self.assertTrue(self.flags({"LLAMA_PRIORITY": "above"}) & 0x00008000)
        self.assertFalse(self.flags({"LLAMA_PRIORITY": "normal"}) & 0x00008000)


if __name__ == "__main__":
    unittest.main()
