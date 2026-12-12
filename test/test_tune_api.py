"""Tuning endpoint: thread / parallelism settings can be changed from this computer without a restart."""
import os
import unittest
from unittest import mock

import helpers  # noqa: F401

try:
    from fastapi.testclient import TestClient
    import main
    from core import extractor as ex, hardware, renderer as R
except Exception as e:                                               # pragma: no cover
    main = None
    IMPORT_ERROR = e


@unittest.skipIf(main is None, "main / TestClient not importable")
class TuneApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.saved = (R.LAMA_PARALLEL, R.LAMA_THREADS, R.LAMA_PARALLEL_WHILE_EXTRACTING, R.LAMA_MIN_SIDE,
                      ex.EXTRACT_WORKERS, ex.EXTRACT_WORKERS_SERIAL, ex.OCR_CROP_SCALE, main.RENDER_CONCURRENCY)
        self.env = {k: os.environ.get(k) for k in main.TUNE_ENV}
        patches = [mock.patch.object(ex, "unload_models"), mock.patch.object(R, "unload_models"),
                   mock.patch.object(main, "status_db", {}),
                   mock.patch.object(main, "preload_all_models", new=mock.AsyncMock())]
        self.unload_ex, self.unload_r, _, self.preload = [p.start() for p in patches]
        for p in patches:
            self.addCleanup(p.stop)

    def tearDown(self):
        R.set_lama_layout(*self.saved[:3])
        R.LAMA_MIN_SIDE, ex.EXTRACT_WORKERS, ex.EXTRACT_WORKERS_SERIAL, ex.OCR_CROP_SCALE, main.RENDER_CONCURRENCY = self.saved[3:]
        for k, v in self.env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_only_from_this_computer(self):
        r = self.client.post("/api/v1/debug/tune", json={"lama_parallel": 1})      # TestClient host is "testclient"
        self.assertEqual(r.status_code, 403)
        self.assertEqual(R.LAMA_PARALLEL, self.saved[0])

    def test_settings_change_and_models_reload(self):
        with mock.patch.object(main, "TUNE_LOCAL_HOSTS", {"testclient"}):
            r = self.client.post("/api/v1/debug/tune", json={
                "env": {"ORT_SPIN": "1", "DETECTOR_THREADS": "3"}, "lama_parallel": 2, "lama_threads": 5,
                "lama_parallel_while_extracting": 2, "lama_min_side": 384, "extract_workers": 1,
                "render_concurrency": 2, "ocr_crop_scale": 1.5})
            self.assertEqual(r.status_code, 200, r.text)
            state = r.json()
            self.assertEqual((R.LAMA_PARALLEL, R.LAMA_THREADS, R.LAMA_PARALLEL_WHILE_EXTRACTING, R.LAMA_MIN_SIDE), (2, 5, 2, 384))
            self.assertEqual((ex.EXTRACT_WORKERS, ex.OCR_CROP_SCALE, main.RENDER_CONCURRENCY), (1, 1.5, 2))
            self.assertEqual((os.environ["ORT_SPIN"], os.environ["DETECTOR_THREADS"]), ("1", "3"))
            self.assertEqual(state["lama_parallel"], 2)
            self.assertEqual(state["env"]["DETECTOR_THREADS"], "3")
            self.unload_ex.assert_called_once_with(True)
            self.unload_r.assert_called_once()
            self.preload.assert_called_once()                      # models are loaded again right away
            with R._lama_slot():                                   # the new semaphore works
                pass
            self.assertEqual(self.client.post("/api/v1/debug/tune", json={"env": {"ORT_SPIN": ""}}).status_code, 200)
            self.assertNotIn("ORT_SPIN", os.environ)
            self.assertEqual(self.client.get("/api/v1/debug/tune").json()["lama_threads"], 5)

    def test_refused_while_a_task_runs_and_for_other_variables(self):
        with mock.patch.object(main, "TUNE_LOCAL_HOSTS", {"testclient"}):
            self.assertEqual(self.client.post("/api/v1/debug/tune", json={"env": {"APP_PASSWORD": "x"}}).status_code, 400)
            main.status_db["t"] = {"status": "processing"}
            self.assertEqual(self.client.post("/api/v1/debug/tune", json={"lama_parallel": 1}).status_code, 409)
        self.unload_ex.assert_not_called()

    def test_llm_slots_restart_llama_server(self):
        from core import engine, llama_local
        old = os.environ.get("LLAMA_SLOTS")
        no_gpu = mock.patch("core.hardware.gpu_available", return_value=False)   # default: 1 slot
        no_gpu.start()
        self.addCleanup(no_gpu.stop)
        try:
            os.environ.pop("LLAMA_SLOTS", None)
            self.assertEqual(llama_local.llm_slots(), 1)
            self.assertIn("1", llama_local.build_cmd("srv", "m.gguf", 8192)[llama_local.build_cmd("srv", "m.gguf", 8192).index("--parallel") + 1])
            with mock.patch.object(main, "TUNE_LOCAL_HOSTS", {"testclient"}), \
                    mock.patch.object(engine, "restart_llm", return_value=True) as restart:
                r = self.client.post("/api/v1/debug/tune", json={"llm_slots": 2})
                self.assertEqual((r.status_code, r.json()["llm_slots"], r.json()["llm_restarted"]), (200, 2, True))
                restart.assert_called_once()
                self.client.post("/api/v1/debug/tune", json={"llm_slots": 2})          # unchanged: no second restart
                restart.assert_called_once()
            cmd = llama_local.build_cmd("srv", "m.gguf", 8192)
            self.assertEqual(cmd[cmd.index("--parallel") + 1], "2")
            self.assertTrue(llama_local.config_key(8192).endswith("slots2"))
        finally:
            os.environ.pop("LLAMA_SLOTS", None) if old is None else os.environ.__setitem__("LLAMA_SLOTS", old)

    def test_llm_bench_counts_tokens(self):
        from core import engine
        fake = {"usage": {"completion_tokens": 50}, "choices": [{"message": {"content": "{}"}}]}
        with mock.patch.object(engine, "_call_turbovec_llm", return_value=fake) as call:
            self.assertEqual(self.client.post("/api/v1/debug/llm_bench", json={"concurrency": 2, "requests": 4}).status_code, 403)
            with mock.patch.object(main, "TUNE_LOCAL_HOSTS", {"testclient"}):
                out = self.client.post("/api/v1/debug/llm_bench", json={"concurrency": 2, "requests": 4}).json()
        self.assertEqual((out["requests"], out["concurrency"], out["completion_tokens"], out["failed"]), (4, 2, 200, 0))
        self.assertEqual(call.call_count, 4)
        self.assertIn("ID: 0 | 原文:", call.call_args[0][0]["messages"][1]["content"])

    def test_thread_count_from_the_environment(self):
        class Opts:
            intra_op_num_threads = 0
        with mock.patch.dict(os.environ, {"X_THREADS": "3"}):
            self.assertEqual(hardware.ort_threads(Opts(), "X_THREADS").intra_op_num_threads, 3)
        for bad in ("", "0", "abc"):
            with mock.patch.dict(os.environ, {"X_THREADS": bad}):
                self.assertEqual(hardware.ort_threads(Opts(), "X_THREADS").intra_op_num_threads, 0)


if __name__ == "__main__":
    unittest.main()
