"""Tests for core/llama_local.py (direct llama.cpp launch, no Docker).
Run all tests:  python -m unittest discover -s test
"""
import os
import sys
import time
import unittest
from unittest import mock

from helpers import fake_repo
from core import llama_local as ll


class FindTests(unittest.TestCase):
    def test_finds_binary_in_llama_dir(self):
        root = fake_repo([f"llama/bin/{ll.EXE}"])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LLAMA_SERVER_BIN", None)
            self.assertEqual(ll.find_llama_server(root), os.path.join(root, "llama", "bin", ll.EXE))

    def test_model_skips_mmproj(self):
        root = fake_repo(["models/mmproj-F16.gguf", "models/Qwen3.5-4B-Q4_K_M.gguf"])
        os.environ.pop("LLAMA_MODEL_PATH", None)
        self.assertTrue(ll.find_model(root).endswith("Qwen3.5-4B-Q4_K_M.gguf"))

    def test_env_override_missing_file_is_none(self):
        with mock.patch.dict(os.environ, {"LLAMA_MODEL_PATH": "/nope/x.gguf"}):
            self.assertIsNone(ll.find_model(fake_repo([])))


class BuildCmdTests(unittest.TestCase):
    def test_gpu_cmd(self):
        cmd = ll.build_cmd("srv", "m.gguf", 8192)
        self.assertEqual(cmd[:3], ["srv", "--model", "m.gguf"])
        for a, b in [("--port", "18089"), ("--ctx-size", "8192"), ("--n-gpu-layers", "99"), ("--host", "127.0.0.1")]:
            self.assertEqual(cmd[cmd.index(a) + 1], b)
        self.assertEqual(cmd[cmd.index("--load-mode") + 1], "none")
        self.assertNotIn("--no-mmap", cmd)          # removed in current llama.cpp

    def test_kv_cache_q8_by_default(self):
        cmd = ll.build_cmd("srv", "m.gguf", 8192)
        self.assertEqual(cmd[cmd.index("--flash-attn") + 1], "on")
        self.assertEqual(cmd[cmd.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(cmd[cmd.index("--cache-type-v") + 1], "q8_0")

    def test_kv_f16_turns_it_off(self):
        self.assertNotIn("--cache-type-k", ll.build_cmd("srv", "m.gguf", 8192, kv_type="f16"))

    def test_cpu_and_extra(self):
        cmd = ll.build_cmd("srv", "m.gguf", 4096, cpu_only=True, extra="-fa on")
        self.assertEqual(cmd[cmd.index("--n-gpu-layers") + 1], "0")
        self.assertEqual(cmd[-2:], ["-fa", "on"])


class LaunchTests(unittest.TestCase):
    def test_missing_files_returns_false(self):
        with mock.patch.object(ll, "find_llama_server", return_value=None):
            self.assertFalse(ll.launch(8192, os.path.join(fake_repo([]), "log.txt")))

    @unittest.skipIf(os.name == "nt", "fake server is a shell script")
    def test_launch_runs_binary_with_args(self):
        root = fake_repo(["models/q.gguf"])
        out = os.path.join(root, "args.txt")
        fake = os.path.join(root, "llama", ll.EXE)
        os.makedirs(os.path.dirname(fake))
        with open(fake, "w") as f:
            f.write(f'#!/bin/sh\necho "$@" > "{out}"\n')
        os.chmod(fake, 0o755)
        env = {"LLAMA_SERVER_BIN": fake, "LLAMA_MODEL_PATH": os.path.join(root, "models", "q.gguf")}
        with mock.patch.dict(os.environ, env):
            self.assertTrue(ll.launch(8192, os.path.join(root, "log", "llama.log")))
        for _ in range(50):
            if os.path.exists(out) and os.path.getsize(out):
                break
            time.sleep(0.1)
        self.assertIn("--port 18089", open(out).read())


if __name__ == "__main__":
    unittest.main()
