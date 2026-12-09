"""MTP: GGUF detection, flag, model choice, fallback without MTP when the server dies."""
import os
import sys
import time
import unittest
from unittest import mock

from helpers import REPO, fake_repo
from gguf_fixture import write_gguf
from core import llama_local as ll


class GgufTests(unittest.TestCase):
    def test_reads_nextn(self):
        root = fake_repo([])
        self.assertEqual(ll.gguf_nextn_layers(write_gguf(os.path.join(root, "a.gguf"), nextn=1)), 1)
        self.assertEqual(ll.gguf_nextn_layers(write_gguf(os.path.join(root, "b.gguf"))), 0)

    def test_not_gguf_is_zero(self):
        p = os.path.join(fake_repo(["x.gguf"]), "x.gguf")
        self.assertEqual(ll.gguf_nextn_layers(p), 0)

    def test_real_model_parses_if_present(self):
        models = [f for f in os.listdir(os.path.join(REPO, "models"))
                  if f.endswith(".gguf")] if os.path.isdir(os.path.join(REPO, "models")) else []
        if not models:
            self.skipTest("no model downloaded")
        self.assertGreaterEqual(ll.gguf_nextn_layers(os.path.join(REPO, "models", models[0])), 0)


class MtpChoiceTests(unittest.TestCase):
    def test_auto_follows_file(self):
        root = fake_repo([])
        with_mtp = write_gguf(os.path.join(root, "m.gguf"), nextn=1)
        without = write_gguf(os.path.join(root, "n.gguf"))
        with mock.patch.dict(os.environ, {"LLAMA_MTP": "auto"}):
            self.assertTrue(ll.mtp_wanted(with_mtp))
            self.assertFalse(ll.mtp_wanted(without))
        with mock.patch.dict(os.environ, {"LLAMA_MTP": "0"}):
            self.assertFalse(ll.mtp_wanted(with_mtp))

    def test_flag_in_cmd(self):
        cmd = ll.build_cmd("srv", "m.gguf", 8192, mtp=True)
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-mtp")
        self.assertNotIn("--spec-type", ll.build_cmd("srv", "m.gguf", 8192))

    def test_mtp_model_picked_first(self):
        root = fake_repo([])
        os.makedirs(os.path.join(root, "models"))
        write_gguf(os.path.join(root, "models", "A-Q4_K_M.gguf"))
        write_gguf(os.path.join(root, "models", "Qwen3.5-4B.Q5_K_M.gguf"), nextn=1)   # name has no "MTP"
        os.environ.pop("LLAMA_MODEL_PATH", None)
        self.assertTrue(ll.find_model(root).endswith("Q5_K_M.gguf"))


FAKE = """#!/bin/sh
case "$*" in *--spec-type*) exit 1;; esac
echo "$@" > "{out}"
"""


@unittest.skipIf(os.name == "nt", "fake server is a shell script")
class FallbackTests(unittest.TestCase):
    def _setup(self):
        root = fake_repo([])
        out = os.path.join(root, "started_without_mtp.txt")
        binary = os.path.join(root, ll.EXE)
        open(binary, "w").write(FAKE.format(out=out)); os.chmod(binary, 0o755)
        model = write_gguf(os.path.join(root, "m.gguf"), nextn=1)
        env = {"LLAMA_SERVER_BIN": binary, "LLAMA_MODEL_PATH": model, "LLAMA_MTP": "auto"}
        return root, out, env

    def _wait(self, path, s=5):
        t = time.time()
        while time.time() - t < s and not os.path.exists(path):
            time.sleep(0.05)
        return os.path.exists(path)

    def test_restarts_without_mtp(self):
        root, out, env = self._setup()
        with mock.patch.dict(os.environ, env):
            self.assertTrue(ll.launch(8192, os.path.join(root, "l.log"), fallback_window_s=5))
            self.assertTrue(self._wait(out))
        self.assertNotIn("--spec-type", open(out).read())

    def test_no_fallback_after_note_stop(self):
        class Proc:                                   # server killed on purpose by the app
            def wait(self, timeout=None):
                ll.note_stop()
                return 1
        with mock.patch.object(ll, "_spawn") as sp:
            ll._mtp_fallback(Proc(), ["srv"], "log", 5)
        sp.assert_not_called()

    def test_fallback_when_it_dies(self):
        class Proc:
            def wait(self, timeout=None):
                return 1
        with mock.patch.object(ll, "_spawn") as sp:
            ll._mtp_fallback(Proc(), ["srv"], "log", 5)
        sp.assert_called_once_with(["srv"], "log")

if __name__ == "__main__":
    unittest.main()
