"""Every flag build_cmd() uses must exist in the downloaded llama.cpp (llama/llama-common.dll).
Skipped when llama.cpp is not downloaded."""
import os
import re
import unittest

from helpers import REPO
from core import llama_local as ll

DLL = os.path.join(REPO, "llama", "llama-common.dll")


@unittest.skipUnless(os.path.isfile(DLL), "llama.cpp not downloaded")
class LlamaFlagTests(unittest.TestCase):
    def test_flags_known_to_llama_cpp(self):
        data = open(DLL, "rb").read()
        known = set(re.findall(rb"-{1,2}[a-z][a-z0-9-]*", data))
        cmd = ll.build_cmd("srv", "m.gguf", 8192, mtp=True)
        flags = [a for a in cmd if a.startswith("-")]
        missing = [f for f in flags if f.encode() not in known]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
