"""setup_llama.ps1: release scan (not releases/latest) and asset regexes match real llama.cpp names."""
import os
import re
import unittest

from helpers import REPO

SRC = open(os.path.join(REPO, "setup_llama.ps1"), encoding="utf-8").read()
# Real asset names from release b13098 (2026-12-09)
NAMES = ["cudart-llama-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip",
         "llama-b13098-bin-win-cpu-x64.zip", "llama-b13098-bin-win-cuda-12.4-x64.zip",
         "llama-b13098-bin-win-cuda-13.5-x64.zip", "llama-b13098-bin-win-vulkan-x64.zip"]


def patterns(backend):
    line = re.search(rf'"{backend}"\s*{{ \$patterns = @\((.*?)\) }}', SRC).group(1)
    return re.findall(r"'([^']+)'", line)


class SetupLlamaTests(unittest.TestCase):
    def test_not_using_latest_endpoint(self):
        self.assertNotIn("llama.cpp/releases/latest", SRC)
        self.assertIn("releases?per_page=30", SRC)

    def test_each_backend_matches_one_asset(self):
        expect = {"cuda": ["llama-b13098-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"],
                  "vulkan": ["llama-b13098-bin-win-vulkan-x64.zip"],
                  "cpu": ["llama-b13098-bin-win-cpu-x64.zip"]}
        for backend, want in expect.items():
            got = [[n for n in NAMES if re.match(p, n)] for p in patterns(backend)]
            self.assertEqual(got, [[w] for w in want], backend)


if __name__ == "__main__":
    unittest.main()
