"""main.py must bind to HOST/PORT from the environment (LAN hosting); engine must not default to Docker."""
import os
import re
import unittest

from helpers import REPO


def read(rel):
    return open(os.path.join(REPO, rel), encoding="utf-8").read()


class HostingTests(unittest.TestCase):
    def test_main_uses_host_port_env(self):
        src = read("pdf_translate/main.py")
        self.assertIn('HOST = os.getenv("HOST", "127.0.0.1")', src)
        self.assertRegex(src, r"uvicorn\.run\(app, host=HOST, port=PORT\)")

    def test_no_docker_defaults(self):
        for rel in ("pdf_translate/core/engine.py", "pdf_translate/core/llm_filter.py"):
            self.assertNotIn("docker.io/ai", read(rel).split("_llm_expected_mb")[0], rel)
            self.assertNotIn("com.docker", read(rel), rel)

    def test_thinking_disabled_in_requests(self):
        self.assertIn('payload.setdefault("chat_template_kwargs", {"enable_thinking": False})',
                      read("pdf_translate/core/engine.py"))


if __name__ == "__main__":
    unittest.main()
