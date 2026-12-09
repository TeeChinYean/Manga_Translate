"""End-to-end: engine.ensure_turbovec_llm_ready() starts the project-local llama-server
(a fake one here, serving /health on 18089) and requests carry enable_thinking=False.
Needs httpx (pip install -r pdf_translate/requirements.txt). Not on Windows (shell-script fake)."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import helpers  # noqa: F401  (sys.path)

try:
    import httpx  # noqa: F401
    from core import engine
except ImportError:
    engine = None

FAKE_SERVER = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
LOG = sys.argv[1]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        open(LOG, "ab").write(body + b"\n")
        self.send_response(500); self.end_headers()
HTTPServer(("127.0.0.1", 18089), H).serve_forever()
'''


@unittest.skipIf(engine is None or os.name == "nt", "needs httpx and a POSIX shell")
class EngineLaunchTests(unittest.TestCase):
    def test_autolaunch_local_llama(self):
        root = tempfile.mkdtemp(prefix="mt_eng_")
        model = os.path.join(root, "q.gguf"); open(model, "w").close()
        py = os.path.join(root, "fake.py"); open(py, "w").write(FAKE_SERVER)
        reqlog = os.path.join(root, "requests.jsonl")
        binary = os.path.join(root, "llama-server")
        open(binary, "w").write(f'#!/bin/sh\nexec "{sys.executable}" "{py}" "{reqlog}"\n')
        os.chmod(binary, 0o755)
        env = {"LLAMA_SERVER_BIN": binary, "LLAMA_MODEL_PATH": model}
        try:
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(engine, "_llama_server_running", return_value=False):
                engine._LAST_LAUNCH["t"] = 0.0
                self.assertTrue(engine.ensure_turbovec_llm_ready(auto_launch=True, max_wait_seconds=20))
            body = json.loads(open(reqlog).readline())        # the pre-warm request
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        finally:
            subprocess.run(["pkill", "-f", py], capture_output=True)


if __name__ == "__main__":
    unittest.main()
