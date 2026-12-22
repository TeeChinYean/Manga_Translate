"""MangaTranslate.exe (launcher/launcher.c): a Windows program (no console of its own) built from
the current source, with the same mode settings as start_web_app.bat. Running it is only
possible on Windows."""
import hashlib
import os
import re
import struct
import subprocess
import tempfile
import shutil
import unittest

from helpers import REPO

EXE = os.path.join(REPO, "MangaTranslate.exe")
SOURCE = os.path.join(REPO, "launcher", "launcher.c")
BAT = os.path.join(REPO, "start_web_app.bat")


def read(path, mode="r"):
    with open(path, mode, **({} if "b" in mode else {"encoding": "utf-8"})) as f:
        return f.read()


def c_tables():
    text = read(SOURCE)
    block = text.split("MODE-TABLE-BEGIN", 1)[1].split("MODE-TABLE-END", 1)[0]
    tables = {}
    for name, body in re.findall(r"static const setting_t (\w+)\[\] = \{(.*?)\};", block, flags=re.S):
        tables[name] = {k: (None if v == "NULL" else v[2:-1])
                        for k, v in re.findall(r'\{L"(\w+)", (NULL|L"[^"]*")\}', body)}
    return tables


def bat_tables():
    tables, current = {"MODE_CPU": {}, "MODE_GPU": {}, "MODE_AUTO": {}, "LAN": {}}, None
    for line in read(BAT).splitlines():
        line = line.strip()
        low = line.lower()
        if low.startswith('if "%lan%"=="1"'):
            current = "LAN"
        elif '"%mode%"=="cpu"' in low and low.endswith("("):
            current = "MODE_CPU"
        elif '"%mode%"=="gpu"' in low and low.endswith("("):
            current = "MODE_GPU"
        elif low == ") else (":
            current = "MODE_AUTO"
        elif line == ")":
            current = None
        m = re.match(r'set "(\w+)=([^"]*)"$', line)
        if m and current:
            tables[current][m.group(1)] = m.group(2) or None
    return tables


class LauncherTests(unittest.TestCase):
    def test_exe_is_a_64_bit_windows_program_without_a_console(self):
        data = read(EXE, "rb")
        self.assertEqual(data[:2], b"MZ")
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        self.assertEqual(data[pe:pe + 4], b"PE\0\0")
        machine, = struct.unpack_from("<H", data, pe + 4)
        magic, = struct.unpack_from("<H", data, pe + 24)
        subsystem, = struct.unpack_from("<H", data, pe + 24 + 68)
        self.assertEqual((machine, magic, subsystem), (0x8664, 0x20B, 2), "x86-64, PE32+, windowed (app mode shows no console)")
        self.assertLess(len(data), 2_000_000, "a launcher, not a bundle")

    def test_exe_was_built_from_the_current_source(self):
        sha = hashlib.sha1(read(SOURCE, "rb").replace(b"\r\n", b"\n")).hexdigest().encode()
        self.assertIn(sha, read(EXE, "rb"), "launcher.c changed: run launcher/build.py again")

    def test_loading_page_takes_the_server_address_from_the_launcher(self):
        page = read(os.path.join(REPO, "launcher", "loading.html"))
        self.assertIn("location.hash", page)
        self.assertIn('mode: "no-cors"', page, "only whether the server answers matters")
        self.assertIn("location.replace(url)", page)
        self.assertIn('fetch(url + "/favicon.ico"', page, "a tiny answer: nothing is cut off when the page moves on")

    def test_modes_set_what_the_bat_sets(self):
        self.assertEqual(c_tables(), bat_tables())
        self.assertEqual(c_tables()["MODE_CPU"]["CPU_ONLY"], "1")
        self.assertIsNone(c_tables()["MODE_GPU"]["CPU_ONLY"])

    @unittest.skipUnless(os.name == "nt", "the .exe only runs on Windows")
    def test_check_reports_what_would_be_started(self):
        with tempfile.TemporaryDirectory() as root:
            shutil.copy(EXE, os.path.join(root, "MangaTranslate.exe"))
            os.makedirs(os.path.join(root, "pdf_translate"))
            open(os.path.join(root, "pdf_translate", "main.py"), "w").close()

            def check(*args, **env):
                out = subprocess.run([os.path.join(root, "MangaTranslate.exe"), "--check", *args], capture_output=True,
                                     timeout=30, env={**os.environ, **env}).stdout.decode("utf-8")
                lines = [ln for ln in out.splitlines() if "=" in ln]
                return dict(ln.split("=", 1) for ln in lines if not ln.startswith("env ")), \
                    {ln[4:].split("=", 1)[0]: ln[4:].split("=", 1)[1] for ln in lines if ln.startswith("env ")}
            info, env = check()
            self.assertEqual((info["mode"], info["lan"], info["browser"], info["port"]), ("auto", "0", "1", "8000"))
            self.assertEqual(info["ui"], "app" if info["window_browser"] else "console", "its own window when Edge / Chrome exists")
            self.assertEqual(info["loading_page_found"], "0")
            self.assertTrue(info["server_log"].endswith(os.path.join("pdf_translate", "data", "server_output.log")))
            self.assertNotIn(os.path.normcase(root), os.path.normcase(info["window_profile"]), "the browser profile is not in the project")
            self.assertEqual(check("console")[0]["ui"], "console")
            self.assertEqual(check("lan")[0]["ui"], "console", "the LAN password is printed in the console")
            self.assertEqual(os.path.normcase(info["root"]), os.path.normcase(root))
            self.assertEqual((info["python_found"], info["script_found"], info["python"]), ("0", "1", "python"))
            self.assertEqual(env, {})
            info, env = check("CPU", "lan", "nobrowser", PORT="8123")
            self.assertEqual((info["mode"], info["lan"], info["browser"], info["url"]), ("cpu", "1", "0", "http://127.0.0.1:8123"))
            self.assertEqual(env, {"CPU_ONLY": "1", "LAMA_BACKEND": "onnx", "EXTRACT_DEVICE": "cpu",
                                   "MANGA_OCR_GPU_WORKER": "0", "HOST": "0.0.0.0"})
            os.makedirs(os.path.join(root, ".venv", "Scripts"))
            open(os.path.join(root, ".venv", "Scripts", "python.exe"), "w").close()
            info, _ = check("gpu")
            self.assertEqual(info["python_found"], "1")
            self.assertTrue(info["python"].endswith(os.path.join(".venv", "Scripts", "python.exe")))


if __name__ == "__main__":
    unittest.main()
