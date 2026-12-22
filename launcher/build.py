"""Build MangaTranslate.exe (the launcher) from launcher.c. Works on any OS: zig cross-compiles.

    uv run --with ziglang python launcher/build.py

Writes MangaTranslate.exe into the project folder. The sha1 of launcher.c is compiled in, so
test/test_launcher.py can tell when the .exe is older than its source.
"""
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "MangaTranslate.exe"))


def source_sha1() -> str:
    with open(os.path.join(HERE, "launcher.c"), "rb") as f:
        return hashlib.sha1(f.read().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    zig = [sys.executable, "-m", "ziglang"]
    with tempfile.TemporaryDirectory() as tmp:            # nothing but the .exe is left in the project
        res, exe = os.path.join(tmp, "launcher.res"), os.path.join(tmp, "MangaTranslate.exe")
        steps = [
            zig + ["rc", "-fo", res, "--", os.path.join(HERE, "launcher.rc")],
            zig + ["cc", "-target", "x86_64-windows-gnu", "-municode", "-Wl,--subsystem,windows", "-O2", "-s", f'-DSOURCE_SHA1="{source_sha1()}"',
                   os.path.join(HERE, "launcher.c"), res, "-o", exe, "-lws2_32", "-liphlpapi", "-lshell32", "-lole32", "-lshlwapi", "-luser32", "-ladvapi32", "-Wall", "-Wextra"],
        ]
        for step in steps:
            done = subprocess.run(step, cwd=HERE)
            if done.returncode:
                return done.returncode
        with open(exe, "rb") as src, open(OUT, "wb") as dst:
            dst.write(src.read())
    print("built", OUT, os.path.getsize(OUT), "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
