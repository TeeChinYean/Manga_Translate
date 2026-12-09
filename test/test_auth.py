"""LAN login (core/auth.py): Basic auth only when APP_PASSWORD is set."""
import base64
import os
import unittest
from unittest import mock

import helpers  # noqa: F401
from core import auth


def basic(pw, user="x"):
    return "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()


class CheckHeaderTests(unittest.TestCase):
    def test_no_password_allows_all(self):
        self.assertTrue(auth.check_header("", ""))

    def test_any_user_name(self):
        for user in ("", "漫畫", "x y"):
            for enc in ("utf-8", "gbk"):
                try:
                    raw = user.encode(enc) + b":s3cret"
                except UnicodeEncodeError:
                    continue
                hdr = "Basic " + base64.b64encode(raw).decode()
                self.assertTrue(auth.check_header(hdr, "s3cret"), (user, enc))

    def test_right_and_wrong(self):
        self.assertTrue(auth.check_header(basic("s3cret"), "s3cret"))
        self.assertFalse(auth.check_header(basic("nope"), "s3cret"))
        self.assertFalse(auth.check_header("", "s3cret"))
        self.assertFalse(auth.check_header("Basic !!!", "s3cret"))


try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
except ImportError:
    FastAPI = None


@unittest.skipIf(FastAPI is None, "needs fastapi")
class MiddlewareTests(unittest.TestCase):
    def _client(self):
        app = FastAPI()

        @app.get("/")
        def root():
            return {"ok": True}
        auth.install(app)
        return TestClient(app)

    def test_login_required_when_set(self):
        with mock.patch.dict(os.environ, {"APP_PASSWORD": "s3cret"}):
            c = self._client()
            r = c.get("/")
            self.assertEqual(r.status_code, 401)
            self.assertIn("Basic", r.headers["www-authenticate"])
            self.assertEqual(c.get("/", headers={"Authorization": basic("s3cret")}).status_code, 200)

    def test_open_when_unset(self):
        with mock.patch.dict(os.environ, {"APP_PASSWORD": ""}):
            self.assertEqual(self._client().get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()
