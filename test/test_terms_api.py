"""Glossary editor: term file of a series (engine helpers) and the /api/v1/terms routes."""
import json
import os
import tempfile
import unittest
from unittest import mock

import helpers  # noqa: F401

try:
    from core import engine
except ImportError:
    engine = None

VOL5, VOL1 = "図書館の大魔術師 第5巻.pdf", "図書館の大魔術師 第１巻.pdf"
TERMS = [{"src": "シオ", "dst": "希欧"}, {"src": "セドナ", "dst": "塞德娜"},
         {"src": "A", "dst": "甲"},              # too short
         {"src": "カフナ", "dst": "カフナ"},      # no-op
         {"src": "", "dst": ""}]                 # empty row from the page


@unittest.skipIf(engine is None, "engine dependencies missing")
class SeriesTermsTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="mt_terms_")
        p = mock.patch.object(engine, "_TERMS_DIR", self.dir)
        p.start()
        self.addCleanup(p.stop)

    def test_write_then_read(self):
        out = engine.write_series_terms(VOL5, TERMS)
        self.assertEqual((out["series"], out["saved"]), ("図書館の大魔術師", 2))
        self.assertEqual([t["src"] for t in out["rejected"]], ["A", "カフナ"])
        files = os.listdir(self.dir)
        self.assertEqual(len(files), 1, files)                       # no .tmp left
        with open(os.path.join(self.dir, files[0]), encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"シオ": "希欧", "セドナ": "塞德娜"})
        got = engine.read_series_terms(VOL1)                         # another volume, same series
        self.assertEqual(got["series"], "図書館の大魔術師")
        self.assertEqual(got["terms"], [{"src": "シオ", "dst": "希欧", "valid": True},
                                        {"src": "セドナ", "dst": "塞德娜", "valid": True}])

    def test_read_marks_entries_the_translator_ignores(self):
        _, path = engine.series_terms_path(VOL5)
        os.makedirs(self.dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"シオ": "希欧", "ドルグ": "ドルグ"}, f, ensure_ascii=False)
        self.assertEqual([t["valid"] for t in engine.read_series_terms(VOL5)["terms"]], [True, False])

    def test_unknown_series_and_empty_name(self):
        self.assertEqual(engine.read_series_terms("New Manga v01.pdf"), {"series": "New Manga", "terms": []})
        self.assertEqual(engine.read_series_terms(""), {"series": "", "terms": []})
        with self.assertRaises(ValueError):
            engine.write_series_terms("", TERMS)

    def test_saved_terms_are_used_by_the_next_task(self):
        engine.write_series_terms(VOL5, TERMS)
        try:
            engine.set_active_series(VOL1)
            self.assertEqual(engine._PROPER_NOUNS.get("シオ"), "希欧")
        finally:
            engine.set_active_series("")

    def test_api_routes(self):
        try:
            from fastapi.testclient import TestClient
            import main
        except Exception as e:                                        # pragma: no cover
            self.skipTest(f"main / TestClient not importable: {e}")
        client = TestClient(main.app)
        r = client.put("/api/v1/terms", json={"name": VOL5, "terms": TERMS})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["saved"], 2)
        r = client.get("/api/v1/terms", params={"name": VOL1})
        self.assertEqual([t["dst"] for t in r.json()["terms"]], ["希欧", "塞德娜"])
        self.assertEqual(client.put("/api/v1/terms", json={"name": "", "terms": []}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
