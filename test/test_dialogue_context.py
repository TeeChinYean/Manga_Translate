"""Dialogue context: the last translated lines are shown to the LLM with the next batch."""
import json
import re
import unittest
from unittest import mock

import helpers  # noqa: F401

try:
    from core import engine
except ImportError:
    engine = None

LINES_A = ["今日はいい天気ですね", "そうだね、散歩に行こうか"]
LINES_B = ["どこへ行くつもりなの", "川のほうまで歩いてみよう"]


def blocks(lines):
    return [{"id": i, "text": t} for i, t in enumerate(lines)]


@unittest.skipIf(engine is None, "engine dependencies missing")
class DialogueContextTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        engine.reset_dialogue_context()
        patches = [mock.patch.object(engine, "_call_turbovec_llm", side_effect=self.fake_llm),
                   mock.patch.object(engine, "llm_available", return_value=True),
                   mock.patch.object(engine, "_google_translate_one", return_value="")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.eng = engine.HighPerformanceTranslationEngine()

    def fake_llm(self, payload, timeout=0, tag=""):
        user = payload["messages"][-1]["content"]
        if tag != "batch":
            return None
        self.calls.append(user)
        ids = re.findall(r"^ID: (\d+) \|", user, flags=re.M)
        reply = {i: f"第{len(self.calls)}批译文{i}号" for i in ids}
        return {"choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}],
                "usage": {"completion_tokens": 10}}

    def translate(self, lines, **kw):
        out, _ = self.eng.translate_batch(blocks(lines), source_lang="Japanese", **kw)
        return out

    def test_next_batch_sees_the_previous_lines(self):
        first = self.translate(LINES_A)
        self.assertNotIn("前文", self.calls[0])
        self.translate(LINES_B)
        prompt = self.calls[1]
        self.assertIn("前文", prompt)
        for src, dst in zip(LINES_A, first):
            self.assertIn(f"{src} → {dst}", prompt)
        self.assertLess(prompt.index("前文"), prompt.index("ID: 0 |"), "context comes before the new lines")
        self.assertEqual(len(re.findall(r"^ID: \d+ \|", prompt, flags=re.M)), len(LINES_B), "context lines get no ID")

    def test_chunks_of_one_call_share_context(self):
        self.translate(LINES_A + LINES_B, context_chunk_size=2)
        self.assertEqual(len(self.calls), 2)
        self.assertIn(LINES_A[1] + " → ", self.calls[1])

    def test_only_the_last_lines_are_kept(self):
        with mock.patch.object(engine, "TRANSLATE_CONTEXT_LINES", 1):
            self.translate(LINES_A)
            self.translate(LINES_B)
        self.assertIn(LINES_A[1] + " → ", self.calls[1])
        self.assertNotIn(LINES_A[0] + " → ", self.calls[1])

    def test_off_new_task_and_retranslation_have_no_context(self):
        with mock.patch.object(engine, "TRANSLATE_CONTEXT_LINES", 0):
            self.translate(LINES_A)
            self.translate(LINES_B)
        self.assertNotIn("前文", self.calls[1])
        self.translate(LINES_A, extra_hint="不要保留假名")            # language-check retry
        self.assertNotIn("前文", self.calls[2])
        engine.set_active_series("")                                   # next task
        self.translate(LINES_B)
        self.assertNotIn("前文", self.calls[3])

    def test_long_lines_are_cut(self):
        engine._remember_lines([("あ" * 200, "啊" * 200)])
        block = engine._context_prompt()
        self.assertIn("あ" * engine.CONTEXT_LINE_MAX_CHARS + " → ", block)
        self.assertNotIn("あ" * (engine.CONTEXT_LINE_MAX_CHARS + 1), block)


if __name__ == "__main__":
    unittest.main()
