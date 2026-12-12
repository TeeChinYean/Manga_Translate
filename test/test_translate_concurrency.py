"""Several translation calls in flight (one per llama-server slot): pipeline and dialogue context."""
import asyncio
import json
import os
import re
import threading
import unittest
from unittest import mock

import helpers  # noqa: F401
from core.async_stages import run_three_stage_pipeline

try:
    from core import engine
except ImportError:
    engine = None


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, pages=8, concurrency=1, batch_lines=2, fail_on=None, call_seconds=0.02):
        log = {"now": 0, "peak": 0, "starts": [], "rendered": [], "taken_while_busy": 0, "taken": 0}

        async def source():
            for n in range(1, pages + 1):
                yield {"page_num": n}
                log["taken"] = n

        async def call(batch):
            log["starts"].append([p["page_num"] for p in batch])
            log["now"] += 1
            log["peak"] = max(log["peak"], log["now"])
            taken = log["taken"]
            await asyncio.sleep(call_seconds / len(log["starts"]))        # later calls finish sooner
            if concurrency == 1:
                log["taken_while_busy"] = max(log["taken_while_busy"], log["taken"] - taken)
            log["now"] -= 1
            if fail_on in [p["page_num"] for p in batch]:
                raise RuntimeError("llm down")
            return [p for p in batch if p["page_num"] != 3]               # page 3: nothing to render

        async def one(page):
            out = await call([page])
            return out[0] if out else None

        async def render(page):
            log["rendered"].append(page["page_num"])

        asyncio.run(run_three_stage_pipeline(
            source(), one, render, queue_size=3, translate_concurrency=concurrency,
            translate_batch=call if batch_lines else None, batch_lines=batch_lines))
        return log

    def test_one_call_at_a_time_by_default(self):
        log = self.run_pipeline(concurrency=1)
        self.assertEqual(log["peak"], 1)
        self.assertEqual(log["starts"], [[1, 2], [3, 4], [5, 6], [7, 8]])
        self.assertEqual(sorted(log["rendered"]), [1, 2, 4, 5, 6, 7, 8])
        # queue of 3 + the page the producer is holding: the translator takes nothing while it is busy
        self.assertLessEqual(log["taken_while_busy"], 4)

    def test_two_calls_overlap_and_start_in_reading_order(self):
        log = self.run_pipeline(concurrency=2)
        self.assertEqual(log["peak"], 2)
        self.assertEqual(log["starts"], [[1, 2], [3, 4], [5, 6], [7, 8]])
        self.assertEqual(sorted(log["rendered"]), [1, 2, 4, 5, 6, 7, 8], "every page once, whatever the finish order")

    def test_never_more_than_the_limit(self):
        self.assertEqual(self.run_pipeline(pages=12, concurrency=3, batch_lines=1)["peak"], 3)

    def test_per_page_mode(self):
        log = self.run_pipeline(concurrency=2, batch_lines=0)
        self.assertEqual(log["peak"], 2)
        self.assertEqual(log["starts"], [[n] for n in range(1, 9)])
        self.assertEqual(sorted(log["rendered"]), [1, 2, 4, 5, 6, 7, 8])

    def test_a_failed_call_stops_the_pipeline(self):
        for concurrency in (1, 2):
            with self.assertRaisesRegex(RuntimeError, "llm down"):
                self.run_pipeline(concurrency=concurrency, fail_on=4)

    def test_last_short_batch_is_translated(self):
        log = self.run_pipeline(pages=5, concurrency=2)
        self.assertEqual(log["starts"][-1], [5])
        self.assertEqual(sorted(log["rendered"]), [1, 2, 4, 5])


LINES = [["今日はいい天気ですね", "そうだね、散歩に行こうか"],
         ["どこへ行くつもりなの", "川のほうまで歩いてみよう"],
         ["それは楽しそうだ", "お弁当も持っていこう"]]


@unittest.skipIf(engine is None, "engine dependencies missing")
class ContextTests(unittest.TestCase):
    def setUp(self):
        self.prompts = {}
        self.second_started = threading.Event()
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
        batch = next(k for k, lines in enumerate(LINES) if lines[0] in user.split("ID: 0 |")[1])
        self.prompts[batch] = user
        if batch == 0:
            self.second_started.wait(5)                     # batch 0 is still running when batch 1 starts
        if batch == 1:
            self.second_started.set()
        ids = re.findall(r"^ID: (\d+) \|", user, flags=re.M)
        return {"choices": [{"message": {"content": json.dumps({i: f"第{batch}批{i}号" for i in ids}, ensure_ascii=False)}}],
                "usage": {"completion_tokens": 10}}

    def translate(self, batch):
        return self.eng.translate_batch([{"id": i, "text": t} for i, t in enumerate(LINES[batch])],
                                        source_lang="Japanese")[0]

    def test_a_batch_started_meanwhile_sees_the_source_lines_before_it(self):
        first = threading.Thread(target=self.translate, args=(0,))
        first.start()
        while 0 not in self.prompts:
            pass
        self.translate(1)                                    # finishes before batch 0
        first.join(5)
        head = self.prompts[1].split("ID: 0 |")[0]
        self.assertIn("正在翻译", head)
        for line in LINES[0]:
            self.assertIn(line, head)
            self.assertNotIn(line + " →", head, "no translation yet")
        self.assertEqual(len(re.findall(r"^ID: \d+ \|", self.prompts[1], flags=re.M)), 2, "context lines get no ID")

        self.translate(2)                                    # both are done now
        head = self.prompts[2].split("ID: 0 |")[0]
        self.assertNotIn("正在翻译", head)
        order = [head.index(line + " → ") for line in LINES[0] + LINES[1]]
        self.assertEqual(order, sorted(order), "reading order, not finish order")

    def test_untranslated_lines_are_forgotten(self):
        text, handle = engine._context_begin(["あいう", "えお"])
        self.assertEqual(text, "")
        self.assertIn("あいう", engine._context_prompt())
        engine._context_end(handle, ["", "诶哦"])
        block = engine._context_prompt()
        self.assertNotIn("あいう", block)
        self.assertIn("えお → 诶哦", block)
        engine._context_end(engine._context_begin(["かきく"])[1])       # chunk failed and is split
        self.assertNotIn("かきく", engine._context_prompt())

    def test_off(self):
        with mock.patch.object(engine, "TRANSLATE_CONTEXT_LINES", 0):
            self.assertEqual(engine._context_begin(["あいう"]), ("", []))
            self.assertEqual(engine._context_prompt(), "")


class SettingTests(unittest.TestCase):
    def test_one_call_per_llm_slot(self):
        try:
            import main
        except Exception as e:                                        # pragma: no cover
            self.skipTest(f"main not importable: {e}")
        from core import llama_local
        # (GPU found, environment) -> calls in flight
        cases = [(False, {}, 1), (True, {}, 2), (True, {"LLAMA_SLOTS": "1"}, 1), (False, {"LLAMA_SLOTS": "2"}, 2),
                 (True, {"TRANSLATE_CONCURRENCY": "1"}, 1), (False, {"TRANSLATE_CONCURRENCY": "3"}, 3),
                 (False, {"TRANSLATE_CONCURRENCY": "x"}, 1), (True, {"LLAMA_SLOTS": "x"}, 2), (False, {"LLAMA_SLOTS": "9"}, 4)]
        for gpu, env, expected in cases:
            clean = {k: v for k, v in os.environ.items() if k not in ("LLAMA_SLOTS", "TRANSLATE_CONCURRENCY")}
            with mock.patch.dict(os.environ, {**clean, **env}, clear=True), \
                    mock.patch("core.hardware.gpu_available", return_value=gpu):
                self.assertEqual(main.translate_concurrency(), expected, (gpu, env))
                if "TRANSLATE_CONCURRENCY" not in env:
                    cmd = llama_local.build_cmd("srv", "m.gguf", 8192)
                    self.assertEqual(cmd[cmd.index("--parallel") + 1], str(expected), "one server slot per call")


if __name__ == "__main__":
    unittest.main()
