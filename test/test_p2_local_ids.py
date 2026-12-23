"""P2: each LLM batch uses short keys 1..n and the answers go back to the right blocks."""
import json
import re

import pytest


@pytest.fixture()
def engine(monkeypatch):
    from core import engine as e
    monkeypatch.setattr(e, "llm_available", lambda *a, **k: True)
    monkeypatch.setattr(e, "_google_translate_one", lambda *a, **k: "")   # no network
    return e


def run_batch(monkeypatch, engine, texts, reply_for):
    calls = []

    def fake_llm(payload, timeout=15.0, tag="llm"):
        calls.append(payload)
        user = payload["messages"][-1]["content"]
        pairs = re.findall(r"ID: (\d+) \| 原文: (.+)", user)
        content = json.dumps({k: reply_for(t) for k, t in pairs}, ensure_ascii=False)
        return {"choices": [{"message": {"content": content}}], "usage": {"completion_tokens": 1}}

    monkeypatch.setattr(engine, "_call_turbovec_llm", fake_llm)
    eng = engine.HighPerformanceTranslationEngine()
    blocks = [{"text": t} for t in texts]
    results, _ = eng.translate_batch(blocks, source_lang="Japanese", context_chunk_size=12)
    return results, calls


def test_keys_are_short_and_answers_map_back(monkeypatch, engine):
    texts = ["123", "こんにちは", "ドーン", "ありがとう", "またね"]
    table = {"こんにちは": "你好", "ありがとう": "谢谢", "またね": "再见"}
    results, calls = run_batch(monkeypatch, engine, texts, lambda t: table.get(t, "随便"))
    batch = [c for c in calls if c.get("response_format")]
    assert len(batch) == 1
    user = batch[0]["messages"][-1]["content"]
    keys = re.findall(r"ID: (\d+) \|", user)
    assert keys == [str(i) for i in range(1, len(keys) + 1)]          # 1..n, not block indices
    schema = batch[0]["response_format"].get("json_schema", {}).get("schema", {})
    if schema:
        assert sorted(schema["required"], key=int) == keys
    assert results[1] == "你好" and results[3] == "谢谢" and results[4] == "再见"


def test_unknown_keys_are_ignored(monkeypatch, engine):
    def fake_llm(payload, timeout=15.0, tag="llm"):
        return {"choices": [{"message": {"content": json.dumps({"99": "错的", "1": "你好"}, ensure_ascii=False)}}]}

    monkeypatch.setattr(engine, "_call_turbovec_llm", fake_llm)
    eng = engine.HighPerformanceTranslationEngine()
    results, _ = eng.translate_batch([{"text": "こんにちは"}], source_lang="Japanese")
    assert results == ["你好"]


def test_two_chunks_each_start_at_one(monkeypatch, engine):
    texts = [f"セリフ{i}です" for i in range(15)]
    results, calls = run_batch(monkeypatch, engine, texts, lambda t: "台词" + t[3:-2])
    batch = [c for c in calls if c.get("response_format")]
    assert len(batch) == 2
    for c in batch:
        assert re.findall(r"ID: (\d+) \|", c["messages"][-1]["content"])[0] == "1"
    assert results == ["台词" + str(i) for i in range(15)]
