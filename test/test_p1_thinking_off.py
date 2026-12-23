"""P1: every LLM request asks Qwen not to think; a server that rejects the field still works."""
import pytest


@pytest.fixture()
def engine(monkeypatch):
    from core import engine as e
    monkeypatch.setattr(e, "_NO_THINK_OK", True)
    monkeypatch.setattr(e, "_get_llama_api_key", lambda: None)
    return e


def fake_server(monkeypatch, engine, answers):
    """answers(payload) -> status. Records every payload sent."""
    sent = []

    def _stream_chat(url, payload, headers, timeout):
        sent.append(payload)
        status = answers(payload)
        data = {"choices": [{"message": {"content": "{}"}}], "usage": {"completion_tokens": 3}}
        return status, (data if status == 200 else None)

    monkeypatch.setattr(engine, "_stream_chat", _stream_chat)
    return sent


def test_request_turns_thinking_off_without_touching_caller_payload(monkeypatch, engine):
    sent = fake_server(monkeypatch, engine, lambda p: 200)
    payload = {"model": "m", "messages": []}
    assert engine._call_turbovec_llm_raw(payload) is not None
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in payload


def test_server_rejecting_the_field_falls_back_once_and_remembers(monkeypatch, engine):
    sent = fake_server(monkeypatch, engine, lambda p: 400 if "chat_template_kwargs" in p else 200)
    assert engine._call_turbovec_llm_raw({"model": "m", "messages": []}) is not None
    assert [("chat_template_kwargs" in p) for p in sent] == [True, False]
    assert engine._NO_THINK_OK is False
    sent.clear()
    engine._call_turbovec_llm_raw({"model": "m", "messages": []})
    assert [("chat_template_kwargs" in p) for p in sent] == [False]


def test_other_400_keeps_the_field_and_reports_400(monkeypatch, engine):
    fake_server(monkeypatch, engine, lambda p: 400)      # e.g. json_schema not supported
    assert engine._call_turbovec_llm_raw({"model": "m", "messages": []}) is None
    assert engine._TLS.last_status == 400
    assert engine._NO_THINK_OK is True


def test_caller_supplied_template_kwargs_win(monkeypatch, engine):
    sent = fake_server(monkeypatch, engine, lambda p: 200)
    engine._call_turbovec_llm_raw({"model": "m", "messages": [], "chat_template_kwargs": {"enable_thinking": True}})
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": True}
