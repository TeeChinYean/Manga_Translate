"""Item 4 + 5: proper-noun auto discovery removed (existing .auto.json still used as hints),
unused imports / variables removed (ruff F clean)."""
import json
import re
import shutil
import subprocess

import pytest

from test_p2_local_ids import run_batch


@pytest.fixture()
def engine(monkeypatch):
    from core import engine as e
    monkeypatch.setattr(e, "llm_available", lambda *a, **k: True)
    monkeypatch.setattr(e, "_google_translate_one", lambda *a, **k: "")
    return e


def test_discovery_code_is_gone(engine):
    for name in ("AUTO_PROPER_NOUNS_ENABLED", "_extract_proper_nouns_from_batch",
                 "_filter_discovered_terms", "_save_auto_terms"):
        assert not hasattr(engine, name), name


def test_one_llm_call_per_batch(monkeypatch, engine):
    monkeypatch.setenv("AUTO_PROPER_NOUNS", "1")      # the old switch no longer adds a call
    results, calls = run_batch(monkeypatch, engine, ["こんにちは", "ありがとう"], lambda t: "你好")
    assert len(calls) == 1 and results == ["你好", "你好"]


def test_existing_auto_terms_are_still_prompt_hints(monkeypatch, engine):
    monkeypatch.setattr(engine, "_AUTO_TERMS", {"アルフ": "阿尔夫"})
    monkeypatch.setattr(engine, "_PROPER_NOUNS", {})
    _, calls = run_batch(monkeypatch, engine, ["アルフが来た"], lambda t: "阿尔夫来了")
    prompt = json.dumps(calls[0]["messages"], ensure_ascii=False)
    assert "アルフ" in prompt and "阿尔夫" in prompt


@pytest.mark.skipif(not shutil.which("ruff"), reason="ruff not installed")
def test_no_unused_imports_or_names(app_dir):
    out = subprocess.run(["ruff", "check", "--isolated", "--select", "F", "--output-format", "concise", "."],
                         cwd=app_dir, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


def test_main_imports_sys_once(app_dir):
    src = open(f"{app_dir}/main.py", encoding="utf-8").read()
    assert len(re.findall(r"^import sys$", src, re.M)) == 1
