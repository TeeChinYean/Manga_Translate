"""B1-B4: requirements, pymupdf import name, dead numeric passthrough, unused names."""
import re
import subprocess


def test_requirements_list_manga_ocr_and_pin_pymupdf(app_dir):
    req = open(f"{app_dir}/requirements.txt", encoding="utf-8").read()
    assert re.search(r"^manga-ocr>=", req, re.M)
    m = re.search(r"^pymupdf==(\d+)\.(\d+)\.(\d+)", req, re.M)       # exported from uv.lock
    assert m and (1, 24, 3) <= tuple(map(int, m.groups())) < (3,)
    pyproject = open(f"{app_dir}/../pyproject.toml", encoding="utf-8").read()
    assert '"pymupdf>=1.24.3,<3"' in pyproject and '"manga-ocr>=0.1.14"' in pyproject


def test_no_module_imports_the_deprecated_fitz_name(app_dir):
    out = subprocess.run(["git", "grep", "-nE", r"^\s*(import fitz|from fitz)", "--", "*.py"],
                         cwd=app_dir, capture_output=True, text=True).stdout
    assert out.strip() == "", out


def test_numbers_are_never_translated_or_erased(monkeypatch):
    from core import engine as e
    monkeypatch.setattr(e, "llm_available", lambda *a, **k: True)
    monkeypatch.setattr(e, "_google_translate_one", lambda *a, **k: "")
    monkeypatch.setattr(e, "_call_turbovec_llm", lambda p, timeout=0, tag="": {
        "choices": [{"message": {"content": "{}"}}]})
    for text in ("12", "123", "2024"):
        results, _ = e.HighPerformanceTranslationEngine().translate_batch([{"text": text}], source_lang="Japanese")
        assert results == [""]
        assert not e.will_translate(text, "Japanese")
    src = open(e.__file__, encoding="utf-8").read()
    assert "Numeric Passthrough" not in src


def test_removed_unused_names(app_dir):
    main = open(f"{app_dir}/main.py", encoding="utf-8").read()
    assert "render_tasks" not in main
    assert main.count("import pymupdf as fitz") == 1
    renderer = open(f"{app_dir}/core/renderer.py", encoding="utf-8").read()
    assert not re.search(r"^import sys$", renderer, re.M)
