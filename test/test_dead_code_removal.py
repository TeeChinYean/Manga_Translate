"""The removed legacy / hidden code stays removed and nothing still depends on it."""
import os
import re
import subprocess

REMOVED_FILES = [
    "Program.cs", "PdfTranslate.Native.cs", "NativeEngine", "PdfTranslate.CSharp", "setup_csharp_env.sh",
    "core/pipeline.py", "core/llm_filter.py", "setup_ollama_env.sh", "mit_config.json",
    "config/trtllm_config.json",
]


def test_removed_files_are_gone(app_dir):
    for rel in REMOVED_FILES:
        assert not os.path.exists(os.path.join(app_dir, rel)), rel


def test_nothing_imports_removed_modules(app_dir):
    out = subprocess.run(["git", "grep", "-nE", r"(from core\.(pipeline|llm_filter)|import core\.(pipeline|llm_filter)\b|\.render_preview_images\(|\.render_translated_pdf\(|preview/render)",
                          "--", "*.py", "*.html"], cwd=app_dir, capture_output=True, text=True)
    assert out.stdout.strip() == "", out.stdout


def test_index_page_loads_without_tuning_panel(client):
    r = client.get("/")
    assert r.status_code == 200
    for gone in ("tuningSidebar", "openSidebarBtn", "/api/v1/preview/render", "fetchPreview"):
        assert gone not in r.text
    # uploads still send the old panel's default parameters
    for field in ("ink_thresh", "dilate_iter", "max_stroke_ratio", "font_scale"):
        assert f"tuningParams.{field}" in r.text
    assert re.search(r"const tuningParams = \{ ink_thresh: 95, dilate_iter: 2, max_stroke_ratio: 0\.35, font_scale: 1\.00 \}", r.text)


def test_preview_route_removed(main_module):
    paths = {getattr(r, "path", "") for r in main_module.app.routes}
    assert "/api/v1/preview/render" not in paths
    for kept in ("/api/v1/translate/upload", "/api/v1/edit/open", "/api/v1/edit/fontsize", "/api/v1/fonts"):
        assert kept in paths


def test_pipeline_modes_unchanged_behaviour(main_module):
    m = main_module
    assert m.PIPELINE_MODES == ("auto", "overlap", "overlap_render", "serial")
    assert not hasattr(m, "AUTO_OVERLAP_MIN_PAGES") and not hasattr(m, "AUTO_GPU_MODE")
    for mode in ("auto", "stream", "overlap", "anything"):
        assert m.resolve_pipeline_mode(mode, 5) == "overlap"
        assert m.resolve_pipeline_mode(mode, 50) == "overlap"
    assert m.resolve_pipeline_mode("serial", 5) == "serial"
    assert m.resolve_pipeline_mode("overlap_render", 5) == "overlap_render"


def test_mode_dropdown_has_no_duplicate_options(client):
    html = client.get("/").text
    select = html[html.index('id="pipelineMode"'):]
    select = select[:select.index("</select>")]
    opts = re.findall(r'<option value="([a-z_]+)"', select)
    assert opts == ["auto", "serial", "overlap_render"]
