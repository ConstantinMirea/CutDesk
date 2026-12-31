"""A1781: visual.overlay logo filter tests (scaled width form, geometry, escaping)."""

import importlib
import importlib.util
import types
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_real(module) -> bool:
    """True when the module is the genuine one, not a MagicMock stand-in."""
    import unittest.mock
    return not isinstance(module, unittest.mock.MagicMock)


def _load_from_file(name):
    """Load a real module from its source file, bypassing sys.modules."""
    path = ROOT / (name.replace(".", "/") + ".py")
    if not path.is_file():
        init = ROOT / name.replace(".", "/") / "__init__.py"
        if not init.is_file():
            module = types.ModuleType(name)
            module.__path__ = [str(ROOT / name.replace(".", "/"))]
            sys.modules[name] = module
            return module
        path = init
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    parent = name.rpartition(".")[0]
    if parent:
        existing = sys.modules.get(parent)
        if existing is None or not isinstance(getattr(existing, "__path__", None), list):
            sys.modules[parent] = _load_from_file(parent)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def _real_module(name):
    """Import the genuine module even when a previous test file left a
    MagicMock in sys.modules under that name (test_mcp_server patches the
    core modules globally in setup_module). The sys.modules entry is restored
    afterwards so later test files still see whatever was installed."""
    previous = sys.modules.get(name)
    sys.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
        if not _is_real(module):
            module = _load_from_file(name)
    finally:
        if previous is not None:
            sys.modules[name] = previous
    return module


_PRE_IMPORT_MODULES = dict(sys.modules)
_overlay = _real_module("visual.overlay")
build_overlay_filter = _overlay.build_overlay_filter
escape_filter_path = _overlay.escape_filter_path
overlay_geometry = _overlay.overlay_geometry
sys.modules.clear()
sys.modules.update(_PRE_IMPORT_MODULES)


def test_overlay_filter_uses_positional_scale_form():
    """The scale arg is positional (scale=300:-1), never the mixed scale=w= form."""
    fragment = build_overlay_filter(1080, 1920, "logo.png", "top-right")
    assert "scale=300:-1" in fragment
    assert "scale=w=" not in fragment


def test_overlay_filter_safe_zone_geometry():
    """The top-right logo lands at x=752:y=240 for the 9:16 preset."""
    assert overlay_geometry(1080, 1920) == {"width": 300, "x": 752, "y": 240}
    fragment = build_overlay_filter(1080, 1920, "logo.png", "top-right")
    assert "overlay=x=752:y=240" in fragment


def test_overlay_opacity_uses_colorchannelmixer():
    assert "colorchannelmixer=aa=0.5" in build_overlay_filter(
        1080, 1920, "logo.png", opacity=0.5
    )
    assert "colorchannelmixer=aa=1" in build_overlay_filter(
        1080, 1920, "logo.png", opacity=1.0
    )


def test_overlay_filter_escapes_movie_path():
    """Windows paths, UNC paths, spaces and quotes survive the filter escaping."""
    awkward = r"\\server\share\my logo's:clip.png"
    escaped = escape_filter_path(awkward)
    # Backslashes are doubled, the single quote escaped, colon and space escaped.
    assert escaped.startswith("\\\\\\\\")
    assert "\\'" in escaped and "\\:" in escaped and "\\ " in escaped
    fragment = build_overlay_filter(1080, 1920, awkward, "top-right")
    quoted = "'" + escaped.replace("'", "'\\''") + "'"
    assert quoted == _overlay.quote_filter_path(awkward)
    assert f"movie={quoted}," in fragment
    assert r"share\my" not in fragment  # the raw path never appears


def test_overlay_opacity_bounds():
    import pytest
    with pytest.raises(ValueError):
        build_overlay_filter(1080, 1920, "logo.png", opacity=1.5)
    with pytest.raises(ValueError):
        build_overlay_filter(1080, 1920, "logo.png", opacity=-0.1)


def test_overlay_geometry_all_positions():
    assert overlay_geometry(1080, 1920, "top-left") == {"width": 300, "x": 28, "y": 240}
    assert overlay_geometry(1080, 1920, "bottom-left") == {"width": 300, "x": 28, "y": 1592}
    assert overlay_geometry(1080, 1920, "bottom-right") == {"width": 300, "x": 752, "y": 1592}
    assert "overlay=x=28:y=1592" in build_overlay_filter(1080, 1920, "logo.png", "bottom-left")


_compose = _real_module("engine.compose")
_resolve_logo_path = _compose._resolve_logo_path
_get_preset = _real_module("presets.platforms").get_preset


def test_compose_logo_dict_explicit_path_and_manifest_primary():
    project = {"render_settings": {"logo": {"position": "bottom-left", "opacity": 0.5,
                                            "safe_zone": True, "path": "C:/brand/logo.png"}}}
    assert _resolve_logo_path(project) == "C:/brand/logo.png"
    # Explicit path wins over a conflicting manifest primary even when enabled.
    explicit_enabled = {
        "render_settings": {"logo": {"enabled": True, "position": "bottom-left",
                                     "opacity": 0.5, "safe_zone": True,
                                     "path": "C:/brand/logo.png"}},
        "_manifest": {"kit_path": "C:/kit", "logos": {"primary": "conflicting.png"}},
    }
    assert _resolve_logo_path(explicit_enabled) == "C:/brand/logo.png"
    manifest_project = {"render_settings": {"logo": {"enabled": True, "position": "top-left",
                                                     "opacity": 1.0, "safe_zone": True}},
                        "_manifest": {"kit_path": "C:/kit", "logos": {"primary": "logo.png"}}}
    assert _resolve_logo_path(manifest_project) == str(Path("C:/kit") / "logo.png")
    bare = {"render_settings": {"logo": {"enabled": True, "position": "top-right", "opacity": 0.5, "safe_zone": True}},
            "_manifest": None}
    assert _resolve_logo_path(bare) is None  # no dict-string fallback, no crash


def test_build_render_plan_timed_png_overlay_alongside_logo(tmp_path):
    """A timed PNG overlay keeps its -i input and time-bounded filter while
    the enabled explicit logo path resolves alongside it (C550/C557)."""
    import hashlib

    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"fake video bytes")
    overlay_path = tmp_path / "badge.png"
    overlay_path.write_bytes(b"fake png bytes")
    clip_ref = "clip-1"
    overlay_ref = "badge-1"
    assets = {
        clip_ref: {"path": str(clip_path),
                   "sha256": hashlib.sha256(clip_path.read_bytes()).hexdigest(),
                   "probe": {"duration": 5.0, "width": 1080, "height": 1920,
                             "audio_codec": None, "audio_channels": None}},
        overlay_ref: {"path": str(overlay_path),
                      "sha256": hashlib.sha256(overlay_path.read_bytes()).hexdigest(),
                      "probe": {"width": 300, "height": 200}},
    }
    project = {
        "name": "timed-overlay-logo", "preset": "shorts", "version": 1,
        "work_dir": str(tmp_path),
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [{
            "clip_id": "c1", "asset_ref": clip_ref,
            "src_in": 0.0, "src_out": 5.0, "tl_in": 0.0, "tl_out": 5.0}]}],
        "overlays": [{"overlay_id": "ov1", "asset_ref": overlay_ref,
                      "in": 1.0, "out": 2.0,
                      "transform": {"x": 100, "y": 200}}],
        "asset_refs": [], "schema_version": 1,
        "render_settings": {"logo": {"enabled": True, "position": "top-right",
                                     "opacity": 1.0, "safe_zone": True,
                                     "path": "C:/brand/logo.png"}},
        "_manifest": {"kit_path": "C:/kit", "logos": {"primary": "conflicting.png"}},
    }
    argv = _compose.build_render_plan(project, _get_preset("shorts"), assets,
                                      config={"prefer": "libx264"})
    # Timed PNG overlay: looped -i input with its file, then the bounded filter.
    assert "-loop" in argv
    assert str(overlay_path) in argv
    graph = argv[argv.index("-filter_complex") + 1]
    assert "overlay=x=100:y=200:enable='between(t,1,2)':eof_action=repeat" in graph
    # Logo precedence holds in the real plan: explicit path, not manifest primary.
    assert "C:/brand/logo.png" in argv
    assert "C:/kit/conflicting.png" not in argv
    assert "C:\\kit\\conflicting.png" not in argv


def test_movie_paths_are_single_quoted_in_both_builders():
    """CutDesk P1 FAT regression: both overlay builders embed the logo as
    movie='<escaped>' so a UNC path survives FFmpeg's filtergraph parser."""
    unc = r"\\FILESRV\Share\brand\shield-primary.png"
    expected = r"movie='\\\\FILESRV\\Share\\brand\\shield-primary.png',"
    assert expected in build_overlay_filter(1080, 1920, unc)
    graph = _overlay.build_render_filtergraph("[v0]", ("[voice]", "[music]"), 1080, 1920, unc)
    assert expected in graph
    assert r"movie=\\" not in graph  # never the unquoted form


def test_overlay_logo_uses_1920x1080_timeline_geometry():
    """A 1920x1080 timeline places the top-right logo inside 1920x1080."""
    class Timeline:
        width = 1920
        height = 1080
    geometry = overlay_geometry(1920, 1080, "top-right")
    assert geometry == {"width": 300, "x": 1592, "y": 28}
    assert 0 <= geometry["x"] and geometry["x"] + geometry["width"] <= 1920
    assert 0 <= geometry["y"] and geometry["y"] <= 1080
    fragment = _overlay.overlay_logo(Timeline(), "logo.png")
    assert "overlay=x=1592:y=28" in fragment
    assert "overlay=x=752:y=240" not in fragment
    assert "overlay=x=1592:y=28" in build_overlay_filter(1920, 1080, "logo.png", "top-right")


def test_overlay_geometry_landscape_top_right():
    assert overlay_geometry(1920, 1080, "top-right") == {"width": 300, "x": 1592, "y": 28}


def test_overlay_logo_uses_project_preset_frame(monkeypatch, tmp_path):
    import cutdesk_mcp.tools_core  # noqa: F401
    import cutdesk_mcp.tools_media  # noqa: F401
    import cutdesk_mcp.tools
    from project import store

    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    store.create_project("p", "youtube-1080")
    logo_path = str(tmp_path / "logo.png")
    # Patch the module the handler actually imports (the real
    # visual.overlay already bound on the visual package), not the
    # separately file-loaded _overlay object: patching only _overlay /
    # sys.modules leaves the handler calling the unpatched module.
    monkeypatch.setattr("visual.overlay.load_brand_manifest",
                        lambda: {"logos": {"primary": "logo.png"}})
    monkeypatch.setattr("visual.overlay.resolve_logo_path",
                        lambda manifest, key: logo_path)
    result = cutdesk_mcp.tools.TOOLS["overlay_logo"][1]({"project_id": "p"})["result"]
    assert "overlay=x=1592:y=28" in result["filter"]
    assert "scale=300:-1" in result["filter"]
