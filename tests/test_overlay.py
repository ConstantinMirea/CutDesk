"""A1781: visual.overlay logo filter tests (positional scale form, geometry, escaping)."""

import importlib
import importlib.util
import types
from pathlib import Path
import sys

import pytest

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
            # A namespace package (e.g. engine/): create a real package module.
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
    MagicMock in sys.modules under that name. The sys.modules entry is
    restored afterwards so later test files still see whatever was installed."""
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
    """Windows paths, UNC paths and quotes survive the filter escaping."""
    awkward = r"\\server\share\my logo's:clip.png"
    escaped = escape_filter_path(awkward)
    # Single-quoted; backslashes doubled, the quote and the colon escaped.
    assert escaped.startswith("'") and escaped.endswith("'")
    assert "\\\\" in escaped and "\\'" in escaped and "\\:" in escaped
    fragment = build_overlay_filter(1080, 1920, awkward, "top-right")
    assert f"movie={escaped}," in fragment
    assert r"share\my" not in fragment  # the raw path never appears


def test_overlay_opacity_bounds():
    with pytest.raises(ValueError):
        build_overlay_filter(1080, 1920, "logo.png", opacity=1.5)
    with pytest.raises(ValueError):
        build_overlay_filter(1080, 1920, "logo.png", opacity=-0.1)