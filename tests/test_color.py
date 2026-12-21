"""A1759: hermetic tests for visual.color and the visual MCP tools.

.cube files are written under ``tmp_path`` (in a folder with a space);
``engine.config.get_config`` is monkeypatched to return the temp
``[resources] lut_dirs``. No ffmpeg, no network, no GPU, no repo-root writes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import engine.config
from visual import color


@pytest.fixture()
def lut_root(tmp_path, monkeypatch):
    """A temp LUT folder with a space in its name, served via get_config."""
    root = tmp_path / "my luts"
    root.mkdir()
    monkeypatch.setattr(
        engine.config, "get_config",
        lambda: {"resources": {"lut_dirs": [str(root)]}},
    )
    return root


def _write_cube(path, size_line):
    path.write_text("# demo\n" + size_line + "\n0.0 0.0 0.0\n", encoding="utf-8")
    return path


def test_lut_dirs_default_empty_from_config(monkeypatch):
    monkeypatch.setattr(engine.config, "get_config", lambda: {})
    assert color.lut_dirs() == []


def test_apply_lut_3d_builds_lut3d_filter(lut_root):
    _write_cube(lut_root / "demo.cube", "LUT_3D_SIZE 2")
    target = {"label": "0:v"}
    result = color.apply_lut(target, "demo")
    assert result.startswith("lut3d=file='")
    assert result.endswith("'")
    assert "my luts" in result
    assert "demo.cube" in result
    assert target == {"label": "0:v"}


def test_apply_lut_1d_accepted(lut_root):
    _write_cube(lut_root / "demo.cube", "LUT_1D_SIZE 2")
    result = color.apply_lut({}, "demo")
    assert result.startswith("lut3d=file='")
    assert "demo.cube" in result


def test_missing_lut_lists_available(lut_root):
    _write_cube(lut_root / "demo.cube", "LUT_3D_SIZE 2")
    with pytest.raises(LookupError) as excinfo:
        color.apply_lut({}, "missing")
    assert "demo.cube" in str(excinfo.value)


def test_missing_lut_lists_none_on_empty_dir(lut_root):
    with pytest.raises(LookupError) as excinfo:
        color.apply_lut({}, "missing")
    assert "none" in str(excinfo.value)


def test_available_luts_sorted_deduplicated(lut_root):
    _write_cube(lut_root / "zeta.cube", "LUT_3D_SIZE 2")
    _write_cube(lut_root / "alpha.cube", "LUT_1D_SIZE 2")
    assert color.available_luts() == ["alpha.cube", "zeta.cube"]


def test_adjust_defaults_return_null():
    assert color.adjust() == "null"


def test_adjust_combined_filter():
    assert color.adjust(exposure=1.0, contrast=1.2, saturation=0.5, temperature=4000) == (
        "eq=contrast=1.2:gamma=2:saturation=0.5,colortemperature=temperature=4000"
    )


def test_adjust_rejects_negative_saturation():
    with pytest.raises(ValueError, match="saturation must be 0 or greater"):
        color.adjust(saturation=-1.0)


def test_adjust_rejects_non_positive_contrast():
    with pytest.raises(ValueError, match="contrast must be greater than 0"):
        color.adjust(contrast=0.0)


def test_apply_lut_rejects_non_dict_target():
    with pytest.raises(TypeError, match="apply_lut target must be the clip or track dict"):
        color.apply_lut("0:v", "demo")


def test_apply_lut_requires_lut_name(lut_root):
    with pytest.raises(ValueError, match="lut_name is required"):
        color.apply_lut({}, "")


def test_lut_format_requires_size_header(lut_root):
    _write_cube(lut_root / "bad.cube", "TITLE \"bad\"")
    with pytest.raises(ValueError, match="LUT_1D_SIZE or LUT_3D_SIZE"):
        color.lut_format(lut_root / "bad.cube")


def test_color_stage_runs_before_overlay(lut_root):
    assert color.STAGE_ORDER.index("color") < color.STAGE_ORDER.index("overlay")
    _write_cube(lut_root / "demo.cube", "LUT_3D_SIZE 2")
    stage = color.build_color_stage("0:v", lut_name="demo", contrast=1.2)
    assert stage.startswith("[0:v]")
    assert stage.endswith("[colored]")
    assert "eq=contrast=1.2" in stage
    assert "lut3d=file='" in stage
    assert color.build_color_stage() == "[0:v]null[colored]"


def test_visual_tools_registered():
    import cutdesk_mcp.tools
    import cutdesk_mcp.tools_visual

    for name in ("apply_lut", "adjust_color"):
        assert name in cutdesk_mcp.tools.TOOLS
        assert name in cutdesk_mcp.tools.WRITE_TOOLS
        schema = cutdesk_mcp.tools.TOOLS[name][0]
        assert "dry_run" in schema.get("properties", {})
        assert schema.get("description")
    outcome = cutdesk_mcp.tools_visual._apply_lut(
        {"project_id": "p1", "lut_name": "demo", "dry_run": True}
    )
    assert "result" in outcome and "note" in outcome
    assert outcome["result"]["project_id"] == "p1"
    outcome = cutdesk_mcp.tools_visual._adjust_color(
        {"project_id": "p1", "contrast": 1.2, "dry_run": True}
    )
    assert "result" in outcome and "note" in outcome
