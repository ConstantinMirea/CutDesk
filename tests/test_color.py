"""A1759: hermetic tests for visual.color and the visual MCP tools.

.cube files are written under tmp_path (folder name contains a space) and
``engine.config.get_config`` is monkeypatched to point ``[resources]
lut_dirs`` at them. No ffmpeg, no network, no GPU, no repo-root writes.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import visual.color as color


def _patch_lut_dirs(monkeypatch, *dirs):
    import engine.config as engine_config

    config = {"resources": {"lut_dirs": [str(d) for d in dirs]}}
    monkeypatch.setattr(engine_config, "get_config", lambda: config)


def _write_cube(directory, name, header):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(header + "\n0 0 0\n1 1 1\n", encoding="utf-8")
    return path


def _lut_dir(tmp_path, monkeypatch):
    directory = tmp_path / "lut dir"
    _write_cube(directory, "demo.cube", "LUT_3D_SIZE 2")
    _patch_lut_dirs(monkeypatch, directory)
    return directory


def test_lut_dirs_default_empty_from_config(monkeypatch):
    import engine.config as engine_config

    monkeypatch.setattr(engine_config, "get_config", lambda: {})
    assert color.lut_dirs() == []
    monkeypatch.setattr(engine_config, "get_config", lambda: {"resources": {}})
    assert color.lut_dirs() == []


def test_apply_lut_3d_builds_lut3d_filter(tmp_path, monkeypatch):
    directory = _lut_dir(tmp_path, monkeypatch)
    assert color.available_luts() == ["demo.cube"]
    assert color.lut_format(directory / "demo.cube") == "3d"
    target = {}
    result = color.apply_lut(target, "demo")
    expected = "lut3d=file='" + str(directory / "demo.cube").replace("\\", "/").replace(":", "\\:") + "'"
    assert result == expected
    assert target == {}
    assert color.apply_lut({}, "demo.cube") == expected


def test_apply_lut_1d_accepted(tmp_path, monkeypatch):
    directory = tmp_path / "lut dir"
    _write_cube(directory, "flat.cube", "LUT_1D_SIZE 2")
    _patch_lut_dirs(monkeypatch, directory)
    assert color.lut_format(directory / "flat.cube") == "1d"
    assert color.apply_lut({}, "flat").startswith("lut3d=file='")


def test_missing_lut_lists_available(tmp_path, monkeypatch):
    directory = _lut_dir(tmp_path, monkeypatch)
    with pytest.raises(LookupError) as excinfo:
        color.apply_lut({}, "missing")
    assert "demo.cube" in str(excinfo.value)
    empty = tmp_path / "empty luts"
    empty.mkdir()
    _patch_lut_dirs(monkeypatch, empty)
    with pytest.raises(LookupError) as excinfo:
        color.find_lut("missing")
    assert "none" in str(excinfo.value)


def test_adjust_defaults_return_null():
    assert color.adjust() == "null"


def test_adjust_combined_filter():
    assert color.adjust(exposure=1.0, contrast=1.2, saturation=0.5, temperature=4000) == (
        "eq=contrast=1.2:gamma=2:saturation=0.5,colortemperature=temperature=4000"
    )


def test_adjust_rejects_negative_saturation():
    with pytest.raises(ValueError, match="saturation"):
        color.adjust(saturation=-0.1)
    with pytest.raises(ValueError, match="contrast"):
        color.adjust(contrast=0.0)


def test_color_stage_runs_before_overlay(tmp_path, monkeypatch):
    _lut_dir(tmp_path, monkeypatch)
    assert color.STAGE_ORDER.index("color") < color.STAGE_ORDER.index("overlay")
    stage = color.build_color_stage("0:v", lut_name="demo", exposure=1.0)
    assert stage.startswith("[0:v]")
    assert stage.endswith("[colored]")
    assert "lut3d=file=" in stage
    assert color.build_color_stage("0:v") == "[0:v]null[colored]"


def test_visual_tools_registered():
    import cutdesk_mcp.tools as tools
    from cutdesk_mcp.tools_visual import _apply_lut

    assert "apply_lut" in tools.TOOLS
    assert "adjust_color" in tools.TOOLS
    assert "apply_lut" in tools.WRITE_TOOLS
    assert "adjust_color" in tools.WRITE_TOOLS
    for name in ("apply_lut", "adjust_color"):
        schema, _handler = tools.TOOLS[name]
        assert "dry_run" in schema.get("properties", {})
        assert schema.get("description")
    outcome = _apply_lut({"project_id": "p1", "lut_name": "demo", "dry_run": True})
    assert outcome["result"]["lut_name"] == "demo"
    assert outcome["note"]
