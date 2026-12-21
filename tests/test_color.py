"""A1759: tests for colour LUTs, exposure and saturation (visual.color).

Hermetic: .cube files are written under ``tmp_path`` (in a folder with a
space) and ``engine.config.get_config`` is monkeypatched to point
``[resources] lut_dirs`` at them. No ffmpeg, no network, no GPU.
"""

import pytest

from engine import config as engine_config
from visual import color


def _patch_lut_dirs(monkeypatch, dirs):
    monkeypatch.setattr(
        engine_config,
        "get_config",
        lambda: {"resources": {"lut_dirs": [str(directory) for directory in dirs]}},
    )


def _write_cube(path, header_line, data_line="0.0 0.0 0.0"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# demo LUT\n" + header_line + "\n" + data_line + "\n", encoding="utf-8")
    return path


@pytest.fixture
def lut_dir(tmp_path):
    directory = tmp_path / "my lut dir"
    _write_cube(directory / "demo.cube", "LUT_3D_SIZE 2")
    _write_cube(directory / "flat.cube", "LUT_1D_SIZE 2", "0.0 0.0 0.0")
    return directory


def test_lut_dirs_default_empty_from_config(monkeypatch):
    monkeypatch.setattr(engine_config, "get_config", lambda: {})
    assert color.lut_dirs() == []


def test_apply_lut_3d_builds_lut3d_filter(lut_dir, monkeypatch):
    _patch_lut_dirs(monkeypatch, [lut_dir])
    target = {"label": "0:v"}
    result = color.apply_lut(target, "demo")
    assert result.startswith("lut3d=file='")
    assert result.endswith("'")
    assert "demo.cube" in result
    assert "\\" not in result  # backslashes become forward slashes
    assert "\\:" in result  # the drive colon is escaped
    assert target == {"label": "0:v"}  # target is not modified


def test_apply_lut_1d_accepted(lut_dir, monkeypatch):
    _patch_lut_dirs(monkeypatch, [lut_dir])
    result = color.apply_lut({}, "flat")
    assert result.startswith("lut3d=file='")
    assert "flat.cube" in result
    assert color.lut_format(lut_dir / "flat.cube") == "1d"
    assert color.lut_format(lut_dir / "demo.cube") == "3d"


def test_missing_lut_lists_available(tmp_path, monkeypatch):
    directory = tmp_path / "luts with space"
    _write_cube(directory / "demo.cube", "LUT_3D_SIZE 2")
    _patch_lut_dirs(monkeypatch, [directory])
    with pytest.raises(LookupError) as excinfo:
        color.find_lut("missing")
    assert "demo.cube" in str(excinfo.value)

    empty = tmp_path / "empty luts"
    empty.mkdir()
    _patch_lut_dirs(monkeypatch, [empty])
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


def test_adjust_rejects_non_positive_contrast():
    with pytest.raises(ValueError, match="contrast"):
        color.adjust(contrast=0.0)


def test_color_stage_runs_before_overlay(lut_dir, monkeypatch):
    _patch_lut_dirs(monkeypatch, [lut_dir])
    assert color.STAGE_ORDER.index("color") < color.STAGE_ORDER.index("overlay")
    stage = color.build_color_stage("0:v", lut_name="demo", contrast=1.2)
    assert stage.startswith("[0:v]")
    assert stage.endswith("[colored]")
    assert "eq=contrast=1.2" in stage
    assert "lut3d=" in stage
    assert color.build_color_stage("0:v", contrast=1.2) == "[0:v]eq=contrast=1.2[colored]"
    assert color.build_color_stage("0:v") == "[0:v]null[colored]"


def test_visual_tools_registered():
    import cutdesk_mcp.tools as tools_module
    from cutdesk_mcp import tools_visual

    for name in ("apply_lut", "adjust_color"):
        assert name in tools_module.TOOLS
        assert name in tools_module.WRITE_TOOLS
        schema = tools_module.TOOLS[name][0]
        assert "dry_run" in schema.get("properties", {})
        assert schema.get("description")

    result = tools_visual._apply_lut({"project_id": "p1", "lut_name": "demo", "dry_run": True})
    assert "result" in result and "note" in result
    assert result["result"]["lut_name"] == "demo"

    adjusted = tools_visual._adjust_color(
        {"project_id": "p1", "contrast": 1.2, "dry_run": True}
    )
    assert "result" in adjusted and "note" in adjusted
    assert adjusted["result"]["contrast"] == 1.2
