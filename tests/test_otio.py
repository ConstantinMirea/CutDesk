"""A1899: hermetic tests for engine.otio_export and the export_otio MCP tool.

Uses the real installed opentimelineio 0.18.1; only the missing-package
test injects ``sys.modules["opentimelineio"] = None``.
"""

import sys
from pathlib import Path

import opentimelineio as otio
import pytest

from engine.otio_export import OtioExportError, compare_roundtrip, export_otio, import_otio



# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _project(tmp_path):
    return {
        "name": "Demo",
        "fps": 25.0,
        "assets": {},
        "tracks": [
            {
                "track_id": "v1",
                "kind": "video",
                "clips": [
                    {"clip_id": "c1", "asset_ref": str(tmp_path / "a.mp4"),
                     "src_in": 1.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 2.0},
                    {"clip_id": "c2", "asset_ref": str(tmp_path / "b.mp4"),
                     "src_in": 0.5, "src_out": 2.5, "tl_in": 3.0, "tl_out": 5.0},
                ],
            },
            {
                "track_id": "a1",
                "kind": "audio",
                "clips": [
                    {"clip_id": "a1-clip", "asset_ref": str(tmp_path / "audio.wav"),
                     "src_in": 0.0, "src_out": 4.0, "tl_in": 0.0, "tl_out": 4.0},
                ],
            },
        ],
        "markers": [
            {"name": "intro", "frame": 25},
            {"name": "half", "seconds": 1.0},
        ],
    }


@pytest.fixture
def project(tmp_path):
    return _project(tmp_path)


# ---------------------------------------------------------------------------
# Export / round-trip
# ---------------------------------------------------------------------------

def test_roundtrip_two_track_project_at_fps_25(project, tmp_path):
    out = tmp_path / "demo.otio"
    export_otio(project, out, fps=25.0)
    timeline = otio.adapters.read_from_file(str(out))
    assert timeline.name == "Demo"
    assert len(timeline.tracks) == 2
    all_markers = [m for track in timeline.tracks for m in track.markers]
    assert len(all_markers) == 2
    clips = []
    for track in timeline.tracks:
        clips.extend(child for child in track
                     if isinstance(child, otio.schema.Clip))
    assert len(clips) == 3
    assert timeline.tracks[0].kind == otio.schema.Track.Kind.Video
    assert timeline.tracks[1].kind == otio.schema.Track.Kind.Audio
    by_name = {clip.name: clip for clip in clips}
    assert by_name["c1"].source_range.start_time.value == pytest.approx(25)
    assert by_name["c1"].source_range.duration.value == pytest.approx(50)
    assert by_name["c2"].source_range.start_time.value == pytest.approx(12.5)
    assert by_name["c2"].source_range.duration.value == pytest.approx(50)
    assert by_name["a1-clip"].source_range.start_time.value == pytest.approx(0)
    assert by_name["a1-clip"].source_range.duration.value == pytest.approx(100)
    assert timeline.duration().value == pytest.approx(125)
    assert all_markers[0].marked_range.start_time.value == 25
    assert all_markers[1].marked_range.start_time.value == 25

    imported = import_otio(out)
    assert imported["tracks"] == 2
    assert imported["clips"] == 3
    assert imported["markers"] == 2
    video_track = imported["timeline"].tracks[0]
    assert video_track.kind == "Video"
    first = list(video_track)[0]
    assert first.name == "c1"
    assert first.source_range.start_time.value == pytest.approx(1.0 * 25.0)
    assert first.source_range.duration.value == pytest.approx((3.0 - 1.0) * 25.0)
    assert first.media_reference.target_url == str(tmp_path / "a.mp4")
    assert imported["timeline"].tracks[1].kind == "Audio"
    imported_markers = [m for track in imported["timeline"].tracks for m in track.markers]
    assert imported_markers[1].marked_range.start_time.value == 25

    result = compare_roundtrip(project, out, fps=25.0)
    assert result["ok"] is True, result["differences"]
    assert result["differences"] == []


def test_export_otio_result_shape(project, tmp_path):
    result = export_otio(project, tmp_path / "demo.otio", fps=25.0)
    assert result["path"] == str(tmp_path / "demo.otio")
    assert result["fps"] == 25.0
    assert result["tracks"] == 2
    assert result["clips"] == 3
    assert result["warnings"] == []
    assert result["not_representable"] == []
    assert "not representable: none" in result["note"]


def test_missing_opentimelineio_raises_not_configured(monkeypatch, project, tmp_path):
    monkeypatch.setitem(sys.modules, "opentimelineio", None)
    with pytest.raises(OtioExportError) as excinfo:
        export_otio(project, tmp_path / "demo.otio", fps=25.0)
    message = str(excinfo.value)
    assert "not configured: opentimelineio is not installed" in message
    assert "opentimelineio" in message


def test_project_with_no_clips_raises(tmp_path):
    empty = {"name": "Empty", "tracks": [{"track_id": "v1", "kind": "video", "clips": []}]}
    with pytest.raises(OtioExportError) as excinfo:
        export_otio(empty, tmp_path / "demo.otio")
    message = str(excinfo.value)
    assert "Empty" in message
    assert "has no clips" in message


def test_output_inside_media_root_raises(project, tmp_path,
                                         reset_cached_state, monkeypatch):
    from engine import config as engine_config

    media = tmp_path / "media"
    base = tmp_path / "config.toml"
    local = tmp_path / "config.local.toml"
    base.write_text('[server]\nport = 8003\n', encoding="utf-8")
    local.write_text("[paths]\nmedia_roots = ['{}']\n".format(media), encoding="utf-8")
    engine_config.CONFIG_PATH = base
    engine_config.LOCAL_CONFIG_PATH = local
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    try:
        engine_config.reload()
        assert engine_config.media_roots() == [str(media)]
        with pytest.raises(OtioExportError) as excinfo:
            export_otio(project, media / "demo.otio", fps=25.0)
    finally:
        reset_cached_state()
    assert "inside the media root" in str(excinfo.value)
    assert "[paths] media_roots" in str(excinfo.value)


def test_speed_ramp_splits_into_two_linear_time_warps(tmp_path):
    project = {
        "name": "Ramp",
        "tracks": [{"track_id": "v1", "kind": "video", "clips": [
            {"clip_id": "c1", "asset_ref": str(tmp_path / "a.mp4"),
             "src_in": 0.0, "src_out": 4.0, "tl_in": 0.0, "tl_out": 4.0,
             "speed": {"start": 1.0, "end": 2.0}},
        ]}],
    }
    out = tmp_path / "ramp.otio"
    result = export_otio(project, out, fps=25.0)
    assert any("speed ramp on clip 'c1' approximated with LinearTimeWarp per segment"
               in warning for warning in result["warnings"])
    assert any("(start=1.0, end=2.0)" in warning for warning in result["warnings"])
    track = import_otio(out)["timeline"].tracks[0]
    children = list(track)
    assert [clip.name for clip in children] == ["c1-1", "c1-2"]
    assert children[0].effects[0].time_scalar == 1.0
    assert children[1].effects[0].time_scalar == 2.0
    assert children[0].source_range.duration.value == pytest.approx(50)
    assert children[1].source_range.start_time.value == pytest.approx(50)


def test_plain_speed_adds_linear_time_warp(tmp_path):
    project = {
        "name": "Fast",
        "tracks": [{"track_id": "v1", "kind": "video", "clips": [
            {"clip_id": "c1", "asset_ref": str(tmp_path / "a.mp4"),
             "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0, "speed": 2.0},
        ]}],
    }
    out = tmp_path / "fast.otio"
    export_otio(project, out, fps=25.0)
    clip = list(import_otio(out)["timeline"].tracks[0])[0]
    assert clip.effects[0].time_scalar == 2.0


def test_transition_out_inserted_after_clip(tmp_path):
    project = {
        "name": "Cut",
        "tracks": [{"track_id": "v1", "kind": "video", "clips": [
            {"clip_id": "c1", "asset_ref": str(tmp_path / "a.mp4"),
             "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0,
             "transition_out": {"name": "dissolve", "duration_frames": 10}},
        ]}],
    }
    out = tmp_path / "cut.otio"
    export_otio(project, out, fps=25.0)
    children = list(import_otio(out)["timeline"].tracks[0])
    transition = children[1]
    assert transition.name == "dissolve"
    assert transition.in_offset.value == pytest.approx(5)
    assert transition.out_offset.value == pytest.approx(5)


def test_overlays_and_render_settings_not_representable(project, tmp_path):
    project["overlays"] = [{"overlay_id": "logo", "asset_ref": "logo.png"}]
    project["render_settings"] = {"duck": {}}
    result = export_otio(project, tmp_path / "demo.otio", fps=25.0)
    assert result["not_representable"] == ["overlay:logo", "render_settings:duck"]
    assert "not representable" in result["note"]
    assert "overlay:logo" in result["note"]
    assert "render_settings:duck" in result["note"]


def test_import_otio_missing_file_names_path(tmp_path):
    with pytest.raises(OtioExportError) as excinfo:
        import_otio(tmp_path / "missing.otio")
    assert str(tmp_path / "missing.otio") in str(excinfo.value)


def test_media_path_resolves_asset_ids(tmp_path):
    project = {"name": "P", "assets": {"asset-1": {"path": str(tmp_path / "x.mp4")}},
               "tracks": [{"track_id": "v1", "kind": "video", "clips": [
                   {"clip_id": "c1", "asset_ref": "asset-1",
                    "src_in": 0.0, "src_out": 1.0, "tl_in": 0.0, "tl_out": 1.0}]}]}
    out = tmp_path / "p.otio"
    export_otio(project, out, fps=25.0)
    clip = list(import_otio(out)["timeline"].tracks[0])[0]
    assert clip.media_reference.target_url == str(tmp_path / "x.mp4")


# ---------------------------------------------------------------------------
# MCP tool
# ---------------------------------------------------------------------------

def test_export_otio_dry_run_writes_nothing(tmp_path):
    import cutdesk_mcp.tools_io as tools_io

    out = tmp_path / "dry.otio"
    result = tools_io._export_otio(
        {"project_id": "p1", "path": str(out), "fps": 25.0, "dry_run": True})
    assert result["result"]["dry_run"] is True
    assert result["result"]["project_id"] == "p1"
    assert not out.exists()


def test_export_otio_real_and_register(project, tmp_path, monkeypatch):
    import cutdesk_mcp.tools as tools
    import cutdesk_mcp.tools_io as tools_io
    from project import store

    monkeypatch.setattr(store, "open_project", lambda project_id: project)
    out = tmp_path / "mcp-demo.otio"
    result = tools_io._export_otio({"project_id": "p1", "path": str(out), "fps": 25.0})
    assert set(result) == {"result", "note"}
    assert result["result"]["path"] == str(out)
    assert result["result"]["fps"] == 25.0
    assert out.is_file()

    registry = tools._ToolRegistry()
    tools_io.register(registry)
    assert "export_otio" in registry.tools
    schema, handler = registry.tools["export_otio"]
    assert callable(handler)
    assert set(schema["required"]) == {"project_id", "path"}
    assert "dry_run" in schema["properties"]
    import registry_expectations
    assert "export_otio" in registry_expectations.live_tool_names()
    assert "export_otio" in registry_expectations.write_tool_names()
