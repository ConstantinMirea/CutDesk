"""A1899: hermetic tests for engine.otio_export and the export_otio MCP tool.

No opentimelineio is installed, so a recording stub module is injected into
sys.modules; its adapters round-trip the recorded structure through JSON.
"""

import json
import sys
import types
from pathlib import Path

import pytest

from engine import otio_export
from engine.otio_export import OtioExportError, compare_roundtrip, export_otio, import_otio


# ---------------------------------------------------------------------------
# opentimelineio stub
# ---------------------------------------------------------------------------

class _StubObject:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class RationalTime(_StubObject):
    def __init__(self, value, rate):
        super().__init__(value=value, rate=rate)


class TimeRange(_StubObject):
    def __init__(self, start_time, duration):
        super().__init__(start_time=start_time, duration=duration)


class ExternalReference(_StubObject):
    def __init__(self, target_url):
        super().__init__(target_url=target_url)


class LinearTimeWarp(_StubObject):
    def __init__(self, time_scalar):
        super().__init__(time_scalar=time_scalar)


class Gap(_StubObject):
    def __init__(self, source_range):
        super().__init__(source_range=source_range)


class Transition(_StubObject):
    def __init__(self, name, in_offset, out_offset):
        super().__init__(name=name, in_offset=in_offset, out_offset=out_offset)


class Clip(_StubObject):
    def __init__(self, name, source_range, media_reference):
        super().__init__(name=name, source_range=source_range,
                         media_reference=media_reference)
        self.effects = []


class Track(_StubObject):
    def __init__(self, name="", kind="Video"):
        super().__init__(name=name, kind=kind)
        self.tracks = []


class Timeline(_StubObject):
    def __init__(self, name="", global_start_time=None):
        super().__init__(name=name, global_start_time=global_start_time)
        self.tracks = []
        self.markers = []


class Marker(_StubObject):
    def __init__(self, name, marked_range):
        super().__init__(name=name, marked_range=marked_range)


_TYPES = {cls.__name__: cls for cls in (
    RationalTime, TimeRange, ExternalReference, LinearTimeWarp, Gap,
    Transition, Clip, Track, Timeline, Marker,
)}


def _to_json(obj):
    if isinstance(obj, _StubObject):
        return {"__type__": type(obj).__name__,
                "__state__": {key: _to_json(value) for key, value in vars(obj).items()}}
    if isinstance(obj, dict):
        return {key: _to_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(value) for value in obj]
    return obj


def _from_json(data):
    if isinstance(data, dict) and "__type__" in data:
        obj = _TYPES[data["__type__"]].__new__(_TYPES[data["__type__"]])
        obj.__dict__.update({key: _from_json(value)
                             for key, value in data["__state__"].items()})
        return obj
    if isinstance(data, dict):
        return {key: _from_json(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_from_json(value) for value in data]
    return data


def _make_stub():
    stub = types.ModuleType("opentimelineio")
    for name in ("Timeline", "Track", "Clip", "Gap", "Transition", "LinearTimeWarp",
                 "ExternalReference", "Marker", "RationalTime", "TimeRange"):
        setattr(stub, name, _TYPES[name])

    adapters = types.ModuleType("opentimelineio.adapters")

    def write_to_file(timeline, path):
        target = Path(str(path))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(_to_json(timeline)), encoding="utf-8")

    def read_from_file(path):
        return _from_json(json.loads(Path(str(path)).read_text(encoding="utf-8")))

    adapters.write_to_file = write_to_file
    adapters.read_from_file = read_from_file
    stub.adapters = adapters
    return stub


@pytest.fixture
def otio_stub(monkeypatch):
    stub = _make_stub()
    monkeypatch.setitem(sys.modules, "opentimelineio", stub)
    return stub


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

def test_roundtrip_two_track_project_at_fps_25(otio_stub, project, tmp_path):
    out = tmp_path / "exports" / "demo.otio"
    result = compare_roundtrip(project, out, fps=25.0)
    assert result["ok"] is True, result["differences"]
    assert result["differences"] == []

    imported = import_otio(out)
    assert imported["tracks"] == 2
    assert imported["clips"] == 3
    assert imported["markers"] == 2
    video_track = imported["timeline"].tracks[0]
    assert video_track.kind == "Video"
    first = video_track.tracks[0]
    assert first.name == "c1"
    assert first.source_range.start_time.value == pytest.approx(1.0 * 25.0)
    assert first.source_range.duration.value == pytest.approx((3.0 - 1.0) * 25.0)
    assert first.media_reference.target_url == str(tmp_path / "a.mp4")
    assert imported["timeline"].tracks[1].kind == "Audio"
    assert imported["timeline"].markers[1].marked_range.start_time.value == 25


def test_export_otio_result_shape(otio_stub, project, tmp_path):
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


def test_project_with_no_clips_raises(otio_stub, tmp_path):
    empty = {"name": "Empty", "tracks": [{"track_id": "v1", "kind": "video", "clips": []}]}
    with pytest.raises(OtioExportError) as excinfo:
        export_otio(empty, tmp_path / "demo.otio")
    message = str(excinfo.value)
    assert "Empty" in message
    assert "has no clips" in message


def test_output_inside_media_root_raises(otio_stub, project, tmp_path,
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


def test_speed_ramp_splits_into_two_linear_time_warps(otio_stub, tmp_path):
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
    assert [clip.name for clip in track.tracks] == ["c1-1", "c1-2"]
    assert track.tracks[0].effects[0].time_scalar == 1.0
    assert track.tracks[1].effects[0].time_scalar == 2.0
    assert track.tracks[0].source_range.duration.value == pytest.approx(50)
    assert track.tracks[1].source_range.start_time.value == pytest.approx(50)


def test_plain_speed_adds_linear_time_warp(otio_stub, tmp_path):
    project = {
        "name": "Fast",
        "tracks": [{"track_id": "v1", "kind": "video", "clips": [
            {"clip_id": "c1", "asset_ref": str(tmp_path / "a.mp4"),
             "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0, "speed": 2.0},
        ]}],
    }
    out = tmp_path / "fast.otio"
    export_otio(project, out, fps=25.0)
    clip = import_otio(out)["timeline"].tracks[0].tracks[0]
    assert clip.effects[0].time_scalar == 2.0


def test_transition_out_inserted_after_clip(otio_stub, tmp_path):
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
    children = import_otio(out)["timeline"].tracks[0].tracks
    transition = children[1]
    assert transition.name == "dissolve"
    assert transition.in_offset.value == pytest.approx(5)
    assert transition.out_offset.value == pytest.approx(5)


def test_overlays_and_render_settings_not_representable(otio_stub, project, tmp_path):
    project["overlays"] = [{"overlay_id": "logo", "asset_ref": "logo.png"}]
    project["render_settings"] = {"duck": {}}
    result = export_otio(project, tmp_path / "demo.otio", fps=25.0)
    assert result["not_representable"] == ["overlay:logo", "render_settings:duck"]
    assert "not representable" in result["note"]
    assert "overlay:logo" in result["note"]
    assert "render_settings:duck" in result["note"]


def test_import_otio_missing_file_names_path(otio_stub, tmp_path):
    with pytest.raises(OtioExportError) as excinfo:
        import_otio(tmp_path / "missing.otio")
    assert str(tmp_path / "missing.otio") in str(excinfo.value)


def test_media_path_resolves_asset_ids(otio_stub, tmp_path):
    project = {"name": "P", "assets": {"asset-1": {"path": str(tmp_path / "x.mp4")}},
               "tracks": [{"track_id": "v1", "kind": "video", "clips": [
                   {"clip_id": "c1", "asset_ref": "asset-1",
                    "src_in": 0.0, "src_out": 1.0, "tl_in": 0.0, "tl_out": 1.0}]}]}
    out = tmp_path / "p.otio"
    export_otio(project, out, fps=25.0)
    clip = import_otio(out)["timeline"].tracks[0].tracks[0]
    assert clip.media_reference.target_url == str(tmp_path / "x.mp4")


# ---------------------------------------------------------------------------
# MCP tool
# ---------------------------------------------------------------------------

class _RecordingRegistry:
    def __init__(self):
        self.tools = {}

    def add(self, name, description, schema, handler, write=False):
        self.tools[name] = {"description": description, "schema": schema,
                            "handler": handler, "write": write}


def test_export_otio_dry_run_writes_nothing(tmp_path):
    import cutdesk_mcp.tools_io as tools_io

    out = tmp_path / "dry.otio"
    result = tools_io._export_otio(
        {"project_id": "p1", "path": str(out), "fps": 25.0, "dry_run": True})
    assert result["result"]["dry_run"] is True
    assert result["result"]["project_id"] == "p1"
    assert not out.exists()


def test_export_otio_real_and_register(otio_stub, project, tmp_path, monkeypatch):
    import cutdesk_mcp.tools_io as tools_io
    from project import store

    monkeypatch.setattr(store, "open_project", lambda project_id: project)
    out = tmp_path / "mcp-demo.otio"
    result = tools_io._export_otio({"project_id": "p1", "path": str(out), "fps": 25.0})
    assert set(result) == {"result", "note"}
    assert result["result"]["path"] == str(out)
    assert result["result"]["fps"] == 25.0
    assert out.is_file()

    registry = _RecordingRegistry()
    tools_io.register(registry)
    assert "export_otio" in registry.tools
    assert registry.tools["export_otio"]["write"] is True
    assert set(registry.tools["export_otio"]["schema"]["required"]) == {"project_id", "path"}
    import cutdesk_mcp.tools
    assert "export_otio" in cutdesk_mcp.tools.TOOLS
    assert cutdesk_mcp.tools.TOOLS["export_otio"][0]["properties"]["dry_run"]["type"] == "boolean"


def test_export_otio_in_live_tools():
    import cutdesk_mcp.tools

    # A1948: this job's tools must be in the live registry, not only on a
    # test-local registry.
    assert "export_otio" in cutdesk_mcp.tools.TOOLS
