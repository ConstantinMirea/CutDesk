"""A1900: speed, speed_ramp, freeze_frame and reverse tests.

Hermetic: render plans are built from build_render_plan with a fake relative
asset path (clip.mp4) and _no_logo True; no ffmpeg or subprocess calls.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timeline.edits import TimelineProject  # noqa: E402
from engine.compose import atempo_chain, build_render_plan  # noqa: E402
from presets.platforms import get_preset  # noqa: E402

# Import tools_core before tools_timeline: tools_core's bottom-of-file
# re-import of tools_timeline handlers only succeeds once the shared
# helpers are defined, so the import order matters (attempt 1 collection error).
import cutdesk_mcp.tools_core  # noqa: E402,F401
from cutdesk_mcp.tools_timeline import register  # noqa: E402


def _project_for(timeline):
    project = {"version": 1, "tracks": [], "asset_refs": [], "name": "demo",
               "render_settings": {}, "_no_logo": True}
    return timeline.to_project(project)


def _render_graph(project):
    argv = build_render_plan(
        project, get_preset("shorts"),
        {"a1": {"path": "clip.mp4",
                "probe": {"duration": 10.0, "width": 1920, "height": 1080,
                          "audio_codec": "aac", "audio_channels": 2}}},
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    return argv[argv.index("-filter_complex") + 1]


def _one_clip(in_point=0.0, out_point=4.0, at=0.0):
    timeline = TimelineProject()
    clip_id = timeline.add_clip("video", "a1", in_point, out_point, at)
    return timeline, clip_id


def test_set_speed_rejects_invalid_speeds():
    timeline, clip_id = _one_clip()
    for bad_speed in (0, -1, 0.1, 4.5):
        with pytest.raises(ValueError, match="speed must be between 0.25 and 4.0"):
            timeline.set_speed(clip_id, bad_speed)


def test_atempo_chain_for_4x_uses_links_within_range():
    chain = atempo_chain(4.0)
    assert chain == ["atempo=2.0", "atempo=2.0"]
    for link in chain:
        assert 0.5 <= float(link.split("=", 1)[1]) <= 2.0
    assert atempo_chain(0.25) == ["atempo=0.5", "atempo=0.5"]


def test_speed_4_render_graph_keeps_audio_pitch():
    timeline, clip_id = _one_clip(out_point=4.0)
    timeline.set_speed(clip_id, 4.0)
    project = _project_for(timeline)
    assert project["tracks"][0]["clips"][0]["tl_out"] == 1.0
    graph = _render_graph(project)
    assert "setpts=PTS/4" in graph
    assert "atempo=2.0,atempo=2.0" in graph
    assert "asetrate" not in graph


def test_speed_ramp_rejects_unsorted_keyframes():
    timeline, clip_id = _one_clip(out_point=4.0)
    with pytest.raises(ValueError, match="sorted"):
        timeline.set_speed_ramp(clip_id, [(2.0, 1.0), (1.0, 2.0)])


def test_speed_ramp_splits_into_deterministic_subclips():
    timeline, clip_id = _one_clip(out_point=4.0)
    timeline.set_speed_ramp(clip_id, [(0.0, 1.0), (2.0, 2.0)])
    clips = timeline.get_timeline()["edl"]["tracks"][0]["clips"]
    assert [clip["speed"] for clip in clips] == [1.0, 2.0]
    assert [(clip["in_point"], clip["out_point"]) for clip in clips] == [(0.0, 2.0), (2.0, 4.0)]
    assert [clip["at"] for clip in clips] == [0.0, 2.0]


def test_freeze_frame_at_clip_end_extends_timeline_and_render_graph():
    timeline, clip_id = _one_clip(out_point=2.0)
    timeline.freeze_frame(clip_id, at=2.0, duration=1.0)
    clip = timeline.get_timeline()["edl"]["tracks"][0]["clips"][0]
    assert timeline._clip_timeline_duration(clip) == 3.0
    assert "tpad=stop_mode=clone:stop_duration=1" in _render_graph(_project_for(timeline))


def test_reverse_rejects_clip_over_60_seconds():
    timeline, clip_id = _one_clip(out_point=61.0)
    with pytest.raises(ValueError, match="reverse is limited to clips of 60 seconds or less"):
        timeline.reverse(clip_id)


def test_reverse_speed_2_render_graph_uses_reverse_filters():
    timeline, clip_id = _one_clip(out_point=5.0)
    timeline.set_speed(clip_id, 2.0)
    timeline.reverse(clip_id)
    clip = timeline.get_timeline()["edl"]["tracks"][0]["clips"][0]
    assert clip["reverse"] is True
    graph = _render_graph(_project_for(timeline))
    assert "reverse,setpts=PTS/2" in graph
    assert "areverse," in graph


class _FakeRegistry:
    def __init__(self):
        self.added = []

    def add(self, name, description, schema, handler, write=False):
        self.added.append({"name": name, "description": description, "schema": schema,
                           "handler": handler, "write": write})


def test_register_adds_speed_freeze_frame_and_reverse():
    registry = _FakeRegistry()
    register(registry)
    by_name = {entry["name"]: entry for entry in registry.added}
    for name, required in (("speed", ["project_id", "clip_id", "speed"]),
                           ("freeze_frame", ["project_id", "clip_id", "at", "duration"]),
                           ("reverse", ["project_id", "clip_id"])):
        assert name in by_name, name
        entry = by_name[name]
        assert isinstance(entry["schema"], dict)
        assert entry["schema"]["required"] == required
        assert callable(entry["handler"])
        assert entry["write"] is True
    assert by_name["speed"]["schema"]["properties"]["speed"]["type"] == "number"
    assert by_name["freeze_frame"]["schema"]["properties"]["at"]["type"] == "number"
    assert by_name["freeze_frame"]["schema"]["properties"]["duration"]["type"] == "number"
