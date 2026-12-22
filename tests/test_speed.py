"""A1900: speed, freeze_frame and reverse tests.

Hermetic: render plans are built from build_render_plan with a fake relative
asset path (``clip.mp4``) and ``_no_logo`` True; no ffmpeg is run.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.compose import atempo_chain, build_render_plan
from presets.platforms import get_preset
from timeline.edits import TimelineProject
from cutdesk_mcp.tools_timeline import register


def _timeline(duration=4.0):
    timeline = TimelineProject()
    clip_id = timeline.add_clip("video", "clip.mp4", 0.0, duration, 0.0)
    return timeline, clip_id


def _project_from_timeline(timeline):
    clip = timeline.tracks[0]["clips"][0]
    saved = {
        "clip_id": clip["id"],
        "asset_ref": clip["asset_id"],
        "src_in": clip["in_point"],
        "src_out": clip["out_point"],
        "tl_in": clip["at"],
        "tl_out": clip["at"] + timeline._clip_timeline_duration(clip),
    }
    for key in ("speed", "reverse", "freeze", "speed_ramp"):
        if key in clip:
            saved[key] = clip[key]
    return {
        "name": "speed",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "video", "kind": "video", "clips": [saved]}],
        "overlays": [],
        "asset_refs": ["clip.mp4"],
        "schema_version": 1,
        "render_settings": {"_no_logo": True},
        "_no_logo": True,
    }


def _assets():
    return {
        "clip.mp4": {
            "path": "clip.mp4",
            "probe": {
                "duration": 10.0,
                "width": 1920,
                "height": 1080,
                "audio_codec": "aac",
                "audio_channels": 2,
            },
        }
    }


def _graph(project):
    argv = build_render_plan(
        project, get_preset("shorts"), _assets(),
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    return argv[argv.index("-filter_complex") + 1]


def test_set_speed_rejects_invalid_speeds():
    timeline, clip_id = _timeline()
    for bad in (0, -1, 0.1, 4.5):
        with pytest.raises(ValueError, match="speed must be between 0.25 and 4.0"):
            timeline.set_speed(clip_id, bad)


def test_atempo_chain_for_4x_uses_links_within_range():
    assert atempo_chain(4.0) == ["atempo=2.0", "atempo=2.0"]
    for link in atempo_chain(4.0):
        value = float(link.split("=", 1)[1])
        assert 0.5 <= value <= 2.0
    assert atempo_chain(0.25) == ["atempo=0.5", "atempo=0.5"]
    for link in atempo_chain(0.25):
        value = float(link.split("=", 1)[1])
        assert 0.5 <= value <= 2.0


def test_speed_4_render_graph_keeps_pitch_and_tl_out():
    timeline, clip_id = _timeline(4.0)
    timeline.set_speed(clip_id, 4.0)
    saved = timeline.to_project({"version": 0, "tracks": [], "asset_refs": []})
    assert saved["tracks"][0]["clips"][0]["tl_out"] == 1.0
    graph = _graph(_project_from_timeline(timeline))
    assert "setpts=PTS/4" in graph
    assert "atempo=2.0,atempo=2.0" in graph
    assert "asetrate" not in graph


def test_unsorted_ramp_keyframes_raise():
    timeline, clip_id = _timeline(4.0)
    with pytest.raises(ValueError, match="sorted"):
        timeline.set_speed_ramp(clip_id, [(2.0, 1.0), (1.0, 2.0)])


def test_valid_ramp_splits_into_sub_clips():
    timeline, clip_id = _timeline(4.0)
    timeline.set_speed_ramp(clip_id, [(0.0, 1.0), (2.0, 2.0)])
    clips = timeline.tracks[0]["clips"]
    assert [clip["speed"] for clip in clips] == [1.0, 2.0]
    assert [(clip["in_point"], clip["out_point"]) for clip in clips] == [(0.0, 2.0), (2.0, 4.0)]
    assert [clip["at"] for clip in clips] == [0.0, 2.0]
    assert clips[0]["id"] == clip_id


def test_freeze_frame_at_clip_end_extends_duration_and_graph():
    timeline, clip_id = _timeline(2.0)
    timeline.freeze_frame(clip_id, at=2.0, duration=1.0)
    clip = timeline.tracks[0]["clips"][0]
    assert timeline._clip_timeline_duration(clip) == 3.0
    assert "tpad=stop_mode=clone:stop_duration=1" in _graph(_project_from_timeline(timeline))


def test_reverse_over_60_seconds_raises():
    timeline, clip_id = _timeline(61.0)
    with pytest.raises(ValueError, match="reverse is limited to clips of 60 seconds or less"):
        timeline.reverse(clip_id)


def test_reverse_speed_2_render_graph():
    timeline, clip_id = _timeline(5.0)
    timeline.set_speed(clip_id, 2.0)
    timeline.reverse(clip_id)
    assert timeline.tracks[0]["clips"][0]["reverse"] is True
    graph = _graph(_project_from_timeline(timeline))
    assert "reverse,setpts=PTS/2" in graph
    assert "areverse," in graph


def test_register_adds_speed_freeze_frame_and_reverse():
    class FakeRegistry:
        def __init__(self):
            self.added = {}

        def add(self, name, description, schema, handler, write=False):
            self.added[name] = {
                "description": description,
                "schema": schema,
                "handler": handler,
                "write": write,
            }

    registry = FakeRegistry()
    register(registry)
    for name in ("speed", "freeze_frame", "reverse"):
        assert name in registry.added
        assert isinstance(registry.added[name]["schema"], dict)
        assert callable(registry.added[name]["handler"])
        assert registry.added[name]["write"] is True
    assert registry.added["speed"]["schema"]["required"] == ["project_id", "clip_id", "speed"]
    assert registry.added["freeze_frame"]["schema"]["required"] == [
        "project_id", "clip_id", "at", "duration",
    ]
    assert registry.added["reverse"]["schema"]["required"] == ["project_id", "clip_id"]
