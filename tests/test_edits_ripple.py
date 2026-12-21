import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cutdesk_mcp.tools
import cutdesk_mcp.tools_core
import cutdesk_mcp.tools_timeline
from timeline.edits import TimelineProject


def _video_clips(project):
    return project.get_timeline()["edl"]["tracks"][0]["clips"]


def test_ripple_delete_clip_closes_gap():
    project = TimelineProject()
    project.add_clip("video", "a1", 0.0, 2.0, 0.0)
    middle_id = project.add_clip("video", "a2", 0.0, 2.0, 2.0)
    project.add_clip("video", "a3", 0.0, 3.0, 4.0)
    version_before = project.edl_version
    project.ripple_delete(clip_id=middle_id)
    clips = _video_clips(project)
    assert len(clips) == 2
    assert clips[1]["at"] == 2.0
    assert project.edl_version == version_before + 1


def test_ripple_delete_range_across_split_boundary():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 0.0, 3.0, 0.0)
    project.split(clip_id, 1.0)
    project.add_clip("video", "a2", 0.0, 2.0, 3.0)
    version_before = project.edl_version
    project.ripple_delete(start=0.5, end=1.5, track="video")
    clips = _video_clips(project)
    assert len(clips) == 3
    assert (clips[0]["at"], clips[0]["in_point"], clips[0]["out_point"]) == (0.0, 0.0, 0.5)
    assert (clips[1]["at"], clips[1]["in_point"], clips[1]["out_point"]) == (0.5, 1.5, 3.0)
    assert clips[2]["at"] == 2.0
    assert project.edl_version == version_before + 1


def test_ripple_delete_ripple_all_shifts_linked_tracks():
    project = TimelineProject()
    project.add_clip("video", "a1", 0.0, 2.0, 0.0)
    project.add_clip("video", "a2", 0.0, 2.0, 2.0)
    project.add_clip("audio", "a3", 0.0, 2.0, 2.0)
    project.ripple_delete(start=0.5, end=1.5, track="video", ripple_all=True)
    audio_clips = project.get_timeline()["edl"]["tracks"][1]["clips"]
    assert audio_clips[0]["at"] == 1.0


def test_ripple_delete_unknown_track_raises():
    project = TimelineProject()
    with pytest.raises(ValueError, match="unknown track id"):
        project.ripple_delete(start=0.0, end=1.0, track="missing")


def test_replace_clip_keeps_duration_when_new_asset_longer():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 0.0, 2.0, 1.0)
    version_before = project.edl_version
    project.replace_clip(clip_id, "b1", 5.0)
    clip = _video_clips(project)[0]
    assert clip["asset_id"] == "b1"
    assert (clip["in_point"], clip["out_point"], clip["at"]) == (0.0, 2.0, 1.0)
    assert clip["source_duration"] == 5.0
    assert project.edl_version == version_before + 1


def test_replace_clip_shorter_asset_raises_without_freeze():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 0.0, 3.0, 0.0)
    with pytest.raises(ValueError, match="is shorter than clip duration"):
        project.replace_clip(clip_id, "b1", 1.0)


def test_replace_clip_shorter_asset_freeze_fits():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 0.0, 3.0, 0.0)
    project.replace_clip(clip_id, "b1", 1.0, fit="freeze")
    clip = _video_clips(project)[0]
    assert clip["asset_id"] == "b1"
    assert clip["source_duration"] == 1.0
    assert clip["out_point"] - clip["in_point"] == 3.0


def test_set_layer_order_sets_z_order():
    project = TimelineProject()
    version_before = project.edl_version
    project.set_layer_order(["overlay", "video", "audio"])
    ids = [track["id"] for track in project.get_timeline()["edl"]["tracks"]]
    assert ids == ["overlay", "video", "audio"]
    assert project.edl_version == version_before + 1


def test_set_layer_order_unknown_track_raises():
    project = TimelineProject()
    with pytest.raises(ValueError, match="unknown track id"):
        project.set_layer_order(["overlay", "video", "missing"])


def test_tools_timeline_exports_new_tools():
    expected = {"ripple_delete", "replace_clip", "set_layer_order",
                "add_clip", "trim", "split", "move", "get_timeline"}
    assert expected <= set(cutdesk_mcp.tools.TOOLS)
    for name in expected:
        schema, handler = cutdesk_mcp.tools.TOOLS[name]
        assert isinstance(schema, dict)
        assert callable(handler)
        assert isinstance(schema.get("description"), str) and schema["description"]
    assert callable(cutdesk_mcp.tools_timeline.register)
    # cutdesk_mcp/tools_core.py re-exports every timeline handler (see its
    # bottom import block); R2 keeps _add_clip importable from tools_core,
    # and the same re-export mechanism makes _trim/_split/_move/
    # _get_timeline_tool present there too, so all five are asserted
    # present, not absent.
    assert hasattr(cutdesk_mcp.tools_core, "_add_clip")
    assert hasattr(cutdesk_mcp.tools_core, "_trim")
    assert hasattr(cutdesk_mcp.tools_core, "_split")
    assert hasattr(cutdesk_mcp.tools_core, "_move")
    assert hasattr(cutdesk_mcp.tools_core, "_get_timeline_tool")
