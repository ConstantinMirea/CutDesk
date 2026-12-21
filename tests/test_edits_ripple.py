import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cutdesk_mcp.tools
import cutdesk_mcp.tools_core
import cutdesk_mcp.tools_timeline
from timeline.edits import TimelineProject


def _clips(project, track_id="video"):
    return next(track for track in project.tracks if track["id"] == track_id)["clips"]


def test_ripple_delete_clip_closes_gap():
    project = TimelineProject()
    project.add_clip("video", "a1", 0.0, 2.0, 0.0)
    middle = project.add_clip("video", "a2", 0.0, 2.0, 2.0)
    project.add_clip("video", "a3", 0.0, 3.0, 4.0)
    before = project.edl_version
    project.ripple_delete(clip_id=middle)
    clips = _clips(project)
    assert [clip["at"] for clip in clips] == [0.0, 2.0]
    assert clips[1]["id"] != middle
    assert project.edl_version == before + 1


def test_ripple_delete_range_across_split_boundary():
    project = TimelineProject()
    first = project.add_clip("video", "a1", 0.0, 2.0, 0.0)
    project.split(first, 1.0)  # second piece: at 1.0, in 1.0 out 2.0
    project.add_clip("video", "a3", 0.0, 3.0, 2.0)
    before = project.edl_version
    # Delete [0.5, 1.5): trims first piece out_point, removes second piece,
    # shifts the later clip left by 1.0.
    project.ripple_delete(start=0.5, end=1.5, track="video")
    clips = _clips(project)
    assert len(clips) == 2
    assert clips[0]["out_point"] == 0.5
    assert clips[1]["at"] == 1.0
    assert project.edl_version == before + 1


def test_ripple_delete_ripple_all_shifts_linked_tracks():
    project = TimelineProject()
    project.add_clip("video", "a1", 0.0, 2.0, 0.0)
    project.add_clip("video", "a2", 0.0, 2.0, 2.0)
    project.add_clip("audio", "s1", 0.0, 2.0, 0.0)
    project.add_clip("audio", "s2", 0.0, 2.0, 4.0)
    project.ripple_delete(start=2.0, end=4.0, track="video", ripple_all=True)
    assert _clips(project, "audio")[1]["at"] == 2.0
    assert len(_clips(project)) == 1


def test_ripple_delete_unknown_track_raises():
    project = TimelineProject()
    with pytest.raises(ValueError, match="unknown track id"):
        project.ripple_delete(start=0.0, end=1.0, track="missing")


def test_replace_clip_keeps_duration_when_new_asset_longer():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 1.0, 4.0, 2.0)
    project.replace_clip(clip_id, "a2", 10.0)
    clip = _clips(project)[0]
    assert (clip["asset_id"], clip["in_point"], clip["out_point"], clip["at"]) == ("a2", 1.0, 4.0, 2.0)
    assert clip["source_duration"] == 10.0


def test_replace_clip_shorter_asset_raises_without_freeze():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 0.0, 3.0, 0.0)
    with pytest.raises(ValueError, match="is shorter than clip duration"):
        project.replace_clip(clip_id, "a2", 1.0)


def test_replace_clip_shorter_asset_freeze_fits():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 1.0, 4.0, 2.0)
    project.replace_clip(clip_id, "a2", 1.0, fit="freeze")
    clip = _clips(project)[0]
    assert clip["source_duration"] == 1.0
    assert clip["out_point"] - clip["in_point"] == 3.0
    assert clip["in_point"] == 0.0


def test_set_layer_order_sets_z_order():
    project = TimelineProject()
    project.set_layer_order(["overlay", "video", "audio"])
    assert [track["id"] for track in project.get_timeline()["edl"]["tracks"]] == ["overlay", "video", "audio"]


def test_set_layer_order_unknown_track_raises():
    project = TimelineProject()
    with pytest.raises(ValueError, match="unknown track id"):
        project.set_layer_order(["video", "audio", "missing"])


def test_tools_timeline_exports_new_tools():
    expected = {"ripple_delete", "replace_clip", "set_layer_order",
                "add_clip", "trim", "split", "move", "get_timeline"}
    assert expected.issubset(cutdesk_mcp.tools.TOOLS)
    for name in expected:
        schema, handler = cutdesk_mcp.tools.TOOLS[name]
        assert isinstance(schema, dict)
        assert callable(handler)
    assert callable(cutdesk_mcp.tools_timeline.register)
    assert not hasattr(cutdesk_mcp.tools_core, "_add_clip")
