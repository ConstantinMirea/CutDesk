"""A1975: add_transition adjacency tolerance (1 ms).

TimelineProject.add_transition accepts clip_b starting within 0.001 s of
clip_a's end (e.g. beat-snap jitter) and rejects larger gaps with the
existing ValueError message.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timeline.edits import TimelineProject


def _two_clips(project, at_b=5.0):
    clip_a = project.add_clip("video", "media/a.mp4", 0.0, 5.0, 0.0)
    clip_b = project.add_clip("video", "media/b.mp4", 0.0, 5.0, at_b)
    return clip_a, clip_b


def _clip(project, clip_id):
    for track in project.get_timeline()["edl"]["tracks"]:
        for clip in track["clips"]:
            if clip["id"] == clip_id:
                return clip
    raise AssertionError("clip not found: " + clip_id)


def test_add_transition_accepts_exact_adjacency():
    project = TimelineProject()
    clip_a, clip_b = _two_clips(project, at_b=5.0)
    project.add_transition(clip_a, clip_b, type="cut", duration=0.0)
    assert _clip(project, clip_b)["transition"] == {"type": "cut", "duration": 0.0}


def test_add_transition_accepts_beat_snap_within_one_ms():
    project = TimelineProject()
    clip_a, clip_b = _two_clips(project, at_b=5.000014)
    project.add_transition(clip_a, clip_b, type="cut", duration=0.0)
    assert _clip(project, clip_b)["transition"] == {"type": "cut", "duration": 0.0}


def test_add_transition_accepts_boundary_one_ms():
    project = TimelineProject()
    clip_a, clip_b = _two_clips(project, at_b=5.001)
    project.add_transition(clip_a, clip_b, type="cut", duration=0.0)
    assert _clip(project, clip_b)["transition"] == {"type": "cut", "duration": 0.0}


@pytest.mark.parametrize("at_b", [5.0011, 4.9989])
def test_add_transition_rejects_gap_over_one_ms(at_b):
    project = TimelineProject()
    clip_a, clip_b = _two_clips(project, at_b=at_b)
    with pytest.raises(ValueError, match="does not start exactly"):
        project.add_transition(clip_a, clip_b, type="cut", duration=0.0)


def test_add_transition_tool_persists_transition_with_beat_snap(tmp_path, monkeypatch):
    import cutdesk_mcp.tools
    from project import store

    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))

    created = cutdesk_mcp.tools.TOOLS["create_project"][1]({"name": "transition", "preset": "shorts"})
    project_id = created["result"]["name"]
    clip_a = cutdesk_mcp.tools.TOOLS["add_clip"][1](
        {"project_id": project_id, "track": "video", "asset_id": "media/a.mp4",
         "in": 0.0, "out": 5.0, "at": 0.0})["result"]["clip_id"]
    clip_b = cutdesk_mcp.tools.TOOLS["add_clip"][1](
        {"project_id": project_id, "track": "video", "asset_id": "media/b.mp4",
         "in": 0.0, "out": 5.0, "at": 5.000014})["result"]["clip_id"]
    cutdesk_mcp.tools.TOOLS["add_transition"][1](
        {"project_id": project_id, "clip_a": clip_a, "clip_b": clip_b,
         "type": "cut", "duration": 0.0})
    saved = store.open_project(project_id)
    clip = next(c for track in saved["tracks"] for c in track["clips"] if c["clip_id"] == clip_b)
    assert clip["transition"] == {"type": "cut", "duration": 0.0}
