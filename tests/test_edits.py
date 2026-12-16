import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timeline.edits import TimelineProject


def test_add_clip_over_edl():
    project = TimelineProject()
    assert project.add_clip("video", "a1", 0.0, 5.0, 0.0) == "clip-1"
    assert project.add_clip("video", "a2", 1.0, 4.0, 5.0) == "clip-2"
    edl = project.get_timeline()["edl"]
    assert edl["edl_version"] == 2
    assert edl["tracks"][0]["clips"] == [
        {"id": "clip-1", "asset_id": "a1", "in_point": 0.0, "out_point": 5.0, "at": 0.0, "source_duration": None},
        {"id": "clip-2", "asset_id": "a2", "in_point": 1.0, "out_point": 4.0, "at": 5.0, "source_duration": None},
    ]
    with pytest.raises(ValueError):
        project.add_clip("missing", "a3", 0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        project.add_clip("video", "a3", 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        project.add_clip("video", "a3", -1.0, 1.0, 0.0)
    assert project.edl_version == 2


def test_trim_over_edl():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 0.0, 5.0, 0.0)
    project.trim(clip_id, new_in=1.0, new_out=4.0)
    clip = project.get_timeline()["edl"]["tracks"][0]["clips"][0]
    assert (clip["in_point"], clip["out_point"]) == (1.0, 4.0)
    assert project.edl_version == 2
    with pytest.raises(KeyError):
        project.trim("missing")
    with pytest.raises(ValueError):
        project.trim(clip_id, new_in=4.0, new_out=4.0)
    assert project.edl_version == 2


def test_split_over_edl():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 1.0, 6.0, 10.0)
    project.split(clip_id, 12.0)
    clips = project.get_timeline()["edl"]["tracks"][0]["clips"]
    assert len(clips) == 2
    assert clips[0]["out_point"] == 3.0
    assert clips[1]["in_point"] == 3.0
    assert clips[1]["at"] == 12.0
    assert project.edl_version == 2
    with pytest.raises(ValueError):
        project.split(clip_id, 10.0)
    assert project.edl_version == 2


def test_move_over_edl():
    project = TimelineProject()
    clip_id = project.add_clip("video", "a1", 0.0, 5.0, 0.0)
    project.move(clip_id, "audio", 3.0)
    edl = project.get_timeline()["edl"]
    assert edl["tracks"][0]["clips"] == []
    assert edl["tracks"][1]["clips"][0]["id"] == clip_id
    assert edl["tracks"][1]["clips"][0]["at"] == 3.0
    assert project.edl_version == 2
    with pytest.raises(KeyError):
        project.move("missing", "video", 0.0)
    assert project.edl_version == 2


def test_get_timeline_json_and_summary():
    project = TimelineProject()
    project.add_clip("video", "a1", 0.0, 5.0, 0.0)
    project.add_clip("overlay", "a2", 1.0, 2.0, 2.0)
    timeline = project.get_timeline()
    edl = timeline["edl"]
    assert set(edl) == {"width", "height", "edl_version", "tracks"}
    assert isinstance(edl["width"], int)
    assert isinstance(edl["height"], int)
    assert isinstance(edl["edl_version"], int)
    assert json.loads(json.dumps(edl)) == edl
    assert isinstance(timeline["summary"], str)
    assert timeline["summary"].splitlines() == [
        "1080x1920 edl v2", "video: 1 clips", "audio: 0 clips", "overlay: 1 clips"
    ]


def test_two_clip_916_timeline_end_to_end(tmp_path):
    project = TimelineProject()
    project.add_clip("video", "a1", 0.0, 5.0, 0.0)
    project.add_clip("video", "a2", 3.0, 8.0, 5.0)
    project.split("clip-1", 2.0)
    project.trim("clip-2", new_in=4.0, new_out=7.0)
    edl = project.get_timeline()["edl"]
    assert (edl["width"], edl["height"], edl["edl_version"]) == (1080, 1920, 4)
    assert edl["tracks"][0]["clips"] == [
        {"id": "clip-1", "asset_id": "a1", "in_point": 0.0, "out_point": 2.0, "at": 0.0, "source_duration": None},
        {"id": "clip-3", "asset_id": "a1", "in_point": 2.0, "out_point": 5.0, "at": 2.0, "source_duration": None},
        {"id": "clip-2", "asset_id": "a2", "in_point": 4.0, "out_point": 7.0, "at": 5.0, "source_duration": None},
    ]
    output = tmp_path / "timeline.json"
    output.write_text(json.dumps(edl))
    assert json.loads(output.read_text()) == edl


def test_engine_seam():
    class FakeEngine:
        def __init__(self):
            self.calls = []

        def probe(self, asset_id):
            self.calls.append(asset_id)
            return 10.0

    fake = FakeEngine()
    project = TimelineProject(engine=fake)
    project.add_clip("video", "a1", 0.0, 5.0, 0.0)
    assert project.get_timeline()["edl"]["tracks"][0]["clips"][0]["source_duration"] == 10.0
    assert fake.calls == ["a1"]
    no_engine = TimelineProject()
    no_engine.add_clip("video", "a2", 0.0, 1.0, 0.0)
    assert no_engine.get_timeline()["edl"]["tracks"][0]["clips"][0]["source_duration"] is None
