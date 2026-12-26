import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timeline.edits import TimelineProject


def test_total_duration_derived_via_real_store(tmp_path, monkeypatch):
    import cutdesk_mcp.tools
    from project import store

    # store.DEFAULT_WORK_DIR is captured at import time, so redirect both the
    # env var (per spec) and the store default; monkeypatch restores both.
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))

    created = cutdesk_mcp.tools.TOOLS["create_project"][1]({"name": "dur", "preset": "shorts"})
    project_id = created["result"]["name"]
    add_clip = cutdesk_mcp.tools.TOOLS["add_clip"][1]
    first = add_clip({"project_id": project_id, "track": "video", "asset_id": "media/a.mp4",
                      "in": 0.0, "out": 5.0, "at": 0.0})["result"]["clip_id"]
    add_clip({"project_id": project_id, "track": "video", "asset_id": "media/b.mp4",
              "in": 0.0, "out": 3.0, "at": 5.0})
    total = cutdesk_mcp.tools.TOOLS["get_timeline"][1]({"project_id": project_id})["result"]["edl"]["total_duration"]
    assert total == pytest.approx(8.0)
    assert total != 0.0
    reloaded = TimelineProject.from_project(store.open_project(project_id))
    assert reloaded.get_timeline()["edl"]["total_duration"] == pytest.approx(total)
    cutdesk_mcp.tools.TOOLS["trim"][1]({"project_id": project_id, "clip_id": first, "in": 0.0, "out": 4.0})
    after = cutdesk_mcp.tools.TOOLS["get_timeline"][1]({"project_id": project_id})["result"]["edl"]["total_duration"]
    assert after == pytest.approx(total - 1.0)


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
    assert {"width", "height", "edl_version", "tracks", "total_duration"} <= set(edl)
    assert edl["total_duration"] == 6.0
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


def _saved_project(clips_by_track, **extra):
    tracks = []
    for track_id, clips in clips_by_track.items():
        tracks.append({
            "track_id": track_id, "kind": track_id,
            "clips": [
                {"clip_id": clip_id, "asset_ref": "media/one.mp4", "src_in": 0.0,
                 "src_out": 5.0, "tl_in": float(index * 5), "tl_out": float(index * 5 + 5)}
                for index, clip_id in enumerate(clips)
            ],
        })
    project = {"version": 1, "tracks": tracks, "asset_refs": ["media/one.mp4"]}
    project.update(extra)
    return project


def test_from_project_initialises_next_clip_number_past_existing_ids():
    project = _saved_project({"video": ["clip-1"], "voice": ["clip-2"], "music": ["clip-3"]})
    timeline = TimelineProject.from_project(project)
    assert timeline._next_clip_number == 4
    assert timeline.add_clip("video", "media/two.mp4", 0.0, 2.0, 10.0) == "clip-4"
    assert timeline.add_clip("voice", "media/three.mp4", 0.0, 2.0, 12.0) == "clip-5"


def test_add_clip_after_reload_returns_unique_ids_across_tracks():
    project = _saved_project({"video": ["clip-1", "clip-2"], "music": ["clip-3"]})
    timeline = TimelineProject.from_project(project)
    assert timeline.add_clip("video", "media/two.mp4", 0.0, 2.0, 10.0) == "clip-4"
    second = timeline.add_clip("music", "media/three.mp4", 0.0, 2.0, 12.0)
    assert second == "clip-5"
    # split mints a fresh, unused id (clip-1 is 5s at 0, split inside it).
    assert timeline.split("clip-1", 2.0) in {"clip-6"}
    ids = [clip["id"] for track in timeline.tracks for clip in track["clips"]]
    assert len(ids) == len(set(ids))
    # Reloading the round-tripped project resumes past every existing id.
    reloaded = TimelineProject.from_project(timeline.to_project(project))
    assert reloaded.add_clip("video", "media/four.mp4", 0.0, 1.0, 20.0) == "clip-7"


def test_from_project_duplicate_ids_and_persisted_counter_do_not_raise():
    project = _saved_project({"video": ["clip-2", "clip-2"], "voice": ["clip-1"]})
    timeline = TimelineProject.from_project(project)  # duplicates must not raise
    assert timeline.add_clip("video", "media/two.mp4", 0.0, 1.0, 10.0) == "clip-3"
    persisted = _saved_project({"video": ["clip-1"]}, next_clip_number=9)
    assert TimelineProject.from_project(persisted).add_clip(
        "video", "media/two.mp4", 0.0, 1.0, 10.0) == "clip-9"
    # A counter below the highest existing id never reissues an existing id.
    low = _saved_project({"video": ["clip-4"]}, next_clip_number=2)
    assert TimelineProject.from_project(low).add_clip(
        "video", "media/two.mp4", 0.0, 1.0, 10.0) == "clip-5"


def test_from_project_uses_preset_dimensions():
    project = _saved_project({"video": ["clip-1"]}, preset="youtube-1080")
    timeline = TimelineProject.from_project(project)
    assert timeline.width == 1920
    assert timeline.height == 1080
    for preset, dimensions in (
        ("youtube-4k", (3840, 2160)),
        ("reels", (1080, 1920)),
        ("shorts", (1080, 1920)),
        ("tiktok", (1080, 1920)),
        ("instagram-4x5", (1080, 1350)),
        ("unknown", (1080, 1920)),
    ):
        loaded = TimelineProject.from_project(_saved_project({"video": ["clip-1"]}, preset=preset))
        assert (loaded.width, loaded.height) == dimensions


def test_from_project_uses_preset_dimensions_empty_tracks():
    cases = [
        ({"version": 1, "preset": "youtube-1080", "tracks": []}, (1920, 1080)),
        ({"version": 1, "preset": "youtube-4k", "tracks": []}, (3840, 2160)),
        ({"version": 1, "preset": "instagram-4x5", "tracks": []}, (1080, 1350)),
        ({"version": 1, "preset": "reels", "tracks": []}, (1080, 1920)),
        ({"version": 1, "tracks": []}, (1080, 1920)),
        ({"version": 1, "preset": "unknown-preset", "tracks": []}, (1080, 1920)),
        ({"version": 1, "preset": "x", "tracks": []}, (1280, 720)),
        ({"version": 1, "preset": "youtube", "tracks": []}, (1920, 1080)),
    ]
    for project, expected in cases:
        edl = TimelineProject.from_project(project).get_timeline()["edl"]
        assert (edl["width"], edl["height"]) == expected


def test_trim_and_split_leave_audio_track_positions_unchanged():
    project = TimelineProject()
    video_id = project.add_clip("video", "v1", 0.0, 8.0, 0.0)
    project.add_clip("video", "v2", 0.0, 5.0, 2.0)
    project.add_clip("audio", "a1", 0.0, 10.0, 0.0)
    project.add_clip("audio", "a2", 0.0, 5.0, 2.0)

    def ats(track_id):
        tracks = {t["id"]: t for t in project.get_timeline()["edl"]["tracks"]}
        return [clip["at"] for clip in tracks[track_id]["clips"]]

    project.trim(video_id, new_out=4.0)
    assert ats("audio") == [0.0, 2.0]
    assert ats("video") == [0.0, 4.0]  # overlapping second video clip pushed forward
    project.split(video_id, 2.0)
    assert ats("audio") == [0.0, 2.0]
    assert ats("video")[2] == 4.0


def test_trim_and_split_video_clip_do_not_move_audio_clip():
    project = TimelineProject()
    video_id = project.add_clip("video", "v1", 0.0, 5.0, 0.0)
    project.add_clip("audio", "a1", 0.0, 5.0, 0.0)
    # Overlapping audio clips: a cross-track de-overlap after a video edit
    # would push the second audio clip to 5.0; it must keep its start.
    project.add_clip("audio", "a2", 0.0, 5.0, 2.0)
    project.trim(video_id, new_in=0.0, new_out=2.0)
    tracks = {track["id"]: track for track in project.tracks}
    assert [clip["at"] for clip in tracks["audio"]["clips"]] == [0.0, 2.0]
    project.split(video_id, 1.0)
    assert [clip["at"] for clip in tracks["audio"]["clips"]] == [0.0, 2.0]
