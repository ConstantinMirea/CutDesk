"""A1965: add_clip must give a new track the kind of its first asset.

Video and image assets create a "video" track, audio-only assets an
"audio" track, and an existing track is never re-kinded. Hermetic:
tmp_path only, no network, no ffmpeg, no live project data.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cutdesk_mcp.tools
from project import assets, store

VIDEO_ASSET_ID = "a" * 64
IMAGE_ASSET_ID = "b" * 64
AUDIO_ASSET_ID = "c" * 64

VIDEO_PROBE = {
    "duration": 10.0,
    "fps": 30.0,
    "width": 1920,
    "height": 1080,
    "video_codec": "h264",
    "audio_codec": None,
    "audio_channels": None,
    "sha256": "video-sha",
}

IMAGE_PROBE = {
    "duration": 0.0,
    "fps": 0.0,
    "width": 1080,
    "height": 1920,
    "video_codec": "png",
    "audio_codec": None,
    "audio_channels": None,
    "sha256": "image-sha",
}

AUDIO_PROBE = {
    "duration": 10.0,
    "fps": 0.0,
    "width": 0,
    "height": 0,
    "video_codec": "",
    "audio_codec": "aac",
    "audio_channels": 2,
    "sha256": "audio-sha",
}


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    return tmp_path


def _seed(work_dir, asset_id, path, probe):
    index_path = assets._index_path(work_dir)
    index = assets._load_index(index_path)
    index[asset_id] = {
        "path": path,
        "probe": probe,
        "imported_at": "2026-12-22T00:00:00+00:00",
        "imported_by": "test",
    }
    assets._save_index(index, index_path)


def _create_project(name="demo"):
    created = cutdesk_mcp.tools.TOOLS["create_project"][1]({"name": name, "preset": "shorts"})
    return created["result"]["name"]


def _add_clip(project_id, track, asset_id, at=0.0):
    return cutdesk_mcp.tools.TOOLS["add_clip"][1](
        {"project_id": project_id, "track": track, "asset_id": asset_id,
         "in": 0.0, "out": 10.0, "at": at}
    )


def _track(project_id, track_id):
    snapshot = cutdesk_mcp.tools.TOOLS["get_timeline"][1]({"project_id": project_id})["result"]
    for track in snapshot["edl"]["tracks"]:
        if track["id"] == track_id:
            return track
    raise AssertionError("track {!r} not in timeline: {!r}".format(track_id, snapshot["edl"]["tracks"]))


def test_add_clip_new_v1_video_asset_kind_video(tmp_path, monkeypatch):
    work_dir = _isolate(tmp_path, monkeypatch)
    _seed(work_dir, VIDEO_ASSET_ID, "media/clip.mp4", VIDEO_PROBE)
    project_id = _create_project()
    _add_clip(project_id, "V1", VIDEO_ASSET_ID)
    track = _track(project_id, "V1")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 1


def test_add_clip_new_v1_image_asset_kind_video(tmp_path, monkeypatch):
    work_dir = _isolate(tmp_path, monkeypatch)
    _seed(work_dir, IMAGE_ASSET_ID, "media/still.png", IMAGE_PROBE)
    project_id = _create_project()
    _add_clip(project_id, "V1", IMAGE_ASSET_ID)
    track = _track(project_id, "V1")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 1


def test_add_clip_new_a1_audio_asset_kind_audio(tmp_path, monkeypatch):
    work_dir = _isolate(tmp_path, monkeypatch)
    _seed(work_dir, AUDIO_ASSET_ID, "media/narration.aac", AUDIO_PROBE)
    project_id = _create_project()
    _add_clip(project_id, "A1", AUDIO_ASSET_ID)
    track = _track(project_id, "A1")
    assert track["kind"] == "audio"
    assert len(track["clips"]) == 1


def test_add_clip_keeps_existing_track_kind(tmp_path, monkeypatch):
    work_dir = _isolate(tmp_path, monkeypatch)
    _seed(work_dir, VIDEO_ASSET_ID, "media/clip.mp4", VIDEO_PROBE)
    _seed(work_dir, AUDIO_ASSET_ID, "media/narration.aac", AUDIO_PROBE)
    project_id = _create_project()
    _add_clip(project_id, "V1", VIDEO_ASSET_ID, at=0.0)
    _add_clip(project_id, "V1", VIDEO_ASSET_ID, at=10.0)
    _add_clip(project_id, "V1", AUDIO_ASSET_ID, at=20.0)
    track = _track(project_id, "V1")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 3


def test_edit_by_transcript_after_add_clip_on_v1(tmp_path, monkeypatch):
    work_dir = _isolate(tmp_path, monkeypatch)
    _seed(work_dir, VIDEO_ASSET_ID, "media/clip.mp4", VIDEO_PROBE)
    project_id = _create_project()
    _add_clip(project_id, "V1", VIDEO_ASSET_ID)
    project = store.open_project(project_id)
    track = next(t for t in project["tracks"] if t["track_id"] == "V1")
    assert track["kind"] == "video"
    clip = track["clips"][0]
    snapshot = [{
        "clip_id": clip["clip_id"],
        "src_in": clip["src_in"],
        "src_out": clip["src_out"],
        "asset_version": "sha-1",
    }]
    from captions.transcript import build_transcript, edit_by_transcript

    transcript = build_transcript(
        VIDEO_ASSET_ID, "sha-1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        snapshot,
    )
    result = edit_by_transcript(project, transcript, ["w-0001"])
    assert len(result["ops"]) >= 1
    assert result["ops"][0]["op"] == "ripple_delete"
    assert result["kept_text"] == "hello"
