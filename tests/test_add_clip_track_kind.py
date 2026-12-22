"""A1965: add_clip must give a newly created track the kind of its first asset.

A video or image asset creates a ``"video"`` track and an audio asset an
``"audio"`` track, while the track id stays the exact ``track`` argument.
An existing track is never re-kinded. The tests drive the real
``cutdesk_mcp.tools.TOOLS`` handlers and the real project store under a
``tmp_path`` work dir; media is generated with ffmpeg / the stdlib ``wave``
module, so no live data or model downloads are involved.
"""

from __future__ import annotations

import struct
import subprocess
import sys
import wave
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cutdesk_mcp.tools as tools_module
from engine import config as engine_config
from project import store as store_module
from timeline.edits import TimelineProject


def _handler(name):
    return tools_module.TOOLS[name][1]


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    yield tmp_path
    engine_config.reload()


def _write_wav(path, seconds=3.0, rate=8000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"".join(struct.pack("<h", 0) for _ in range(int(seconds * rate))))
    return path


def _make_video(path):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i",
         "color=c=black:s=320x180:r=25:d=3", "-an", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(path)],
        check=True, capture_output=True,
    )
    return path


def _make_image(path):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i",
         "color=c=red:s=320x180", "-frames:v", "1", str(path)],
        check=True, capture_output=True,
    )
    return path


def _import(path):
    return _handler("import_asset")({"path": str(path)})["result"]["asset_id"]


def _create(name):
    _handler("create_project")({"name": name, "preset": "shorts"})
    return name


def _add(project_id, track, asset_id, at=0.0, out=2.0):
    return _handler("add_clip")(
        {"project_id": project_id, "track": track, "asset_id": asset_id,
         "in": 0.0, "out": out, "at": at})["result"]


def _track(project_id, track_id):
    timeline = _handler("get_timeline")({"project_id": project_id})["result"]["edl"]
    return next(track for track in timeline["tracks"] if track["id"] == track_id)


def test_add_clip_new_v1_video_asset_kind_video(work_dir):
    project_id = _create("kind-video")
    asset_id = _import(_make_video(work_dir / "clip.mp4"))
    _add(project_id, "V1", asset_id, out=3.0)
    track = _track(project_id, "V1")
    assert track["id"] == "V1"
    assert track["kind"] == "video"
    assert len(track["clips"]) == 1


def test_add_clip_new_v1_image_asset_kind_video(work_dir):
    project_id = _create("kind-image")
    asset_id = _import(_make_image(work_dir / "still.png"))
    _add(project_id, "V1", asset_id, out=2.0)
    track = _track(project_id, "V1")
    assert track["id"] == "V1"
    assert track["kind"] == "video"
    assert len(track["clips"]) == 1


def test_add_clip_new_a1_audio_asset_kind_audio(work_dir):
    project_id = _create("kind-audio")
    asset_id = _import(_write_wav(work_dir / "voice.wav"))
    _add(project_id, "A1", asset_id, out=3.0)
    track = _track(project_id, "A1")
    assert track["id"] == "A1"
    assert track["kind"] == "audio"
    assert len(track["clips"]) == 1


def test_add_clip_keeps_existing_track_kind(work_dir):
    project_id = _create("kind-keeps")
    video_id = _import(_make_video(work_dir / "clip.mp4"))
    audio_id = _import(_write_wav(work_dir / "voice.wav"))
    _add(project_id, "V1", video_id, at=0.0, out=2.0)
    _add(project_id, "V1", audio_id, at=2.0, out=1.0)
    _add(project_id, "V1", video_id, at=3.0, out=1.0)
    track = _track(project_id, "V1")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 3
    reloaded = TimelineProject.from_project(store_module.open_project(project_id))
    assert reloaded._find_track("V1")["kind"] == "video"


def test_edit_by_transcript_after_add_clip_on_v1(work_dir):
    from captions import transcript as transcript_module

    project_id = _create("kind-transcript")
    asset_id = _import(_make_video(work_dir / "clip.mp4"))
    _add(project_id, "V1", asset_id, out=3.0)
    project = store_module.open_project(project_id)
    clip = next(clip for track in project["tracks"] if track["track_id"] == "V1"
                for clip in track["clips"])
    transcript = transcript_module.build_transcript(
        asset_id, asset_id,
        [{"text": "hello", "start": 0.2, "end": 0.7},
         {"text": "world", "start": 0.8, "end": 1.2}],
        [{"clip_id": clip["clip_id"], "src_in": clip["src_in"],
          "src_out": clip["src_out"], "asset_version": asset_id}],
    )
    result = transcript_module.edit_by_transcript(project, transcript, ["w-0001"])
    assert result["ops"]


def test_transcribe_caption_accepts_audio_kind_track(work_dir):
    project_id = _create("kind-transcribe")
    asset_id = _import(_write_wav(work_dir / "voice.wav"))
    _add(project_id, "A1", asset_id, out=3.0)
    assert _track(project_id, "A1")["kind"] == "audio"
    with mock.patch("jobqueue.jobs.submit", return_value="job-a1965") as submit:
        result = _handler("transcribe_caption")({"project_id": project_id})
    submit.assert_called_once()
    assert result["result"]["status"] == "queued"
