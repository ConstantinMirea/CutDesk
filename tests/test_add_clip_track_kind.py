"""A1965: add_clip assigns a track kind when it creates a new track."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cutdesk_mcp import tools_core
from project import assets as assets_module
from project import store


@pytest.fixture(autouse=True)
def _isolate_work_dir(tmp_path, monkeypatch):
    real_create = store.create_project
    real_save = store.save_project

    def create_project(name, preset, work_dir=None):
        if work_dir is None:
            work_dir = str(tmp_path)
        return real_create(name, preset, work_dir)

    def save_project(project, work_dir=None):
        if work_dir is None:
            work_dir = str(tmp_path)
        return real_save(project, work_dir)

    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "create_project", create_project)
    monkeypatch.setattr(store, "save_project", save_project)
    yield


def _add(project_id, track, asset_id):
    return tools_core._add_clip(
        {"project_id": project_id, "track": track, "asset_id": asset_id,
         "in": 0, "out": 2, "at": 0}
    )


def _track(project_id, track_id):
    return next(
        track for track in store.open_project(project_id)["tracks"]
        if track["track_id"] == track_id
    )


@pytest.mark.parametrize(
    "track,expected_kind",
    [
        ("video", "video"),
        ("Video", "video"),
        ("AUDIO", "audio"),
        ("Overlay", "overlay"),
        ("VOICE", "voice"),
        ("MuSiC", "music"),
    ],
)
def test_named_track_gets_lowercased_name_as_kind(track, expected_kind):
    tools_core._create_project({"name": "named"})
    # A video asset: the named kind must win over the asset kind.
    _add("named", track, "media/clip.mp4")
    assert _track("named", track)["kind"] == expected_kind


def test_other_name_with_video_asset_gets_video_kind():
    tools_core._create_project({"name": "v1"})
    _add("v1", "V1", "media/clip.mp4")
    assert _track("v1", "V1")["kind"] == "video"


def test_other_name_with_image_asset_gets_video_kind():
    tools_core._create_project({"name": "img"})
    _add("img", "V1", "media/still.png")
    assert _track("img", "V1")["kind"] == "video"


def test_other_name_with_audio_asset_gets_audio_kind():
    tools_core._create_project({"name": "a1"})
    _add("a1", "A1", "media/song.wav")
    assert _track("a1", "A1")["kind"] == "audio"


def test_other_name_with_registered_audio_asset_gets_audio_kind(monkeypatch):
    monkeypatch.setattr(
        assets_module, "get_asset_info",
        lambda asset_id: {"probe": {"video_codec": "", "width": 0, "height": 0,
                                     "audio_codec": "pcm_s16le", "audio_channels": 2}},
    )
    tools_core._create_project({"name": "reg-audio"})
    _add("reg-audio", "A1", "a" * 64)
    assert _track("reg-audio", "A1")["kind"] == "audio"


def test_other_name_with_registered_image_asset_gets_video_kind(monkeypatch):
    monkeypatch.setattr(
        assets_module, "get_asset_info",
        lambda asset_id: {"probe": {"video_codec": "", "width": 1920, "height": 1080,
                                     "audio_codec": None, "audio_channels": None}},
    )
    tools_core._create_project({"name": "reg-image"})
    _add("reg-image", "V1", "b" * 64)
    assert _track("reg-image", "V1")["kind"] == "video"


def test_other_name_with_unknown_asset_gets_video_kind():
    tools_core._create_project({"name": "unknown"})
    _add("unknown", "V1", "media/mystery.xyz")
    assert _track("unknown", "V1")["kind"] == "video"


def test_add_clip_rejects_unknown_non_hex_asset_id():
    tools_core._create_project({"name": "rej"})
    with pytest.raises(ValueError) as excinfo:
        _add("rej", "V1", "missing-asset")
    message = str(excinfo.value)
    assert "missing-asset" in message
    assert "not a registered asset" in message
    assert store.open_project("rej")["tracks"] == []


def test_existing_track_is_never_modified():
    tools_core._create_project({"name": "existing"})
    _add("existing", "A1", "media/song.wav")
    assert _track("existing", "A1")["kind"] == "audio"
    # A video asset on the same track must not change its kind.
    _add("existing", "A1", "media/clip.mp4")
    assert _track("existing", "A1")["kind"] == "audio"
