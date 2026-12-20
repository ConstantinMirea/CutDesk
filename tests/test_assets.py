"""A1749: hermetic tests for the CutDesk asset registry (project/assets.py).

Everything is tmp_path based: engine.probe.probe_asset, audio.loudness.
measure_loudness and engine.config media_roots/work_dir are monkeypatched,
so the suite never touches ffmpeg, the network or real project data.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from project import assets as assets_module
from project import model, store
from engine import probe as probe_module


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def sha(monkeypatch):
    """Patch probe_asset to return a fixed probe with the real sha of the file.

    The file named ``voice.wav`` carries no audio stream, so the
    ``require_audio`` filter in resolve_project_media has something to skip.
    """
    seen = {}

    def fake_probe_asset(path):
        data = Path(path).read_bytes()
        seen["path"] = str(path)
        seen["sha256"] = _sha256_bytes(data)
        has_audio = Path(path).name != "voice.wav"
        return {
            "duration": 12.5, "fps": 30.0, "width": 1080, "height": 1920,
            "video_codec": "h264",
            "audio_codec": "aac" if has_audio else None,
            "audio_channels": 2 if has_audio else None,
            "sha256": _sha256_bytes(data),
        }

    monkeypatch.setattr(probe_module, "probe_asset", fake_probe_asset)
    return seen


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Set the allow-list to tmp_path/media plus the tmp_path work dir."""
    media = tmp_path / "media"
    media.mkdir()
    monkeypatch.setattr(assets_module.config, "media_roots", lambda: [str(media)])
    monkeypatch.setattr(assets_module.config, "work_dir", lambda: tmp_path / "work")
    return {"media": media, "work": tmp_path / "work"}


def _write(path: Path, data: bytes = b"fake media bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_register_asset_writes_index_atomically(tmp_path, roots, sha):
    media_file = _write(roots["media"] / "one.mp4")

    entry = assets_module.register_asset(str(media_file), work_dir=roots["work"])

    assert entry["asset_id"] == _sha256_bytes(media_file.read_bytes())
    assert entry["path"] == str(media_file.resolve())
    assert entry["probe"]["sha256"] == entry["asset_id"]
    assert entry["imported_by"] == "mcp"
    assert entry["imported_at"]
    assert "loudness" not in entry

    index_file = tmp_path / "work" / "assets" / "index.json"
    assert index_file.is_file()
    index = json.loads(index_file.read_text(encoding="utf-8"))
    assert entry["asset_id"] in index
    assert index[entry["asset_id"]]["path"] == str(media_file.resolve())
    # The atomic write leaves no .tmp file behind.
    assert not (tmp_path / "work" / "assets" / "index.json.tmp").exists()


def test_reimport_same_content_idempotent_and_updates_path(tmp_path, roots, sha):
    first = _write(roots["media"] / "one.mp4")
    entry_a = assets_module.register_asset(str(first), work_dir=roots["work"])

    # Same bytes at the same path: idempotent, no second entry.
    entry_b = assets_module.register_asset(str(first), work_dir=roots["work"])
    index_file = tmp_path / "work" / "assets" / "index.json"
    index = json.loads(index_file.read_text(encoding="utf-8"))
    assert len(index) == 1
    assert entry_b["imported_at"] == entry_a["imported_at"]

    # Same bytes at a second allowed path: entry["path"] updates, still one entry.
    second = _write(roots["media"] / "two.mp4", first.read_bytes())
    entry_c = assets_module.register_asset(str(second), work_dir=roots["work"], imported_by="tester")
    index = json.loads(index_file.read_text(encoding="utf-8"))
    assert len(index) == 1
    assert entry_c["asset_id"] == entry_a["asset_id"]
    assert entry_c["path"] == str(second.resolve())
    assert entry_c["imported_by"] == "tester"
    assert entry_c["imported_at"] == entry_a["imported_at"]


def test_register_asset_missing_file_errors(tmp_path, roots, sha):
    missing = roots["media"] / "ghost.mp4"
    with pytest.raises(ValueError) as excinfo:
        assets_module.register_asset(str(missing), work_dir=roots["work"])
    message = str(excinfo.value)
    assert str(missing) in message
    assert "does not exist" in message
    # Nothing was written: the allow-list check runs before any probe.
    assert not (tmp_path / "work" / "assets" / "index.json").exists()


def test_register_asset_outside_media_roots_rejected(tmp_path, roots, sha):
    outside = _write(tmp_path / "outside" / "rogue.mp4")
    with pytest.raises(ValueError) as excinfo:
        assets_module.register_asset(str(outside), work_dir=roots["work"])
    message = str(excinfo.value)
    assert "[paths] media_roots" in message
    assert str(roots["media"]) in message
    assert "outside the allowed media roots" in message


def test_register_asset_unc_path_with_spaces(tmp_path, sha, monkeypatch):
    # Hermetic stand-in for a UNC share with spaces: a local root whose
    # path contains spaces exercises the same normalisation code path.
    unc_root = tmp_path / "fileserver" / "share" / "dir with spaces"
    unc_root.mkdir(parents=True)
    monkeypatch.setattr(assets_module.config, "media_roots", lambda: [str(unc_root)])
    monkeypatch.setattr(assets_module.config, "work_dir", lambda: tmp_path / "work")

    unc_file = _write(unc_root / "clip.mp4")
    entry = assets_module.register_asset(str(unc_file), work_dir=tmp_path / "work")
    assert entry["asset_id"] == _sha256_bytes(unc_file.read_bytes())
    index_file = tmp_path / "work" / "assets" / "index.json"
    assert index_file.is_file()


def test_register_asset_measures_loudness_when_flagged(tmp_path, roots, sha, monkeypatch):
    from audio import loudness as loudness_module

    calls = []

    def fake_measure(media_path, runner=None):
        calls.append(str(media_path))
        return {"input_i": -23.5, "input_tp": -3.0}

    monkeypatch.setattr(loudness_module, "measure_loudness", fake_measure)

    media_file = _write(roots["media"] / "voice.wav")

    entry = assets_module.register_asset(str(media_file), measure_loudness=True,
                                         work_dir=roots["work"])
    assert entry["loudness"] == {"input_i": -23.5, "input_tp": -3.0}
    assert calls == [str(media_file.resolve())]

    # The default leaves "loudness" absent and does not measure.
    calls.clear()
    other = _write(roots["media"] / "other.wav", b"different bytes")
    entry = assets_module.register_asset(str(other), work_dir=roots["work"])
    assert "loudness" not in entry
    assert calls == []


def test_resolve_asset_path_detects_changed_file(tmp_path, roots, sha):
    media_file = _write(roots["media"] / "one.mp4")
    entry = assets_module.register_asset(str(media_file), work_dir=roots["work"])
    asset_id = entry["asset_id"]

    assert assets_module.resolve_asset_path(asset_id, work_dir=roots["work"]) == str(media_file.resolve())

    # Rewrite the file: the recorded sha no longer matches.
    media_file.write_bytes(b"tampered bytes")
    with pytest.raises(ValueError) as excinfo:
        assets_module.resolve_asset_path(asset_id, work_dir=roots["work"])
    message = str(excinfo.value)
    assert asset_id in message
    assert str(media_file) in message
    assert "changed since import" in message

    # A missing file also fails clearly.
    media_file.unlink()
    with pytest.raises(ValueError):
        assets_module.resolve_asset_path(asset_id, work_dir=roots["work"])

    # An unknown id fails with the unknown-asset_id message.
    with pytest.raises(ValueError) as excinfo:
        assets_module.resolve_asset_path("0" * 64, work_dir=roots["work"])
    assert "unknown asset_id" in str(excinfo.value)
    assert "list_assets" in str(excinfo.value)


def test_corrupt_index_is_backed_up_and_rebuilt(tmp_path, roots, sha):
    assets_dir = tmp_path / "work" / "assets"
    assets_dir.mkdir(parents=True)
    index_file = assets_dir / "index.json"
    index_file.write_text("not json", encoding="utf-8")

    assert assets_module.list_assets(work_dir=roots["work"]) == []
    backups = list(assets_dir.glob("index.json.corrupt-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "not json"

    # The next register_asset writes a fresh, valid index.
    media_file = _write(roots["media"] / "one.mp4")
    entry = assets_module.register_asset(str(media_file), work_dir=roots["work"])
    index = json.loads(index_file.read_text(encoding="utf-8"))
    assert entry["asset_id"] in index
    assert not (assets_dir / "index.json.tmp").exists()


def test_list_assets_filter_and_get_asset_info(tmp_path, roots, sha):
    first = _write(roots["media"] / "intro.mp4")
    second = _write(roots["media"] / "outro voice.wav", b"other bytes")
    assets_module.register_asset(str(first), work_dir=roots["work"])
    assets_module.register_asset(str(second), work_dir=roots["work"])

    everything = assets_module.list_assets(work_dir=roots["work"])
    assert len(everything) == 2
    for summary in everything:
        assert summary["asset_id"]
        assert summary["path"]
        assert summary["resolution"] == "1080x1920"
        assert summary["has_audio"] is True
        assert summary["loudness"] is False
        assert summary["imported_at"]
        assert summary["imported_by"] == "mcp"

    filtered = assets_module.list_assets(filter="VOICE", work_dir=roots["work"])
    assert len(filtered) == 1
    assert filtered[0]["path"] == str(second.resolve())

    info = assets_module.get_asset_info(filtered[0]["asset_id"], work_dir=roots["work"])
    assert info["asset_id"] == filtered[0]["asset_id"]
    assert info["path"] == str(second.resolve())

    with pytest.raises(ValueError) as excinfo:
        assets_module.get_asset_info("0" * 64, work_dir=roots["work"])
    assert "unknown asset_id" in str(excinfo.value)
    assert "list_assets" in str(excinfo.value)


def test_resolve_project_media_picks_first_clip_and_errors_when_none(tmp_path, roots, sha):
    # A real project on disk with a voice track clip and an audio track clip.
    project = store.create_project("demo", "blank", work_dir=roots["work"])
    model.add_track(project, "voice", "voice")
    model.add_track(project, "music", "audio")
    model.add_track(project, "picture", "video")
    voice_file = _write(roots["media"] / "voice.wav", b"voice bytes")
    audio_file = _write(roots["media"] / "music.wav", b"music bytes")
    model.add_clip(project, "voice",
                   {"clip_id": "c1", "asset_ref": _sha256_bytes(voice_file.read_bytes()),
                    "src_in": 0, "src_out": 5, "tl_in": 0, "tl_out": 5})
    model.add_clip(project, "music",
                   {"clip_id": "c2", "asset_ref": _sha256_bytes(audio_file.read_bytes()),
                    "src_in": 0, "src_out": 5, "tl_in": 0, "tl_out": 5})
    store.save_project(project, work_dir=roots["work"])

    # Register both clips so the registry probes drive the require_audio filter.
    assets_module.register_asset(str(voice_file), work_dir=roots["work"])
    assets_module.register_asset(str(audio_file), work_dir=roots["work"])

    # transcribe_caption kinds pick the voice clip...
    path = assets_module.resolve_project_media("demo", track_kinds=("voice", "video"),
                                               work_dir=roots["work"])
    assert path == str(voice_file.resolve())

    # ...and the loudness kinds with require_audio skip the voiceless voice
    # clip and pick the audio clip instead.
    path = assets_module.resolve_project_media("demo", track_kinds=("voice", "audio"),
                                               require_audio=True, work_dir=roots["work"])
    assert path == str(audio_file.resolve())

    # The original file bytes are only ever read, never written.
    assert voice_file.read_bytes() == b"voice bytes"
    assert audio_file.read_bytes() == b"music bytes"

    # An explicit asset_id wins and is re-hashed through the registry.
    assets_module.register_asset(str(audio_file), work_dir=roots["work"])
    path = assets_module.resolve_project_media("demo", asset_id=_sha256_bytes(audio_file.read_bytes()),
                                               work_dir=roots["work"])
    assert path == str(audio_file.resolve())

    # A project with no matching clip gets the clear fix-it error.
    empty = store.create_project("silent", "blank", work_dir=roots["work"])
    model.add_track(empty, "picture", "video")
    store.save_project(empty, work_dir=roots["work"])
    with pytest.raises(ValueError) as excinfo:
        assets_module.resolve_project_media("silent", track_kinds=("voice", "audio"),
                                            require_audio=True, work_dir=roots["work"])
    message = str(excinfo.value)
    assert "loudness: project 'silent' has no audio clip" in message
    assert "add_clip" in message

    with pytest.raises(ValueError) as excinfo:
        assets_module.resolve_project_media("silent", track_kinds=("voice", "video"),
                                            work_dir=roots["work"])
    message = str(excinfo.value)
    assert "transcribe_caption: project 'silent' has no voice or video clip" in message
    assert "add_clip" in message


def test_check_allowed_path_refuses_unc_path_outside_roots(tmp_path, roots):
    # A UNC path outside the configured media roots stays refused: the media
    # allow-list is never loosened by A1824.
    unc = r"\\fileserver\share\media.mp4"
    with pytest.raises(ValueError) as excinfo:
        assets_module.check_allowed_path(unc, work_dir=roots["work"])
    message = str(excinfo.value)
    assert "does not exist" in message or "outside the allowed media roots" in message
    # The configured roots are still named so the caller can fix the config.
    assert str(roots["media"]) in message or "does not exist" in message