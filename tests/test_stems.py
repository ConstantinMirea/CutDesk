"""A1909: focused tests for replace_audio and separate_stems.

Fake LeaseBackend and fake demucs_runner are injected; temp work_dir,
no real demucs, no network, no GPU.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import pytest

from audio import stems as stems_module
from audio.stems import (
    DemucsNotConfigured,
    GpuUnavailable,
    StemError,
    separate_stems,
)
from cutdesk_mcp.tools import TOOLS
from engine import config as engine_config
from project import assets as assets_module
from timeline.edits import TimelineProject


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_registry(work_dir: Path, path: Path, *, has_audio: bool) -> str:
    asset_id = _sha256(path.read_bytes())
    entry = {
        "path": str(path.resolve()),
        "probe": {
            "sha256": asset_id,
            "duration": 4.0,
            "audio_codec": "pcm_s16le" if has_audio else None,
            "audio_channels": 2 if has_audio else None,
        },
        "imported_at": "2026-01-01T00:00:00+00:00",
        "imported_by": "test",
    }
    index_file = Path(assets_module.registry_path(work_dir))
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(json.dumps({asset_id: entry}), encoding="utf-8")
    return asset_id


def _make_source(tmp_path: Path, *, has_audio: bool = True) -> tuple[Path, Path, str]:
    work_dir = tmp_path / "work"
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake audio bytes for stems")
    return work_dir, source, _write_registry(work_dir, source, has_audio=has_audio)


class FakeBackend:
    def __init__(self, *, unavailable: bool = False):
        self._unavailable = unavailable
        self.acquire_calls = 0
        self.release_calls = 0

    def acquire(self, timeout=None, cancel_check=None, log=None):
        self.acquire_calls += 1

    def release(self):
        self.release_calls += 1

    def is_unavailable(self):
        return self._unavailable


def _fake_runner(written, *, backend=None):
    def runner(source_path, stems_dir, stems):
        wanted = ["vocals", "music"] if stems == "both" else [stems]
        for name in wanted:
            target = Path(stems_dir) / "{}.wav".format(name)
            target.write_bytes("stem:{}:{}".format(name, source_path).encode())
            written[name] = target
        if backend is not None:
            written["held"] = backend.acquire_calls
    return runner


def _make_real_wav(path: Path) -> Path:
    """Write a short 0.1s mono 16-bit 8kHz wav with the stdlib wave module."""
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8000)
        wav_file.writeframes(b"\x00\x00" * 800)
    return path


def _import_real_wav(tmp_path: Path, monkeypatch) -> str:
    """Import a real wav through the real import_asset TOOLS handler.

    CUTDESK_WORK_DIR points at tmp_path and engine.config is reloaded, so
    import_asset registers under tmp_path (the canonical work dir). The
    wav sits inside tmp_path, hence inside the allowed media roots.
    """
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    wav_path = _make_real_wav(tmp_path / "source.wav")
    imported = TOOLS["import_asset"][1]({"path": str(wav_path)})
    return imported["result"]["asset_id"]


def test_separate_stems_falls_back_to_canonical_registry(tmp_path, monkeypatch):
    asset_id = _import_real_wav(tmp_path, monkeypatch)
    result = stems_module.separate_stems(
        asset_id, stems="both", work_dir=tmp_path / "stems",
        backend=FakeBackend(), demucs_runner=_fake_runner({}),
    )
    assert result["status"] == "done"
    registry = assets_module.load_registry()
    for stem_id in (result["stems"]["vocals"], result["stems"]["music"]):
        assert stem_id in registry
        assert registry[stem_id]["probe"]["sha256"] == stem_id


def test_separate_stems_handler_uses_canonical_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty_torch_home"))
    asset_id = _import_real_wav(tmp_path, monkeypatch)
    try:
        response = TOOLS["separate_stems"][1]({"asset_id": asset_id})
    except (DemucsNotConfigured, ValueError) as err:
        message = str(err)
        assert "unknown asset_id" not in message
        assert "missing asset" not in message.lower()
        assert "demucs not configured" in message.lower()
        return
    payload = response.get("result", {})
    assert payload.get("status") == "waiting_gpu"
    assert "unknown asset_id" not in str(payload)


def test_separate_stems_unknown_asset_names_canonical_index(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    missing_id = "0" * 64
    with pytest.raises(StemError) as excinfo:
        stems_module.separate_stems(missing_id, work_dir=tmp_path / "stems",
                                     backend=FakeBackend(), demucs_runner=_fake_runner({}))
    message = str(excinfo.value)
    assert missing_id in message
    assert str(tmp_path / "assets" / "index.json") in message


def test_replace_audio_start_and_sync():
    timeline = TimelineProject()
    timeline.add_clip("video", "vid-asset", 0.0, 4.0, 2.0)
    timeline.add_clip("video", "vid-asset", 0.0, 4.0, 6.0)
    first = timeline.add_clip("audio", "old-asset", 0.0, 4.0, 3.0)
    second = timeline.add_clip("audio", "old-asset", 0.0, 4.0, 7.0)
    version = timeline.edl_version

    timeline.replace_audio(first, "new-asset", align="start")
    _, clip = timeline._find_clip(first)
    assert clip["asset_id"] == "new-asset"
    assert clip["at"] == 3.0
    assert timeline.edl_version == version + 1

    timeline.replace_audio(first, "sync-asset", align="sync")
    assert clip["asset_id"] == "sync-asset"
    assert clip["at"] == 2.0

    timeline.replace_audio(second, "sync-asset", align="sync")
    _, second_clip = timeline._find_clip(second)
    assert second_clip["at"] == 6.0

    timeline.replace_audio("audio", "track-asset", align="start")
    assert timeline._find_clip(first)[1]["asset_id"] == "track-asset"
    assert timeline._find_clip(second)[1]["asset_id"] == "track-asset"

    early = TimelineProject()
    early_id = early.add_clip("audio", "old", 0.0, 2.0, 1.0)
    early.replace_audio(early_id, "new", align="sync")
    assert early._find_clip(early_id)[1]["at"] == 0.0


def test_replace_audio_unknown_clip_raises_keyerror():
    timeline = TimelineProject()
    timeline.add_clip("audio", "old", 0.0, 2.0, 0.0)
    with pytest.raises(KeyError):
        timeline.replace_audio("clip-99", "new")
    with pytest.raises(KeyError):
        timeline.replace_audio("no-such-track", "new")


def test_separate_stems_video_only_asset_errors(tmp_path):
    work_dir, _source, asset_id = _make_source(tmp_path, has_audio=False)
    with pytest.raises(StemError, match="no audio"):
        separate_stems(asset_id, work_dir=work_dir, backend=FakeBackend(),
                       demucs_runner=_fake_runner({}))
    with pytest.raises(StemError):
        separate_stems(asset_id, stems="other", work_dir=work_dir,
                       backend=FakeBackend(), demucs_runner=_fake_runner({}))


def test_separate_stems_waiting_gpu_when_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(
        engine_config, "get_config",
        lambda: {"stems": {"model": "htdemucs", "device": "cuda"}},
    )
    work_dir, _source, asset_id = _make_source(tmp_path)
    with pytest.raises(GpuUnavailable) as excinfo:
        separate_stems(asset_id, work_dir=work_dir, backend=FakeBackend(unavailable=True),
                       demucs_runner=_fake_runner({}))
    assert str(excinfo.value).startswith("waiting_gpu: ")


def test_separate_stems_registers_stems(tmp_path):
    work_dir, _source, asset_id = _make_source(tmp_path)
    written = {}
    result = separate_stems(asset_id, stems="both", work_dir=work_dir,
                            backend=FakeBackend(), demucs_runner=_fake_runner(written))
    assert result["status"] == "done"
    assert result["job_id"]
    assert Path(result["dir"]).parent == Path(work_dir) / "stems"
    assert Path(result["dir"]).name == asset_id
    assert (Path(result["dir"]) / "vocals.wav").is_file()
    assert (Path(result["dir"]) / "music.wav").is_file()
    assert result["stems"]["vocals"]
    assert result["stems"]["music"]
    registry = assets_module.load_registry(work_dir)
    for stem_id, name in ((result["stems"]["vocals"], "vocals"),
                          (result["stems"]["music"], "music")):
        assert stem_id in registry
        assert Path(registry[stem_id]["path"]).name == name + ".wav"
        assert registry[stem_id]["probe"]["sha256"] == stem_id


def test_separate_stems_demucs_not_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty_torch_home"))
    work_dir, _source, asset_id = _make_source(tmp_path)
    with pytest.raises(DemucsNotConfigured, match="demucs not configured"):
        separate_stems(asset_id, work_dir=work_dir, backend=FakeBackend())


def test_stems_uses_gpu_lease(tmp_path, monkeypatch):
    monkeypatch.setattr(
        engine_config, "get_config",
        lambda: {"stems": {"model": "htdemucs", "device": "cuda"}},
    )
    work_dir, _source, asset_id = _make_source(tmp_path)
    backend = FakeBackend()
    written = {}
    # Track lease held state by observing acquire before runner writes.
    runner = _fake_runner(written, backend=backend)
    result = separate_stems(asset_id, stems="both", work_dir=work_dir,
                            backend=backend, demucs_runner=runner)
    assert backend.acquire_calls == 1
    assert backend.release_calls == 1
    assert written["held"] == 1
    assert result["status"] == "done"
