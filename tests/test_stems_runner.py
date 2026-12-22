"""A1981: focused tests for the real demucs subprocess runner.

Fake subprocess and fake checkpoint files under tmp_path only; no real
demucs, no model load, no network.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audio import stems as stems_module
from audio.stems import DemucsNotConfigured, StemError, separate_stems
from engine import config as engine_config
from project import assets as assets_module


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_registry(work_dir: Path, path: Path) -> str:
    asset_id = _sha256(path.read_bytes())
    entry = {
        "path": str(path.resolve()),
        "probe": {
            "sha256": asset_id,
            "duration": 4.0,
            "audio_codec": "pcm_s16le",
            "audio_channels": 2,
        },
        "imported_at": "2026-01-01T00:00:00+00:00",
        "imported_by": "test",
    }
    index_file = Path(assets_module.registry_path(work_dir))
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(json.dumps({asset_id: entry}), encoding="utf-8")
    return asset_id


def _make_source(tmp_path: Path) -> tuple[Path, Path, str]:
    work_dir = tmp_path / "work"
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake audio bytes for stems")
    return work_dir, source, _write_registry(work_dir, source)


class FakeBackend:
    def __init__(self):
        self.acquire_calls = 0
        self.release_calls = 0

    def acquire(self, timeout=None, cancel_check=None, log=None):
        self.acquire_calls += 1

    def release(self):
        self.release_calls += 1

    def is_unavailable(self):
        return False


def _patch_stems_config(monkeypatch, *, model="htdemucs", device="cpu"):
    monkeypatch.setattr(
        engine_config,
        "get_config",
        lambda: {"stems": {"model": model, "device": device}},
    )


def _install_checkpoint(tmp_path: Path, monkeypatch, *, empty: bool = False) -> Path:
    torch_home = tmp_path / "torch_home"
    monkeypatch.setenv("TORCH_HOME", str(torch_home))
    checkpoint_dir = torch_home / "hub" / "checkpoints"
    if not empty:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "955717e8-8726e21a.th").write_bytes(b"fake checkpoint")
    return checkpoint_dir / "955717e8-8726e21a.th"


def _fake_run_factory(calls, *, returncode=0, stdout="", stderr=""):
    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        if returncode == 0:
            out = Path(argv[argv.index("-o") + 1])
            track_dir = out / "htdemucs" / "source"
            track_dir.mkdir(parents=True, exist_ok=True)
            (track_dir / "vocals.wav").write_bytes(b"vocals")
            (track_dir / "no_vocals.wav").write_bytes(b"music")
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)
    return fake_run


def _run_runner(tmp_path, monkeypatch, *, stems="both", **fake_kwargs):
    _patch_stems_config(monkeypatch)
    _install_checkpoint(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        "audio.stems.subprocess.run", _fake_run_factory(calls, **fake_kwargs)
    )
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake audio")
    stems_dir = tmp_path / "stems"
    stems_module._default_demucs_runner(str(source), stems_dir, stems)
    return calls, stems_dir


def test_runner_happy_path_both_stems_argv_and_moves(tmp_path, monkeypatch):
    calls, stems_dir = _run_runner(tmp_path, monkeypatch, stems="both")
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert isinstance(argv, list)
    assert argv[argv.index("-n") + 1] == "htdemucs"
    assert argv[argv.index("--two-stems") + 1] == "vocals"
    assert argv[argv.index("-d") + 1] == "cpu"
    assert "-o" in argv
    assert kwargs.get("shell") is not True
    assert (stems_dir / "vocals.wav").is_file()
    assert (stems_dir / "music.wav").is_file()
    # Only the two wanted files remain; the temp folder is gone.
    assert sorted(p.name for p in stems_dir.iterdir()) == ["music.wav", "vocals.wav"]


def test_runner_vocals_only_moves_only_vocals(tmp_path, monkeypatch):
    _calls, stems_dir = _run_runner(tmp_path, monkeypatch, stems="vocals")
    assert (stems_dir / "vocals.wav").is_file()
    assert not (stems_dir / "music.wav").exists()
    assert sorted(p.name for p in stems_dir.iterdir()) == ["vocals.wav"]


def test_cpu_device_needs_no_gpu_lease(tmp_path, monkeypatch):
    _patch_stems_config(monkeypatch, device="cpu")
    calls = []

    def forbidden_default_backend(*args, **kwargs):
        raise AssertionError("default_backend must not be called on cpu")

    monkeypatch.setattr(
        "engine.gpu_lock.default_backend", forbidden_default_backend
    )

    def runner(source_path, stems_dir, stems):
        calls.append((source_path, stems_dir, stems))
        for name in (["vocals", "music"] if stems == "both" else [stems]):
            (Path(stems_dir) / "{}.wav".format(name)).write_bytes(name.encode())

    work_dir, _source, asset_id = _make_source(tmp_path)
    result = separate_stems(
        asset_id, stems="both", work_dir=work_dir, demucs_runner=runner
    )
    assert result["status"] == "done"
    assert len(calls) == 1


def test_non_cpu_device_keeps_gpu_lease(tmp_path, monkeypatch):
    _patch_stems_config(monkeypatch, device="cuda")
    backend = FakeBackend()

    def runner(source_path, stems_dir, stems):
        for name in (["vocals", "music"] if stems == "both" else [stems]):
            (Path(stems_dir) / "{}.wav".format(name)).write_bytes(name.encode())

    work_dir, _source, asset_id = _make_source(tmp_path)
    result = separate_stems(
        asset_id, stems="both", work_dir=work_dir,
        backend=backend, demucs_runner=runner,
    )
    assert result["status"] == "done"
    assert backend.acquire_calls == 1
    assert backend.release_calls == 1


def test_missing_checkpoint_raises_and_runs_nothing(tmp_path, monkeypatch):
    _patch_stems_config(monkeypatch)
    missing = _install_checkpoint(tmp_path, monkeypatch, empty=True)
    calls = []
    monkeypatch.setattr(
        "audio.stems.subprocess.run", _fake_run_factory(calls)
    )
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake audio")
    with pytest.raises(DemucsNotConfigured) as excinfo:
        stems_module._default_demucs_runner(
            str(source), tmp_path / "stems", "both"
        )
    assert str(missing) in str(excinfo.value)
    assert calls == []


def test_failed_demucs_run_raises_last_lines_and_leaves_no_files(tmp_path, monkeypatch):
    _patch_stems_config(monkeypatch)
    _install_checkpoint(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        "audio.stems.subprocess.run",
        _fake_run_factory(calls, returncode=1, stderr="first line\nsecond line\nlast boom line"),
    )
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake audio")
    stems_dir = tmp_path / "stems_failed"
    with pytest.raises(StemError) as excinfo:
        stems_module._default_demucs_runner(str(source), stems_dir, "both")
    assert "last boom line" in str(excinfo.value)
    assert [p for p in stems_dir.iterdir() if p.suffix == ".wav"] == []
    assert list(stems_dir.iterdir()) == []


def test_config_stems_defaults(monkeypatch):
    monkeypatch.setattr(engine_config, "get_config", lambda: {})
    assert engine_config.stems() == {"model": "htdemucs", "device": "cpu"}
