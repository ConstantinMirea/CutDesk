"""A1963: real-librosa beat detection and snap tests (COS-442)."""

from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import config as engine_config
from project import model, store
from project import store as store_module


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    """Point engine.config work_dir at tmp_path (via env + reload)."""
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path), raising=False)
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path), raising=False)
    yield tmp_path
    engine_config.reload()


def _write_click_wav(path, duration=4.0, sample_rate=22050, interval=0.5):
    """Write a mono 16-bit WAV with short clicks every *interval* seconds."""
    frames = []
    total = int(duration * sample_rate)
    click_len = int(0.08 * sample_rate)
    for index in range(total):
        sample = 0
        offset = index % int(interval * sample_rate)
        if offset < click_len:
            decay = 1.0 - offset / click_len
            sample = int(20000 * decay * math.sin(2.0 * math.pi * 1000.0 * offset / sample_rate))
        frames.append(struct.pack("<h", sample))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"".join(frames))
    return path


def _enable_librosa(monkeypatch):
    monkeypatch.setattr(engine_config, "get_config",
                        lambda: {"analysis": {"beats_backend": "librosa"}})


def test_detect_beats_real_librosa(tmp_path, monkeypatch):
    pytest.importorskip("librosa")
    from audio import analysis as analysis_module

    _enable_librosa(monkeypatch)
    wav = _write_click_wav(tmp_path / "clicks.wav")
    result = analysis_module.detect_beats(str(wav))
    assert isinstance(result["bpm"], float)
    assert result["bpm"] == pytest.approx(120.0, abs=10.0)
    assert isinstance(result["beats"], list)
    assert len(result["beats"]) >= 2
    assert all(isinstance(beat, float) for beat in result["beats"])
    assert result["beats"] == sorted(result["beats"])
    assert isinstance(result["confidence"], float)
    assert result["confidence"] >= 0.5


def test_snap_cuts_to_beats_real_librosa(tmp_path, work_dir, monkeypatch):
    pytest.importorskip("librosa")
    from audio import analysis as analysis_module

    _enable_librosa(monkeypatch)
    wav = _write_click_wav(tmp_path / "clicks.wav")
    beats = analysis_module.detect_beats(str(wav))["beats"]
    assert len(beats) >= 3

    project = store.create_project("demo", "shorts", work_dir)
    model.add_track(project, "audio", "audio")
    model.add_clip(project, "audio", {
        "clip_id": "music-1", "asset_ref": str(wav),
        "src_in": 0.0, "src_out": 4.0, "tl_in": 0.0, "tl_out": 4.0,
    })
    model.add_track(project, "video", "video")
    tl_in = beats[2] + 0.01
    model.add_clip(project, "video", {
        "clip_id": "clip-v", "asset_ref": str(wav),
        "src_in": 0.0, "src_out": 1.0, "tl_in": tl_in, "tl_out": tl_in + 1.0,
    })
    store.save_project(project, work_dir)
    before_version = store.open_project("demo", work_dir)["version"]

    result = analysis_module.snap_cuts_to_beats(
        "demo", track="video", music_track="audio", tolerance=0.05, dry_run=True)
    assert isinstance(result["bpm"], float)
    assert result["bpm"] > 0
    snapped = {entry["clip_id"]: entry for entry in result["snapped"]}
    assert "clip-v" in snapped
    assert snapped["clip-v"]["to"] == pytest.approx(beats[2])
    assert store.open_project("demo", work_dir)["version"] == before_version


def test_as_scalar_float_accepts_scalar_and_arrays():
    numpy = pytest.importorskip("numpy")
    from audio.analysis import _as_scalar_float

    assert _as_scalar_float(120.0) == 120.0
    assert _as_scalar_float(120) == 120.0
    assert _as_scalar_float(numpy.float64(120.0)) == 120.0
    assert _as_scalar_float(numpy.array(120.0)) == 120.0
    assert _as_scalar_float(numpy.array([120.0])) == 120.0
    assert _as_scalar_float(numpy.array([[120.0, 90.0], [60.0, 30.0]])) == 120.0
