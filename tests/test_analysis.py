"""A1901: silence detection/removal and beat detection.

Hermetic: everything lives under tmp_path, lavfi WAV fixtures are generated
in-test with ffmpeg, the asset registry is a temp ``<work_dir>/assets/
index.json`` in the real shape, and librosa is mocked for the switch-on path.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import config as engine_config
from project import assets as assets_module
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


def _lavfi(path, segments):
    """Build a WAV from ``(kind, seconds)`` segments: sine tone or anullsrc."""
    inputs, parts = [], []
    for index, (kind, seconds) in enumerate(segments):
        source = ("sine=frequency=440:duration={}:sample_rate=48000".format(seconds)
                  if kind == "tone"
                  else "anullsrc=r=48000:cl=mono,atrim=duration={}".format(seconds))
        inputs.extend(["-f", "lavfi", "-i", source])
        parts.append("[{}:a]".format(index))
    cmd = ["ffmpeg", "-y", "-hide_banner"] + inputs
    if len(parts) > 1:
        cmd += ["-filter_complex", "".join(parts) + "concat=n={}:v=0:a=1[out]".format(len(parts)),
                "-map", "[out]"]
    else:
        cmd += ["-map", "0:a"]
    cmd += ["-ar", "48000", "-ac", "1", str(path)]
    subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
    return path


def _write_index(work, asset_id, path):
    assets_dir = Path(work) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "path": str(Path(path).resolve()),
        "probe": {"duration": 3.0, "fps": 0.0, "width": 0, "height": 0,
                  "video_codec": "", "audio_codec": "pcm_s16le",
                  "audio_channels": 1, "sha256": asset_id},
        "imported_at": "2026-01-01T00:00:00+00:00",
        "imported_by": "test",
    }
    (assets_dir / "index.json").write_text(json.dumps({asset_id: entry}), encoding="utf-8")
    return asset_id


def _make_project(work, wav_path, asset_id=None, track_id="audio", kind="audio",
                  src_in=0.0, src_out=3.0, tl_in=0.0, tl_out=3.0, name="demo"):
    if asset_id is None:
        asset_id = hashlib.sha256(Path(wav_path).read_bytes()).hexdigest()
    _write_index(work, asset_id, wav_path)
    project = store.create_project(name, "shorts", work)
    model.add_track(project, track_id, kind)
    model.add_clip(project, track_id, {
        "clip_id": "clip-1", "asset_ref": asset_id,
        "src_in": float(src_in), "src_out": float(src_out),
        "tl_in": float(tl_in), "tl_out": float(tl_out),
    })
    store.save_project(project, work)
    return asset_id


def _current_bytes(work, name="demo"):
    return (Path(work) / "projects" / name / "current.json").read_bytes()


def test_detect_silence_lavfi_wav(tmp_path):
    from audio.analysis import detect_silence

    wav = _lavfi(tmp_path / "mix.wav", [("tone", 1.0), ("silent", 1.0), ("tone", 1.0)])
    ranges = detect_silence(str(wav))
    assert len(ranges) == 1
    assert ranges[0]["start"] == pytest.approx(1.0, abs=0.2)
    assert ranges[0]["end"] == pytest.approx(2.0, abs=0.2)


def test_remove_silence_honours_padding_at_boundaries(tmp_path, work_dir):
    from audio.analysis import detect_silence, remove_silence

    wav = _lavfi(tmp_path / "mix.wav", [("tone", 1.0), ("silent", 1.0), ("tone", 1.0)])
    _make_project(work_dir, wav)
    ranges = detect_silence(str(wav), threshold_db=-40.0, min_len=0.5)
    assert ranges
    res = remove_silence("demo", track="audio", padding=0.2, dry_run=True)
    assert res["ops"][0]["op"] == "ripple_delete"
    assert res["ops"][0]["start"] == pytest.approx(ranges[0]["start"] - 0.2, abs=0.03)
    assert res["ops"][0]["end"] == pytest.approx(ranges[0]["end"] + 0.2, abs=0.03)

    lead = _lavfi(tmp_path / "lead.wav", [("silent", 1.0), ("tone", 2.0)])
    _make_project(work_dir, lead, src_out=3.0, tl_out=3.0, name="demo2")
    res2 = remove_silence("demo2", track="audio", padding=0.2, dry_run=True)
    assert res2["ops"][0]["start"] == 0.0


def test_remove_silence_dry_run_then_apply_one_version(tmp_path, work_dir):
    from audio.analysis import remove_silence

    wav = _lavfi(tmp_path / "mix.wav", [("tone", 1.0), ("silent", 1.0), ("tone", 1.0)])
    _make_project(work_dir, wav)
    before_version = store.open_project("demo", work_dir)["version"]
    before_bytes = _current_bytes(work_dir)

    dry = remove_silence("demo", track="audio", dry_run=True)
    assert dry["ops"]
    assert store.open_project("demo", work_dir)["version"] == before_version
    assert _current_bytes(work_dir) == before_bytes

    applied = remove_silence("demo", track="audio", dry_run=False)
    assert applied["ops"]
    after = store.open_project("demo", work_dir)
    assert after["version"] == before_version + 1
    audio = next(track for track in after["tracks"] if track["track_id"] == "audio")
    assert max(clip["tl_out"] for clip in audio["clips"]) < 3.0


def test_remove_silence_all_silent_refused(tmp_path, work_dir):
    from audio.analysis import remove_silence

    wav = _lavfi(tmp_path / "quiet.wav", [("silent", 2.0)])
    _make_project(work_dir, wav, src_out=2.0, tl_out=2.0)
    before_version = store.open_project("demo", work_dir)["version"]
    with pytest.raises(ValueError, match="refusing to remove silence"):
        remove_silence("demo", track="audio", dry_run=False)
    assert store.open_project("demo", work_dir)["version"] == before_version


def test_detect_beats_not_configured_names_config_key(tmp_path, work_dir, monkeypatch):
    from audio.analysis import detect_beats

    # Isolate from any live config.local.toml that sets
    # [analysis] beats_backend: point LOCAL_CONFIG_PATH at a file that
    # does not exist and clear the cached merged config before running.
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH",
                        tmp_path / "absent-local-config.toml")
    engine_config.reload()
    try:
        wav = _lavfi(tmp_path / "mix.wav", [("tone", 1.0), ("silent", 1.0), ("tone", 1.0)])
        with pytest.raises(ValueError) as excinfo:
            detect_beats(str(wav))
        assert "[analysis] beats_backend" in str(excinfo.value)
        assert "not configured" in str(excinfo.value)
    finally:
        monkeypatch.undo()
        engine_config.reload()


def test_detect_beats_switch_on_mocked_librosa(tmp_path, work_dir, monkeypatch):
    from audio import analysis as analysis_module

    wav = _lavfi(tmp_path / "mix.wav", [("tone", 2.0)])
    monkeypatch.setattr(engine_config, "get_config",
                        lambda: {"analysis": {"beats_backend": "librosa"}})

    class _Beat:
        @staticmethod
        def beat_track(y=None, sr=None, units=None):
            if units == "time":
                return 120.0, [0.0, 0.5, 1.0, 1.5]
            return 120.0, [0, 12, 24, 36]

    fake = types.SimpleNamespace(beat=_Beat, load=lambda path: ([], 22050),
                                 frames_to_time=lambda frames, sr=None: [float(f) * 0.25 for f in frames])
    monkeypatch.setitem(sys.modules, "librosa", fake)

    result = analysis_module.detect_beats(str(wav))
    assert result["beats"]
    assert result["beats"] == sorted(result["beats"])
    assert result["bpm"] == pytest.approx(120.0)
    assert isinstance(result["confidence"], float)


def test_snap_cuts_low_confidence_no_snap(tmp_path, work_dir, monkeypatch):
    from audio import analysis as analysis_module

    wav = _lavfi(tmp_path / "mix.wav", [("tone", 2.0)])
    _make_project(work_dir, wav, track_id="audio", src_out=2.0, tl_out=2.0)
    project = store.open_project("demo", work_dir)
    model.add_track(project, "video", "video")
    model.add_clip(project, "video", {
        "clip_id": "clip-2", "asset_ref": str(wav.resolve()),
        "src_in": 0.0, "src_out": 1.0, "tl_in": 0.51, "tl_out": 1.51,
    })
    store.save_project(project, work_dir)

    monkeypatch.setattr(analysis_module, "detect_beats",
                        lambda path: {"beats": [0.5, 1.0, 1.5], "bpm": 0.0, "confidence": 0.2})
    before_version = store.open_project("demo", work_dir)["version"]
    result = analysis_module.snap_cuts_to_beats("demo", tolerance=0.05, dry_run=True)
    assert result["snapped"] == []
    assert result["unsnapped"]
    assert store.open_project("demo", work_dir)["version"] == before_version


class _FakeRegistry:
    def __init__(self):
        self.calls = {}

    def add(self, name, description, schema, handler, write=False):
        self.calls[name] = {"description": description, "schema": schema,
                            "handler": handler, "write": write}


def test_mcp_audio_tools_register(tmp_path, work_dir, monkeypatch):
    from audio import analysis as analysis_module
    import cutdesk_mcp.tools_audio as tools_audio

    registry = _FakeRegistry()
    tools_audio.register(registry)
    assert {"detect_silence", "remove_silence", "detect_beats", "snap_cuts_to_beats"} <= set(registry.calls)
    assert registry.calls["remove_silence"]["write"] is True
    assert registry.calls["snap_cuts_to_beats"]["write"] is True
    assert registry.calls["detect_silence"]["write"] is False
    assert registry.calls["detect_beats"]["write"] is False

    monkeypatch.setattr(analysis_module, "detect_silence",
                        lambda path, threshold_db=-40.0, min_len=0.5, **kwargs:
                        [{"start": 1.0, "end": 2.0}])
    handler = registry.calls["remove_silence"]["handler"]
    dry = handler({"project_id": "demo", "dry_run": True})
    assert "result" in dry and "note" in dry

    # The dry-run handler must not need a real project; a live remove_silence
    # handler delegates to audio.analysis.remove_silence.
    monkeypatch.setattr(analysis_module, "remove_silence",
                        lambda project_id, **kwargs: {"ops": [], "removed_seconds": 0.0, "track": "audio"})
    live = handler({"project_id": "demo", "dry_run": False})
    assert live["result"]["track"] == "audio" and live["note"]
