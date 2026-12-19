import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import ffmpeg, probe


def test_import_asset_returns_asset_id_and_probe_info(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"fake video bytes")
    ffprobe_json = json.dumps(
        {
            "format": {"duration": "12.5"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "avg_frame_rate": "25/1"},
                {"codec_type": "audio", "codec_name": "aac", "channels": 2},
            ],
        }
    )
    monkeypatch.setattr(probe, "run_command", lambda command: ffprobe_json)

    result = ffmpeg.import_asset(source)

    assert result["asset_id"] == hashlib.sha256(b"fake video bytes").hexdigest()
    assert result["probe"] == {
        "duration": 12.5,
        "fps": 25.0,
        "width": 1920,
        "height": 1080,
        "video_codec": "h264",
        "audio_codec": "aac",
        "audio_channels": 2,
        "sha256": hashlib.sha256(b"fake video bytes").hexdigest(),
    }


def test_nvenc_detection(monkeypatch):
    monkeypatch.setattr(ffmpeg, "run_command", lambda command: " V....D hevc_nvenc NVIDIA NVENC hevc encoder")
    assert ffmpeg.detect_nvenc_nvdec()["nvenc"] is True
    monkeypatch.setattr(ffmpeg, "run_command", lambda command: " V....D libx264 H.264 software encoder")
    assert ffmpeg.detect_nvenc_nvdec()["nvenc"] is False


def test_ffmpeg_version_parsed(monkeypatch):
    monkeypatch.setattr(ffmpeg, "run_command", lambda command: "ffmpeg version 7.1 Copyright")
    assert ffmpeg.get_ffmpeg_version() == "7.1"


def test_load_config_defaults(tmp_path):
    # A1728: work_dir is machine-specific, so it is built from tmp_path here
    # (a neutral placeholder under the temp dir) rather than a hardcoded
    # drive-letter Dev path that the hygiene scan must never see in a tracked
    # file. The committed config.toml intentionally carries no work_dir.
    work_dir = tmp_path / "work"
    config_copy = tmp_path / "config.toml"
    config_copy.write_text(
        '[server]\nport = 8003\nbind = "localhost"\nlan = false\n\n'
        f'[paths]\nwork_dir = "{work_dir.as_posix()}"\n',
        encoding="utf-8",
    )

    config = ffmpeg.load_config(config_copy)

    assert config["server"]["port"] == 8003
    assert config["server"]["bind"] == "localhost"
    assert config["paths"]["work_dir"] == work_dir.as_posix()
