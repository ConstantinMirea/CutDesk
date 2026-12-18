"""Tests for async render submission without starting a real ffmpeg process."""

from pathlib import Path
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.config as engine_config
from engine import render as render_module
from presets.platforms import get_preset


@pytest.fixture
def nvenc_preferred_config(monkeypatch, tmp_path):
    """Config whose preferred encoder is h264_nvenc (encoder().vcodec == h264_nvenc)."""
    (tmp_path / "config.toml").write_text('[encoder]\nprefer = "h264_nvenc"\n', encoding="utf-8")
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    engine_config.reload()
    yield
    engine_config.reload()


def test_render_returns_job_id_and_records_output_metadata(monkeypatch, tmp_path):
    def fake_ffmpeg(command, progress_callback, cancel_callback):
        assert "scale=1080:1920" in command
        output = Path(command[-1])
        output.write_bytes(b"rendered by test")
        progress_callback(2.0, None)
        cancel_callback()
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        {"name": "demo", "duration_seconds": 2, "work_dir": str(tmp_path), "input_path": "original.mp4"},
        get_preset("shorts"),
    )
    assert isinstance(job_id, str) and job_id
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status == "done":
            break
        time.sleep(0.01)
    else:
        raise AssertionError("render did not finish")
    assert len(job.output["sha256"]) == 64
    assert set(job.output) >= {"duration_seconds", "size_bytes", "encoder_version"}
    assert job.output["encoder_version"]


def _wait_for_terminal(job_id):
    deadline = time.monotonic() + 5
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError("render did not finish")


def test_nvenc_failure_falls_back_to_libx264_with_error_logged(monkeypatch, tmp_path, nvenc_preferred_config):
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        if "-c:v" in command and command[command.index("-c:v") + 1] == "h264_nvenc":
            raise RuntimeError("ffmpeg failed: [h264_nvenc @ 0x1] Failed to open NVENC encoder: driver too old")
        output = Path(command[-1])
        output.write_bytes(b"rendered by libx264 fallback")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        {"name": "nvenc-fail", "duration_seconds": 2, "work_dir": str(tmp_path), "input_path": "original.mp4"},
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    # NVENC was tried first, then the identical command with -c:v libx264.
    assert len(commands) == 2
    assert commands[0][commands[0].index("-c:v") + 1] == "h264_nvenc"
    assert commands[1][commands[1].index("-c:v") + 1] == "libx264"
    joined = " ".join(job.logs)
    assert "h264_nvenc" in joined and "driver too old" in joined
    assert "libx264" in joined
    assert job.output["video_codec"] == "libx264"
    assert job.output["requested_video_codec"] == "h264_nvenc"


def test_nvenc_success_never_falls_back(monkeypatch, tmp_path, nvenc_preferred_config):
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered by nvenc")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        {"name": "nvenc-ok", "duration_seconds": 2, "work_dir": str(tmp_path), "input_path": "original.mp4"},
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 1
    assert commands[0][commands[0].index("-c:v") + 1] == "h264_nvenc"
    assert "video_codec" not in job.output
    assert "requested_video_codec" not in job.output


def test_both_encoders_failing_marks_job_failed_with_both_errors(monkeypatch, tmp_path, nvenc_preferred_config):
    nvenc_error = "ffmpeg failed: h264_nvenc: Failed to open encoder"
    x264_error = "ffmpeg failed: libx264: No such encoder"

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        cancel_callback()
        codec = command[command.index("-c:v") + 1]
        raise RuntimeError(nvenc_error if codec == "h264_nvenc" else x264_error)

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        {"name": "both-fail", "duration_seconds": 2, "work_dir": str(tmp_path), "input_path": "original.mp4"},
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "failed"
    joined = " ".join(job.logs)
    assert "h264_nvenc: Failed to open encoder" in joined
    assert "libx264: No such encoder" in joined
