"""Tests for async render submission without starting a real ffmpeg process."""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import render as render_module
from presets.platforms import get_preset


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
