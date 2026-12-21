"""A1752: hermetic tests for engine/preview.py and the render/preview tools.

Monkeypatches engine.ffmpeg.run_command and uses temp dirs only: no network,
no real ffmpeg and no GPU. The job queue runs the submitted work on its
worker thread, so render_range polls get_job until the job finishes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataclasses import dataclass

from engine import preview
from engine import ffmpeg as engine_ffmpeg
from jobqueue import jobs as jobs_module
from presets import platforms


@dataclass(frozen=True)
class _PreviewPreset:
    name: str = "preview"
    width: int = 540
    height: int = 960
    aspect_ratio: str = "9:16"
    fps: int = 30
    video_codec: str = "libx264"
    container: str = "mp4"
    audio_codec: str = "aac"


def _fake_run_command_factory(calls, stdout=""):
    def fake(argv):
        calls.append(list(argv))
        last = str(argv[-1])
        if last.endswith((".png", ".mp4", ".webm")) and "-" not in last:
            Path(last).parent.mkdir(parents=True, exist_ok=True)
            Path(last).write_bytes(b"fake")
        return stdout

    return fake


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_ffmpeg, "run_command", _fake_run_command_factory(calls))
    return calls


def _wait_for_job(job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs_module.get_job(job_id)
        if job is not None and job.status in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    return jobs_module.get_job(job_id)


def test_render_range_returns_job_and_builds_argv(monkeypatch, tmp_path, fake_ffmpeg):
    monkeypatch.setitem(platforms.PLATFORMS, "preview", _PreviewPreset())
    project = {"name": "demo", "duration_seconds": 6, "work_dir": str(tmp_path),
               "input_path": str(tmp_path / "input.mp4"), "tracks": []}
    job_id = preview.render_range(project, 1.0, 3.0, "preview")
    assert isinstance(job_id, str) and job_id
    job = _wait_for_job(job_id)
    assert job.status == "done", job.error
    argv = fake_ffmpeg[-1]
    assert "-ss" in argv and "1.0" in argv
    assert "-t" in argv and "2.0" in argv
    assert "scale=540:960" in argv


def test_render_range_outside_timeline_raises(monkeypatch, tmp_path):
    monkeypatch.setitem(platforms.PLATFORMS, "preview", _PreviewPreset())
    project = {"name": "demo", "duration_seconds": 6, "work_dir": str(tmp_path),
               "input_path": "input.mp4", "tracks": []}
    with pytest.raises(ValueError, match="outside the timeline"):
        preview.render_range(project, 4.0, 9.0, "preview")


def test_render_frame_returns_png_path(tmp_path, fake_ffmpeg):
    project = {"name": "demo", "duration_seconds": 6, "work_dir": str(tmp_path),
               "input_path": "input.mp4", "tracks": []}
    path = preview.render_frame(project, 2.5)
    assert isinstance(path, str) and path.endswith(".png")
    argv = fake_ffmpeg[-1]
    assert "-frames:v" in argv and "1" in argv


def test_contact_sheet_tile_dimensions(tmp_path, fake_ffmpeg):
    asset = {"path": str(tmp_path / "asset.mp4"), "duration": 6.0,
             "asset_id": "a" * 64, "work_dir": str(tmp_path)}
    result = preview.contact_sheet(asset, cols=3, rows=2, every_n_s=1.0)
    assert result["rows"] == 2
    assert result["tile_filter"] == "tile=3x2"
    assert "tile=3x2" in " ".join(fake_ffmpeg[-1])


def test_generate_proxy_writes_540p_mp4_and_skips_audio_only(monkeypatch, tmp_path, fake_ffmpeg):
    asset_id = "b" * 64
    result = preview.generate_proxy(
        asset_id, source_path=str(tmp_path / "asset.mp4"), work_dir=str(tmp_path),
        probe={"video_codec": "h264", "width": 1080, "height": 1920})
    assert result == str(tmp_path / "proxies" / (asset_id + ".mp4"))
    assert "scale=-2:540" in fake_ffmpeg[-1]
    assert "libx264" in fake_ffmpeg[-1]
    calls_before = len(fake_ffmpeg)
    skipped = preview.generate_proxy(
        asset_id, source_path=str(tmp_path / "audio.wav"), work_dir=str(tmp_path),
        probe={"video_codec": None})
    assert skipped["skipped"] is True
    assert skipped["path"] is None
    assert skipped["note"] == "audio-only asset; no video proxy generated"
    assert len(fake_ffmpeg) == calls_before


def test_qc_basic_reports_pass_warn_fail(monkeypatch, tmp_path):
    out = str(tmp_path / "out.mp4")
    preset = _PreviewPreset()
    monkeypatch.setattr(engine_ffmpeg, "run_command",
                        lambda argv: "black_start: 1.0 black_end: 2.0\nI: -14.0 LUFS\n")
    assert preview.qc_basic(out, preset=preset)["overall"] == "fail"
    monkeypatch.setattr(engine_ffmpeg, "run_command",
                        lambda argv: "Stream #0:0: Video: h264, 540x960\n"
                                     "silence_start: 1.0\nI: -14.0 LUFS\n")
    result = preview.qc_basic(out, preset=preset)
    assert result["overall"] == "warn"
    statuses = {item["check"]: item["status"] for item in result["items"]}
    assert statuses["silencedetect"] == "warn"
    monkeypatch.setattr(engine_ffmpeg, "run_command",
                        lambda argv: "Stream #0:0: Video: h264, 540x960\nI: -14.0 LUFS\n")
    result = preview.qc_basic(out, preset=preset)
    assert result["overall"] == "pass"
    assert all(item["status"] == "pass" for item in result["items"])


def test_tools_render_registers_preview_tools():
    import cutdesk_mcp.tools as tools_module
    import cutdesk_mcp.tools_render as tools_render

    expected = {
        "create_project", "open_project", "list_projects", "import_asset",
        "list_assets", "get_asset_info",
        "add_clip", "trim", "split", "move", "get_timeline",
        "render", "get_job", "cancel_job", "list_jobs",
        "overlay_logo", "duck_music", "loudness", "transcribe_caption",
        "duplicate_project", "delete_project", "retry_job", "set_fit",
        "render_range", "render_frame", "contact_sheet", "generate_proxy", "qc_basic",
    }
    assert set(tools_module.TOOLS) == expected
    for name in ("render_range", "render_frame", "contact_sheet", "generate_proxy"):
        schema = tools_module.TOOLS[name][0]
        assert schema["properties"].get("dry_run", {}).get("type") == "boolean"
    assert tools_module.TOOLS["render"][1] is tools_render._render
    assert tools_module.TOOLS["get_job"][1] is tools_render._get_job
    assert tools_module.TOOLS["cancel_job"][1] is tools_render._cancel_job
    assert tools_module.TOOLS["list_jobs"][1] is tools_render._list_jobs
    for name in expected:
        schema = tools_module.TOOLS[name][0]
        assert isinstance(schema.get("description"), str) and schema["description"]
