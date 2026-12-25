"""Hermetic tests for CPU-only previews, proxies and basic QC (A1752)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import preview as preview_module  # noqa: E402
from engine import ffmpeg as ffmpeg_module  # noqa: E402
from presets.platforms import Preset  # noqa: E402


def _wait_done(job_id, timeout=10.0):
    from jobqueue import jobs as jobs_module

    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs_module.get_job(job_id)
        if job is not None and job.status in ("done", "failed", "cancelled"):
            return job
    raise AssertionError("job {} did not finish".format(job_id))


def _record_argv(tmp_path, monkeypatch, stdout=""):
    calls = []

    def fake_run_command(argv, **kwargs):
        calls.append(list(argv))
        output = argv[-1]
        if str(output).endswith((".png", ".mp4", ".png")) or output.endswith("-"):
            if output != "-":
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_bytes(b"fake")
        return stdout

    monkeypatch.setattr(ffmpeg_module, "run_command", fake_run_command)
    # preview imports ffmpeg module object, so patching engine.ffmpeg works.
    return calls


def test_render_range_returns_job_and_builds_argv(tmp_path, monkeypatch):
    calls = _record_argv(tmp_path, monkeypatch)
    from presets import platforms

    monkeypatch.setattr(
        platforms, "get_preset",
        lambda name: Preset(name="preview", width=540, height=960, aspect_ratio="9:16",
                            fps=30, video_codec="libx264", container="mp4", audio_codec="aac"),
    )
    import hashlib

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip bytes")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    project = {"name": "demo", "work_dir": str(tmp_path), "duration_seconds": 6.0,
               "input_path": "input.mp4",
               "tracks": [{"track_id": "v0", "kind": "video", "clips": [
                   {"clip_id": "clip1", "asset_ref": digest, "src_in": 0.0,
                    "src_out": 6.0, "tl_in": 0.0, "tl_out": 6.0}]} ],
               "assets": {digest: {"path": str(source), "sha256": digest,
                                   "probe": {"duration": 6.0, "width": 320, "height": 180,
                                             "fps": 30.0, "audio_codec": "aac",
                                             "audio_channels": 2}}}}
    job_id = preview_module.render_range(project, 1.0, 3.0, "preview")
    assert isinstance(job_id, str) and job_id
    job = _wait_done(job_id)
    assert job.status == "done", job.output
    assert calls
    argv = next(
        call for call in calls
        if call and Path(str(call[-1])).is_relative_to(tmp_path / "previews")
    )
    assert any("scale=540:960" in arg for arg in argv)
    assert Path(argv[-1]).is_relative_to(tmp_path / "previews")
    assert str(source) in argv
    assert "input.mp4" not in argv


def test_render_range_outside_timeline_raises(tmp_path):
    project = {"name": "demo", "work_dir": str(tmp_path), "duration_seconds": 6.0, "tracks": []}
    with pytest.raises(ValueError) as excinfo:
        preview_module.render_range(project, 4.0, 9.0, "shorts")
    assert "outside the timeline" in str(excinfo.value)
    assert "4.0" in str(excinfo.value) and "9.0" in str(excinfo.value)


def test_render_frame_returns_png_path(tmp_path, monkeypatch):
    calls = _record_argv(tmp_path, monkeypatch)
    project = {"name": "demo", "work_dir": str(tmp_path), "duration_seconds": 6.0,
               "input_path": "input.mp4", "tracks": []}
    path = preview_module.render_frame(project, 2.5)
    assert isinstance(path, str) and path.endswith(".png")
    assert calls and "-frames:v" in calls[0] and "1" in calls[0]


def test_contact_sheet_tile_dimensions(tmp_path, monkeypatch):
    calls = _record_argv(tmp_path, monkeypatch)
    asset = {"path": str(tmp_path / "source.mp4"), "duration": 6.0, "work_dir": str(tmp_path)}
    result = preview_module.contact_sheet(asset, cols=3, rows=2, every_n_s=1.0)
    assert result["rows"] == 2
    assert result["tile_filter"] == "tile=3x2"
    assert calls and any("tile=3x2" in arg for arg in calls[0])


def test_generate_proxy_writes_540p_mp4_and_skips_audio_only(tmp_path, monkeypatch):
    calls = _record_argv(tmp_path, monkeypatch)
    asset_id = "a" * 64
    out = preview_module.generate_proxy(
        asset_id, source_path=str(tmp_path / "source.mp4"), work_dir=str(tmp_path),
        probe={"video_codec": "h264", "width": 1920, "height": 1080},
    )
    assert out == str(tmp_path / "proxies" / (asset_id + ".mp4"))
    assert calls and "scale=-2:540" in calls[0]
    calls.clear()
    skipped = preview_module.generate_proxy(
        asset_id, source_path=str(tmp_path / "audio.mp3"), work_dir=str(tmp_path),
        probe={"video_codec": None},
    )
    assert skipped == {"path": None, "skipped": True,
                       "note": "audio-only asset; no video proxy generated"}
    assert calls == []


def test_qc_basic_reports_pass_warn_fail(tmp_path, monkeypatch):
    preset = Preset(name="preview", width=540, height=960, aspect_ratio="9:16", fps=30,
                    video_codec="libx264", container="mp4", audio_codec="aac")
    _record_argv(tmp_path, monkeypatch, stdout="black_start:1 black_end:2\nI: -14.0 LUFS\nStream: 540x960")
    assert preview_module.qc_basic("out.mp4", preset=preset)["overall"] == "fail"

    _record_argv(tmp_path, monkeypatch, stdout="silence_start: 1\nI: -14.0 LUFS\nStream: 540x960")
    assert preview_module.qc_basic("out.mp4", preset=preset)["overall"] == "warn"

    _record_argv(tmp_path, monkeypatch, stdout="I: -14.0 LUFS\nStream: 540x960")
    assert preview_module.qc_basic("out.mp4", preset=preset)["overall"] == "pass"


def test_tools_render_registers_preview_tools():
    import cutdesk_mcp.tools as tools_module
    import registry_expectations

    live = registry_expectations.live_tool_names()
    assert live == registry_expectations.live_tool_names()
    assert live
    for name in ("render_range", "render_frame", "contact_sheet", "generate_proxy"):
        schema = tools_module.TOOLS[name][0]
        assert schema["properties"].get("dry_run", {}).get("type") == "boolean"
