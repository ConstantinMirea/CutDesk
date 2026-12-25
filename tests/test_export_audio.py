"""A1979: hermetic tests for engine.audio_export and the export_audio tool.

The fixtures build a plain project dict on tmp_path (one picture clip whose
asset carries audio, one music clip, assets in a temp work dir) and monkeypatch
engine.config's output_dir/media_roots to tmp paths. Everything else calls the
real functions: engine.audio_export.build_audio_export_plan,
engine.audio_export.export_audio, the jobqueue and cutdesk_mcp.tools.TOOLS.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.config as engine_config
import engine.render as render_module
import jobqueue.jobs as jobs_module
import project.store as store_module
from engine import audio_export


def _project(tmp_path):
    """A plain project: a picture clip whose asset has audio + a music clip."""
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    video = work_dir / "source.mp4"
    video.write_bytes(b"source video bytes")
    music = work_dir / "song.mp3"
    music.write_bytes(b"source audio bytes")
    return {
        "name": "demo project",
        "project_id": "demo",
        "duration_seconds": 2,
        "work_dir": str(work_dir),
        "tracks": [
            {
                "track_id": "v0",
                "kind": "video",
                "clips": [{
                    "clip_id": "clip1",
                    "asset_ref": "video-asset",
                    "src_in": 0.0,
                    "src_out": 2.0,
                    "tl_in": 0.0,
                    "tl_out": 2.0,
                }],
            },
            {
                "track_id": "m0",
                "kind": "music",
                "clips": [{
                    "clip_id": "clip2",
                    "asset_ref": "music-asset",
                    "src_in": 0.0,
                    "src_out": 2.0,
                    "tl_in": 0.0,
                    "tl_out": 2.0,
                }],
            },
        ],
        "assets": {
            "video-asset": {"path": str(video),
                            "probe": {"duration": 2.0, "width": 1920, "height": 1080,
                                       "audio_codec": "aac", "audio_channels": 2}},
            "music-asset": {"path": str(music),
                            "probe": {"duration": 2.0, "audio_codec": "mp3", "audio_channels": 2}},
        },
    }


def _graph(argv):
    return argv[argv.index("-filter_complex") + 1]


def test_plan_wav_audio_only(tmp_path):
    out = tmp_path / "out" / "mix.wav"
    argv = audio_export.build_audio_export_plan(_project(tmp_path), "wav", None, out)
    graph = _graph(argv)
    assert graph.endswith("[audioout]")
    assert "loudnorm=" in graph
    assert "-map" in argv and "[audioout]" in argv
    assert "-vn" in argv
    assert argv[argv.index("-c:a") + 1] == "pcm_s16le"
    assert argv[argv.index("-ar") + 1] == "48000"
    assert argv[-1] == str(out)
    joined = " ".join(argv)
    assert "-c:v" not in argv
    assert "_videoout" not in joined
    assert "-r" not in argv


def _assert_no_video_chains(argv):
    """Assert the plan's graph has no setpts chain and no video chain feeding amix."""
    graph = _graph(argv)
    assert "setpts" not in graph
    chains = [chain.strip() for chain in graph.split(";") if chain.strip()]
    for chain in chains:
        if "amix=" in chain:
            inputs = re.match(r"(?:\[[^\]]+\])+", chain)
            assert inputs, f"amix chain without inputs: {chain!r}"
            for label in re.findall(r"\[([^\]]+)\]", inputs.group(0)):
                producer = next(
                    (c for c in chains if re.search(r"\[" + re.escape(label) + r"\]\s*$", c)), None)
                if producer is not None:
                    assert ":v]" not in producer, f"video chain feeds amix: {producer!r}"
                    assert "setpts" not in producer, f"setpts chain feeds amix: {producer!r}"
    return graph


def test_plan_formats_mp3_m4a_and_unknown(tmp_path):
    project = _project(tmp_path)
    mp3 = audio_export.build_audio_export_plan(project, "mp3", None, tmp_path / "o.mp3")
    assert "-c:a" in mp3 and mp3[mp3.index("-c:a") + 1] == "libmp3lame"
    assert "-b:a" in mp3 and mp3[mp3.index("-b:a") + 1] == "320k"
    assert "-f" in mp3 and mp3[mp3.index("-f") + 1] == "mp3"
    assert mp3[-1].endswith(".mp3")

    m4a = audio_export.build_audio_export_plan(project, "m4a", None, tmp_path / "o.m4a")
    assert m4a[m4a.index("-c:a") + 1] == "aac"
    assert m4a[m4a.index("-b:a") + 1] == "192k"
    assert m4a[m4a.index("-f") + 1] == "ipod"
    assert m4a[-1].endswith(".m4a")

    with pytest.raises(ValueError) as excinfo:
        audio_export.build_audio_export_plan(project, "ogg", None, tmp_path / "o.ogg")
    assert "valid formats are flac, m4a, mp3, wav" in str(excinfo.value)


def test_plan_all_formats_have_no_video_chains(tmp_path):
    project = _project(tmp_path)
    for fmt in ("wav", "mp3", "m4a", "flac"):
        _assert_no_video_chains(audio_export.build_audio_export_plan(
            project, fmt, None, tmp_path / f"o.{fmt}"))


def test_plan_flac(tmp_path):
    assert audio_export._check_format("flac") == "flac"
    flac = audio_export.build_audio_export_plan(
        _project(tmp_path), "flac", None, tmp_path / "o.flac")
    assert flac[flac.index("-c:a") + 1] == "flac"
    assert flac[flac.index("-f") + 1] == "flac"
    assert flac[-1].endswith(".flac")
    assert "-b:a" not in flac


def test_plan_loudness_overrides_default(tmp_path):
    project = _project(tmp_path)
    graph = _graph(audio_export.build_audio_export_plan(project, "wav", -16, tmp_path / "o.wav"))
    assert "loudnorm=I=-16" in graph
    assert "loudnorm=I=-14" not in graph


def test_export_audio_job_output(tmp_path, monkeypatch):
    project = _project(tmp_path)
    monkeypatch.setattr(engine_config, "output_dir", lambda: tmp_path / "out")
    monkeypatch.setattr(engine_config, "media_roots", lambda: [str(tmp_path / "media")])

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        Path(command[-1]).write_bytes(b"ID3fake")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    # export_audio re-imports engine.render through sys.modules, which may be
    # a different module object than the one imported above; patch that one
    # too so the fake is honoured no matter which copy work() calls.
    import sys as _sys

    _sys_modules_render = _sys.modules.get("engine.render")
    if _sys_modules_render is not None and _sys_modules_render is not render_module:
        monkeypatch.setattr(_sys_modules_render, "run_ffmpeg", fake_ffmpeg)
    _engine_pkg = _sys.modules.get("engine")
    _pkg_render = getattr(_engine_pkg, "render", None) if _engine_pkg is not None else None
    if _pkg_render is not None and _pkg_render is not render_module and _pkg_render is not _sys_modules_render:
        monkeypatch.setattr(_pkg_render, "run_ffmpeg", fake_ffmpeg)
    import engine.audio_export as _audio_export_module

    if getattr(_audio_export_module, "engine_render", None) is not None:
        monkeypatch.setattr(_audio_export_module.engine_render, "run_ffmpeg", fake_ffmpeg)
    # Belt and braces: patch every real engine.render copy still reachable
    # anywhere in sys.modules, so the fresh `from engine import render`
    # inside export_audio sees the fake regardless of reload history.
    for _any_render in list(_sys.modules.values()):
        if getattr(_any_render, "__name__", "") == "engine.render" and hasattr(_any_render, "run_ffmpeg"):
            monkeypatch.setattr(_any_render, "run_ffmpeg", fake_ffmpeg)
    job_id = audio_export.export_audio(project, "mp3", None)
    assert isinstance(job_id, str) and job_id
    job = None
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = jobs_module.get_job(job_id)
        if job and job.status == "done":
            break
        time.sleep(0.01)
    assert job is not None and job.status == "done", getattr(job, "error", None)
    output = job.output
    assert output["output_path"].startswith(str(tmp_path / "out"))
    assert not output["output_path"].startswith(str(tmp_path / "media"))
    assert output["output_path"].endswith(".mp3")
    assert output["format"] == "mp3"
    assert len(output["sha256"]) == 64
    assert os.path.getsize(output["output_path"]) == 7


def test_tool_registry_and_dry_run(tmp_path, monkeypatch):
    import cutdesk_mcp.tools

    project = _project(tmp_path)
    work_dir = tmp_path / "wd"
    (work_dir / "projects" / "demo").mkdir(parents=True)
    (work_dir / "projects" / "demo" / "current.json").write_text(
        json.dumps(project), encoding="utf-8")
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(work_dir))

    assert "export_audio" in cutdesk_mcp.tools.TOOLS
    assert "export_audio" in cutdesk_mcp.tools.WRITE_TOOLS
    schema, handler = cutdesk_mcp.tools.TOOLS["export_audio"]
    assert schema["required"] == ["project_id", "format"]
    assert schema["properties"]["format"]["enum"] == ["wav", "mp3", "m4a"]
    assert schema["properties"]["dry_run"]["type"] == "boolean"

    dry = handler({"project_id": "demo", "format": "wav", "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert "job_id" not in dry["result"]

    with pytest.raises(ValueError):
        handler({"project_id": "demo", "format": "ogg"})


# ---------------------------------------------------------------------------
# A1992: build_audio_export_plan must keep the render plan's inputs and
# must not leave a leading ";" (or any unconnected picture chain) in the
# graph; the exports below run the real ffmpeg/ffprobe binaries.
# ---------------------------------------------------------------------------


def test_a1992_keeps_inputs(tmp_path):
    from presets import platforms

    import engine.render as engine_render
    from engine import compose

    project = _project(tmp_path)
    argv = audio_export.build_audio_export_plan(project, "wav", None, tmp_path / "o.wav")
    idx = argv.index("-filter_complex")
    assert argv.count("-filter_complex") == 1
    assert argv[:idx][:2] == ["ffmpeg", "-y"]
    assert argv[:idx].count("-i") >= 2
    assert "-protocol_whitelist" in argv[:idx]
    # Every entry before -filter_complex is exactly the render plan's prefix.
    plan = compose.build_render_plan(
        project, platforms.get_preset("shorts"),
        engine_render._resolve_render_assets(project))
    assert argv[:idx] == plan[:plan.index("-filter_complex")]
    assert str(tmp_path / "o.wav") == argv[-1]


def test_a1992_graph_starts_after_semicolon(tmp_path):
    graph = _graph(audio_export.build_audio_export_plan(
        _project(tmp_path), "wav", None, tmp_path / "o.wav"))
    assert not graph.startswith(";")
    assert not graph.endswith(";")
    assert ";;" not in graph
    assert graph.endswith("[audioout]")
    assert "_videoout" not in graph
    chains = graph.split(";")
    assert all(chain.strip() for chain in chains)
    outputs = []
    for chain in chains:
        match = re.search(r"\[([^\]]+)\]\s*$", chain)
        assert match, f"chain has no output label: {chain!r}"
        outputs.append(match.group(1))
    # Every output except the mapped [audioout] is consumed by another chain.
    for position, label in enumerate(outputs):
        if label == "audioout":
            continue
        assert any(f"[{label}]" in other for other_pos, other in enumerate(chains)
                   if other_pos != position), f"unconnected output label [{label}]"


def _run_ffmpeg(*args):
    result = subprocess.run(["ffmpeg", "-y", *args], capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result


def _real_project(tmp_path, video, music):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    return {
        "name": "a1992 demo",
        "project_id": "a1992-demo",
        "duration_seconds": 2,
        "work_dir": str(work_dir),
        "tracks": [
            {"track_id": "v0", "kind": "video", "clips": [{
                "clip_id": "clip1", "asset_ref": "video-asset",
                "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}]},
            {"track_id": "m0", "kind": "music", "clips": [{
                "clip_id": "clip2", "asset_ref": "music-asset",
                "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}]},
        ],
        "assets": {
            "video-asset": {"path": str(video), "probe": {
                "duration": 2.0, "width": 320, "height": 240,
                "audio_codec": "aac", "audio_channels": 2}},
            "music-asset": {"path": str(music), "probe": {
                "duration": 2.0, "audio_codec": "mp3", "audio_channels": 2}},
        },
    }


def _probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type", "-show_entries", "format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_a1992_real_exports_audio_only(tmp_path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe binaries not available")
    video = tmp_path / "clip.mp4"
    music = tmp_path / "song.mp3"
    _run_ffmpeg("-f", "lavfi", "-i",
                "testsrc2=duration=2:size=320x240:rate=10",
                "-f", "lavfi", "-i",
                "sine=frequency=440:duration=2:sample_rate=48000",
                "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video))
    _run_ffmpeg("-f", "lavfi", "-i",
                "sine=frequency=440:duration=2:sample_rate=48000",
                "-c:a", "libmp3lame", str(music))
    project = _real_project(tmp_path, video, music)
    for fmt in ("wav", "mp3", "m4a"):
        out = tmp_path / f"export.{fmt}"
        argv = audio_export.build_audio_export_plan(project, fmt, None, out)
        assert argv.count("-filter_complex") == 1
        result = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        info = _probe(out)
        types = [stream.get("codec_type") for stream in info.get("streams", [])]
        assert types.count("audio") == 1, types
        assert types.count("video") == 0, types
        assert abs(float(info["format"]["duration"]) - 2.0) <= 0.2
        detect = subprocess.run(
            ["ffmpeg", "-i", str(out), "-vn", "-af", "volumedetect",
             "-f", "null", "-"], capture_output=True, text=True, timeout=60)
        match = re.search(r"max_volume:\s*(-?[\d.]+)\s*dB", detect.stderr)
        assert match, detect.stderr
        assert float(match.group(1)) > -60, detect.stderr