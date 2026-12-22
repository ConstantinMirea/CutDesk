"""A1898: tests for visual.thumbnail and the thumbnail MCP handlers.

Hermetic: synthetic lavfi sources are generated with ffmpeg into tmp_path,
ffmpeg is mocked only where the test asserts argv, and face/eyes scorers are
plain lambdas. No network.
"""

import json
import subprocess
from pathlib import Path

import pytest

import engine.probe
from visual import thumbnail
from cutdesk_mcp import tools_intel


def _run_ffmpeg(argv):
    subprocess.run(argv, check=True, capture_output=True, text=True)


def _noise_then_gray(path):
    """1s of sharp noise followed by 1s of flat gray (d=1 on each source)."""
    _run_ffmpeg([
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", "nullsrc=s=320x180:r=25:d=1,noise=alls=40:allf=t+u",
        "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=25:d=1",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ])


def _gray_only(path, seconds=2):
    _run_ffmpeg([
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=25:d={}".format(seconds),
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ])


def _probe_size(path):
    payload = json.loads(engine.probe.run_command([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", str(path),
    ]))
    video = next(stream for stream in payload["streams"]
                 if stream.get("codec_type") == "video")
    return int(video["width"]), int(video["height"])


def test_sharpness_ordering_top_frame_first(tmp_path):
    source = tmp_path / "source.mp4"
    _noise_then_gray(source)
    result = thumbnail.pick_thumbnails(str(source), n=5, work_dir=tmp_path)
    candidates = result["candidates"]
    assert candidates, "expected thumbnail candidates"
    assert candidates[0]["time"] < 1.0, "sharp noise frames should rank first"
    assert candidates[0]["sharpness"] > candidates[-1]["sharpness"]
    assert candidates[0]["sharpness"] > 100.0


def test_pick_thumbnails_returns_n_with_scores(tmp_path):
    source = tmp_path / "source.mp4"
    _gray_only(source)
    result = thumbnail.pick_thumbnails(str(source), n=3, work_dir=tmp_path,
                                       face_scorer=lambda path: 0.5,
                                       eyes_scorer=lambda path: 0.25)
    candidates = result["candidates"]
    assert len(candidates) == 3
    assert result["warning"] is None
    for candidate in candidates:
        assert set(candidate) == {"time", "score", "sharpness", "face", "eyes", "colorfulness"}
        assert candidate["face"] == 0.5
        assert candidate["eyes"] == 0.25
    scores = [candidate["score"] for candidate in candidates]
    assert scores == sorted(scores, reverse=True)


def test_all_blurry_returns_best_with_warning(tmp_path):
    source = tmp_path / "source.mp4"
    _gray_only(source)
    result = thumbnail.pick_thumbnails(str(source), n=5, work_dir=tmp_path)
    assert len(result["candidates"]) == 1
    assert result["warning"]
    assert "blurry" in result["warning"].lower()


def test_compose_thumbnail_outputs_1280x720_and_1080x1920(tmp_path):
    source = tmp_path / "source.mp4"
    _gray_only(source)
    result = thumbnail.compose_thumbnail(str(source), "My Title", work_dir=tmp_path)
    assert result["sizes"] == [[1280, 720], [1080, 1920]]
    assert len(result["outputs"]) == 2
    assert len(result["argv"]) == 2
    for output, expected_size in zip(result["outputs"], result["sizes"]):
        assert Path(output).is_file()
        assert Path(output).parent.name == "thumbnails"
        assert _probe_size(output) == tuple(expected_size)


def test_compose_thumbnail_drawtext_argv_and_escaping(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    _gray_only(source)
    captured = []
    real_run_command = engine.probe.run_command

    def fake_run_command(argv):
        if argv and argv[0] == "ffmpeg":
            captured.append(argv)
            return ""
        return real_run_command(argv)

    monkeypatch.setattr(engine.probe, "run_command", fake_run_command)
    result = thumbnail.compose_thumbnail(
        str(source), "Cut: Desk's 100% vlog", work_dir=tmp_path)
    assert len(captured) == 2
    assert result["argv"] == captured
    filter_complex = captured[0][captured[0].index("-filter_complex") + 1]
    assert "drawtext" in filter_complex
    assert r"Cut\: Desk\'s 100%% vlog" in filter_complex
    assert "[base]" in filter_complex


def test_compose_thumbnail_missing_title_error(tmp_path):
    source = tmp_path / "source.mp4"
    _gray_only(source)
    for bad_title in (None, "", "   "):
        with pytest.raises(ValueError, match="requires 'title'"):
            thumbnail.compose_thumbnail(str(source), bad_title, work_dir=tmp_path)


def test_compose_thumbnail_time_outside_asset_range_error(tmp_path):
    source = tmp_path / "source.mp4"
    _gray_only(source, seconds=2)
    with pytest.raises(ValueError) as excinfo:
        thumbnail.compose_thumbnail(str(source), "Title", work_dir=tmp_path, time=999.0)
    message = str(excinfo.value)
    assert "999.0" in message
    assert "outside asset duration" in message
    assert "2.0" in message


class _RecordingRegistry:
    def __init__(self):
        self.entries = {}

    def add(self, name, description, schema, handler, write=False):
        self.entries[name] = {
            "description": description, "schema": schema,
            "handler": handler, "write": write,
        }


def test_mcp_tools_registered_and_compose_dry_run(tmp_path, monkeypatch):
    registry = _RecordingRegistry()
    tools_intel.register(registry)
    assert registry.entries["pick_thumbnails"]["write"] is False
    assert registry.entries["compose_thumbnail"]["write"] is True
    assert registry.entries["compose_thumbnail"]["schema"]["properties"]["dry_run"]["type"] == "boolean"
    assert registry.entries["pick_thumbnails"]["handler"] is tools_intel._pick_thumbnails
    assert registry.entries["compose_thumbnail"]["handler"] is tools_intel._compose_thumbnail

    def _forbidden(*args, **kwargs):
        raise AssertionError("compose_thumbnail must not run on a dry run")

    monkeypatch.setattr(thumbnail, "compose_thumbnail", _forbidden)
    response = tools_intel._compose_thumbnail(
        {"asset_id": "asset-1", "title": "Title", "dry_run": True})
    assert response["result"]["dry_run"] is True
    assert response["result"]["title"] == "Title"
    assert response["note"].startswith("dry run:")

    with pytest.raises(ValueError):
        tools_intel._pick_thumbnails({})
