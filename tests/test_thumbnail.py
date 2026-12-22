"""A1898: hermetic tests for visual/thumbnail.py and its MCP tools."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.probe
from visual import thumbnail

REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg/ffprobe are needed for real thumbnail tests")


def _register(tmp_path, path, duration=2.0):
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    content = path.read_bytes()
    asset_id = hashlib.sha256(content).hexdigest()
    entry = {"path": str(path),
             "probe": {"sha256": asset_id, "duration": duration, "fps": 25.0,
                       "width": 64, "height": 64},
             "imported_at": datetime.now(timezone.utc).isoformat(),
             "imported_by": "test"}
    (assets / "index.json").write_text(json.dumps({asset_id: entry}), encoding="utf-8")
    return asset_id


def _make_clip(tmp_path, name, lavfi_args, duration=2.0):
    clip = tmp_path / name
    subprocess.run(["ffmpeg", "-hide_banner", "-y"] + lavfi_args +
                   ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
                   check=True, capture_output=True)
    return clip


def _sharp_then_blurry(tmp_path):
    # First half: random noise (high Laplacian variance); second: flat colour.
    clip = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y",
         "-f", "lavfi", "-i", "noise=alls=255:s=64x64:r=25:d=1",
         "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=25:d=1",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True, capture_output=True)
    return clip


def _flat_clip(tmp_path):
    return _make_clip(tmp_path, "flat.mp4",
                      ["-f", "lavfi", "-i", "color=c=gray:s=64x64:r=25:d=2"], duration=2.0)


def _probe_size(path):
    payload = json.loads(engine.probe.run_command(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(path)]))
    stream = payload["streams"][0]
    return (int(stream["width"]), int(stream["height"]))


def test_sharpness_ordering_top_frame_first(tmp_path):
    clip = _sharp_then_blurry(tmp_path)
    asset_id = _register(tmp_path, clip, duration=2.0)
    result = thumbnail.pick_thumbnails(asset_id, n=5, work_dir=tmp_path)
    candidates = result["candidates"]
    assert candidates
    assert candidates[0]["sharpness"] > 100.0
    assert candidates[0]["time"] < 1.0
    scores = [candidate["score"] for candidate in candidates]
    assert scores == sorted(scores, reverse=True)


def test_pick_thumbnails_returns_n_with_scores(tmp_path):
    clip = _sharp_then_blurry(tmp_path)
    asset_id = _register(tmp_path, clip, duration=2.0)
    result = thumbnail.pick_thumbnails(asset_id, n=3, work_dir=tmp_path)
    assert len(result["candidates"]) == 3
    for candidate in result["candidates"]:
        assert set(candidate) >= {"time", "sharpness", "face", "eyes", "score", "blurry"}
        assert candidate["face"] == 0.0 and candidate["eyes"] == 0.0
    assert result["warning"] is None


def test_all_blurry_returns_best_with_warning(tmp_path):
    clip = _flat_clip(tmp_path)
    asset_id = _register(tmp_path, clip, duration=2.0)
    result = thumbnail.pick_thumbnails(asset_id, n=5, work_dir=tmp_path)
    assert len(result["candidates"]) == 1
    assert result["warning"]


def test_compose_thumbnail_outputs_1280x720_and_1080x1920(tmp_path):
    clip = _flat_clip(tmp_path)
    asset_id = _register(tmp_path, clip, duration=2.0)
    result = thumbnail.compose_thumbnail(asset_id, "My Title", brand="CutDesk",
                                         time=0.5, work_dir=tmp_path)
    assert result["sizes"] == [[1280, 720], [1080, 1920]]
    assert len(result["outputs"]) == 2
    for output, size in zip(result["outputs"], result["sizes"]):
        assert Path(output).is_file()
        assert _probe_size(output) == tuple(size)
    assert result["argv"][0] == "ffmpeg"
    assert "drawtext" in " ".join(result["argv"])


def test_compose_thumbnail_drawtext_argv_and_escaping(tmp_path, monkeypatch):
    clip = _flat_clip(tmp_path)
    asset_id = _register(tmp_path, clip, duration=2.0)
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(engine.probe, "probe_asset",
                        lambda path: {"duration": 2.0, "fps": 25.0, "sha256": "abc",
                                      "width": 64, "height": 64})
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = thumbnail.compose_thumbnail(
        asset_id, "Title: 100% 'Best' \\ One", brand="Brand: 100%",
        time=0.0, work_dir=tmp_path)
    argv = captured["cmd"]
    assert result["argv"] == argv
    graph = argv[argv.index("-filter_complex") + 1]
    assert "drawtext" in graph
    assert "100%%" in graph
    assert "\\:" in graph
    assert "Brand" in graph


def test_compose_thumbnail_missing_title_error(tmp_path):
    clip = _flat_clip(tmp_path)
    asset_id = _register(tmp_path, clip, duration=2.0)
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(asset_id, "", work_dir=tmp_path)
    assert "title" in str(exc.value).lower()


def test_compose_thumbnail_time_outside_asset_range_error(tmp_path):
    clip = _flat_clip(tmp_path)
    asset_id = _register(tmp_path, clip, duration=2.0)
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(asset_id, "Title", time=999.0, work_dir=tmp_path)
    message = str(exc.value)
    assert "999.0" in message and "2.0" in message
    assert "between 0 and 2.0" in message


def test_mcp_tools_registered_and_compose_dry_run(tmp_path):
    import cutdesk_mcp.tools

    pick_schema, pick_handler = cutdesk_mcp.tools.TOOLS["pick_thumbnails"]
    assert pick_schema.get("description")
    compose_schema, compose_handler = cutdesk_mcp.tools.TOOLS["compose_thumbnail"]
    assert compose_schema.get("description")
    assert "dry_run" in compose_schema["properties"]
    assert "pick_thumbnails" not in cutdesk_mcp.tools.WRITE_TOOLS
    out = compose_handler({"asset_id": "asset-1", "title": "Hi", "dry_run": True})
    assert out["result"]["dry_run"] is True
    assert out["note"].startswith("dry run: ")
    assert out["result"]["title"] == "Hi"
    with pytest.raises(ValueError):
        compose_handler({"asset_id": "asset-1", "dry_run": True})
