"""A1898: hermetic tests for the thumbnail picker and composer (visual/thumbnail.py).

Synthetic lavfi frames are generated with the real ffmpeg binary; the ffmpeg
subprocess calls are mocked only in the test that asserts the compose argv.
No network, no third-party image library, tmp_path only.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.probe
from cutdesk_mcp import tools as tools_module
from cutdesk_mcp import tools_intel
from visual import thumbnail


def _make_video(tmp_path, name="source.mp4", filtergraph=None, duration=2.0):
    """Render a small synthetic clip with the real ffmpeg and return its path."""
    path = tmp_path / name
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", filtergraph or "testsrc2=size=160x120:rate=10:duration={}".format(duration),
         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True, capture_output=True)
    return path


def _register(tmp_path, content, asset_id=None):
    """Write an assets/index.json entry and return the (asset_id, path) pair."""
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "clip.mp4").write_bytes(content)
    if asset_id is None:
        asset_id = hashlib.sha256(content).hexdigest()
    entry = {"path": str(assets / "clip.mp4"),
             "probe": {"sha256": asset_id, "duration": 2.0, "fps": 10.0}}
    (assets / "index.json").write_text(json.dumps({asset_id: entry}), encoding="utf-8")
    return asset_id


def test_sharpness_ordering_top_frame_first(tmp_path):
    sharp = _make_video(tmp_path, "sharp.mp4")
    blurry = _make_video(tmp_path, "blurry.mp4",
                         filtergraph="testsrc2=size=160x120:rate=10:duration=2,gblur=sigma=12")
    result = thumbnail.pick_thumbnails(sharp, n=1)
    assert result["candidates"]
    assert result["candidates"][0]["sharpness"] == max(
        candidate["sharpness"] for candidate in result["candidates"])
    result = thumbnail.pick_thumbnails(sharp, n=1)
    blurred_result = thumbnail.pick_thumbnails(blurry, n=1)
    assert result["candidates"][0]["sharpness"] > blurred_result["candidates"][0]["sharpness"]


def test_pick_thumbnails_returns_n_with_scores(tmp_path):
    source = _make_video(tmp_path)
    result = thumbnail.pick_thumbnails(source, n=3)
    candidates = result["candidates"]
    assert len(candidates) <= 3
    assert candidates
    for candidate in candidates:
        assert set(candidate) == {"time", "score", "sharpness", "face", "eyes", "colorfulness"}
        assert isinstance(candidate["time"], float)
        assert isinstance(candidate["score"], float)
        assert isinstance(candidate["sharpness"], float)
        assert candidate["face"] == 0.0
        assert candidate["eyes"] == 0.0
    scores = [candidate["score"] for candidate in candidates]
    assert scores == sorted(scores, reverse=True)
    # A face scorer receives each sampled frame and raises its score.
    scored = thumbnail.pick_thumbnails(
        source, n=2, face_scorer=lambda path: 1.0 if Path(path).is_file() else 0.0)
    assert all(candidate["face"] == 1.0 for candidate in scored["candidates"])


def test_all_blurry_returns_best_with_warning(tmp_path):
    blurry = _make_video(tmp_path, "blurry.mp4",
                         filtergraph="testsrc2=size=160x120:rate=10:duration=2,gblur=sigma=12")
    result = thumbnail.pick_thumbnails(blurry, n=3)
    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["sharpness"] < thumbnail.BLURRY_THRESHOLD
    assert result["warning"] and "blurry" in result["warning"]


def test_compose_thumbnail_outputs_1280x720_and_1080x1920(tmp_path):
    source = _make_video(tmp_path)
    logo = Path(__file__).resolve().parent / "fixtures" / "placeholder-logo.png"
    result = thumbnail.compose_thumbnail(
        source, "Cut: Desk's 100% vlog", logo_path=logo, work_dir=tmp_path)
    assert result["sizes"] == [[1280, 720], [1080, 1920]]
    assert len(result["outputs"]) == 2
    assert len(result["argv"]) == 2
    for size, output in zip(result["sizes"], result["outputs"]):
        path = Path(output)
        assert path.is_file(), "thumbnail {} was not written".format(output)
        probe = engine.probe.probe_asset(path)
        assert [probe["width"], probe["height"]] == size


def test_compose_thumbnail_drawtext_argv_and_escaping(tmp_path, monkeypatch):
    source = _make_video(tmp_path)
    recorded = []
    monkeypatch.setattr(engine.probe, "run_command", lambda cmd: recorded.append(cmd) or "")
    logo = Path(__file__).resolve().parent / "fixtures" / "placeholder-logo.png"
    result = thumbnail.compose_thumbnail(
        source, "Cut: Desk's 100% vlog", logo_path=logo, work_dir=tmp_path)
    assert len(recorded) == 2
    for argv in recorded:
        assert argv[0] == "ffmpeg"
        graph = argv[argv.index("-filter_complex") + 1]
        assert "drawtext" in graph
        assert "[base]" in graph
        # The brand text is escaped: backslash, colon, quote and percent all
        # carry their extra escape backslash inside the quoted option value.
        assert "Cut\\:\\ Desk\\'s 100%% vlog" in graph
    assert result["outputs"]


def test_compose_thumbnail_missing_title_error(tmp_path):
    source = _make_video(tmp_path)
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(source, "   ", work_dir=tmp_path)
    assert "title" in str(exc.value)


def test_compose_thumbnail_time_outside_asset_range_error(tmp_path):
    source = _make_video(tmp_path, duration=2.0)
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(source, "Title", work_dir=tmp_path, time=999.0)
    message = str(exc.value)
    assert "999" in message
    assert "outside asset duration" in message


def test_mcp_tools_registered_and_compose_dry_run():
    assert "pick_thumbnails" in tools_module.TOOLS
    assert "compose_thumbnail" in tools_module.TOOLS
    pick_schema, _pick_handler = tools_module.TOOLS["pick_thumbnails"]
    assert pick_schema["properties"]["n"]["default"] == 5
    assert "dry_run" not in pick_schema["properties"]
    compose_schema, compose_handler = tools_module.TOOLS["compose_thumbnail"]
    assert compose_schema["properties"]["dry_run"]["type"] == "boolean"
    assert "compose_thumbnail" in tools_module.WRITE_TOOLS
    response = compose_handler({"asset_id": "asset-1", "title": "Hello"})
    assert response["result"]["dry_run"] is True
    assert response["note"].startswith("dry run:")