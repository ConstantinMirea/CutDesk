"""A1898: hermetic tests for thumbnail picking and composition."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest import mock

import pytest

import engine.probe
from cutdesk_mcp import tools_intel
from visual import thumbnail


def _two_part_clip(tmp_path, name, first_source, second_source):
    clip = tmp_path / name
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i", first_source,
         "-f", "lavfi", "-i", second_source,
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-an", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True, capture_output=True, timeout=60)
    return clip


def _noise_then_gray(tmp_path):
    return _two_part_clip(
        tmp_path, "mixed.mp4",
        "nullsrc=s=320x180:r=25:d=1,noise=alls=40:allf=t+u",
        "color=c=gray:s=320x180:r=25:d=1")


def _gray_clip(tmp_path):
    return _two_part_clip(
        tmp_path, "gray.mp4",
        "color=c=gray:s=320x180:r=25:d=1", "color=c=gray:s=320x180:r=25:d=1")


def _plain_clip(tmp_path, name, color):
    return _two_part_clip(
        tmp_path, name, "color=c={}:s=320x180:r=25:d=1".format(color),
        "color=c={}:s=320x180:r=25:d=1".format(color))


def test_sharpness_ordering_top_frame_first(tmp_path):
    clip = _noise_then_gray(tmp_path)
    result = thumbnail.pick_thumbnails(str(clip), n=5, work_dir=tmp_path)
    assert result["candidates"]
    assert result["candidates"][0]["sharpness"] > 100.0
    assert all(result["candidates"][0]["sharpness"] >= c["sharpness"]
               for c in result["candidates"][1:])
    assert result["warning"] is None


def test_pick_thumbnails_returns_n_with_scores(tmp_path):
    clip = _noise_then_gray(tmp_path)
    result = thumbnail.pick_thumbnails(
        str(clip), n=3, work_dir=tmp_path,
        face_scorer=lambda path: 0.5, eyes_scorer=lambda path: 0.25)
    assert len(result["candidates"]) == 3
    scores = [c["score"] for c in result["candidates"]]
    assert scores == sorted(scores, reverse=True)
    for candidate in result["candidates"]:
        assert set(candidate) == {"time", "score", "sharpness", "face", "eyes", "colorfulness"}
        assert candidate["face"] == 0.5 and candidate["eyes"] == 0.25
        assert isinstance(candidate["time"], float)


def test_all_blurry_returns_best_with_warning(tmp_path):
    clip = _gray_clip(tmp_path)
    result = thumbnail.pick_thumbnails(str(clip), n=3, work_dir=tmp_path)
    assert result["candidates"]
    assert "blurry" in (result["warning"] or "").lower()
    assert all(c["sharpness"] < 100.0 for c in result["candidates"])


def test_compose_thumbnail_outputs_1280x720_and_1080x1920(tmp_path):
    clip = _plain_clip(tmp_path, "source.mp4", "steelblue")
    result = thumbnail.compose_thumbnail(str(clip), "Hello", work_dir=tmp_path)
    assert result["sizes"] == [[1280, 720], [1080, 1920]]
    assert len(result["outputs"]) == 2
    for path_str, (width, height) in zip(result["outputs"], result["sizes"]):
        path = Path(path_str)
        assert path.is_file()
        probe = engine.probe.probe_asset(path)
        assert (probe["width"], probe["height"]) == (width, height)


def test_compose_thumbnail_drawtext_argv_and_escaping(tmp_path, monkeypatch):
    clip = tmp_path / "fake.mp4"
    clip.write_bytes(b"fake")
    monkeypatch.setattr(engine.probe, "probe_asset",
                        lambda path: {"duration": 12.5, "fps": 25.0, "width": 64, "height": 64})
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"png")
        return ""

    monkeypatch.setattr(engine.probe, "run_command", fake_run)
    result = thumbnail.compose_thumbnail(str(clip), "Cut: Desk's 100% vlog",
                                         work_dir=tmp_path, time=1.0)
    assert len(calls) == 2 and len(result["argv"]) == 2
    joined = " ".join(calls[0])
    assert "drawtext=" in joined
    assert r"Cut\: Desk\'s 100\% vlog" in joined


def test_compose_thumbnail_missing_title_error(tmp_path):
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(str(tmp_path / "x.mp4"), "   ")
    assert "compose_thumbnail requires 'title'" in str(exc.value)


def test_compose_thumbnail_time_outside_asset_range_error(tmp_path):
    clip = _plain_clip(tmp_path, "short.mp4", "green")
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(str(clip), "Title", work_dir=tmp_path, time=999.0)
    assert "999.0" in str(exc.value)
    assert "duration 2" in str(exc.value)


def test_mcp_tools_registered_and_compose_dry_run(tmp_path, monkeypatch):
    captured = {}

    class FakeRegistry:
        def add(self, name, description, schema, handler, write=False):
            captured[name] = (schema, handler, write)

    tools_intel.register(FakeRegistry())
    assert captured["pick_thumbnails"][2] is False
    assert captured["compose_thumbnail"][2] is True
    assert "dry_run" in captured["compose_thumbnail"][0]["properties"]
    assert "asset_id" in captured["compose_thumbnail"][0]["required"]

    monkeypatch.setattr(thumbnail, "pick_thumbnails",
                        lambda asset, n=5, **kwargs: {"candidates": [{"time": 0.0}], "warning": None})
    picked = tools_intel._pick_thumbnails({"asset_id": "asset-1"})
    assert picked["result"]["candidates"] and "note" in picked

    dry = tools_intel._compose_thumbnail(
        {"asset_id": "asset-1", "title": "Hi", "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert "note" in dry
