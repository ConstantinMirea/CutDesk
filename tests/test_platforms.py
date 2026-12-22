"""Tests for the built-in output-platform presets."""

from dataclasses import replace
from pathlib import Path
import hashlib
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from presets.platforms import PLATFORMS, get_preset
from engine import render as render_module


def test_short_form_platforms_are_vertical_nvenc_presets():
    for name in ("shorts", "reels", "tiktok"):
        preset = get_preset(name)
        assert (preset.width, preset.height, preset.aspect_ratio) == (1080, 1920, "9:16")
        assert preset.video_codec == "h264_nvenc"


def test_vertical_preset_is_first_and_unknown_platform_fails():
    first = next(iter(PLATFORMS.values()))
    assert first.aspect_ratio == "9:16"
    with pytest.raises(KeyError):
        get_preset("unknown")


def test_new_platform_presets():
    p = get_preset("youtube-1080")
    assert (p.width, p.height, p.aspect_ratio) == (1920, 1080, "16:9")
    p = get_preset("youtube-4k")
    assert (p.width, p.height) == (3840, 2160) and p.alt_video_codec == "hevc_nvenc"
    p = get_preset("x")
    assert (p.width, p.height) == (1280, 720) and p.max_bytes == 536870912
    p = get_preset("instagram-4x5")
    assert (p.width, p.height, p.aspect_ratio) == (1080, 1350, "4:5")
    p = get_preset("preview")
    assert (p.width, p.height) == (540, 960) and p.video_codec == "libx264"
    assert p.fast is True and p.cpu_allowed is True
    p = get_preset("shorts-silent")
    assert p.audio is False and p.loudness_target is None
    for name in ("youtube-1080", "youtube-4k", "x", "instagram-4x5", "preview"):
        preset = get_preset(name)
        assert preset.audio is True
        assert preset.loudness_target == -14
        assert preset.video_bitrate_cap is not None
        assert preset.audio_bitrate_cap is not None


def test_unknown_preset_lists_valid_names():
    with pytest.raises(KeyError) as exc:
        get_preset("nope")
    msg = str(exc.value)
    assert "valid presets" in msg
    for name in PLATFORMS:
        assert name in msg


def _one_clip_project(tmp_path):
    media = tmp_path / "original.mp4"
    media.write_bytes(b"source video bytes")
    digest = hashlib.sha256(media.read_bytes()).hexdigest()
    return {
        "name": "demo", "duration_seconds": 1, "work_dir": str(tmp_path),
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [{"clip_id": "clip1", "asset_ref": digest, "src_in": 0.0, "src_out": 1.0, "tl_in": 0.0, "tl_out": 1.0}]}],
        "assets": {digest: {"path": str(media), "sha256": digest, "probe": {"duration": 1.0, "width": 1920, "height": 1080, "audio_codec": None, "audio_channels": None}}},
    }


def test_silent_preset_plan_skips_audio_and_loudness(tmp_path):
    project = _one_clip_project(tmp_path)
    assets = project["assets"]
    out = tmp_path / "out.mp4"
    plan = render_module.prepare_render_plan(None, project, get_preset("shorts-silent"), assets, out, "h264_nvenc", None, 1)
    assert "-an" in plan["command"]
    map_values = [plan["command"][i + 1] for i, t in enumerate(plan["command"]) if t == "-map"]
    assert map_values == ["[_videoout]"]
    assert not any("[audioout]" in t or "loudnorm" in t for t in plan["command"])
    assert plan["measured"] == {}
    class Stub:
        def plan_render(self, *args, **kwargs):
            raise AssertionError("plan_render must not be called for silent preset")
    plan2 = render_module.prepare_render_plan(Stub(), project, get_preset("shorts-silent"), assets, out, "h264_nvenc", None, 1)
    assert "-an" in plan2["command"]


def test_audio_preset_applies_caps_and_loudness_target():
    argv = ["ffmpeg", "-y", "-filter_complex", "x[_videoout];anullsrc,loudnorm=I=-14:TP=-1.0:LRA=11[audioout]", "-map", "[_videoout]", "-map", "[audioout]", "-c:a", "aac", "-progress", "pipe:1", "out.mp4"]
    out = render_module.apply_preset_options(list(argv), get_preset("youtube-1080"))
    assert out[out.index("-b:v") + 1] == "12M"
    assert out[out.index("-b:a") + 1] == "192k"
    alt = replace(get_preset("youtube-1080"), loudness_target=-16)
    out2 = render_module.apply_preset_options(list(argv), alt)
    fc = out2[out2.index("-filter_complex") + 1]
    assert "I=-16" in fc


def test_auto_split_segments_and_reports_sha256(tmp_path, monkeypatch):
    source = tmp_path / "big.mp4"
    source.write_bytes(b"x" * 2000)
    captured = {}
    def fake(command, progress_callback, cancel_callback):
        captured["command"] = command
        pattern = Path(command[-1])
        for n, data in enumerate((b"part-one", b"part-two"), start=1):
            part = pattern.parent / pattern.name.replace("%03d", f"{n:03d}")
            part.write_bytes(data)
        return {"encoder_version": "ffmpeg version test"}
    monkeypatch.setattr(render_module, "run_ffmpeg", fake)
    parts = render_module.split_output_parts(source, get_preset("youtube-1080"), auto_split_mb=1e-4)
    cmd = captured["command"]
    assert cmd[cmd.index("-f") + 1] == "segment"
    assert "-fs" in cmd
    assert len(parts) == 2
    for part in parts:
        assert part["sha256"] == hashlib.sha256(Path(part["path"]).read_bytes()).hexdigest()


def test_auto_split_under_limit_is_noop(tmp_path, monkeypatch):
    source = tmp_path / "small.mp4"
    source.write_bytes(b"small")
    monkeypatch.setattr(render_module, "run_ffmpeg", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ffmpeg must not be called")))
    assert render_module.split_output_parts(source, get_preset("youtube-1080"), auto_split_mb=100) == []
