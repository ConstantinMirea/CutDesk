"""A1915: focused tests for visual.keying and the visual MCP handlers."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from visual import keying


def test_chroma_key_filter_orders_despill_after_chromakey():
    outcome = keying.chroma_key({"path": "clip.mp4"}, "#00FF00", 0.01, 0.0)
    expected = "chromakey=color=0x00ff00:similarity=0.01:blend=0,despill=type=green"
    assert outcome["filter"] == expected
    argv = outcome["argv"]
    assert argv[argv.index("-vf") + 1] == expected
    assert outcome["argv"] == [
        "ffmpeg", "-y", "-i", "clip.mp4", "-vf", expected,
        "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
        "clip.mp4.keyed.mov",
    ]
    assert outcome["warnings"] == []
    # 0x input normalises the same way.
    assert keying.build_chroma_filter("0X00FF00", 0.01, 0.0) == expected


def test_chroma_key_blend_zero_and_similarity_range():
    assert "blend=0" in keying.chroma_key({"path": "clip.mp4"}, blend=0.0)["filter"]
    with pytest.raises(ValueError) as excinfo:
        keying.chroma_key({"path": "clip.mp4"}, similarity=1.5)
    assert "similarity" in str(excinfo.value)
    with pytest.raises(ValueError):
        keying.build_chroma_filter("red")
    with pytest.raises(ValueError) as blend_exc:
        keying.build_chroma_filter(blend=-0.1)
    assert "blend" in str(blend_exc.value)


def test_chroma_key_no_green_warning():
    outcome = keying.chroma_key({"path": "clip.mp4"}, color="#0000FF")
    assert outcome["filter"].endswith(",despill=type=blue")
    assert any("no green detected" in warning for warning in outcome["warnings"])


def test_remove_background_not_configured(monkeypatch):
    from engine import config as engine_config

    monkeypatch.setattr(engine_config, "get_config", lambda: {})
    with pytest.raises(ValueError) as excinfo:
        keying.remove_background({"path": "clip.mp4"})
    assert str(excinfo.value).startswith("not configured: [matting] provider")
    monkeypatch.setattr(engine_config, "get_config", lambda: {"matting": {"provider": "  "}})
    with pytest.raises(ValueError):
        keying.remove_background({"path": "clip.mp4"})


def test_remove_background_alpha_job_and_asset(tmp_path, monkeypatch):
    from engine import config as engine_config
    from jobqueue import jobs as jobs_module
    from project import assets

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"fake clip")
    output = tmp_path / "clip-alpha.mkv"
    output.write_bytes(b"alpha intermediate")
    captured = {}

    def fake_submit(worker, *args, **kwargs):
        captured["worker"] = worker
        return "job-42"

    progress = []
    monkeypatch.setattr(jobs_module, "submit", fake_submit)
    monkeypatch.setattr(jobs_module, "set_progress", lambda value: progress.append(value))
    # Real register_asset, but hermetic: probe + roots point at tmp_path and
    # work_dir is the tmp dir, so the real index.json shape is written there.
    monkeypatch.setattr(engine_config, "work_dir", lambda: tmp_path)
    monkeypatch.setattr(engine_config, "media_roots", lambda: [str(tmp_path)])

    def fake_probe(path):
        data = Path(path).read_bytes()
        return {
            "duration": 1.0, "fps": 25.0, "width": 640, "height": 360,
            "video_codec": "ffv1", "audio_codec": None, "audio_channels": None,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    monkeypatch.setattr("engine.probe.probe_asset", fake_probe)
    # Re-point assets' probe import: register_asset imports probe lazily and
    # calls probe.probe_asset, so the monkeypatch above is the one used.
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)

    outcome = keying.remove_background(
        {"path": str(source), "probe": {"frames": 4}},
        config={"matting": {"provider": "ffmpeg_alpha"}},
    )
    assert outcome == {"job_id": "job-42", "output": str(output), "provider": "ffmpeg_alpha"}
    assert "worker" in captured
    captured["worker"]()
    assert progress == [25.0, 50.0, 75.0, 100.0]
    index = json.loads((tmp_path / "assets" / "index.json").read_text(encoding="utf-8"))
    asset_id = hashlib.sha256(b"alpha intermediate").hexdigest()
    assert asset_id in index
    entry = index[asset_id]
    assert entry["path"] == str(output.resolve())
    assert entry["probe"]["sha256"] == asset_id
    assert entry["imported_by"] == "mcp"


def test_visual_tools_dry_run_and_live_handlers(monkeypatch):
    import cutdesk_mcp.tools
    import cutdesk_mcp.tools_visual

    for name in ("chroma_key", "remove_background"):
        assert name in cutdesk_mcp.tools.TOOLS
        schema = cutdesk_mcp.tools.TOOLS[name][0]
        assert "dry_run" in schema.get("properties", {})
        assert schema.get("description")
        assert "clip_path" in schema["properties"]
        assert schema["required"] == ["clip_path"]

    def no_subprocess(*args, **kwargs):
        raise AssertionError("dry run must not spawn ffmpeg")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    outcome = cutdesk_mcp.tools_visual._chroma_key(
        {"clip_path": "clip.mp4", "dry_run": True}
    )
    assert "result" in outcome and "note" in outcome
    assert outcome["result"]["clip_path"] == "clip.mp4"
    outcome = cutdesk_mcp.tools_visual._remove_background(
        {"clip_path": "clip.mp4", "dry_run": True}
    )
    assert "result" in outcome and "note" in outcome
    assert outcome["result"]["clip_path"] == "clip.mp4"

    # Live chroma_key returns the keying dict without running anything.
    outcome = cutdesk_mcp.tools_visual._chroma_key({"clip_path": "clip.mp4"})
    assert outcome["result"]["filter"].startswith("chromakey=color=0x00ff00")
    assert "note" in outcome

    # Live remove_background propagates the not-configured error naming the fix.
    from engine import config as engine_config

    monkeypatch.setattr(engine_config, "get_config", lambda: {})
    with pytest.raises(ValueError) as excinfo:
        cutdesk_mcp.tools_visual._remove_background({"clip_path": "clip.mp4"})
    assert "not configured: [matting] provider" in str(excinfo.value)
