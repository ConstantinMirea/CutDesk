"""A1898: hermetic tests for the thumbnail picker and composer."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cutdesk_mcp.tools_intel
import engine.probe
from visual import thumbnail


def _register(tmp_path, asset_id=None, name="clip.mp4", content=b"fake-media"):
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / name).write_bytes(content)
    if asset_id is None:
        asset_id = hashlib.sha256(content).hexdigest()
    entry = {
        "path": str(assets / name),
        "probe": {"sha256": asset_id, "duration": 2.0, "fps": 25.0,
                  "width": 64, "height": 64},
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "imported_by": "test",
    }
    (assets / "index.json").write_text(json.dumps({asset_id: entry}), encoding="utf-8")
    return asset_id


def _make_video(path, duration=2.0, segments=None):
    segments = segments or ["color=c=black:s=320x180:r=25:d=1",
                            "nullsrc=s=320x180:r=25:d=1,noise=alls=60"]
    inputs = []
    for lavfi in segments:
        inputs.extend(["-f", "lavfi", "-i", lavfi])
    inputs.extend(["-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
                   "-an", "-c:v", "libx264", "-crf", "0",
                   "-pix_fmt", "yuv420p", str(path)])
    if duration != 2.0:
        inputs = ["-t", "{:g}".format(duration)] + inputs
    subprocess.run(["ffmpeg", "-hide_banner", "-y"] + inputs, check=True,
                   capture_output=True)


def _real_asset(tmp_path, **kwargs):
    clip = tmp_path / "source.mp4"
    _make_video(clip, **kwargs)
    _register(tmp_path, name="source.mp4", content=clip.read_bytes())
    return hashlib.sha256(clip.read_bytes()).hexdigest()


def test_sharpness_ordering_top_frame_first(tmp_path):
    asset_id = _real_asset(tmp_path)
    result = thumbnail.pick_thumbnails(asset_id, n=5, work_dir=tmp_path)
    assert result["candidates"]
    assert result["candidates"][0]["sharpness"] >= 100.0
    sharpnesses = [candidate["sharpness"] for candidate in result["candidates"]]
    assert sharpnesses == sorted(sharpnesses, reverse=True)


def test_pick_thumbnails_returns_n_with_scores(tmp_path):
    asset_id = _real_asset(tmp_path)
    result = thumbnail.pick_thumbnails(asset_id, n=3, work_dir=tmp_path)
    assert len(result["candidates"]) == 3
    for candidate in result["candidates"]:
        assert set(candidate) == {"time", "sharpness", "face", "eyes", "score"}
        assert candidate["face"] == 0.0 and candidate["eyes"] == 0.0


def test_all_blurry_returns_best_with_warning(tmp_path):
    clip = tmp_path / "blurry.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-y", "-f", "lavfi",
                    "-i", "color=c=black:s=320x180:r=25:d=2", "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
                   check=True, capture_output=True)
    _register(tmp_path, name="blurry.mp4", content=clip.read_bytes())
    asset_id = hashlib.sha256(clip.read_bytes()).hexdigest()
    result = thumbnail.pick_thumbnails(asset_id, n=5, work_dir=tmp_path)
    assert len(result["candidates"]) == 1
    assert result["warning"] is not None
    assert "blurry" in result["warning"].lower()


def test_compose_thumbnail_outputs_1280x720_and_1080x1920(tmp_path):
    asset_id = _real_asset(tmp_path)
    result = thumbnail.compose_thumbnail(asset_id, title="Launch Day",
                                         time=0.0, work_dir=tmp_path)
    assert result["sizes"] == [[1280, 720], [1080, 1920]]
    assert len(result["outputs"]) == 2 and len(result["argv"]) == 2
    for output, (width, height) in zip(result["outputs"], result["sizes"]):
        probe = engine.probe.probe_asset(output)
        assert probe["width"] == width and probe["height"] == height


def test_compose_thumbnail_drawtext_argv_and_escaping(tmp_path, monkeypatch):
    recorded = []

    def fake_run(cmd):
        recorded.append(cmd)
        return ""

    asset_id = _register(tmp_path)
    monkeypatch.setattr(engine.probe, "run_command", fake_run)
    monkeypatch.setattr(engine.probe, "probe_asset",
                        lambda path: {"duration": 12.5, "fps": 25.0,
                                      "width": 64, "height": 64})
    result = thumbnail.compose_thumbnail(
        asset_id, title="Cut: Desk's 100% vlog", time=0.0, work_dir=tmp_path)
    assert len(recorded) == 2
    assert result["argv"] == recorded
    graph = next(argv[argv.index("-filter_complex") + 1] for argv in recorded)
    assert "[base]" in graph
    assert "drawtext" in graph
    assert r"Cut\: Desk'\''s 100%% vlog" in graph
    assert "fontfile=" in graph


def test_compose_thumbnail_missing_title_error(tmp_path):
    asset_id = _real_asset(tmp_path)
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(asset_id, title="", work_dir=tmp_path)
    assert "title" in str(exc.value).lower()


def test_compose_thumbnail_time_outside_asset_range_error(tmp_path, monkeypatch):
    asset_id = _register(tmp_path)
    monkeypatch.setattr(engine.probe, "probe_asset",
                        lambda path: {"duration": 12.5, "fps": 25.0,
                                      "width": 64, "height": 64})
    with pytest.raises(ValueError) as exc:
        thumbnail.compose_thumbnail(asset_id, title="Launch", time=999.0,
                                    work_dir=tmp_path)
    message = str(exc.value)
    assert "999.0" in message and "12.5" in message


def test_mcp_tools_registered_and_compose_dry_run(monkeypatch):
    import cutdesk_mcp.tools

    for name in ("pick_thumbnails", "compose_thumbnail"):
        assert name in cutdesk_mcp.tools.TOOLS
        schema, _handler = cutdesk_mcp.tools.TOOLS[name]
        assert schema.get("description")
    pick_schema, _pick_handler = cutdesk_mcp.tools.TOOLS["pick_thumbnails"]
    assert "dry_run" not in pick_schema["properties"]
    compose_schema, compose_handler = cutdesk_mcp.tools.TOOLS["compose_thumbnail"]
    assert "dry_run" in compose_schema["properties"]
    out = compose_handler({"asset_id": "asset-1", "title": "Launch",
                           "dry_run": True})
    assert out["result"]["dry_run"] is True
    assert out["note"].startswith("dry run:")


def test_escape_drawtext_text_covers_metacharacters():
    assert thumbnail._escape_drawtext_text(r"C:\Cut: Desk's 100%") == \
        r"'C\:\\Cut\: Desk'\''s 100%%'"


def _import_via_handlers(tmp_path, monkeypatch):
    """Set CUTDESK_WORK_DIR to *tmp_path* and import a real clip via TOOLS."""
    import engine.config
    import cutdesk_mcp.tools

    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine.config.reload()
    clip = tmp_path / "source.mp4"
    _make_video(clip)
    _import_handler = cutdesk_mcp.tools.TOOLS["import_asset"][1]
    imported = _import_handler({"path": str(clip)})
    return imported["result"]["asset_id"]


def test_live_handlers_resolve_registered_asset_without_work_dir(tmp_path, monkeypatch):
    import engine.config
    import cutdesk_mcp.tools

    try:
        asset_id = _import_via_handlers(tmp_path, monkeypatch)
        pick_handler = cutdesk_mcp.tools.TOOLS["pick_thumbnails"][1]
        pick = pick_handler({"asset_id": asset_id, "n": 1})
        assert pick["result"]["candidates"]
        compose_handler = cutdesk_mcp.tools.TOOLS["compose_thumbnail"][1]
        composed = compose_handler({"asset_id": asset_id, "title": "Launch Day",
                                    "time": 0.0})
        outputs = composed["result"]["outputs"]
        assert len(outputs) == 2
        for output in outputs:
            path = Path(output)
            assert path.is_file()
            assert path.parent == tmp_path / "thumbnails"
    finally:
        monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
        engine.config.reload()


def test_explicit_work_dir_still_selects_that_registry(tmp_path, monkeypatch):
    import engine.config

    try:
        asset_id = _import_via_handlers(tmp_path, monkeypatch)
        empty = tmp_path / "empty"
        with pytest.raises(ValueError) as exc:
            thumbnail.pick_thumbnails(asset_id, n=1, work_dir=str(empty))
        message = str(exc.value)
        assert "unknown asset_id" in message
        assert str(empty / "assets" / "index.json") in message
    finally:
        monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
        engine.config.reload()

