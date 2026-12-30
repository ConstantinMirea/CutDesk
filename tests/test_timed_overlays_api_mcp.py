"""C557: timed PNG and text overlay API/MCP contract and render visibility.

Exercises the real FastAPI app (``web.app.create_ui_app`` and
``cutdesk_mcp.server.create_app``) and the live ``cutdesk_mcp.tools.TOOLS``
registry, then renders a short project with the real ``engine.compose`` plan
and checks each overlay is visible only inside its interval.
"""

from __future__ import annotations

import binascii
import hashlib
import struct
import subprocess
import shutil
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import engine.config as engine_config
from cutdesk_mcp import tools as tools_module
from cutdesk_mcp.server import create_app as create_mcp_app
from engine import compose
from presets.platforms import get_preset
from project import assets as assets_mod
from project import model, store
from visual import text as text_mod
from web.app import create_ui_app

TOKEN = "c557-" + "test-only-token"
PROJECT = "timed-demo"
PRESET = "preview"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _asset_entry(path, probe):
    return {"path": str(path), "sha256": _sha256(path), "probe": dict(probe)}


def _run_ffmpeg(args, timeout=300):
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", *args],
                            capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stderr[-2000:].decode(errors="replace")
    return result


def _make_dark_clip(tmp_path):
    path = tmp_path / "dark.mp4"
    _run_ffmpeg(["-f", "lavfi", "-i",
                 "color=c=0x101010:s=1080x1920:d=3:r=30",
                 "-f", "lavfi", "-i", "sine=frequency=220:duration=3:sample_rate=48000",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)])
    return path


def _make_png(tmp_path, name, colour, alpha, size=(300, 200)):
    value = int(colour, 16)
    rgb = ((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF)
    row = bytes((rgb[0], rgb[1], rgb[2], alpha)) * size[0]
    raw = b"".join(b"\x00" + row for _ in range(size[1]))

    def _chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", binascii.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", size[0], size[1], 8, 6, 0, 0, 0)
    path = tmp_path / name
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
                     + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b""))
    return path


@pytest.fixture(autouse=True)
def _work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    engine_config.reload()
    yield tmp_path
    engine_config.reload()


@pytest.fixture(autouse=True)
def _require_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")


@pytest.fixture
def png_asset(tmp_path):
    return _make_png(tmp_path, "red.png", "0xff0000", 255)


@pytest.fixture
def project(_work_dir):
    store.create_project(PROJECT, PRESET, work_dir=_work_dir)
    return PROJECT


@pytest.fixture
def ui_client(_work_dir):
    app = create_ui_app(token=TOKEN, work_dir=_work_dir)
    with TestClient(app) as client:
        yield client


def _login(client):
    response = client.post("/ui/api/login", json={"token": TOKEN})
    assert response.status_code == 200, response.text
    return client


@pytest.fixture
def logged_in(ui_client):
    return _login(ui_client)


def _png_payload(asset_ref):
    return {
        "kind": "png", "asset_ref": asset_ref,
        "start": 1.0, "end": 2.0, "x": 100, "y": 200, "width": 300, "height": 200,
    }


def _text_payload():
    return {
        "kind": "text", "text": "HELLO",
        "start": 1.0, "end": 2.0, "x": 100, "y": 200, "width": 300, "height": 200,
    }


def test_timed_text_builder_uses_interval_and_escapes():
    script = text_mod.timed_text("A{B}\\C", 1.0, 2.0, width=1080, height=1920, x=10, y=20)
    assert "Dialogue: 0,0:00:01.00,0:00:02.00" in script
    assert "A\\{B\\}\\\\C" in script
    assert "\\pos(10,20)" in script


def test_build_ass_script_timed_text_branch():
    script = text_mod.build_ass_script([{
        "kind": "timed_text", "text": "HELLO {there}", "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300, "height": 200},
    }], width=1080, height=1920)
    assert "Dialogue: 0,0:00:01.00,0:00:02.00" in script
    assert "HELLO \\{there\\}" in script
    assert "\\pos(100,200)" in script


def test_api_png_overlay_persists_shape(logged_in, project, png_asset, tmp_path):
    imported = assets_mod.register_asset(str(png_asset), work_dir=tmp_path)
    asset_id = imported["asset_id"]
    assert asset_id == _sha256(png_asset)
    response = logged_in.post(
        "/ui/api/projects/{}/overlays".format(project),
        json=_png_payload(asset_id))
    assert response.status_code in (200, 201), response.text
    saved = response.json()
    assert saved["overlay_id"]
    assert saved["asset_ref"] == asset_id
    assert saved["in"] == 1.0 and saved["out"] == 2.0
    assert saved["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    reopened = store.open_project(project, work_dir=tmp_path)
    assert reopened["overlays"][-1] == {
        "overlay_id": saved["overlay_id"], "asset_ref": asset_id,
        "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300, "height": 200},
    }


def test_api_text_overlay_persists_as_text_item(logged_in, project, tmp_path):
    response = logged_in.post(
        "/ui/api/projects/{}/overlays".format(project), json=_text_payload())
    assert response.status_code in (200, 201), response.text
    saved = response.json()
    assert saved["overlay_id"]
    assert saved["kind"] == "text"
    assert saved["text"] == "HELLO"
    assert saved["in"] == 1.0 and saved["out"] == 2.0
    reopened = store.open_project(project, work_dir=tmp_path)
    item = reopened["render_settings"]["text"][-1]
    assert item["kind"] == "timed_text"
    assert item["text"] == "HELLO"
    assert item["in"] == 1.0 and item["out"] == 2.0
    assert item["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}


def test_mcp_png_and_text_overlays_persist(project, png_asset, tmp_path):
    schema, handler = tools_module.TOOLS["add_timed_overlay"]
    assert schema["properties"]["dry_run"]["type"] == "boolean"
    png = handler({"project_id": project, **_png_payload(str(png_asset))})
    assert png["result"]["overlay_id"]
    assert png["result"]["asset_ref"] == str(png_asset)
    assert png["result"]["in"] == 1.0 and png["result"]["out"] == 2.0
    text = handler({"project_id": project, **_text_payload()})
    assert text["result"]["overlay_id"]
    assert text["result"]["text"] == "HELLO"
    assert text["result"]["in"] == 1.0 and text["result"]["out"] == 2.0
    reopened = store.open_project(project, work_dir=tmp_path)
    assert reopened["overlays"][-1]["asset_ref"] == str(png_asset)
    assert reopened["render_settings"]["text"][-1]["kind"] == "timed_text"


@pytest.mark.parametrize("payload", [
    {**_png_payload("x"), "start": 2.0, "end": 1.0},
    {**_png_payload("x"), "start": -1.0},
    {**_png_payload("x"), "width": 0},
    {**_png_payload("x"), "height": -1},
    {**_text_payload(), "start": 2.0, "end": 2.0},
    {**_text_payload(), "width": 0},
    {**_text_payload(), "asset_ref": "extra"},
    {**_png_payload("x"), "text": "extra"},
])
def test_api_rejects_invalid_overlays(logged_in, project, payload):
    response = logged_in.post(
        "/ui/api/projects/{}/overlays".format(project), json=payload)
    assert 400 <= response.status_code < 500, response.text
    assert "error" in response.json()


def test_api_unknown_project_returns_404(logged_in, png_asset):
    response = logged_in.post(
        "/ui/api/projects/no-such-project/overlays",
        json=_png_payload(_sha256(png_asset)))
    assert response.status_code == 404
    assert "error" in response.json()


def test_api_unknown_png_asset_returns_4xx(logged_in, project):
    response = logged_in.post(
        "/ui/api/projects/{}/overlays".format(project),
        json=_png_payload("0" * 64))
    assert 400 <= response.status_code < 500, response.text
    assert "error" in response.json()


def test_mcp_http_add_timed_overlay_requires_auth(project, png_asset, tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", TOKEN)
    client = TestClient(create_mcp_app())
    payload = {"project_id": project, **_png_payload(str(png_asset))}
    assert client.post("/tools/add_timed_overlay", json=payload).status_code == 401
    headers = {"Authorization": "Bearer " + TOKEN}
    response = client.post("/tools/add_timed_overlay", json=payload, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["overlay_id"]
    reopened = store.open_project(project, work_dir=tmp_path)
    assert reopened["overlays"][-1]["asset_ref"] == str(png_asset)


def test_mcp_invalid_overlay_raises(project, png_asset):
    _, handler = tools_module.TOOLS["add_timed_overlay"]
    with pytest.raises(ValueError):
        handler({"project_id": project, **_png_payload(str(png_asset)), "start": 2.0, "end": 1.0})
    with pytest.raises(ValueError):
        handler({"project_id": project, **_text_payload(), "width": 0})
    with pytest.raises(ValueError):
        handler({"project_id": project, **_png_payload("0" * 64)})


def _render_project(project_dict, assets, tmp_path, output_name):
    argv = compose.build_render_plan(
        project_dict, get_preset("reels"), assets, config={"prefer": "libx264"})
    output = tmp_path / output_name
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    return output


def _extract_frame(output, at, path):
    _run_ffmpeg(["-ss", str(at), "-i", str(output), "-frames:v", "1",
                 "-vf", "crop=1080:1920", "-pix_fmt", "rgb24", "-f", "rawvideo",
                 str(path)])
    return path


def _region_mean_brightness(raw_path, x0, y0, x1, y1, width=1080):
    data = Path(raw_path).read_bytes()
    total = 0
    count = 0
    for y in range(y0, y1):
        base = (y * width + x0) * 3
        for x in range(x1 - x0):
            offset = base + x * 3
            total += data[offset] + data[offset + 1] + data[offset + 2]
            count += 1
    return total / count


def _seed_clip_project(tmp_path, clip_path):
    project = model.new_project(PROJECT, "reels")
    project["work_dir"] = str(tmp_path)
    model.add_track(project, "v0", "video")
    model.add_clip(project, "v0", {
        "clip_id": "c1", "asset_ref": _sha256(clip_path),
        "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0})
    return project


def test_png_overlay_rendered_only_in_interval(tmp_path):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "render-red.png", "0xff0000", 255)
    project = _seed_clip_project(tmp_path, clip)
    model.add_overlay(project, {
        "overlay_id": "ov1", "asset_ref": _sha256(png),
        "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300, "height": 200}})
    assets = {
        _sha256(clip): _asset_entry(
            clip, {"duration": 3.0, "width": 1080, "height": 1920,
                   "audio_codec": "aac", "audio_channels": 2}),
        _sha256(png): _asset_entry(png, {"width": 300, "height": 200}),
    }
    output = _render_project(project, assets, tmp_path, "png-out.mp4")
    before = _extract_frame(output, 0.5, tmp_path / "png-before.raw")
    mid = _extract_frame(output, 1.5, tmp_path / "png-mid.raw")
    after = _extract_frame(output, 2.5, tmp_path / "png-after.raw")
    region = (150, 250, 350, 350)
    assert _region_mean_brightness(mid, *region) > _region_mean_brightness(before, *region) + 10
    assert _region_mean_brightness(mid, *region) > _region_mean_brightness(after, *region) + 10


def test_text_overlay_rendered_only_in_interval(tmp_path):
    clip = _make_dark_clip(tmp_path)
    project = _seed_clip_project(tmp_path, clip)
    project.setdefault("render_settings", {})["text"] = [{
        "kind": "timed_text", "text": "HELLO",
        "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300, "height": 200},
    }]
    assets = {
        _sha256(clip): _asset_entry(
            clip, {"duration": 3.0, "width": 1080, "height": 1920,
                   "audio_codec": "aac", "audio_channels": 2}),
    }
    output = _render_project(project, assets, tmp_path, "text-out.mp4")
    before = _extract_frame(output, 0.5, tmp_path / "text-before.raw")
    mid = _extract_frame(output, 1.5, tmp_path / "text-mid.raw")
    after = _extract_frame(output, 2.5, tmp_path / "text-after.raw")
    region = (100, 200, 400, 300)
    assert _region_mean_brightness(mid, *region) > _region_mean_brightness(before, *region) + 10
    assert _region_mean_brightness(mid, *region) > _region_mean_brightness(after, *region) + 10
