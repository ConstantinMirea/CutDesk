"""C557: timed PNG and text overlay API/MCP integration tests."""

import binascii
import hashlib
import json
import struct
import subprocess
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engine import config as engine_config
from presets.platforms import get_preset
from project import assets as assets_module
from project import model as model_module
from project import store as store_module
from web.app import create_ui_app

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "timed-" + "overlay-test-" + "token"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _make_dark_clip(tmp_path):
    path = tmp_path / "dark.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         "color=c=0x101010:s=1080x1920:d=3:r=30",
         "-f", "lavfi", "-i", "sine=frequency=220:duration=3:sample_rate=48000",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True, capture_output=True,
    )
    return path


def _make_png(tmp_path, name, colour, alpha=255, size=(300, 200)):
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


def _run_ffmpeg(args, timeout=180):
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", *args],
                            capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stderr[-2000:].decode(errors="replace")
    return result


def _sample_pixel(raw_path, x, y, width=1080):
    data = Path(raw_path).read_bytes()
    offset = (y * width + x) * 3
    return tuple(data[offset:offset + 3])


def _is_red(pixel):
    r, g, b = pixel
    return r > 180 and g < 90 and b < 90


def _is_bright(pixel):
    return sum(pixel) > 200


@pytest.fixture(autouse=True)
def _no_ffmpeg_skip():
    import shutil
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(engine_config, "work_dir", lambda: tmp_path)
    monkeypatch.setattr(engine_config, "get_config",
                        lambda: {"paths": {"work_dir": str(tmp_path)},
                                 "auth": {"token": TOKEN}})
    store_module.create_project("demo", "reels", tmp_path)
    return tmp_path


@pytest.fixture
def client(env):
    app = create_ui_app(token=TOKEN, work_dir=env)
    with TestClient(app) as test_client:
        yield test_client


def _login(client):
    response = client.post("/ui/api/login", json={"token": TOKEN})
    assert response.status_code == 200
    return response.json()["csrf_token"]


def _post_overlay(client, project_id, payload):
    return client.post("/ui/api/projects/{}/overlays".format(project_id), json=payload)


def _png_asset(tmp_path, name="red.png"):
    png = _make_png(tmp_path, name, "0xff0000")
    entry = assets_module.register_asset(png, work_dir=tmp_path)
    assert entry["asset_id"] == _sha256(png)
    return png, entry["asset_id"]


def _asset_entry(path, probe):
    return {"path": str(path), "sha256": _sha256(path), "probe": dict(probe)}


def _make_render_project(tmp_path, clip_path, assets, overlays=None, text_items=None):
    from engine import render as render_module

    project = {
        "name": "overlay-demo", "preset": "reels", "version": 1,
        "work_dir": str(tmp_path),
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [{
            "clip_id": "c1", "asset_ref": _sha256(clip_path),
            "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0}]}],
        "overlays": list(overlays or []),
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {"_no_logo": True},
    }
    if text_items:
        project["render_settings"]["text"] = list(text_items)
    resolved = render_module._resolve_render_assets(project) if assets is None else assets
    return project, resolved


def _render_to_file(project, assets, output, tmp_path):
    from engine import compose as compose_module

    argv = compose_module.build_render_plan(
        project, get_preset("reels"), assets, config={"prefer": "libx264"})
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    return output


def _extract_frame(output, at, path):
    _run_ffmpeg(["-ss", str(at), "-i", str(output), "-frames:v", "1",
                 "-vf", "crop=1080:1920", "-pix_fmt", "rgb24", "-f", "rawvideo",
                 str(path)])
    return path


def _check_frame(output, at, tmp_path, name, predicate):
    frame = _extract_frame(output, at, tmp_path / name)
    return predicate(_sample_pixel(frame, 250, 300))


# ---------------------------------------------------------------------------
# API tests
# ---------------------------------------------------------------------------

def test_api_png_overlay_persists_shape(client, env):
    _login(client)
    _, asset_id = _png_asset(env)
    response = _post_overlay(client, "demo", {
        "kind": "png", "start": 1.0, "end": 2.0, "x": 100, "y": 200,
        "width": 300, "height": 200, "asset_ref": asset_id})
    assert response.status_code == 201, response.text
    overlay = response.json()["overlay"]
    assert overlay["asset_ref"] == asset_id
    assert overlay["in"] == 1.0 and overlay["out"] == 2.0
    assert overlay["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    saved = store_module.open_project("demo", env)
    assert saved["overlays"][-1] == overlay
    assert asset_id in saved["asset_refs"]


def test_api_text_overlay_persists_shape(client, env):
    _login(client)
    response = _post_overlay(client, "demo", {
        "kind": "text", "start": 0.5, "end": 1.5, "x": 60, "y": 240,
        "width": 960, "height": 120, "text": "HELLO WORLD"})
    assert response.status_code == 201, response.text
    overlay = response.json()["overlay"]
    assert overlay["in"] == 0.5 and overlay["out"] == 1.5
    assert overlay["transform"] == {"x": 60, "y": 240, "width": 960, "height": 120}
    assert overlay["asset_ref"]
    saved = store_module.open_project("demo", env)
    assert saved["overlays"][-1] == overlay
    items = saved["render_settings"]["text"]
    assert items[-1]["kind"] == "timed_text"
    assert items[-1]["text"] == "HELLO WORLD"
    assert items[-1]["in"] == 0.5 and items[-1]["out"] == 1.5
    assert items[-1]["x"] == 60 and items[-1]["y"] == 240


def test_api_invalid_interval(client, env):
    _login(client)
    _, asset_id = _png_asset(env)
    for start, end in ((2.0, 2.0), (2.0, 1.0), (-1.0, 1.0)):
        response = _post_overlay(client, "demo", {
            "kind": "png", "start": start, "end": end, "x": 10, "y": 10,
            "width": 100, "height": 100, "asset_ref": asset_id})
        assert response.status_code == 400, response.text
        assert "error" in response.json()


def test_api_invalid_dimensions(client, env):
    _login(client)
    _, asset_id = _png_asset(env)
    for width, height in ((0, 100), (-5, 100), (100, 0), (100, -1)):
        response = _post_overlay(client, "demo", {
            "kind": "png", "start": 0.0, "end": 1.0, "x": 10, "y": 10,
            "width": width, "height": height, "asset_ref": asset_id})
        assert response.status_code == 400, response.text


def test_api_unknown_png_asset(client, env):
    _login(client)
    response = _post_overlay(client, "demo", {
        "kind": "png", "start": 0.0, "end": 1.0, "x": 10, "y": 10,
        "width": 100, "height": 100, "asset_ref": "f" * 64})
    assert response.status_code == 400, response.text
    assert "error" in response.json()


def test_api_unknown_project_404(client, env):
    _login(client)
    response = _post_overlay(client, "no-such-project", {
        "kind": "text", "start": 0.0, "end": 1.0, "x": 10, "y": 10,
        "width": 100, "height": 100, "text": "hi"})
    assert response.status_code == 404, response.text
    assert "error" in response.json()


def test_api_payload_mismatch(client, env):
    _login(client)
    _, asset_id = _png_asset(env)
    response = _post_overlay(client, "demo", {
        "kind": "png", "start": 0.0, "end": 1.0, "x": 10, "y": 10,
        "width": 100, "height": 100, "asset_ref": asset_id, "text": "both"})
    assert response.status_code == 400, response.text
    response = _post_overlay(client, "demo", {
        "kind": "text", "start": 0.0, "end": 1.0, "x": 10, "y": 10,
        "width": 100, "height": 100})
    assert response.status_code == 400, response.text


# ---------------------------------------------------------------------------
# MCP tests (live TOOLS registry)
# ---------------------------------------------------------------------------

def _call_tool(name, args):
    import cutdesk_mcp.tools as tools_module

    schema, handler = tools_module.TOOLS[name]
    return handler(dict(args))


def test_mcp_png_and_text_overlays(env):
    _, asset_id = _png_asset(env)
    png_result = _call_tool("add_timed_overlay", {
        "project_id": "demo", "kind": "png", "start": 1.0, "end": 2.0,
        "x": 100, "y": 200, "width": 300, "height": 200, "asset_ref": asset_id})
    overlay = png_result["result"]["overlay"]
    assert overlay["asset_ref"] == asset_id
    assert overlay["in"] == 1.0 and overlay["out"] == 2.0
    assert overlay["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    text_result = _call_tool("add_timed_overlay", {
        "project_id": "demo", "kind": "text", "start": 0.5, "end": 1.5,
        "x": 60, "y": 240, "width": 960, "height": 120, "text": "MCP TEXT"})
    text_overlay = text_result["result"]["overlay"]
    assert text_overlay["asset_ref"]
    assert text_overlay["in"] == 0.5 and text_overlay["out"] == 1.5
    saved = store_module.open_project("demo", env)
    assert len(saved["overlays"]) == 2
    assert saved["render_settings"]["text"][-1]["text"] == "MCP TEXT"


def test_mcp_invalid_inputs_raise(env):
    _, asset_id = _png_asset(env)
    with pytest.raises(ValueError):
        _call_tool("add_timed_overlay", {
            "project_id": "demo", "kind": "png", "start": 2.0, "end": 1.0,
            "x": 10, "y": 10, "width": 100, "height": 100, "asset_ref": asset_id})
    with pytest.raises(ValueError):
        _call_tool("add_timed_overlay", {
            "project_id": "demo", "kind": "png", "start": 0.0, "end": 1.0,
            "x": 10, "y": 10, "width": 0, "height": 100, "asset_ref": asset_id})
    with pytest.raises(ValueError):
        _call_tool("add_timed_overlay", {
            "project_id": "demo", "kind": "png", "start": 0.0, "end": 1.0,
            "x": 10, "y": 10, "width": 100, "height": 100, "asset_ref": "0" * 64})


# ---------------------------------------------------------------------------
# Render tests
# ---------------------------------------------------------------------------

def test_png_overlay_rendered_only_in_interval(tmp_path):
    clip = _make_dark_clip(tmp_path)
    png, asset_id = _png_asset(tmp_path)
    assets = {asset_id: _asset_entry(png, {"width": 300, "height": 200})}
    assets[_sha256(clip)] = _asset_entry(
        clip, {"duration": 3.0, "width": 1080, "height": 1920,
               "audio_codec": "aac", "audio_channels": 2})
    project, resolved = _make_render_project(
        tmp_path, clip, assets, overlays=[{
            "overlay_id": "ov1", "asset_ref": asset_id, "in": 1.0, "out": 2.0,
            "transform": {"x": 100, "y": 200, "width": 300, "height": 200}}])
    output = _render_to_file(project, resolved, tmp_path / "out.png.mp4", tmp_path)
    assert _check_frame(output, 0.5, tmp_path, "before.raw", _is_red) is False
    assert _check_frame(output, 1.5, tmp_path, "mid.raw", _is_red) is True
    assert _check_frame(output, 2.5, tmp_path, "after.raw", _is_red) is False


def test_text_overlay_rendered_only_in_interval(tmp_path):
    from visual import text as text_module

    clip = _make_dark_clip(tmp_path)
    assets = {_sha256(clip): _asset_entry(
        clip, {"duration": 3.0, "width": 1080, "height": 1920,
               "audio_codec": "aac", "audio_channels": 2})}
    script = text_module.timed_text(
        "HELLO", 1.0, 2.0, width=1080, height=1920, x=100, y=200)
    assert "Dialogue: 0,0:00:01.00,0:00:02.00" in script
    assert "HELLO" in script
    text_ref = hashlib.sha256(script.encode("utf-8")).hexdigest()
    asset_folder = tmp_path / "text" / "assets"
    asset_folder.mkdir(parents=True, exist_ok=True)
    asset_path = asset_folder / (text_ref + ".ass")
    asset_path.write_text(script, encoding="utf-8")
    assets[text_ref] = {"path": str(asset_path), "sha256": text_ref,
                        "probe": {"sha256": text_ref}}
    project, resolved = _make_render_project(
        tmp_path, clip, assets,
        overlays=[{
            "overlay_id": "txt1", "asset_ref": text_ref, "in": 1.0, "out": 2.0,
            "transform": {"x": 100, "y": 200, "width": 800, "height": 120}}],
        text_items=[{
            "kind": "timed_text", "text": "HELLO", "in": 1.0, "out": 2.0,
            "x": 100, "y": 200, "width": 800, "height": 120,
            "overlay_id": "txt1", "asset_ref": text_ref}])
    output = _render_to_file(project, resolved, tmp_path / "out.text.mp4", tmp_path)
    assert _check_frame(output, 0.5, tmp_path, "text_before.raw", _is_bright) is False
    assert _check_frame(output, 1.5, tmp_path, "text_mid.raw", _is_bright) is True
    assert _check_frame(output, 2.5, tmp_path, "text_after.raw", _is_bright) is False
