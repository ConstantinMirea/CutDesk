"""C557: timed PNG and text overlays through the REST API and the MCP tool."""

import binascii
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cutdesk_mcp import tools as tools_module
from engine import compose
from presets.platforms import get_preset
from project import assets as assets_module
from project import model as model_module
from project import store as store_module

TOKEN = "test-" + "token-c557"
AUTH = {"Authorization": "Bearer " + TOKEN}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_ffmpeg(args, timeout=180):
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


def _extract_frame(output, at, path):
    _run_ffmpeg(["-ss", str(at), "-i", str(output), "-frames:v", "1",
                 "-vf", "crop=1080:1920", "-pix_fmt", "rgb24", "-f", "rawvideo",
                 str(path)])
    return path


def _sample_pixel(raw_path, x, y, width=1080):
    data = Path(raw_path).read_bytes()
    offset = (y * width + x) * 3
    return tuple(data[offset:offset + 3])


def _is_red(pixel):
    return pixel[0] > 180 and pixel[1] < 90 and pixel[2] < 90


def _is_bright(pixel):
    return pixel[0] > 150 and pixel[1] > 150 and pixel[2] > 150


def _asset_entry(path, probe):
    return {"path": str(path), "sha256": _sha256(path), "probe": dict(probe)}


def _plan(project, assets):
    return compose.build_render_plan(project, get_preset("reels"), assets,
                                     config={"prefer": "libx264"})


def _build_base_project(tmp_path, clip_path):
    """A store-created project with the dark clip on a video track."""
    project = model_module.new_project("timed-overlays", "reels")
    project["work_dir"] = str(tmp_path)
    model_module.add_track(project, "v0", "video")
    model_module.add_clip(project, "v0", {
        "clip_id": "c1", "asset_ref": _sha256(clip_path),
        "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0})
    return project


def _render_project(tmp_path, project, assets):
    argv = _plan(project, assets)
    output = tmp_path / "out.mp4"
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    return output


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(assets_module, "config", __import__("engine.config", fromlist=["config"]))
    return tmp_path


@pytest.fixture
def client(work_dir):
    from web.app import create_ui_app

    app = create_ui_app(token=TOKEN, work_dir=work_dir)
    with TestClient(app) as test_client:
        yield test_client


def _login(client):
    response = client.post("/ui/api/login", json={"token": TOKEN})
    assert response.status_code == 200
    return response.json()["csrf_token"]


def _call(name, args):
    return tools_module.TOOLS[name][1](args)


def _overlay_payload(**overrides):
    payload = {"kind": "png", "start": 1.0, "end": 2.0, "x": 100, "y": 200,
               "width": 300, "height": 200, "asset_ref": "placeholder"}
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------- API: PNG


def test_api_png_overlay_persists_shape(client, work_dir):
    clip = _make_dark_clip(work_dir)
    png = _make_png(work_dir, "red.png", "0xff0000", 255)
    asset_id = assets_module.register_asset(png, work_dir=work_dir)["asset_id"]
    store_module.create_project("timed-overlays", "reels")
    csrf = _login(client)
    response = client.post(
        "/ui/api/projects/timed-overlays/overlays",
        json=_overlay_payload(asset_ref=asset_id),
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["kind"] == "png"
    assert body["in"] == 1.0 and body["out"] == 2.0
    assert body["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    assert body["asset_ref"] == asset_id
    saved = store_module.open_project("timed-overlays", work_dir)
    assert saved["overlays"] == [body["overlay_id"] and {
        "overlay_id": body["overlay_id"], "asset_ref": asset_id,
        "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300, "height": 200}}]
    assert asset_id in saved["asset_refs"]


def test_api_text_overlay_persists_shape(client, work_dir):
    store_module.create_project("timed-overlays", "reels")
    csrf = _login(client)
    response = client.post(
        "/ui/api/projects/timed-overlays/overlays",
        json=_overlay_payload(kind="text", text="HELLO", x=50, y=60,
                              width=400, height=80),
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["kind"] == "text"
    assert body["in"] == 1.0 and body["out"] == 2.0
    assert body["transform"] == {"x": 50, "y": 60, "width": 400, "height": 80}
    assert body["text"] == "HELLO"
    saved = store_module.open_project("timed-overlays", work_dir)
    assert saved["overlays"][0]["overlay_id"] == body["overlay_id"]
    assert saved["render_settings"]["text"] == [{
        "kind": "timed_text", "overlay_id": body["overlay_id"], "text": "HELLO",
        "in": 1.0, "out": 2.0,
        "transform": {"x": 50, "y": 60, "width": 400, "height": 80}}]


def test_api_unknown_project_404(client, work_dir):
    csrf = _login(client)
    response = client.post(
        "/ui/api/projects/nope/overlays",
        json=_overlay_payload(kind="text", text="HELLO"),
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 404
    assert "error" in response.json()


def test_api_invalid_interval_400(client, work_dir):
    store_module.create_project("timed-overlays", "reels")
    csrf = _login(client)
    for start, end in ((2.0, 2.0), (2.0, 1.0), (-1.0, 1.0)):
        response = client.post(
            "/ui/api/projects/timed-overlays/overlays",
            json=_overlay_payload(kind="text", text="HELLO", start=start, end=end),
            headers={"X-CSRF-Token": csrf},
        )
        assert response.status_code == 400, (start, end, response.text)
        assert "error" in response.json()


def test_api_invalid_dimensions_400(client, work_dir):
    store_module.create_project("timed-overlays", "reels")
    csrf = _login(client)
    for overrides in ({"width": 0}, {"height": -5}, {"width": 0.0}):
        response = client.post(
            "/ui/api/projects/timed-overlays/overlays",
            json=_overlay_payload(kind="text", text="HELLO", **overrides),
            headers={"X-CSRF-Token": csrf},
        )
        assert response.status_code == 400, (overrides, response.text)
        assert "error" in response.json()


def test_api_unknown_png_asset_400(client, work_dir):
    store_module.create_project("timed-overlays", "reels")
    csrf = _login(client)
    response = client.post(
        "/ui/api/projects/timed-overlays/overlays",
        json=_overlay_payload(asset_ref="0" * 64),
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 400
    assert "error" in response.json()


def test_api_wrong_kind_payload_400(client, work_dir):
    store_module.create_project("timed-overlays", "reels")
    csrf = _login(client)
    response = client.post(
        "/ui/api/projects/timed-overlays/overlays",
        json=_overlay_payload(asset_ref="0" * 64, text="HELLO"),
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 400
    assert "error" in response.json()


# ------------------------------------------------------------- MCP: both kinds


def test_mcp_png_and_text_overlays_persist(work_dir):
    clip = _make_dark_clip(work_dir)
    png = _make_png(work_dir, "red.png", "0xff0000", 255)
    asset_id = assets_module.register_asset(png, work_dir=work_dir)["asset_id"]
    store_module.create_project("timed-overlays", "reels")
    png_result = _call("add_timed_overlay", {
        "project_id": "timed-overlays", "kind": "png",
        "start": 1.0, "end": 2.0, "x": 100, "y": 200,
        "width": 300, "height": 200, "asset_ref": asset_id,
        "work_dir": str(work_dir)})
    assert png_result["result"]["overlay_id"]
    assert png_result["result"]["asset_ref"] == asset_id
    assert png_result["result"]["in"] == 1.0 and png_result["result"]["out"] == 2.0
    assert png_result["result"]["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    text_result = _call("add_timed_overlay", {
        "project_id": "timed-overlays", "kind": "text",
        "start": 0.5, "end": 1.5, "x": 50, "y": 60,
        "width": 400, "height": 80, "text": "HELLO",
        "work_dir": str(work_dir)})
    assert text_result["result"]["overlay_id"]
    assert text_result["result"]["text"] == "HELLO"
    assert text_result["result"]["in"] == 0.5 and text_result["result"]["out"] == 1.5
    saved = store_module.open_project("timed-overlays", work_dir)
    assert [o["overlay_id"] for o in saved["overlays"]] == [
        png_result["result"]["overlay_id"], text_result["result"]["overlay_id"]]
    assert saved["render_settings"]["text"][0]["text"] == "HELLO"


def test_mcp_invalid_interval_and_asset_raise(work_dir):
    store_module.create_project("timed-overlays", "reels")
    with pytest.raises(ValueError):
        _call("add_timed_overlay", {
            "project_id": "timed-overlays", "kind": "text", "start": 2.0, "end": 2.0,
            "x": 0, "y": 0, "width": 100, "height": 50, "text": "HELLO",
            "work_dir": str(work_dir)})
    with pytest.raises(ValueError):
        _call("add_timed_overlay", {
            "project_id": "timed-overlays", "kind": "png", "start": 0.0, "end": 1.0,
            "x": 0, "y": 0, "width": 100, "height": 50, "asset_ref": "0" * 64,
            "work_dir": str(work_dir)})
    with pytest.raises(ValueError):
        _call("add_timed_overlay", {
            "project_id": "timed-overlays", "kind": "text", "start": 0.0, "end": 1.0,
            "x": 0, "y": 0, "width": 0, "height": 50, "text": "HELLO",
            "work_dir": str(work_dir)})


def test_mcp_http_route_exposes_add_timed_overlay(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", TOKEN)
    from cutdesk_mcp import server as server_module

    client = TestClient(server_module.create_app())
    response = client.post("/tools/add_timed_overlay", json={
        "project_id": "nope", "kind": "text", "start": 0.0, "end": 1.0,
        "x": 0, "y": 0, "width": 100, "height": 50, "text": "HELLO"}, headers=AUTH)
    assert response.status_code in (400, 404, 500)
    assert response.json().get("error")


# ------------------------------------------------------------------ rendering


@pytest.fixture(autouse=True)
def _require_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")


def test_png_overlay_rendered_only_in_interval(tmp_path):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "red.png", "0xff0000", 255)
    assets = {_sha256(clip): _asset_entry(
        clip, {"duration": 3.0, "width": 1080, "height": 1920,
               "audio_codec": "aac", "audio_channels": 2}),
        _sha256(png): _asset_entry(png, {"width": 300, "height": 200})}
    project = _build_base_project(tmp_path, clip)
    project["render_settings"] = {"_no_logo": True}
    model_module.add_overlay(project, {
        "overlay_id": "ov1", "asset_ref": _sha256(png), "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300, "height": 200}})
    output = _render_project(tmp_path, project, assets)
    before = _extract_frame(output, 0.5, tmp_path / "before.raw")
    mid = _extract_frame(output, 1.5, tmp_path / "mid.raw")
    after = _extract_frame(output, 2.5, tmp_path / "after.raw")
    assert _is_red(_sample_pixel(mid, 250, 300))
    assert not _is_red(_sample_pixel(before, 250, 300))
    assert not _is_red(_sample_pixel(after, 250, 300))


def test_text_overlay_rendered_only_in_interval(tmp_path):
    clip = _make_dark_clip(tmp_path)
    assets = {_sha256(clip): _asset_entry(
        clip, {"duration": 3.0, "width": 1080, "height": 1920,
               "audio_codec": "aac", "audio_channels": 2})}
    project = _build_base_project(tmp_path, clip)
    project["render_settings"] = {"_no_logo": True, "text": [{
        "kind": "timed_text", "overlay_id": "ov-text", "text": "HELLO",
        "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 400, "height": 80}}]}
    model_module.add_overlay(project, {
        "overlay_id": "ov-text", "asset_ref": "text/ov-text.ass",
        "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 400, "height": 80}})
    output = _render_project(tmp_path, project, assets)
    before = _extract_frame(output, 0.5, tmp_path / "before.raw")
    mid = _extract_frame(output, 1.5, tmp_path / "mid.raw")
    after = _extract_frame(output, 2.5, tmp_path / "after.raw")
    mid_bright = any(_is_bright(_sample_pixel(mid, x, y))
                     for x in range(120, 400, 20) for y in range(210, 270, 20))
    assert mid_bright
    assert not any(_is_bright(_sample_pixel(before, x, y))
                   for x in range(120, 400, 20) for y in range(210, 270, 20))
    assert not any(_is_bright(_sample_pixel(after, x, y))
                   for x in range(120, 400, 20) for y in range(210, 270, 20))


def test_timed_text_builder_only_over_interval():
    from visual.text import timed_text

    script = timed_text("A {B} \\ C", 1.0, 2.0, 100, 200, width=1080, height=1920)
    assert "Dialogue: 0,0:00:01.00,0:00:02.00,TimedText," in script
    assert r"\pos(100,200)" in script
    assert r"A \{B\} \\ C" in script
    with pytest.raises(ValueError):
        timed_text("X", 2.0, 1.0, 0, 0)
