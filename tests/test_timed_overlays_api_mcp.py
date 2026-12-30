"""C557: timed PNG and text overlays through the REST API and MCP tool."""

import binascii
import hashlib
import json
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cutdesk_mcp import tools as tools_module
from engine import compose, config as engine_config
from presets.platforms import get_preset
from project import assets as assets_mod
from project import model, store
from visual.text import timed_text_overlay
from web.app import create_ui_app

AUTH_VALUE = "overlay-test-value"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    engine_config.reload()
    yield tmp_path


@pytest.fixture
def client(tmp_path):
    app = create_ui_app(token=AUTH_VALUE, work_dir=tmp_path)
    with TestClient(app) as test_client:
        response = test_client.post("/ui/api/login", json={"token": AUTH_VALUE})
        assert response.status_code == 200
        yield test_client


def _call(args):
    return tools_module.TOOLS["add_timed_overlay"][1](args)


def _run_ffmpeg(args, timeout=180):
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", *args],
                            capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stderr[-2000:].decode(errors="replace")
    return result


def _make_dark_clip(tmp_path, width=540, height=960):
    path = tmp_path / "dark.mp4"
    _run_ffmpeg(["-f", "lavfi", "-i",
                 "color=c=0x101010:s={}x{}:d=3:r=30".format(width, height),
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


def _seed_project(tmp_path, name, clip_path):
    store.create_project(name, "preview")
    project = store.open_project(name)
    model.add_track(project, "v0", "video")
    model.add_clip(project, "v0", {
        "clip_id": "c1", "asset_ref": _sha256(clip_path),
        "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0})
    store.save_project(project)
    return project


def _render_assets(tmp_path, clip_path, *pngs):
    assets = {_sha256(clip_path): {"path": str(clip_path), "sha256": _sha256(clip_path),
                                   "probe": {"duration": 3.0, "width": 540, "height": 960,
                                             "audio_codec": "aac", "audio_channels": 2}}}
    for png in pngs:
        assets[_sha256(png)] = {"path": str(png), "sha256": _sha256(png),
                                "probe": {"width": 300, "height": 200}}
    return assets


def _render(tmp_path, project, assets, name):
    argv = compose.build_render_plan(project, get_preset("preview"), assets,
                                     config={"prefer": "libx264"})
    output = tmp_path / name
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    return output


def _extract_frame(output, at, path, width=540, height=960):
    _run_ffmpeg(["-ss", str(at), "-i", str(output), "-frames:v", "1",
                 "-vf", "crop={}:{}".format(width, height), "-pix_fmt", "rgb24",
                 "-f", "rawvideo", str(path)])
    return path


def _sample_pixel(raw_path, x, y, width=540):
    data = Path(raw_path).read_bytes()
    offset = (y * width + x) * 3
    return tuple(data[offset:offset + 3])


def _is_red(pixel):
    return pixel[0] > 180 and pixel[1] < 90 and pixel[2] < 90


def _region_mean(raw_path, x0, y0, x1, y1, width=540):
    data = Path(raw_path).read_bytes()
    total = 0
    count = 0
    for y in range(y0, y1):
        base = (y * width + x0) * 3
        for x in range(x0, x1):
            offset = base + (x - x0) * 3
            total += data[offset] + data[offset + 1] + data[offset + 2]
            count += 1
    return total / max(count, 1)


def test_api_png_overlay_persists_shape(tmp_path, client):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "red.png", "0xff0000", 255)
    asset_id = assets_mod.register_asset(png, work_dir=tmp_path)["asset_id"]
    _seed_project(tmp_path, "api-png", clip)
    response = client.post("/ui/api/projects/api-png/overlays", json={
        "kind": "png", "start": 1.0, "end": 2.0, "x": 100, "y": 200,
        "width": 300, "height": 200, "asset_ref": asset_id})
    assert response.status_code == 201, response.text
    saved = response.json()
    assert saved["kind"] == "png"
    overlay = saved["overlay"]
    assert overlay["asset_ref"] == asset_id
    assert overlay["in"] == 1.0 and overlay["out"] == 2.0
    assert overlay["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    persisted = store.open_project("api-png")["overlays"]
    assert persisted == [overlay]


def test_api_text_overlay_persists_text_item(tmp_path, client):
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "api-text", clip)
    response = client.post("/ui/api/projects/api-text/overlays", json={
        "kind": "text", "start": 1.0, "end": 2.0, "x": 100, "y": 400,
        "width": 800, "height": 200, "text": "HELLO"})
    assert response.status_code == 201, response.text
    saved = response.json()
    assert saved["kind"] == "text"
    assert saved["overlay"]["in"] == 1.0 and saved["overlay"]["out"] == 2.0
    assert saved["overlay"]["transform"] == {"x": 100, "y": 400, "width": 800, "height": 200}
    items = store.open_project("api-text")["render_settings"]["text"]
    assert items == [{"kind": "animated_text", "text": "HELLO", "in": 1.0, "out": 2.0,
                      "x": 100, "y": 400, "width": 800, "height": 200}]


def test_mcp_png_overlay(tmp_path):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "red.png", "0xff0000", 255)
    asset_id = assets_mod.register_asset(png, work_dir=tmp_path)["asset_id"]
    _seed_project(tmp_path, "mcp-png", clip)
    outcome = _call({"project_id": "mcp-png", "kind": "png", "start": 1.0, "end": 2.0,
                     "x": 100, "y": 200, "width": 300, "height": 200, "asset_ref": asset_id})
    result = outcome["result"]
    assert result["kind"] == "png"
    assert result["overlay"]["overlay_id"]
    assert result["overlay"]["asset_ref"] == asset_id
    assert result["overlay"]["in"] == 1.0 and result["overlay"]["out"] == 2.0
    assert result["overlay"]["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    assert store.open_project("mcp-png")["overlays"][0]["asset_ref"] == asset_id


def test_mcp_text_overlay(tmp_path):
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "mcp-text", clip)
    outcome = _call({"project_id": "mcp-text", "kind": "text", "start": 1.0, "end": 2.0,
                     "x": 100, "y": 400, "width": 800, "height": 200, "text": "HELLO"})
    result = outcome["result"]
    assert result["kind"] == "text"
    assert result["overlay"]["in"] == 1.0 and result["overlay"]["out"] == 2.0
    assert result["overlay"]["text"] == "HELLO"
    items = store.open_project("mcp-text")["render_settings"]["text"]
    assert items[0]["text"] == "HELLO" and items[0]["in"] == 1.0 and items[0]["out"] == 2.0


def test_mcp_http_add_timed_overlay(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", AUTH_VALUE)
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "mcp-http", clip)
    from cutdesk_mcp import server
    with TestClient(server.create_app()) as http:
        response = http.post("/tools/add_timed_overlay",
                             headers={"Authorization": "Bearer " + AUTH_VALUE},
                             json={"project_id": "mcp-http", "kind": "text", "start": 0.5,
                                   "end": 1.5, "x": 10, "y": 20, "width": 400, "height": 100,
                                   "text": "HI"})
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["overlay"]["in"] == 0.5 and result["overlay"]["out"] == 1.5
    assert store.open_project("mcp-http")["render_settings"]["text"][0]["text"] == "HI"


def test_api_invalid_start_end(tmp_path, client):
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "api-bad-interval", clip)
    for body in ({"kind": "text", "start": 2.0, "end": 2.0, "x": 0, "y": 0,
                  "width": 100, "height": 50, "text": "X"},
                 {"kind": "text", "start": -1.0, "end": 1.0, "x": 0, "y": 0,
                  "width": 100, "height": 50, "text": "X"},
                 {"kind": "text", "start": 2.0, "end": 1.0, "x": 0, "y": 0,
                  "width": 100, "height": 50, "text": "X"}):
        response = client.post("/ui/api/projects/api-bad-interval/overlays", json=body)
        assert response.status_code == 400, response.text
        assert "error" in response.json()
    assert response.status_code in (400, 404, 422)
    response = client.post("/ui/api/projects/no-such-project/overlays", json={
        "kind": "text", "start": 0.0, "end": 1.0, "x": 0, "y": 0,
        "width": 100, "height": 50, "text": "X"})
    assert response.status_code == 404, response.text


def test_api_unknown_png_asset(tmp_path, client):
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "api-bad-asset", clip)
    response = client.post("/ui/api/projects/api-bad-asset/overlays", json={
        "kind": "png", "start": 0.0, "end": 1.0, "x": 0, "y": 0,
        "width": 100, "height": 50, "asset_ref": "0" * 64})
    assert response.status_code in (400, 404), response.text
    assert "error" in response.json()
    assert "asset_ref" in response.json()["error"]


def test_api_invalid_dimensions(tmp_path, client):
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "api-bad-dims", clip)
    for width, height in ((0, 50), (100, 0), (-5, 50)):
        response = client.post("/ui/api/projects/api-bad-dims/overlays", json={
            "kind": "text", "start": 0.0, "end": 1.0, "x": 0, "y": 0,
            "width": width, "height": height, "text": "X"})
        assert response.status_code == 400, response.text
        assert "error" in response.json()


def test_mcp_invalid_interval_and_dimensions(tmp_path):
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "mcp-bad", clip)
    with pytest.raises(ValueError):
        _call({"project_id": "mcp-bad", "kind": "text", "start": 2.0, "end": 1.0,
               "x": 0, "y": 0, "width": 100, "height": 50, "text": "X"})
    with pytest.raises(ValueError):
        _call({"project_id": "mcp-bad", "kind": "text", "start": 0.0, "end": 1.0,
               "x": 0, "y": 0, "width": 0, "height": 50, "text": "X"})
    with pytest.raises(ValueError):
        _call({"project_id": "mcp-bad", "kind": "png", "start": 0.0, "end": 1.0,
               "x": 0, "y": 0, "width": 100, "height": 50, "asset_ref": "0" * 64})


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_png_overlay_rendered_only_in_interval(tmp_path, client):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "red.png", "0xff0000", 255)
    asset_id = assets_mod.register_asset(png, work_dir=tmp_path)["asset_id"]
    _seed_project(tmp_path, "render-png", clip)
    response = client.post("/ui/api/projects/render-png/overlays", json={
        "kind": "png", "start": 1.0, "end": 2.0, "x": 100, "y": 200,
        "width": 300, "height": 200, "asset_ref": asset_id})
    assert response.status_code == 201, response.text
    project = store.open_project("render-png")
    project["work_dir"] = str(tmp_path)
    output = _render(tmp_path, project, _render_assets(tmp_path, clip, png), "render-png.mp4")
    before = _extract_frame(output, 0.5, tmp_path / "before.raw")
    mid = _extract_frame(output, 1.5, tmp_path / "mid.raw")
    after = _extract_frame(output, 2.5, tmp_path / "after.raw")
    assert _is_red(_sample_pixel(mid, 250, 300))
    assert not _is_red(_sample_pixel(before, 250, 300))
    assert not _is_red(_sample_pixel(after, 250, 300))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_text_overlay_rendered_only_in_interval(tmp_path):
    clip = _make_dark_clip(tmp_path)
    _seed_project(tmp_path, "render-text", clip)
    outcome = _call({"project_id": "render-text", "kind": "text", "start": 1.0, "end": 2.0,
                     "x": 100, "y": 400, "width": 800, "height": 200, "text": "HELLO"})
    assert outcome["result"]["overlay"]["in"] == 1.0
    project = store.open_project("render-text")
    project["work_dir"] = str(tmp_path)
    output = _render(tmp_path, project, _render_assets(tmp_path, clip), "render-text.mp4")
    before = _extract_frame(output, 0.5, tmp_path / "before.raw")
    mid = _extract_frame(output, 1.5, tmp_path / "mid.raw")
    after = _extract_frame(output, 2.5, tmp_path / "after.raw")
    before_mean = _region_mean(before, 100, 400, 900, 600)
    mid_mean = _region_mean(mid, 100, 400, 900, 600)
    after_mean = _region_mean(after, 100, 400, 900, 600)
    assert mid_mean > before_mean + 10
    assert mid_mean > after_mean + 10
    assert abs(before_mean - after_mean) < 5


def test_timed_text_overlay_builder_escapes_and_times():
    script = timed_text_overlay(r"HELLO {world}", 1.0, 2.0, width=800, height=200,
                                x=100, y=400, output_width=540, output_height=960)
    assert "Dialogue: 0,0:00:01.00,0:00:02.00,TimedText," in script
    assert r"\pos(100,400)" in script
    assert r"HELLO \{world\}" in script
    assert "PlayResX: 540" in script and "PlayResY: 960" in script
