"""C557: timed PNG and text overlay REST API + MCP tool, rendered on a real project."""

import binascii
import hashlib
import io
import json
import os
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

TEST_TOKEN = chr(99) + "557-test-token"
# cutdesk_mcp.server calls create_app() at import time and refuses without a
# token; default one for this test process only (fixtures repoint work dirs).
os.environ.setdefault("CUTDESK_MCP_TOKEN", TEST_TOKEN)

import cutdesk_mcp.tools as tools_module  # noqa: E402
from cutdesk_mcp import server as server_module  # noqa: E402
from cutdesk_mcp.tools_visual import add_timed_overlay  # noqa: E402
from engine import compose as compose_module  # noqa: E402
from engine import render as render_module  # noqa: E402
from presets import platforms as presets_module  # noqa: E402
from project import assets as assets_module  # noqa: E402
from project import model as model_module  # noqa: E402
from project import store as store_module  # noqa: E402
from visual import text as text_module  # noqa: E402
from web.app import create_ui_app  # noqa: E402


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_ffmpeg(args, timeout=180):
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", *args],
                            capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stderr[-2000:].decode(errors="replace")
    return result


def _make_dark_clip(tmp_path, size="540x960"):
    path = tmp_path / "dark.mp4"
    _run_ffmpeg(["-f", "lavfi", "-i",
                 "color=c=0x101010:s={}:d=3:r=30".format(size),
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


def _make_text_sample(tmp_path, name="sample.png", size=(160, 60)):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", size, (16, 16, 16))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=40)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((10, 10), "HELLO", fill=(255, 255, 255), font=font)
    path = tmp_path / name
    image.save(str(path))
    return path


def _seed_project(tmp_path, clip, name="timed"):
    try:
        project = store_module.create_project(name, "preview", tmp_path)
    except FileExistsError:
        project = store_module.open_project(name, tmp_path)
        if any(c.get("clip_id") == "c1" for t in project.get("tracks", []) for c in t.get("clips", [])):
            return project
    project["work_dir"] = str(tmp_path)
    if not project.get("tracks"):
        model_module.add_track(project, "v0", "video")
    model_module.add_clip(project, "v0", {
        "clip_id": "c1", "asset_ref": _sha256(clip),
        "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0})
    store_module.save_project(project, tmp_path)
    return project


@pytest.fixture(autouse=True)
def _no_ffmpeg_skip():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture()
def client(work_dir):
    app = create_ui_app(TEST_TOKEN, work_dir=work_dir)
    with TestClient(app) as test_client:
        response = test_client.post("/ui/api/login", json={"token": TEST_TOKEN})
        assert response.status_code == 200, response.text
        test_client.headers.update({"X-CSRF-Token": response.json()["csrf_token"]})
        yield test_client


def _png_payload(asset_ref):
    return {"kind": "png", "asset_ref": asset_ref, "start": 1.0, "end": 2.0,
            "x": 100, "y": 200, "width": 300, "height": 200}


def _text_payload():
    return {"kind": "text", "text": "HELLO", "start": 1.0, "end": 2.0,
            "x": 28, "y": 700, "width": 300, "height": 60}


def test_api_png_overlay_persists_and_validates(work_dir, client):
    clip = _make_dark_clip(work_dir)
    png = _make_png(work_dir, "red.png", "0xff0000", 255)
    assets_module.register_asset(png, work_dir=work_dir)
    _seed_project(work_dir, clip)
    response = client.post("/ui/api/projects/timed/overlays",
                           json=_png_payload(_sha256(png)))
    assert response.status_code == 200, response.text
    overlay = response.json()["overlay"]
    assert overlay["in"] == 1.0 and overlay["out"] == 2.0
    assert overlay["transform"] == {"x": 100, "y": 200, "width": 300, "height": 200}
    reopened = store_module.open_project("timed", work_dir)
    assert reopened["overlays"][-1] == overlay
    assert _sha256(png) in reopened["asset_refs"]


def test_api_text_overlay_persists_and_validates(work_dir, client):
    clip = _make_dark_clip(work_dir)
    _seed_project(work_dir, clip)
    response = client.post("/ui/api/projects/timed/overlays", json=_text_payload())
    assert response.status_code == 200, response.text
    overlay = response.json()["overlay"]
    assert overlay["in"] == 1.0 and overlay["out"] == 2.0
    assert overlay["transform"] == {"x": 28, "y": 700, "width": 300, "height": 60}
    assert overlay["asset_ref"].startswith("text/") and overlay["asset_ref"].endswith(".ass")
    assert (work_dir / "projects" / "timed" / overlay["asset_ref"]).is_file()
    reopened = store_module.open_project("timed", work_dir)
    assert reopened["overlays"][-1] == overlay
    items = reopened["render_settings"]["text"]
    assert items[-1]["name"] == "HELLO" and items[-1]["in"] == 1.0 and items[-1]["out"] == 2.0


@pytest.mark.parametrize("payload", [
    {**_text_payload(), "start": 2.0, "end": 1.0},
    {**_text_payload(), "start": -1.0},
    {**_text_payload(), "width": 0},
    {**_text_payload(), "height": -5},
    {**_text_payload(), "kind": "png", "asset_ref": _sha256(Path(__file__))},
    {"kind": "png", "asset_ref": "0" * 64, "start": 1.0, "end": 2.0,
     "x": 0, "y": 0, "width": 10, "height": 10},
])
def test_api_invalid_overlay_rejected(work_dir, client, payload):
    clip = _make_dark_clip(work_dir)
    _seed_project(work_dir, clip)
    response = client.post("/ui/api/projects/timed/overlays", json=payload)
    assert response.status_code in (400, 404), response.text
    assert "error" in response.json()


def test_api_unknown_project_rejected(work_dir, client):
    response = client.post("/ui/api/projects/missing/overlays", json=_text_payload())
    assert response.status_code == 404, response.text


def test_mcp_png_and_text_overlays(work_dir, monkeypatch):
    monkeypatch.setattr(server_module, "load_token", lambda: TEST_TOKEN)
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", TEST_TOKEN)
    clip = _make_dark_clip(work_dir)
    png = _make_png(work_dir, "red.png", "0xff0000", 255)
    assets_module.register_asset(png, work_dir=work_dir)
    _seed_project(work_dir, clip)

    schema, handler = tools_module.TOOLS["add_timed_overlay"]
    assert "dry_run" in schema["properties"]
    result = handler({"project_id": "timed", "dry_run": True, **_png_payload(_sha256(png))})
    assert result["result"]["dry_run"] is True

    with TestClient(server_module.create_app()) as client:
        headers = {"Authorization": "Bearer " + TEST_TOKEN}
        response = client.post("/tools/add_timed_overlay",
                               json={"project_id": "timed", **_png_payload(_sha256(png))},
                               headers=headers)
        assert response.status_code == 200, response.text
        overlay = response.json()["result"]["overlay"]
        assert overlay["in"] == 1.0 and overlay["out"] == 2.0
        assert overlay["transform"]["width"] == 300

        response = client.post("/tools/add_timed_overlay",
                               json={"project_id": "timed", **_text_payload()}, headers=headers)
        assert response.status_code == 200, response.text
        text_overlay = response.json()["result"]["overlay"]
        assert text_overlay["asset_ref"].startswith("text/")

        bad = client.post("/tools/add_timed_overlay",
                          json={"project_id": "timed", **_text_payload(), "start": 3.0, "end": 1.0},
                          headers=headers)
        assert bad.status_code == 400
        unknown = client.post("/tools/add_timed_overlay",
                              json={"project_id": "timed", "kind": "png",
                                    "asset_ref": "0" * 64, "start": 1.0, "end": 2.0,
                                    "x": 0, "y": 0, "width": 10, "height": 10}, headers=headers)
        assert unknown.status_code == 400

    reopened = store_module.open_project("timed", work_dir)
    assert len(reopened["overlays"]) == 2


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


def _render(project, tmp_path):
    """Render *project* through the real compose+ffmpeg path; return the output."""
    preset = presets_module.get_preset("preview")
    render_assets = render_module._resolve_render_assets(project)
    argv = compose_module.build_render_plan(project, preset, render_assets,
                                            config={"prefer": "libx264"})
    assert "overlay=x=100:y=200:enable='between(t,1,2)':eof_action=repeat" in argv[argv.index("-filter_complex") + 1]
    output = tmp_path / "render.mp4"
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    return output


def test_png_overlay_rendered_only_in_interval(work_dir):
    clip = _make_dark_clip(work_dir)
    png = _make_png(work_dir, "red.png", "0xff0000", 255)
    assets_module.register_asset(png, work_dir=work_dir)
    _seed_project(work_dir, clip)
    add_timed_overlay("timed", _png_payload(_sha256(png)), work_dir=work_dir)
    project = store_module.open_project("timed", work_dir)
    output = _render(project, work_dir)
    assert _is_red(_sample_pixel(_extract_frame(output, 1.5, work_dir / "mid.raw"), 250, 300))
    assert not _is_red(_sample_pixel(_extract_frame(output, 0.5, work_dir / "before.raw"), 250, 300))
    assert not _is_red(_sample_pixel(_extract_frame(output, 2.5, work_dir / "after.raw"), 250, 300))


def test_text_overlay_rendered_only_in_interval(work_dir):
    clip = _make_dark_clip(work_dir)
    _seed_project(work_dir, clip)
    add_timed_overlay("timed", _text_payload(), work_dir=work_dir)
    project = store_module.open_project("timed", work_dir)

    def _white_pixels(frame_path):
        data = Path(frame_path).read_bytes()
        count = 0
        for y in range(700, 781, 3):
            for x in range(28, 201, 3):
                offset = (y * 540 + x) * 3
                pixel = tuple(data[offset:offset + 3])
                if pixel[0] > 180 and pixel[1] > 180 and pixel[2] > 180:
                    count += 1
        return count

    preset = presets_module.get_preset("preview")
    render_assets = render_module._resolve_render_assets(project)
    argv = compose_module.build_render_plan(project, preset, render_assets,
                                            config={"prefer": "libx264"})
    output = work_dir / "render.mp4"
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    assert _white_pixels(_extract_frame(output, 1.5, work_dir / "mid.raw")) > 5
    assert _white_pixels(_extract_frame(output, 0.5, work_dir / "before.raw")) == 0
    assert _white_pixels(_extract_frame(output, 2.5, work_dir / "after.raw")) == 0


def test_timed_text_builder_interval_and_position():
    script = text_module.timed_text("Hello {world}", 1.0, 2.0, width=540, height=960, x=28, y=700)
    assert "Dialogue: 0,0:00:01.00,0:00:02.00,TimedText,,0,0,0,,{\\pos(28,700)}Hello \\{world\\}" in script
    assert "Style: TimedText," in script
