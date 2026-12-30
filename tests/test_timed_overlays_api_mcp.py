"""C557: timed PNG and text overlay API/MCP tests.

Drives the real FastAPI app (``cutdesk_mcp.server.create_app``, which mounts
the ``/ui`` router) and the live ``cutdesk_mcp.tools.TOOLS`` registry, then
renders a short real project through ``engine.compose.build_render_plan`` and
measures the output frames with ffmpeg (crop + signalstats YAVG). All media
and projects live under a temporary work dir; no live services.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine.compose as compose
from engine import config as engine_config
from presets.platforms import get_preset

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

TOKEN = "c557-" + "test-only-token"
AUTH = {"Authorization": "Bearer " + TOKEN}


def _toml_path(path: Path) -> str:
    return str(path).replace("\\", "/")


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Hermetic config + work dir, MCP app, and one black 3 s base clip."""
    from engine import render as render_module
    from project import assets as assets_module
    from project import store

    work = tmp_path / "work"
    media = tmp_path / "media"
    out = tmp_path / "renders"
    for folder in (work, media, out):
        folder.mkdir()
    (tmp_path / "config.toml").write_text(
        "[paths]\n"
        f"work_dir = '{_toml_path(work)}'\n"
        f"output_dir = '{_toml_path(out)}'\n"
        f"media_roots = ['{_toml_path(media)}']\n"
        "[gpu]\nlock_required = false\n"
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", TOKEN)
    for owner, attr in (
        (render_module, "config"),
        (render_module.compose, "engine_config"),
        (render_module.gpu_lock, "config"),
        (assets_module, "config"),
    ):
        monkeypatch.setattr(owner, attr, engine_config)
    engine_config.reload()
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(work))
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *a, **k: None)

    clip = media / "black.mp4"
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "color=c=black:size=320x180:rate=25:duration=3",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
        capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-800:]

    overlay_png = media / "white.png"
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "color=c=white:size=80x40:rate=1", "-frames:v", "1", str(overlay_png)],
        capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-800:]

    from cutdesk_mcp.server import create_app
    from fastapi.testclient import TestClient

    client = TestClient(create_app())
    yield {"client": client, "work": work, "media": media, "out": out,
           "clip": clip, "overlay_png": overlay_png}
    engine_config.reload()


def _post(client, tool: str, payload: dict):
    return client.post("/tools/" + tool, json=payload, headers=AUTH)


def _make_project(env, name="demo"):
    response = _post(env["client"], "create_project", {"name": name, "preset": "preview"})
    assert response.status_code == 200, response.text
    return response.json()["result"]


def _import(env, path):
    response = _post(env["client"], "import_asset", {"path": str(path)})
    assert response.status_code == 200, response.text
    return response.json()["result"]


def _login_csrf(env):
    response = env["client"].post("/ui/api/login", json={"token": TOKEN})
    assert response.status_code == 200, response.text
    return response.json()["csrf_token"]


def _add_overlay_api(env, project_id, payload, csrf=None):
    return env["client"].post(
        "/ui/api/projects/{}/overlays".format(project_id), json=payload,
        headers={"X-CSRF-Token": csrf or _login_csrf(env)})


def _saved_overlays(env, project_id):
    project = json.loads(
        (env["work"] / "projects" / project_id / "current.json").read_text(encoding="utf-8"))
    return project["overlays"]


def _add_clip(env, project_id, asset_id):
    response = _post(env["client"], "add_clip", {
        "project_id": project_id, "track": "video", "asset_id": asset_id,
        "in": 0.0, "out": 3.0, "at": 0.0})
    assert response.status_code == 200, response.text
    return response.json()["result"]


def _load_project(env, project_id):
    project = json.loads(
        (env["work"] / "projects" / project_id / "current.json").read_text(encoding="utf-8"))
    project["work_dir"] = str(env["work"])
    return project


def _render(env, project_id, name="out.mp4"):
    from project import assets as assets_module

    project = _load_project(env, project_id)
    registry = assets_module.load_registry(str(env["work"]))
    assets = {}
    for overlay in project.get("overlays") or []:
        ref = str(overlay.get("asset_ref") or "")
        if ref in registry:
            assets[ref] = registry[ref]
    for track in project.get("tracks") or []:
        for clip in track.get("clips") or []:
            ref = str(clip.get("asset_ref") or "")
            if ref in registry and ref not in assets:
                assets[ref] = registry[ref]
    argv = compose.build_render_plan(
        project, get_preset("preview"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True})
    output = env["out"] / name
    argv[-1] = str(output)
    result = subprocess.run(argv, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-1200:]
    return output


def _crop_yavg(path, t, x, y, w, h):
    """Average luma of the crop window at time *t* via signalstats."""
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-ss", str(t), "-i", str(path),
         "-frames:v", "1",
         "-vf", "crop={}:{}:{}:{},signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-".format(w, h, x, y),
         "-f", "null", "-"],
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-800:]
    match = re.search(r"YAVG=([\d.]+)", result.stdout + result.stderr)
    assert match is not None, (result.stdout[-400:], result.stderr[-400:])
    return float(match.group(1))


# --- API creation ------------------------------------------------------------


def test_api_png_overlay_persists_shape(env):
    _make_project(env)
    asset_id = _import(env, env["overlay_png"])["asset_id"]
    response = _add_overlay_api(env, "demo", {
        "kind": "png", "asset_ref": asset_id, "start": 1.0, "end": 2.0,
        "x": 10, "y": 20, "width": 80, "height": 40})
    assert response.status_code == 200, response.text
    saved = response.json()["overlay"]
    assert saved["in"] == 1.0 and saved["out"] == 2.0
    assert saved["transform"] == {"x": 10, "y": 20, "width": 80, "height": 40}
    assert saved["asset_ref"] and saved["overlay_id"]
    persisted = _saved_overlays(env, "demo")
    assert len(persisted) == 1
    entry = persisted[0]
    assert set(entry) == {"overlay_id", "asset_ref", "in", "out", "transform"}
    assert entry["overlay_id"] == saved["overlay_id"]
    assert entry["in"] == 1.0 and entry["out"] == 2.0
    assert entry["transform"] == {"x": 10, "y": 20, "width": 80, "height": 40}
    assert Path(entry["asset_ref"]).suffix.lower() == ".png"


def test_api_text_overlay_persists_shape(env):
    _make_project(env)
    response = _add_overlay_api(env, "demo", {
        "kind": "text", "text": "HELLO", "start": 1.0, "end": 2.0,
        "x": 10, "y": 20, "width": 200, "height": 40})
    assert response.status_code == 200, response.text
    saved = response.json()["overlay"]
    assert saved["in"] == 1.0 and saved["out"] == 2.0
    assert saved["transform"] == {"x": 10, "y": 20, "width": 200, "height": 40}
    entry = _saved_overlays(env, "demo")[0]
    assert entry["overlay_id"] == saved["overlay_id"]
    text_file = Path(entry["asset_ref"])
    assert text_file.is_file()
    assert text_file.read_text(encoding="utf-8") == "HELLO"


# --- MCP creation ------------------------------------------------------------


def test_mcp_add_timed_overlay_png_and_text(env):
    from cutdesk_mcp import tools as tools_module

    _make_project(env)
    assert "add_timed_overlay" in tools_module.TOOLS
    asset_id = _import(env, env["overlay_png"])["asset_id"]
    response = _post(env["client"], "add_timed_overlay", {
        "project_id": "demo", "kind": "png", "asset_ref": asset_id,
        "start": 1.0, "end": 2.0, "x": 10, "y": 20, "width": 80, "height": 40})
    assert response.status_code == 200, response.text
    png = response.json()["result"]
    assert png["overlay_id"] and png["in"] == 1.0 and png["out"] == 2.0
    assert png["transform"] == {"x": 10, "y": 20, "width": 80, "height": 40}
    response = _post(env["client"], "add_timed_overlay", {
        "project_id": "demo", "kind": "text", "text": "HELLO",
        "start": 1.0, "end": 2.0, "x": 10, "y": 20, "width": 200, "height": 40})
    assert response.status_code == 200, response.text
    text = response.json()["result"]
    assert text["overlay_id"] and text["in"] == 1.0 and text["out"] == 2.0
    assert len(_saved_overlays(env, "demo")) == 2


def test_mcp_handler_via_live_tools_registry(env):
    from cutdesk_mcp import tools as tools_module

    _make_project(env)
    _schema, handler = tools_module.TOOLS["add_timed_overlay"]
    outcome = handler({
        "project_id": "demo", "kind": "text", "text": "DIRECT",
        "start": 0.5, "end": 1.5, "x": 5, "y": 6, "width": 120, "height": 30})
    assert outcome["result"]["in"] == 0.5 and outcome["result"]["out"] == 1.5
    assert outcome["result"]["overlay_id"]


# --- validation / errors ------------------------------------------------------


@pytest.mark.parametrize("payload", [
    {"kind": "png", "asset_ref": "x", "start": 2.0, "end": 1.0, "x": 0, "y": 0, "width": 10, "height": 10},
    {"kind": "png", "asset_ref": "x", "start": -1.0, "end": 1.0, "x": 0, "y": 0, "width": 10, "height": 10},
    {"kind": "png", "asset_ref": "x", "start": 0.0, "end": 1.0, "x": 0, "y": 0, "width": 0, "height": 10},
    {"kind": "png", "asset_ref": "x", "start": 0.0, "end": 1.0, "x": 0, "y": 0, "width": 10, "height": -1},
    {"kind": "text", "text": "X", "start": 0.0, "end": 1.0, "x": 0, "y": 0, "width": 10, "height": 10, "asset_ref": "x"},
    {"kind": "png", "asset_ref": "x", "start": 0.0, "end": 1.0, "x": 0, "y": 0, "width": 10, "height": 10, "text": "X"},
])
def test_api_invalid_overlay_returns_4xx(env, payload):
    _make_project(env)
    response = _add_overlay_api(env, "demo", payload)
    assert 400 <= response.status_code < 500, response.text
    assert response.json()["error"]


def test_api_unknown_png_asset_returns_4xx(env):
    _make_project(env)
    response = _add_overlay_api(env, "demo", {
        "kind": "png", "asset_ref": "f" * 64, "start": 0.0, "end": 1.0,
        "x": 0, "y": 0, "width": 10, "height": 10})
    assert 400 <= response.status_code < 500, response.text
    assert "asset_ref" in response.json()["error"]


def test_api_unknown_project_returns_404(env):
    response = _add_overlay_api(env, "no-such-project", {
        "kind": "text", "text": "X", "start": 0.0, "end": 1.0,
        "x": 0, "y": 0, "width": 10, "height": 10})
    assert response.status_code == 404, response.text
    assert "project" in response.json()["error"].lower()


def test_mcp_invalid_interval_returns_tool_error(env):
    _make_project(env)
    response = _post(env["client"], "add_timed_overlay", {
        "project_id": "demo", "kind": "text", "text": "X",
        "start": 1.0, "end": 1.0, "x": 0, "y": 0, "width": 10, "height": 10})
    assert response.status_code == 400, response.text
    assert response.json()["error"]


def test_api_overlay_requires_login_and_csrf(env):
    _make_project(env)
    payload = {"kind": "text", "text": "X", "start": 0.0, "end": 1.0,
               "x": 0, "y": 0, "width": 10, "height": 10}
    assert env["client"].post("/ui/api/projects/demo/overlays", json=payload).status_code == 401
    assert env["client"].post(
        "/ui/api/projects/demo/overlays", json=payload,
        headers={"X-CSRF-Token": "wrong"}).status_code == 401
    _login_csrf(env)
    assert env["client"].post(
        "/ui/api/projects/demo/overlays", json=payload,
        headers={"X-CSRF-Token": "wrong"}).status_code == 403


def test_timed_text_builder_uses_interval_and_escapes():
    from visual import text as text_module

    script = text_module.timed_text("A {B} \\ C", 1.0, 2.5, width=540, height=960, x=10, y=20)
    assert "Dialogue: 0,0:00:01.00,0:00:02.50,TimedText" in script
    assert "\\{B\\}" in script
    assert "\\\\" in script


# --- rendered visibility ------------------------------------------------------


def test_png_overlay_rendered_only_in_interval(env):
    _make_project(env)
    asset_id = _import(env, env["clip"])["asset_id"]
    _add_clip(env, "demo", asset_id)
    response = _post(env["client"], "add_timed_overlay", {
        "project_id": "demo", "kind": "png", "asset_ref": str(env["overlay_png"]),
        "start": 1.0, "end": 2.0, "x": 120, "y": 40, "width": 80, "height": 40})
    assert response.status_code == 200, response.text
    output = _render(env, "demo", "png.mp4")
    before = _crop_yavg(output, 0.5, 120, 40, 80, 40)
    inside = _crop_yavg(output, 1.5, 120, 40, 80, 40)
    after = _crop_yavg(output, 2.5, 120, 40, 80, 40)
    assert before < 30, f"PNG visible before its interval: YAVG {before}"
    assert inside > 200, f"PNG not bright inside its interval: YAVG {inside}"
    assert after < 30, f"PNG visible after its interval: YAVG {after}"


def test_text_overlay_rendered_only_in_interval(env):
    _make_project(env)
    asset_id = _import(env, env["clip"])["asset_id"]
    _add_clip(env, "demo", asset_id)
    response = _post(env["client"], "add_timed_overlay", {
        "project_id": "demo", "kind": "text", "text": "HELLO",
        "start": 1.0, "end": 2.0, "x": 120, "y": 40, "width": 200, "height": 40})
    assert response.status_code == 200, response.text
    output = _render(env, "demo", "text.mp4")
    before = _crop_yavg(output, 0.5, 120, 40, 200, 40)
    inside = _crop_yavg(output, 1.5, 120, 40, 200, 40)
    after = _crop_yavg(output, 2.5, 120, 40, 200, 40)
    assert before < 30, f"text visible before its interval: YAVG {before}"
    assert inside > (before + 10), f"text not brighter inside its interval: {inside} vs {before}"
    assert after < 30, f"text visible after its interval: YAVG {after}"
