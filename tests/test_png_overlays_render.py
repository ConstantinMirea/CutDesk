"""C550: timed PNG overlays alpha-composited from project overlays on render."""

import binascii
import hashlib
import importlib
import json
import struct
import zlib
import shutil
import subprocess
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_real(module) -> bool:
    import unittest.mock
    return not isinstance(module, unittest.mock.MagicMock)


def _load_from_file(name):
    import importlib.util
    import types
    path = ROOT / (name.replace(".", "/") + ".py")
    if not path.is_file():
        init = ROOT / name.replace(".", "/") / "__init__.py"
        if not init.is_file():
            module = types.ModuleType(name)
            module.__path__ = [str(ROOT / name.replace(".", "/"))]
            sys.modules[name] = module
            return module
        path = init
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    parent = name.rpartition(".")[0]
    if parent:
        existing = sys.modules.get(parent)
        if existing is None or not isinstance(getattr(existing, "__path__", None), list):
            sys.modules[parent] = _load_from_file(parent)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def _real_module(name):
    previous = sys.modules.get(name)
    sys.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
        if not _is_real(module):
            module = _load_from_file(name)
    finally:
        if previous is not None:
            sys.modules[name] = previous
    return module


_PRE_IMPORT_MODULES = dict(sys.modules)
compose = _real_module("engine.compose")
_presets_platforms = _real_module("presets.platforms")
get_preset = _presets_platforms.get_preset
render_mod = _real_module("engine.render")
assets_mod = _real_module("project.assets")
model_mod = _real_module("project.model")
sys.modules.clear()
sys.modules.update(_PRE_IMPORT_MODULES)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _asset_entry(path, probe):
    return {"path": str(path), "sha256": _sha256(path), "probe": dict(probe)}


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
    """An RGBA PNG filled with one colour at a constant alpha.

    Written directly with the stdlib (zlib/struct): the ffmpeg build on the
    test host has no lut/lutalpha filter, so baking alpha through ffmpeg
    fails there.
    """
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


def _make_project(tmp_path, clip_path, assets, overlays=None, include_overlays=True):
    project = {
        "name": "overlay-demo", "preset": "reels", "version": 1,
        "work_dir": str(tmp_path),
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [{
            "clip_id": "c1", "asset_ref": _sha256(clip_path),
            "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0}]}],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {"_no_logo": True},
    }
    if include_overlays:
        project["overlays"] = list(overlays or [])
    return project


def _assets_for(tmp_path, clip_path, *pngs):
    assets = {_sha256(clip_path): _asset_entry(
        clip_path, {"duration": 3.0, "width": 1080, "height": 1920,
                    "audio_codec": "aac", "audio_channels": 2})}
    for png in pngs:
        assets[_sha256(png)] = _asset_entry(png, {"width": 300, "height": 200})
    return assets


def _plan(project, assets):
    return compose.build_render_plan(project, get_preset("reels"), assets,
                                     config={"prefer": "libx264"})


def _graph_of(argv):
    return argv[argv.index("-filter_complex") + 1]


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
    r, g, b = pixel
    return r > 180 and g < 90 and b < 90


@pytest.fixture(autouse=True)
def _no_ffmpeg_skip():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")


def test_timed_png_overlay_is_composited_only_in_its_window(tmp_path):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "red.png", "0xff0000", 255)
    assets = _assets_for(tmp_path, clip, png)
    project = _make_project(tmp_path, clip, assets, [{
        "overlay_id": "ov1", "asset_ref": _sha256(png), "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300},
    }])
    argv = _plan(project, assets)
    graph = _graph_of(argv)
    assert "overlay=x=100:y=200:enable='between(t,1,2)':eof_action=repeat" in graph
    assert argv.count("-i") == 2
    output = tmp_path / "out.mp4"
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    def is_red(frame_path):
        return _is_red(_sample_pixel(frame_path, 250, 300))
    frame_before = _extract_frame(output, 0.5, tmp_path / "before.raw")
    frame_mid = _extract_frame(output, 1.5, tmp_path / "mid.raw")
    frame_after = _extract_frame(output, 2.5, tmp_path / "after.raw")
    assert is_red(frame_mid) and not is_red(frame_before) and not is_red(frame_after)


def test_png_overlay_alpha_is_respected(tmp_path):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "half_red.png", "0xff0000", 128)
    assets = _assets_for(tmp_path, clip, png)
    project = _make_project(tmp_path, clip, assets, [{
        "overlay_id": "ov-alpha", "asset_ref": _sha256(png), "in": 0.0, "out": 3.0,
        "transform": {"x": 100, "y": 200},
    }])
    argv = _plan(project, assets)
    output = tmp_path / "out_alpha.mp4"
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    frame = _extract_frame(output, 1.5, tmp_path / "alpha.raw")
    pixel = _sample_pixel(frame, 200, 300)
    # Half-transparent red over a dark backdrop: reddened, but not full red.
    assert pixel[0] > 100 and pixel[0] < 220
    assert pixel[1] < 90 and pixel[2] < 90


def test_no_overlays_keeps_graph_unchanged(tmp_path):
    clip = _make_dark_clip(tmp_path)
    assets = _assets_for(tmp_path, clip)
    empty = _plan(_make_project(tmp_path, clip, assets, overlays=[]), assets)
    absent = _plan(_make_project(tmp_path, clip, assets, include_overlays=False), assets)
    assert _graph_of(empty) == _graph_of(absent)
    assert empty.count("-i") == absent.count("-i")


def test_missing_overlay_asset_names_overlay_id_and_asset_ref(tmp_path):
    clip = _make_dark_clip(tmp_path)
    assets = _assets_for(tmp_path, clip)
    project = _make_project(tmp_path, clip, assets, [{
        "overlay_id": "ov-missing", "asset_ref": "missing-overlay-asset.png",
        "in": 0.0, "out": 1.0, "transform": {},
    }])
    with pytest.raises(ValueError) as excinfo:
        _plan(project, assets)
    assert "ov-missing" in str(excinfo.value)
    assert "missing-overlay-asset.png" in str(excinfo.value)


def test_imported_overlay_resolves_through_registry_after_reopen(tmp_path):
    clip = _make_dark_clip(tmp_path)
    png = _make_png(tmp_path, "imported-red.png", "0xff0000", 255)
    imported = assets_mod.register_asset(png, work_dir=tmp_path)
    asset_id = imported["asset_id"]
    assert asset_id == _sha256(png)
    assets_mod.register_asset(clip, work_dir=tmp_path)
    # Registering the PNG must have written the real registry index.
    registry = json.loads((tmp_path / "assets" / "index.json").read_text(encoding="utf-8"))
    assert assets_mod.resolve_asset_path(asset_id, tmp_path) == str(png)
    assert asset_id in registry
    project = model_mod.new_project("imported-overlay", "reels")
    project["work_dir"] = str(tmp_path)
    model_mod.add_track(project, "v0", "video")
    model_mod.add_clip(project, "v0", {
        "clip_id": "c1", "asset_ref": _sha256(clip),
        "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0})
    model_mod.add_overlay(project, {
        "overlay_id": "ov1-hook", "asset_ref": asset_id,
        "in": 1.0, "out": 2.0,
        "transform": {"x": 100, "y": 200, "width": 300}})
    assert asset_id in project["asset_refs"]
    # Save and reopen: canonical JSON round-trip, then migrate, as store does.
    reopened = json.loads(model_mod.canonical_json(project))
    model_mod.migrate_project(reopened)
    assert reopened["overlays"][0]["asset_ref"] == asset_id
    assert asset_id in reopened["asset_refs"]
    # Render with the registered mapping (no explicit project assets).
    render_assets = render_mod._resolve_render_assets(reopened)
    assert asset_id in render_assets and str(Path(render_assets[asset_id]["path"])) == str(png)
    argv = _plan(reopened, render_assets)
    graph = _graph_of(argv)
    assert "overlay=x=100:y=200:enable='between(t,1,2)':eof_action=repeat" in graph
    assert argv.count("-i") == 2
    output = tmp_path / "out_imported.mp4"
    argv = [arg if arg != "output" else str(output) for arg in argv]
    _run_ffmpeg(argv[1:])
    frame = _extract_frame(output, 1.5, tmp_path / "imported.raw")
    assert _is_red(_sample_pixel(frame, 250, 300))


def test_imported_overlay_missing_id_names_overlay_and_ref(tmp_path):
    clip = _make_dark_clip(tmp_path)
    assets_mod.register_asset(clip, work_dir=tmp_path)
    project = model_mod.new_project("missing-overlay", "reels")
    project["work_dir"] = str(tmp_path)
    model_mod.add_track(project, "v0", "video")
    model_mod.add_clip(project, "v0", {
        "clip_id": "c1", "asset_ref": _sha256(clip),
        "src_in": 0.0, "src_out": 3.0, "tl_in": 0.0, "tl_out": 3.0})
    missing_ref = "0" * 64
    model_mod.add_overlay(project, {
        "overlay_id": "ov1-hook", "asset_ref": missing_ref,
        "in": 0.0, "out": 1.0, "transform": {}})
    with pytest.raises(ValueError) as excinfo:
        render_mod._require_registered_refs(
            project, render_mod._resolve_render_assets(project))
    assert "ov1-hook" in str(excinfo.value) and missing_ref in str(excinfo.value)
    with pytest.raises(ValueError) as plan_excinfo:
        _plan(project, render_mod._resolve_render_assets(project))
    assert "ov1-hook" in str(plan_excinfo.value) and missing_ref in str(plan_excinfo.value)


def test_non_image_overlay_is_ignored(tmp_path):
    clip = _make_dark_clip(tmp_path)
    assets = _assets_for(tmp_path, clip)
    project = _make_project(tmp_path, clip, assets, [{
        "overlay_id": "ov-video", "asset_ref": "movie.mp4",
        "in": 0.0, "out": 1.0, "transform": {},
    }])
    argv = _plan(project, assets)
    baseline = _plan(_make_project(tmp_path, clip, assets, overlays=[]), assets)
    assert argv.count("-i") == baseline.count("-i")
    assert _graph_of(argv) == _graph_of(baseline)
    assert "movie.mp4" not in argv
