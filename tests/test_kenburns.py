"""A1934: Ken Burns and 2.5D-on-stills tests (hermetic, no ffmpeg/network)."""

import hashlib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.compose as compose
from engine import config as engine_config
from presets.platforms import get_preset
from visual.kenburns import (
    KenBurnsModelError,
    clamp_rect,
    ken_burns,
    parallax_2_5d,
    still_clip,
)

# A2031-r2: keep one jobqueue.jobs module object for the whole session.
# test_render's _real_module("jobqueue.jobs") pops sys.modules and reloads a
# second copy, restoring sys.modules but leaving the jobqueue package
# attribute bound to the new copy. test_captions_timed then binds one copy
# at collection while tools_media's ``from jobqueue import jobs`` resolves
# the other, so its monkeypatch of submit is bypassed and the real
# uuid-returning submit runs. Reuse the already-loaded module on re-import.
import importlib.abc
import importlib.machinery

_loaded_jobs = sys.modules.get("jobqueue.jobs")
if _loaded_jobs is not None and isinstance(_loaded_jobs, type(sys)):
    class _ReuseJobsLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return _loaded_jobs

        def exec_module(self, module):
            pass

    class _ReuseJobsFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "jobqueue.jobs":
                return importlib.machinery.ModuleSpec(fullname, _ReuseJobsLoader(), is_package=False)
            return None

    sys.meta_path.insert(0, _ReuseJobsFinder())


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    """Config pointing at a tmp work dir so no machine paths leak in."""
    (tmp_path / "config.toml").write_text(
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n', encoding="utf-8"
    )
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *args, **kwargs: None)
    engine_config.reload()
    yield
    engine_config.reload()


def make_clip(asset_ref="a1", src_in=0.0, src_out=None, tl_out=None):
    return {
        "clip_id": "clip1",
        "asset_ref": asset_ref,
        "src_in": src_in,
        "src_out": src_out if src_out is not None else 5.0,
        "tl_in": 0.0,
        "tl_out": tl_out if tl_out is not None else 5.0,
    }


def make_project(clips, render_settings=None):
    return {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": dict(render_settings or {}),
    }


def make_assets(tmp_path, name="clip.mp4"):
    media = tmp_path / name
    media.write_bytes(b"fake video bytes")
    return {
        "a1": {
            "path": str(media),
            "sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
            "probe": {"duration": 10.0, "width": 1920, "height": 1080,
                      "audio_codec": None, "audio_channels": None},
        },
    }


def _probe_clip(duration=4.0, width=1920, height=1080):
    clip = still_clip("a1", duration)
    clip["probe"] = {"width": width, "height": height}
    return clip


def test_stage_registered():
    assert "kenburns" in [stage["name"] for stage in compose.STAGES]


def test_ken_burns_prescale_precedes_zoompan():
    clip = _probe_clip(4.0)
    flt = ken_burns(clip, {"x": 0, "y": 0, "w": 540, "h": 960},
                    {"x": 40, "y": 40, "w": 270, "h": 480}, "linear")
    assert flt.index("scale=") < flt.index("zoompan")
    assert "flags=lanczos" in flt
    assert "fps=30" in flt
    assert "s=1080x1920" in flt
    assert "d=120" in flt


def test_zoompan_uses_output_fps_and_duration():
    flt = ken_burns(_probe_clip(2.0), {"x": 0, "y": 0, "w": 960, "h": 540},
                    {"x": 10, "y": 10, "w": 480, "h": 270}, "linear",
                    output_size=(1920, 1080), fps=25)
    assert "fps=25" in flt
    assert "s=1920x1080" in flt
    assert "d=50" in flt


def test_rect_outside_image_is_clamped():
    assert clamp_rect({"x": -50, "y": -20, "w": 5000, "h": 5000}, 1000, 800) == {
        "x": 0, "y": 0, "w": 1000, "h": 800}
    clip = _probe_clip(2.0, width=1000, height=800)
    flt = ken_burns(clip, {"x": -50, "y": -20, "w": 5000, "h": 5000},
                    {"x": -10, "y": -10, "w": 9999, "h": 9999}, "linear")
    zoom = flt[flt.index("zoompan"):]
    # No negative literal coordinate may survive clamping in x=/y= expressions.
    assert "x='-" not in zoom and "y='-" not in zoom


def test_still_smaller_than_output_warns_and_upscales():
    clip = _probe_clip(2.0, width=640, height=360)
    with pytest.warns(UserWarning, match="upscale"):
        flt = ken_burns(clip, {"x": 0, "y": 0, "w": 320, "h": 180},
                        {"x": 10, "y": 10, "w": 160, "h": 90}, "linear",
                        output_size=(1080, 1920), fps=30)
    match = re.search(r"scale=(\d+):(\d+):flags=lanczos", flt)
    assert match is not None
    assert int(match.group(1)) >= 1080 and int(match.group(2)) >= 1920


def test_ease_invalid_and_in_out_differs():
    clip = _probe_clip(2.0)
    with pytest.raises(ValueError):
        ken_burns(clip, {"x": 0, "y": 0, "w": 960, "h": 540},
                  {"x": 10, "y": 10, "w": 480, "h": 270}, "bogus")
    start = {"x": 0, "y": 0, "w": 960, "h": 540}
    end = {"x": 10, "y": 10, "w": 480, "h": 270}
    assert ken_burns(clip, start, end, "in-out") != ken_burns(clip, start, end, "linear")
    assert ken_burns(clip, start, end, "in") != ken_burns(clip, start, end, "linear")
    assert ken_burns(clip, start, end, "out") != ken_burns(clip, start, end, "linear")


def test_still_clip_has_duration():
    clip = still_clip("a1", 4.0)
    assert clip["src_out"] == 4.0
    assert clip["tl_out"] == 4.0
    assert clip["still"] is True
    assert still_clip("a1", 4.0, tl_in=1.5)["tl_out"] == 5.5
    assert still_clip("a1", 4.0, ken_burns={"ease": "in"})["ken_burns"] == {"ease": "in"}
    assert "ken_burns" not in still_clip("a1", 4.0, ken_burns=None)


def test_parallax_2_5d_not_configured_raises(monkeypatch):
    monkeypatch.setattr(engine_config, "get_config", lambda: {})
    with pytest.raises(KenBurnsModelError, match=r"kenburns\.depth_model"):
        parallax_2_5d(_probe_clip())
    with pytest.raises(KenBurnsModelError, match="not configured"):
        parallax_2_5d(_probe_clip())
    layers = parallax_2_5d(
        _probe_clip(), depth_model=lambda clip: {"width": 1920, "height": 1080}, shift=12
    )
    assert "overlay=x=-12:y=0" in layers["background"]
    assert "overlay=x=12:y=0" in layers["foreground"]
    assert layers["shift"] == 12


def test_build_render_plan_emits_kenburns_before_concat(tmp_path, isolated_config):
    assets = make_assets(tmp_path)
    render_settings = {
        "_no_logo": True,
        "ken_burns": {
            "a1": {
                "start_rect": {"x": 0, "y": 0, "w": 960, "h": 540},
                "end_rect": {"x": 40, "y": 40, "w": 480, "h": 270},
                "ease": "linear",
            }
        },
    }
    project = make_project([make_clip()], render_settings)
    argv = compose.build_render_plan(
        project, get_preset("shorts"), assets, engine_config.encoder()
    )
    graph = argv[argv.index("-filter_complex") + 1]
    assert "zoompan" in graph
    assert graph.index("scale=") < graph.index("zoompan")
    assert "[v0]" in graph
