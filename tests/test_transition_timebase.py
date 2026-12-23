"""A1999: crossfade timebase fix - both xfade legs are normalised with
settb=AVTB,fps=<preset fps> before the xfade, and the acrossfade output is
placed on the timeline with adelay from the left clip's tl_in.

The acceptance tests call the real ``build_render_plan`` and real ffmpeg
(lavfi clips, isolated_config fixture); they skip when ffmpeg is absent.
"""

import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.compose as compose
from engine import config as engine_config
from presets.platforms import get_preset

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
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


# --- input / project helpers ------------------------------------------------


def _lavfi(tmp_path, name, command):
    path = tmp_path / name
    result = subprocess.run(command + [str(path)], capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-800:]
    return path


def _sine_source(tmp_path, name, duration=3.0, size="320x180", rate=25, freq=440):
    """A small libx264/aac mp4: testsrc picture + sine tone audio."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}",
        "-t", f"{duration:g}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
    ])


def _still_source(tmp_path, name="still.png", width=320, height=180):
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=25",
        "-frames:v", "1", "-c:v", "png",
    ])


def _asset(path, duration, with_audio=True, fps=25.0):
    data = path.read_bytes()
    probe = {"duration": float(duration), "width": 320, "height": 180, "fps": fps}
    if with_audio:
        probe.update({"audio_codec": "aac", "audio_channels": 2})
    else:
        probe.update({"audio_codec": None, "audio_channels": None})
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "probe": probe}


def _clip(clip_id, asset_ref, src_in, src_out, tl_in, **extra):
    clip = {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in,
            "src_out": src_out, "tl_in": tl_in, "tl_out": tl_in + (src_out - src_in)}
    clip.update(extra)
    return clip


def _project(clips, render_settings=None):
    return {
        "name": "demo", "preset": "shorts", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": dict(render_settings or {"_no_logo": True}),
    }


def _graph_for(clips, assets):
    argv = compose.build_render_plan(
        _project(clips), get_preset("shorts"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    return argv[argv.index("-filter_complex") + 1]


def _render(tmp_path, isolated_config, project, assets, name="out.mp4"):
    argv = compose.build_render_plan(
        project, get_preset("shorts"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    output = tmp_path / name
    argv[-1] = str(output)
    result = subprocess.run(argv, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-1200:]
    return output


def _duration_of(path):
    if shutil.which("ffprobe") is not None:
        result = subprocess.run(
            ["ffprobe", "-hide_banner", "-v", "error", "-show_entries",
             "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
        return float(result.stdout.strip())
    result = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)],
                            capture_output=True, text=True, timeout=60)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", result.stderr)
    assert match is not None
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


# --- graph normalisation -----------------------------------------------------


def test_crossfade_graph_normalises_both_xfade_inputs(tmp_path):
    """Each settb=AVTB,fps= fragment PRODUCES an xfade input label; the
    single xfade consumes both normalised labels."""
    src1 = _sine_source(tmp_path, "c1.mp4", duration=1.0, freq=440)
    src2 = _sine_source(tmp_path, "c2.mp4", duration=2.0, freq=880)
    src3 = _sine_source(tmp_path, "c3.mp4", duration=1.0, freq=660)
    assets = {"a1": _asset(src1, 1.0), "a2": _asset(src2, 2.0), "a3": _asset(src3, 1.0)}
    clips = [
        _clip("c1", "a1", 0.0, 1.0, 0.0),
        _clip("c2", "a2", 0.0, 2.0, 1.5),
        _clip("c3", "a3", 0.0, 1.0, 2.0, transition={"type": "crossfade", "duration": 1.5}),
    ]
    graph = _graph_for(clips, assets)
    xfades = list(re.finditer(r"\[(xfl\d+)\]\[(xfr\d+)\]xfade=", graph))
    assert len(xfades) == 1
    left, right = xfades[0].group(1), xfades[0].group(2)
    assert re.search(rf"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[{left}\]", graph) is not None, graph
    assert re.search(rf"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[{right}\]", graph) is not None, graph
    assert f"[{left}][{right}]xfade=transition=" in graph


# --- real-ffmpeg renders ------------------------------------------------------


def test_crossfade_after_concat_with_gap_renders_and_has_expected_length(tmp_path, isolated_config):
    """c1 (1 s @ 0), a 0.5 s gap, c2 (2 s @ 1.5), c3 (1 s @ 2.0, crossfade
    1.5 s): the xfade offset is 2.0 s over a 2.5 s group, so the render is
    3.0 s long - the audio acrossfade must be placed on the timeline too."""
    src1 = _sine_source(tmp_path, "c1.mp4", duration=1.0, freq=440)
    src2 = _sine_source(tmp_path, "c2.mp4", duration=2.0, freq=880)
    src3 = _sine_source(tmp_path, "c3.mp4", duration=1.0, freq=660)
    assets = {"a1": _asset(src1, 1.0), "a2": _asset(src2, 2.0), "a3": _asset(src3, 1.0)}
    clips = [
        _clip("c1", "a1", 0.0, 1.0, 0.0),
        _clip("c2", "a2", 0.0, 2.0, 1.5),
        _clip("c3", "a3", 0.0, 1.0, 2.0, transition={"type": "crossfade", "duration": 1.5}),
    ]
    output = _render(tmp_path, isolated_config, _project(clips), assets)
    assert _duration_of(output) == pytest.approx(3.0, abs=0.2)


def test_crossfade_from_still_to_clip_renders_and_has_expected_length(tmp_path, isolated_config):
    """A 1.5 s still (no audio) crossfading 1.0 s into a 1.5 s clip at
    tl_in 0.5: the render is 2.0 s long."""
    still = _still_source(tmp_path)
    clip_src = _sine_source(tmp_path, "clip.mp4", duration=1.5, freq=440)
    assets = {"a1": _asset(still, 1.5, with_audio=False), "a2": _asset(clip_src, 1.5)}
    clips = [
        _clip("c1", "a1", 0.0, 1.5, 0.0, still=True),
        _clip("c2", "a2", 0.0, 1.5, 0.5, transition={"type": "crossfade", "duration": 1.0}),
    ]
    output = _render(tmp_path, isolated_config, _project(clips), assets)
    assert _duration_of(output) == pytest.approx(2.0, abs=0.2)
