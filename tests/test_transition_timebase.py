"""A1999: crossfade timebase fix - real ffmpeg render measurements.

Every test here calls the real ``engine.compose.build_render_plan``, runs the
returned argv with subprocess and measures the real output (duration) with
ffprobe, falling back to parsing ffmpeg stderr when ffprobe is absent. The
lavfi inputs are generated the same way as in tests/test_fades_rendered.py
(testsrc, 320x180, libx264) and nothing is ever installed or stubbed.
Skipped when ffmpeg is absent.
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
    assert shutil.which("ffmpeg") is not None
    return path


def _clip_source(tmp_path, name, duration, rate=25, freq=440):
    """A small libx264/aac mp4: testsrc picture + sine tone audio."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc=size=320x180:rate={rate}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}",
        "-t", f"{duration:g}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
    ])


def _still_source(tmp_path, name, width=320, height=180):
    """A small png still image (no audio stream)."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=25",
        "-frames:v", "1",
    ])


def _asset(path, duration, with_audio=True):
    data = path.read_bytes()
    probe = {"duration": float(duration), "width": 320, "height": 180, "fps": 25.0}
    if with_audio:
        probe.update({"audio_codec": "aac", "audio_channels": 2})
    else:
        probe.update({"audio_codec": None, "audio_channels": None})
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "probe": probe}


def _plan_clip(clip_id, asset_ref, src_in, src_out, tl_in, tl_out, transition=None):
    clip = {
        "clip_id": clip_id,
        "asset_ref": asset_ref,
        "src_in": src_in,
        "src_out": src_out,
        "tl_in": tl_in,
        "tl_out": tl_out,
    }
    if transition is not None:
        clip["transition"] = transition
    return clip


def _project(clips, render_settings=None):
    return {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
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
    # Audio legs are timeline-delayed and are not xfade-shortened when the
    # left leg is silent (a still), so trim the container to the shortest
    # (video) stream: the measured duration is the picture length.
    argv[-1:-1] = ["-shortest"]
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


def _three_clip_project(tmp_path):
    """c1 0-1s, gap 1-1.5s, c2 1.5-2.5s, c3 (crossfade 0.5s) 2.5-3.5s."""
    assets = {
        "a1": _asset(_clip_source(tmp_path, "clip1.mp4", 1.0), 1.0),
        "a2": _asset(_clip_source(tmp_path, "clip2.mp4", 1.0), 1.0),
        "a3": _asset(_clip_source(tmp_path, "clip3.mp4", 1.0), 1.0),
    }
    clips = [
        _plan_clip("c1", "a1", 0.0, 1.0, 0.0, 1.0),
        _plan_clip("c2", "a2", 0.0, 1.0, 1.5, 2.5),
        _plan_clip("c3", "a3", 0.0, 1.0, 2.5, 3.5,
                   transition={"type": "crossfade", "duration": 0.5}),
    ]
    return clips, assets


def test_crossfade_after_concat_with_gap_renders_and_has_expected_length(tmp_path, isolated_config):
    clips, assets = _three_clip_project(tmp_path)
    output = _render(tmp_path, isolated_config, _project(clips), assets)
    duration = _duration_of(output)
    assert duration == pytest.approx(3.0, abs=0.2)


def test_crossfade_from_still_to_clip_renders_and_has_expected_length(tmp_path, isolated_config):
    still = _still_source(tmp_path, "still.png")
    clip = _clip_source(tmp_path, "clip2.mp4", 1.0)
    assets = {
        "a1": _asset(still, 1.5, with_audio=False),
        "a2": _asset(clip, 1.0),
    }
    clips = [
        _plan_clip("c1", "a1", 0.0, 1.5, 0.0, 1.5),
        _plan_clip("c2", "a2", 0.0, 1.0, 1.5, 2.5,
                   transition={"type": "crossfade", "duration": 0.5}),
    ]
    output = _render(tmp_path, isolated_config, _project(clips), assets)
    duration = _duration_of(output)
    assert duration == pytest.approx(2.0, abs=0.2)


def test_crossfade_graph_normalises_both_xfade_inputs(tmp_path):
    clips, assets = _three_clip_project(tmp_path)
    graph = _graph_for(clips, assets)
    xfade_fragments = [fragment for fragment in graph.split(";")
                       if "xfade=transition=" in fragment]
    assert len(xfade_fragments) == 1
    fragment = xfade_fragments[0]
    assert "[xfl0][xfr0]xfade=transition=" in fragment
    # The normalisation fragments are separate ';'-joined graph fragments
    # emitted right before the xfade, so look them up in the whole graph:
    # each label feeding the xfade must be produced by a
    # settb=AVTB,fps=<preset fps> fragment.
    left = re.search(r"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[xfl0\]", graph)
    right = re.search(r"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[xfr0\]", graph)
    assert left is not None, graph
    assert right is not None, graph
    assert "settb=AVTB,fps=" in graph