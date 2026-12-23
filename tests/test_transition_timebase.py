"""A1999: crossfade timebase fix.

Every test calls the real ``build_render_plan``. The graph test asserts that
each xfade input pair is normalised with ``settb=AVTB,fps=<preset fps>`` on
both legs right before the xfade (the settb fragment PRODUCES each xfade
input label), and the two render tests run real ffmpeg on lavfi clips and
measure the output duration. Skipped when ffmpeg is absent.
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

import engine.compose as compose  # noqa: E402
from engine import config as engine_config  # noqa: E402
from presets.platforms import get_preset  # noqa: E402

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


# --- helpers -----------------------------------------------------------------


def _video_asset(path, duration=10.0):
    path.write_bytes(b"fake video bytes")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 10.0, "width": 1920, "height": 1080,
                  "fps": 30.0, "audio_codec": "aac", "audio_channels": 2},
    }


def _make_assets(tmp_path, count):
    return {
        "a{}".format(i + 1): _video_asset(tmp_path / "clip{}.mp4".format(i + 1))
        for i in range(count)
    }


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


def _project(clips):
    return {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {},
    }


def _graph_for(clips, assets):
    argv = compose.build_render_plan(
        _project(clips), get_preset("shorts"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    return argv[argv.index("-filter_complex") + 1]


def _lavfi(tmp_path, name, command):
    path = tmp_path / name
    result = subprocess.run(command + [str(path)], capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-800:]
    return path


def _sine_source(tmp_path, name, duration, size="320x180", rate=25, freq=440):
    """A small libx264/aac mp4: testsrc picture + sine tone audio."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", "testsrc=size={}:rate={}".format(size, rate),
        "-f", "lavfi", "-i", "sine=frequency={}".format(freq),
        "-t", "{}".format(duration),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
    ])


def _image_asset(path):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 0.04, "width": 300, "height": 200,
                  "audio_codec": None, "audio_channels": None},
    }


def _rendered_asset(path, duration, with_audio=True):
    probe = {"duration": float(duration), "width": 320, "height": 180, "fps": 25.0}
    if with_audio:
        probe.update({"audio_codec": "aac", "audio_channels": 2})
    else:
        probe.update({"audio_codec": None, "audio_channels": None})
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "probe": probe}


def _render_project(tmp_path, isolated_config, project, assets, name="out.mp4"):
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


def _rendered_clip(clip_id, asset_ref, src_in, src_out, tl_in, **extra):
    clip = {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in,
            "src_out": src_out, "tl_in": tl_in, "tl_out": tl_in + (src_out - src_in)}
    clip.update(extra)
    return clip


def _render_project_dict(clips):
    return {
        "name": "demo", "preset": "shorts", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": {"_no_logo": True},
    }


# --- graph: both xfade inputs normalised -------------------------------------


def test_crossfade_graph_normalises_both_xfade_inputs(tmp_path):
    assets = _make_assets(tmp_path, 3)
    clips = [
        _plan_clip("c1", "a1", 0.0, 1.0, 0.0, 1.0),
        _plan_clip("c2", "a2", 0.0, 1.0, 1.5, 2.5),
        _plan_clip("c3", "a3", 0.0, 1.0, 2.0, 3.0,
                   transition={"type": "crossfade", "duration": 0.5}),
    ]
    graph = _graph_for(clips, assets)
    xfades = list(re.finditer(r"\[(xfl\d+)\]\[(xfr\d+)\]xfade=", graph))
    assert len(xfades) == 1
    left, right = xfades[0].group(1), xfades[0].group(2)
    assert re.search(r"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[" + left + r"\]", graph) is not None, graph
    assert re.search(r"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[" + right + r"\]", graph) is not None, graph
    assert "[{}][{}]xfade=transition=".format(left, right) in graph


# --- real ffmpeg renders ------------------------------------------------------


def test_crossfade_after_concat_with_gap_renders_and_has_expected_length(tmp_path, isolated_config):
    first = _sine_source(tmp_path, "first.mp4", duration=1.0, rate=25, freq=440)
    second = _sine_source(tmp_path, "second.mp4", duration=1.0, rate=25, freq=880)
    assets = {"a1": _rendered_asset(first, 1.0), "a2": _rendered_asset(second, 1.0)}
    third = _sine_source(tmp_path, "third.mp4", duration=1.0, rate=25, freq=660)
    assets["a3"] = _rendered_asset(third, 1.0)
    project = _render_project_dict([
        _rendered_clip("c1", "a1", 0.0, 1.0, 0.0),
        _rendered_clip("c2", "a2", 0.0, 1.0, 1.5),
        _rendered_clip("c3", "a3", 0.0, 1.0, 2.0,
                       transition={"type": "crossfade", "duration": 0.5}),
    ])
    output = _render_project(tmp_path, isolated_config, project, assets)
    assert _duration_of(output) == pytest.approx(3.0, abs=0.2)


def test_crossfade_from_still_to_clip_renders_and_has_expected_length(tmp_path, isolated_config):
    still = _lavfi(tmp_path, "still.png", [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", "color=c=green:s=300x200:d=0.1",
        "-frames:v", "1",
    ])
    clip = _sine_source(tmp_path, "clip.mp4", duration=1.5, rate=25, freq=440)
    assets = {"still": _image_asset(still), "a1": _rendered_asset(clip, 1.5)}
    project = _render_project_dict([
        _rendered_clip("c1", "still", 0.0, 1.5, 0.0, still=True),
        _rendered_clip("c2", "a1", 0.0, 1.5, 1.0,
                       transition={"type": "crossfade", "duration": 0.5}),
    ])
    output = _render_project(tmp_path, isolated_config, project, assets, name="still.mp4")
    assert _duration_of(output) == pytest.approx(2.0, abs=0.2)
