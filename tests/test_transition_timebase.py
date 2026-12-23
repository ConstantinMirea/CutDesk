"""A1999: crossfade timebase - real ffmpeg render measurements.

The acceptance tests here never assert on filter-graph text alone for the
rendered lengths: each one generates small lavfi inputs (testsrc + sine,
320x180, 25 fps, libx264/aac mp4) with ffmpeg, renders through
``engine.compose.build_render_plan`` and measures the real output with
ffprobe/ffmpeg (duration). Skipped when ffmpeg is absent (never installs or
downloads anything).

The graph test checks that both inputs feeding the xfade carry
``settb=AVTB,fps=`` normalisation, which is what keeps a concat group or an
overlay on the left from failing ffmpeg with a timebase mismatch.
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


def _sine_source(tmp_path, name="clip.mp4", duration=2.0, size="320x180", rate=25, freq=440):
    """A small libx264/aac mp4: testsrc picture + sine tone audio."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}",
        "-t", f"{duration:g}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
    ])


def _still_source(tmp_path, name="still.png", size="320x180", rate=25):
    """A single png still made with lavfi (no audio)."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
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


def _clip(clip_id, asset_ref, src_in, src_out, tl_in, **extra):
    clip = {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in,
            "src_out": src_out, "tl_in": tl_in, "tl_out": tl_in + (src_out - src_in)}
    clip.update(extra)
    return clip


def _project(clips):
    return {
        "name": "demo", "preset": "shorts", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": {"_no_logo": True},
    }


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


def _gap_project():
    return _project([
        _clip("c1", "a1", 0.0, 1.0, 0.0),
        _clip("c2", "a2", 0.0, 1.0, 1.5),
        _clip("c3", "a3", 0.0, 1.0, 2.5,
              transition={"type": "crossfade", "duration": 0.5}),
    ])


def _gap_assets(tmp_path):
    assets = {}
    for i, freq in enumerate((440, 550, 660), start=1):
        src = _sine_source(tmp_path, f"clip{i}.mp4", duration=1.0, freq=freq)
        assets[f"a{i}"] = _asset(src, 1.0)
    return assets


# --- render acceptance tests -------------------------------------------------


def test_crossfade_after_concat_with_gap_renders_and_has_expected_length(tmp_path, isolated_config):
    """c1 (0.0-1.0), a 0.5 s gap, c2 (1.5-2.5), c3 (2.5-3.5) with a 0.5 s
    crossfade: the xfade left side is the concat of c1, gap and c2 (2.5 s),
    offset 2.0, total length 3.0 s."""
    assets = _gap_assets(tmp_path)
    output = _render(tmp_path, isolated_config, _gap_project(), assets)
    assert _duration_of(output) == pytest.approx(3.0, abs=0.2)


def test_crossfade_from_still_to_clip_renders_and_has_expected_length(tmp_path, isolated_config):
    """A still (0.0-1.5) then a lavfi clip (1.5-2.5) with a 0.5 s crossfade
    renders 2.0 s: the still loops on the preset frame rate and the xfade
    input normalisation keeps the still and the clip on one timebase."""
    still = _still_source(tmp_path, "still.png")
    clip_src = _sine_source(tmp_path, "clip.mp4", duration=1.0, freq=440)
    assets = {"a1": _asset(still, 1.5, with_audio=False), "a2": _asset(clip_src, 1.0)}
    project = _project([
        _clip("c1", "a1", 0.0, 1.5, 0.0),
        _clip("c2", "a2", 0.0, 1.0, 1.5,
              transition={"type": "crossfade", "duration": 0.5}),
    ])
    output = _render(tmp_path, isolated_config, project, assets)
    assert _duration_of(output) == pytest.approx(2.0, abs=0.2)


# --- graph acceptance test ---------------------------------------------------


def test_crossfade_graph_normalises_both_xfade_inputs(tmp_path, isolated_config):
    """On the c1, gap, c2, c3 project the -filter_complex graph contains a
    ``settb=AVTB,fps=`` fragment on the label feeding each side of the single
    ``xfade=`` fragment."""
    assets = _gap_assets(tmp_path)
    argv = compose.build_render_plan(
        _gap_project(), get_preset("shorts"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    graph = argv[argv.index("-filter_complex") + 1]
    xfades = re.findall(r"\[([^\]]+)\]\[([^\]]+)\]xfade=", graph)
    assert len(xfades) == 1
    left_label, right_label = xfades[0]
    assert re.search(r"settb=AVTB,fps=[0-9.]+\[" + re.escape(left_label) + r"\]", graph) is not None
    assert re.search(r"settb=AVTB,fps=[0-9.]+\[" + re.escape(right_label) + r"\]", graph) is not None
