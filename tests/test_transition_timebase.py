"""A1999: crossfade timebase fix - real ffmpeg render measurements.

Each render test generates lavfi inputs (testsrc + sine, 320x180, 25 fps,
libx264/aac), renders through the real ``engine.compose.build_render_plan``
and measures the real output with ffprobe (falling back to parsing ffmpeg
stderr when ffprobe is absent). Skipped when ffmpeg is absent (never
installs or downloads anything).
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


def _sine_source(tmp_path, name, duration, size="320x180", rate=25, freq=440):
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
    """A still image made with lavfi (no audio): one testsrc frame as a png."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
        "-frames:v", "1", "-c:v", "png",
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


def _plan(tmp_path, isolated_config, project, assets, name="out.mp4"):
    return compose.build_render_plan(
        project, get_preset("shorts"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )


def _render(tmp_path, isolated_config, project, assets, name="out.mp4"):
    argv = _plan(tmp_path, isolated_config, project, assets, name)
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


def _gap_project(tmp_path):
    """Three lavfi clips with a 0.5 s gap and a 0.5 s crossfade on c3."""
    clips = [
        _clip("c1", "a1", 0.0, 1.0, 0.0),
        _clip("c2", "a2", 0.0, 1.0, 1.5),
        _clip("c3", "a3", 0.0, 1.0, 2.5,
              transition={"type": "crossfade", "duration": 0.5}),
    ]
    return _project(clips)


def _gap_assets(tmp_path):
    sources = {}
    for i in range(1, 4):
        sources["a{}".format(i)] = _sine_source(
            tmp_path, "clip{}.mp4".format(i), 1.5, freq=440 + 110 * i)
    return {ref: _asset(path, 1.5) for ref, path in sources.items()}


# --- acceptance tests --------------------------------------------------------


def test_crossfade_after_concat_with_gap_renders_and_has_expected_length(tmp_path, isolated_config):
    """c1 0.0-1.0, gap 1.0-1.5, c2 1.5-2.5, c3 2.5-3.5 with a 0.5 s crossfade:
    the xfade left side is the concat of c1, gap and c2 (2.5 s), offset 2.0,
    total length 3.0 s."""
    assets = _gap_assets(tmp_path)
    output = _render(tmp_path, isolated_config, _gap_project(tmp_path), assets)
    assert _duration_of(output) == pytest.approx(3.0, abs=0.2)


def test_crossfade_from_still_to_clip_renders_and_has_expected_length(tmp_path, isolated_config):
    """A still (1.5 s) then a clip (1.0 s) with a 0.5 s crossfade: total 2.0 s."""
    still = _still_source(tmp_path)
    clip_source = _sine_source(tmp_path, "clip.mp4", 1.5, freq=440)
    assets = {"a1": _asset(still, 1.5, with_audio=False), "a2": _asset(clip_source, 1.5)}
    project = _project([
        _clip("c1", "a1", 0.0, 1.5, 0.0),
        _clip("c2", "a2", 0.0, 1.0, 1.5,
              transition={"type": "crossfade", "duration": 0.5}),
    ])
    output = _render(tmp_path, isolated_config, project, assets)
    assert _duration_of(output) == pytest.approx(2.0, abs=0.2)


def test_crossfade_graph_normalises_both_xfade_inputs(tmp_path, isolated_config):
    """On the c1, gap, c2, c3 project the filtergraph carries a
    ``settb=AVTB,fps=`` fragment PRODUCING each side of the single
    ``xfade=`` fragment (the xfade input labels are the outputs of the
    settb filters, not their inputs)."""
    argv = _plan(tmp_path, isolated_config, _gap_project(tmp_path), _gap_assets(tmp_path))
    graph = argv[argv.index("-filter_complex") + 1]
    xfades = list(re.finditer(r"\[(xfl\d+)\]\[(xfr\d+)\]xfade=", graph))
    assert len(xfades) == 1
    left, right = xfades[0].group(1), xfades[0].group(2)
    assert re.search(rf"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[{left}\]", graph) is not None, graph
    assert re.search(rf"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[{right}\]", graph) is not None, graph
    assert f"[{left}][{right}]xfade=transition=" in graph
