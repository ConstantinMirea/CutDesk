"""A1999: crossfade timebase fix - real ffmpeg render measurements.

The xfade pair normalises both legs with ``settb=AVTB,fps=<preset.fps>``
before the xfade so mixed-rate inputs join on one timebase, and the paired
acrossfade is delayed to the left leg's ``tl_in`` so the audio ends where the
video xfade ends. Tests call the real ``build_render_plan`` and measure real
ffmpeg renders; skipped when ffmpeg is absent.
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


# --- fake-asset graph helpers (like tests/test_transition_offsets.py) ------


def _fake_asset(path, duration=10.0):
    path.write_bytes(b"fake video bytes")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": duration, "width": 1920, "height": 1080,
                  "fps": 30.0, "audio_codec": "aac", "audio_channels": 2},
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


def _graph_for(clips, assets):
    argv = compose.build_render_plan(
        {
            "name": "demo",
            "preset": "shorts",
            "version": 1,
            "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
            "overlays": [],
            "asset_refs": [],
            "schema_version": 1,
            "render_settings": {},
        },
        get_preset("shorts"),
        assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    return argv[argv.index("-filter_complex") + 1]


def test_crossfade_graph_normalises_both_xfade_inputs(tmp_path):
    """Both xfade legs are normalised with settb=AVTB,fps= before the xfade.

    The settb filter PRODUCES the [xflN]/[xfrN] labels the xfade consumes, so
    the assertion searches the full graph for a settb fragment feeding each
    xfade input label.
    """
    assets = {
        "a{}".format(i + 1): _fake_asset(tmp_path / "clip{}.mp4".format(i + 1))
        for i in range(3)
    }
    clips = [
        _plan_clip("c1", "a1", 0.0, 1.0, 0.0, 1.0),
        _plan_clip("c2", "a2", 0.0, 1.5, 1.5, 3.0),
        _plan_clip("c3", "a3", 0.0, 1.0, 3.0, 4.0,
                   transition={"type": "crossfade", "duration": 1.0}),
    ]
    graph = _graph_for(clips, assets)
    xfades = list(re.finditer(r"\[(xfl\d+)\]\[(xfr\d+)\]xfade=", graph))
    assert len(xfades) == 1
    left, right = xfades[0].group(1), xfades[0].group(2)
    assert re.search(rf"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[{left}\]", graph) is not None, graph
    assert re.search(rf"\[[^\]]+\]settb=AVTB,fps=[0-9.]+\[{right}\]", graph) is not None, graph
    assert f"[{left}][{right}]xfade=transition=" in graph


# --- real-ffmpeg helpers ----------------------------------------------------


def _lavfi(tmp_path, name, command):
    path = tmp_path / name
    result = subprocess.run(command + [str(path)], capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-800:]
    assert shutil.which("ffmpeg") is not None
    return path


def _sine_source(tmp_path, name, duration, freq=440):
    """A small libx264/aac mp4: testsrc picture + sine tone audio."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25",
        "-f", "lavfi", "-i", f"sine=frequency={freq}",
        "-t", f"{duration:g}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
    ])


def _make_still(tmp_path, name="still.png"):
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=green:s=300x200:d=0.1",
        "-frames:v", "1",
    ])


def _video_asset(path, duration):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": float(duration), "width": 320, "height": 180,
                  "fps": 25.0, "audio_codec": "aac", "audio_channels": 2},
    }


def _image_asset(path):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 0.04, "width": 300, "height": 200,
                  "audio_codec": None, "audio_channels": None},
    }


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


def _render(tmp_path, project, assets, name="out.mp4"):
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


def test_crossfade_after_concat_with_gap_renders_and_has_expected_length(tmp_path, isolated_config):
    """c1 (1.0 s) + 0.5 s gap + c2 (1.5 s) joined to c3 (1.0 s) by a 1.0 s
    crossfade renders 3.0 s: chain 3.0 s, xfade offset 2.0 s."""
    first = _sine_source(tmp_path, "c1.mp4", 1.0, freq=440)
    second = _sine_source(tmp_path, "c2.mp4", 1.5, freq=660)
    third = _sine_source(tmp_path, "c3.mp4", 1.0, freq=880)
    assets = {"a1": _video_asset(first, 1.0), "a2": _video_asset(second, 1.5),
              "a3": _video_asset(third, 1.0)}
    project = _project([
        _clip("c1", "a1", 0.0, 1.0, 0.0),
        _clip("c2", "a2", 0.0, 1.5, 1.5),
        _clip("c3", "a3", 0.0, 1.0, 3.0,
              transition={"type": "crossfade", "duration": 1.0}),
    ])
    output = _render(tmp_path, project, assets)
    assert _duration_of(output) == pytest.approx(3.0, abs=0.2)


def test_crossfade_from_still_to_clip_renders_and_has_expected_length(tmp_path, isolated_config):
    """A 1.5 s still joined to a 1.5 s clip by a 1.0 s crossfade renders
    2.0 s (1.5 + 1.5 - 1.0)."""
    still = _make_still(tmp_path)
    clip = _sine_source(tmp_path, "clip.mp4", 1.5, freq=440)
    assets = {"still": _image_asset(still), "a1": _video_asset(clip, 1.5)}
    project = _project([
        _clip("c1", "still", 0.0, 1.5, 0.0, still=True),
        _clip("c2", "a1", 0.0, 1.5, 1.5,
              transition={"type": "crossfade", "duration": 1.0}),
    ])
    output = _render(tmp_path, project, assets, name="still.mp4")
    assert _duration_of(output) == pytest.approx(2.0, abs=0.2)


def _color_source(tmp_path, name, duration, color, freq=None):
    """A colour picture clip; silent unless *freq* gives it a sine tone."""
    if freq is None:
        audio = ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    else:
        audio = ["-f", "lavfi", "-i", f"sine=frequency={freq}:channel_layout=stereo:sample_rate=48000"]
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"color=c={color}:size=320x180:rate=25",
        *audio,
        "-t", f"{duration:g}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "2", "-shortest",
    ])


def _stream_durations(path):
    result = subprocess.run(
        ["ffprobe", "-hide_banner", "-v", "error", "-show_entries",
         "stream=codec_type,duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    durations = {}
    for line in result.stdout.splitlines():
        kind, _sep, value = line.partition(",")
        if value:
            durations[kind] = float(value)
    return durations


def _scene_change_times(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path),
         "-vf", "select='gt(scene\\,0.3)'", "-showinfo", "-f", "null", "-"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-800:]
    return [float(value) for value in re.findall(r"pts_time:([0-9.]+)", result.stderr)]


def _first_sound_time(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path),
         "-af", "silencedetect=noise=-35dB:d=0.2", "-f", "null", "-"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-800:]
    match = re.search(r"silence_end: ([0-9.]+)", result.stderr)
    assert match is not None, result.stderr[-800:]
    return float(match.group(1))


def test_two_crossfades_then_cut_audio_video_sync(tmp_path, isolated_config):
    """Three clips joined by two 0.5 s crossfades, then a fourth plain-cut
    clip: the output is 6.0 - 1.0 = 5.0 s long, the fourth clip starts at
    output time 4.5 - 1.0 = 3.5 s, and picture and sound end together.
    The first three clips are silent, so silencedetect finds the fourth
    clip's tone onset; its yellow picture follows the blue third clip, so
    scene detection finds the cut."""
    first = _color_source(tmp_path, "c1.mp4", 1.5, "red")
    second = _color_source(tmp_path, "c2.mp4", 1.5, "green")
    third = _color_source(tmp_path, "c3.mp4", 1.5, "blue")
    fourth = _color_source(tmp_path, "c4.mp4", 1.5, "yellow", freq=880)
    assets = {"a1": _video_asset(first, 1.5), "a2": _video_asset(second, 1.5),
              "a3": _video_asset(third, 1.5), "a4": _video_asset(fourth, 1.5)}
    project = _project([
        _clip("c1", "a1", 0.0, 1.5, 0.0),
        _clip("c2", "a2", 0.0, 1.5, 1.5,
              transition={"type": "crossfade", "duration": 0.5}),
        _clip("c3", "a3", 0.0, 1.5, 3.0,
              transition={"type": "crossfade", "duration": 0.5}),
        _clip("c4", "a4", 0.0, 1.5, 4.5),
    ])
    output = _render(tmp_path, project, assets)
    durations = _stream_durations(output)
    assert "video" in durations and "audio" in durations, durations
    assert abs(durations["video"] - durations["audio"]) <= 0.1, durations
    assert durations["video"] == pytest.approx(5.0, abs=0.15), durations
    picture_start = _scene_change_times(output)[-1]
    assert picture_start == pytest.approx(3.5, abs=0.1), picture_start
    sound_start = _first_sound_time(output)
    assert sound_start == pytest.approx(3.5, abs=0.1), sound_start
    assert abs(sound_start - picture_start) <= 0.1, (sound_start, picture_start)


def test_no_transition_plan_filtergraph_unchanged(tmp_path):
    """Same four-clip layout with no transitions: no xfade/acrossfade, and
    every adelay equals the clip's own tl_in (boundaries == [])."""
    assets = {
        "a{}".format(i + 1): _fake_asset(tmp_path / "clip{}.mp4".format(i + 1))
        for i in range(4)
    }
    clips = [
        _plan_clip("c1", "a1", 0.0, 1.5, 0.0, 1.5),
        _plan_clip("c2", "a2", 0.0, 1.5, 1.5, 3.0),
        _plan_clip("c3", "a3", 0.0, 1.5, 3.0, 4.5),
        _plan_clip("c4", "a4", 0.0, 1.5, 4.5, 6.0),
    ]
    graph = _graph_for(clips, assets)
    assert "xfade=" not in graph
    assert "acrossfade" not in graph
    delays = [
        (int(left), int(right))
        for left, right in re.findall(r"adelay=(\d+)\|(\d+)", graph)
    ]
    assert delays == [(0, 0), (1500, 1500), (3000, 3000), (4500, 4500)], delays
