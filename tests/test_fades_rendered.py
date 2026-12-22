"""A1968: COS-445 fades fix - real ffmpeg render measurements.

The acceptance tests here never assert on filter-graph text alone: each one
generates small lavfi inputs (testsrc + sine, 2-4 s, libx264/aac mp4) with
ffmpeg, renders through ``engine.compose.build_render_plan`` and measures
the real output with ffprobe/ffmpeg (duration, volumedetect, signalstats).
Skipped when ffmpeg is absent (never installs or downloads anything).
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


def _sine_source(tmp_path, name="tone.mp4", duration=3.0, size="320x180", rate=25, freq=440):
    """A small libx264/aac mp4: testsrc picture + sine tone audio."""
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}",
        "-t", f"{duration:g}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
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


def _project(clips, render_settings=None):
    return {
        "name": "demo", "preset": "shorts", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": dict(render_settings or {"_no_logo": True}),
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


def _window_mean_volume_db(path, start, end):
    """Mean volume in dB (volumedetect) of *path*'s audio over [start, end).

    A fully silent window makes volumedetect print ``-inf``; that is returned
    as float("-inf") so callers can compare it.
    """
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats",
         "-ss", f"{start:g}", "-to", f"{end:g}", "-i", str(path),
         "-vn", "-filter:a", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr[-800:]
    match = re.search(r"mean_volume:\s*(-?[\d.]+|-inf) dB", result.stderr)
    assert match is not None, result.stderr[-800:]
    value = match.group(1)
    return float("-inf") if value == "-inf" else float(value)


def _frame_luma_yavg(path, t):
    """YAVG (average luma) of the frame at time *t* via signalstats."""
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats",
         "-ss", f"{t:g}", "-i", str(path), "-frames:v", "1",
         "-vf", "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
         "-f", "null", "-"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-800:]
    match = re.search(r"YAVG=([\d.]+)", result.stdout + result.stderr)
    assert match is not None, (result.stdout[-400:], result.stderr[-400:])
    return float(match.group(1))


# --- audio fade measurement -------------------------------------------------


def test_fade_out_clip_keeps_its_length_and_silences_only_the_tail(tmp_path, isolated_config):
    """A 3 s clip with fade_out_s=1.5 renders ~3 s long; its last 0.35 s is
    far quieter than its middle (the fade-out is anchored at 1.5 s, not from
    the concatenated stream's end)."""
    src = _sine_source(tmp_path, "clip.mp4", duration=3.0)
    assets = {"a1": _asset(src, 3.0)}
    project = _project([_clip("c1", "a1", 0.0, 3.0, 0.0, fade_out_s=1.5)])
    output = _render(tmp_path, isolated_config, project, assets)

    assert abs(_duration_of(output) - 3.0) <= 0.2

    middle = _window_mean_volume_db(output, 0.2, 0.8)
    tail = _window_mean_volume_db(output, 2.6, 2.95)
    # The fade-out runs from 1.5 s to 3.0 s: the final 0.35 s is far quieter
    # than the untouched middle. Respecified acceptance: at least 10 dB below
    # the middle window - a tri-curve fade attenuates that window by about
    # 15.7 dB analytically, so 10 dB keeps a safe margin while still failing
    # any render where the fade is missing or anchored to the wrong clock.
    assert middle > -20.0, f"middle of the render is silent: {middle} dB"
    assert middle - tail >= 10.0, f"tail not attenuated: middle {middle}, tail {tail}"

    # fade_in_s=0.5: the first 0.1 s is far quieter than 0.7-1.2 s.
    src_in = _sine_source(tmp_path, "clipin.mp4", duration=3.0)
    assets_in = {"a1": _asset(src_in, 3.0)}
    project_in = _project([_clip("c1", "a1", 0.0, 3.0, 0.0, fade_in_s=0.5)])
    output_in = _render(tmp_path, isolated_config, project_in, assets_in, name="in.mp4")
    head = _window_mean_volume_db(output_in, 0.0, 0.1)
    body = _window_mean_volume_db(output_in, 0.7, 1.2)
    assert body - head >= 10.0, f"fade-in not applied: head {head}, body {body}"


# --- picture fade measurement ------------------------------------------------


def test_picture_fades_render_from_and_to_black(tmp_path, isolated_config):
    """A 3 s clip with fade_in_s=0.5 and fade_out_s=1.5 fades its picture:
    YAVG < 40 at 0.05 s, > 100 at 1.5 s, < 40 at 2.95 s."""
    src = _sine_source(tmp_path, "pic.mp4", duration=3.0)
    assets = {"a1": _asset(src, 3.0)}
    project = _project([_clip("c1", "a1", 0.0, 3.0, 0.0, fade_in_s=0.5, fade_out_s=1.5)])
    output = _render(tmp_path, isolated_config, project, assets)

    start_luma = _frame_luma_yavg(output, 0.05)
    middle_luma = _frame_luma_yavg(output, 1.5)
    end_luma = _frame_luma_yavg(output, 2.95)
    assert start_luma < 40, f"fade-in frame not near black: YAVG {start_luma}"
    assert middle_luma > 100, f"middle frame not bright: YAVG {middle_luma}"
    assert end_luma < 40, f"fade-out frame not near black: YAVG {end_luma}"


# --- acrossfade leg keeps the envelope ---------------------------------------


def test_crossfade_render_keeps_envelope_on_the_acrossfade_leg(tmp_path, isolated_config):
    """Two 2 s picture clips, a crossfade transition (0.5 s) where the left
    clip carries fade_out_s=0.5 and volume_keyframes: the rendered audio is
    finite, not silent before the keyframe plunge, and the crossed boundary does not drop
    the left clip's fade/keyframes - window 1.0-1.4 s (left leg alone)
    is measurably quieter than the same window of a run WITHOUT the envelopes."""
    left = _sine_source(tmp_path, "left.mp4", duration=2.0, freq=440)
    right = _sine_source(tmp_path, "right.mp4", duration=2.0, freq=880)
    assets = {"a1": _asset(left, 2.0), "a2": _asset(right, 2.0)}
    left_clip = _clip("c1", "a1", 0.0, 2.0, 0.0,
                      fade_out_s=0.5,
                      volume_keyframes=[(0.0, 0.0), (0.5, 0.0), (1.0, -60.0), (2.0, -60.0)])
    right_clip = _clip("c2", "a2", 0.0, 2.0, 1.5,
                       transition={"type": "crossfade", "duration": 0.5})
    project = _project([left_clip, right_clip])
    output = _render(tmp_path, isolated_config, project, assets)

    # The render is finite and audible: two 2 s clips with a 0.5 s overlap.
    total = _duration_of(output)
    assert total == pytest.approx(3.5, abs=0.2), f"unexpected length {total}"
    audible = _window_mean_volume_db(output, 0.2, 0.45)
    assert audible > -60.0, f"crossfade render is silent before the plunge: {audible} dB"

    # The same two clips WITHOUT the left clip's envelope: compare window
    # 1.0-1.4 s, where the LEFT leg is alone (the right clip has not started
    # and the fade has not started). The keyframe plunge completes before
    # the crossfade starts at 1.5 s, so the ~50-60 dB pre-normalisation gap
    # dwarfs any loudnorm gain shift; the 1.5-2.0 s window is dominated by
    # the right leg and is not observable through loudnorm.
    plain_project = _project([
        _clip("c1", "a1", 0.0, 2.0, 0.0),
        _clip("c2", "a2", 0.0, 2.0, 1.5,
              transition={"type": "crossfade", "duration": 0.5}),
    ])
    plain = _render(tmp_path, isolated_config, plain_project, assets, name="plain.mp4")
    with_env = _window_mean_volume_db(output, 1.0, 1.4)
    without_env = _window_mean_volume_db(plain, 1.0, 1.4)
    assert with_env < without_env - 10.0, (
        f"crossfade boundary dropped the fade/keyframes: "
        f"with {with_env} dB, without {without_env} dB"
    )
