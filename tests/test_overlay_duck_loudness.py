import array
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio.duck import DEFAULT_DUCK, build_duck_filter
from audio.loudness import (
    loudnorm_filter,
    loudness_targets,
    make_loudness_report,
    measure_loudness,
    write_loudness_report,
)
from visual.overlay import build_overlay_filter, overlay_geometry


def test_overlay_geometry_9x16():
    assert overlay_geometry(1080, 1920) == {"width": 300, "x": 752, "y": 240}


def test_overlay_filter_safe_zone():
    fragment = build_overlay_filter(1080, 1920, "logo.png", "top-right")
    assert "scale=300:-1" in fragment
    assert "overlay=x=752:y=240" in fragment


def test_overlay_opacity():
    assert "colorchannelmixer=aa=0.5" in build_overlay_filter(1080, 1920, "logo.png", opacity=0.5)
    assert "colorchannelmixer=aa=1" in build_overlay_filter(1080, 1920, "logo.png", opacity=1.0)


def test_duck_filter():
    fragment = build_duck_filter("[0:a]", "[1:a]", **DEFAULT_DUCK)
    assert fragment == (
        "[0:a]asplit[v1][vsc];[1:a][vsc]sidechaincompress="
        "threshold=0.0316228:ratio=8:attack=20:release=250[mduck];"
        "[v1][mduck]amix=inputs=2:normalize=0[ducked]"
    )
    assert "[1:a][vsc]sidechaincompress=" in fragment


def test_duck_threshold_linear_clamped():
    assert "threshold=0.0316228" in build_duck_filter("[0:a]", "[1:a]", threshold_db=-30)
    assert "threshold=1" in build_duck_filter("[0:a]", "[1:a]", threshold_db=0)
    assert "threshold=0.00098" in build_duck_filter("[0:a]", "[1:a]", threshold_db=-100)


def test_duck_voice_only():
    assert build_duck_filter("[0:a]", None) == "[0:a]anull[ducked]"
    assert build_duck_filter("[0:a]", "") == "[0:a]anull[ducked]"


def test_duck_mono_stereo_same():
    assert build_duck_filter("[0:a]", "[1:a]") == build_duck_filter("[0:a]", "[1:a]")
    assert "channel" not in build_duck_filter("[0:a]", "[1:a]")


def test_loudnorm_presets():
    assert loudness_targets("tiktok") == {"integrated_lufs": -14.0, "true_peak_dbtp": -1.0, "lra": 11.0}
    try:
        loudness_targets("bogus")
    except ValueError as exc:
        assert "unknown preset 'bogus'" in str(exc)
    else:
        raise AssertionError("loudness_targets('bogus') did not raise ValueError")


def test_loudnorm_custom_target():
    assert loudnorm_filter(integrated_lufs=-12).startswith("loudnorm=I=-12:")
    assert loudnorm_filter(integrated_lufs=-12) == "loudnorm=I=-12:TP=-1:LRA=11"


def test_loudnorm_two_pass():
    measured = {"input_i": -14.0, "input_tp": -1.0, "input_lra": 11.0, "input_thresh": -24.0, "target_offset": 0.0}
    assert loudnorm_filter(measured=measured) == (
        "loudnorm=I=-14:TP=-1:LRA=11:measured_I=-14:measured_TP=-1:"
        "measured_LRA=11:measured_thresh=-24:offset=0:linear=true"
    )


def test_loudnorm_measured_missing_key():
    measured = {"input_i": -14.0, "input_tp": -1.0, "input_lra": 11.0, "target_offset": 0.0}
    try:
        loudnorm_filter(measured=measured)
    except ValueError as exc:
        assert "input_thresh" in str(exc)
    else:
        raise AssertionError("loudnorm_filter did not raise ValueError for missing input_thresh")


def test_measure_missing_json():
    def fake(command, **kwargs):
        return type("Result", (), {"stderr": "no loudness json here", "returncode": 1})()

    try:
        measure_loudness("in.mp4", runner=fake)
    except ValueError as exc:
        assert "measurement JSON" in str(exc)
    else:
        raise AssertionError("measure_loudness did not raise ValueError without measurement JSON")


def test_loudness_report_input_output(tmp_path):
    inp = {"input_i": -14.0, "input_tp": -1.0, "input_lra": 11.0, "input_thresh": -24.0}
    out = {"input_i": -13.9, "input_tp": -1.1, "input_lra": 10.9, "input_thresh": -24.0}
    out_path = tmp_path / "r.json"
    write_loudness_report(make_loudness_report(inp, out, preset="reels"), out_path)
    loaded = json.loads(out_path.read_text())
    assert loaded["input"] == inp
    assert loaded["output"] == out
    assert loaded["targets"]["integrated_lufs"] == -14.0


def _rms(raw_path):
    samples = array.array("h")
    samples.fromfile(open(raw_path, "rb"), 96000)
    return (sum(x * x for x in samples) / len(samples)) ** 0.5


def test_lavfi_duck_music_drops(tmp_path):
    baseline = tmp_path / "base.raw"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=2:sample_rate=48000",
            "-filter_complex", "[0:a]lowpass=f=300[low]", "-map", "[low]",
            "-ac", "1", "-ar", "48000", "-f", "s16le", str(baseline),
        ],
        capture_output=True, check=True, timeout=60,
    )
    ducked = tmp_path / "duck.raw"
    # Voice is the out-of-band 1500 Hz tone and the music the in-band 220 Hz
    # tone, so the lowpass-ed [low] band of the ducked mix measures the
    # sidechain-compressed music (it must drop while the voice speaks).
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "sine=frequency=1500:duration=2:sample_rate=48000",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=2:sample_rate=48000",
            "-filter_complex", f"{build_duck_filter('[0:a]', '[1:a]')};[ducked]lowpass=f=300[low]",
            "-map", "[low]", "-ac", "1", "-ar", "48000", "-f", "s16le", str(ducked),
        ],
        capture_output=True, check=True, timeout=60,
    )
    base_rms = _rms(str(baseline))
    duck_rms = _rms(str(ducked))
    assert base_rms > 0
    assert duck_rms <= 0.7 * base_rms


def test_lavfi_silent_music(tmp_path):
    out = tmp_path / "out.raw"
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=2",
            "-f", "lavfi", "-i", "sine=frequency=1000:duration=2:sample_rate=48000",
            "-filter_complex", build_duck_filter("[0:a]", "[1:a]"),
            "-map", "[ducked]", "-ac", "1", "-ar", "48000", "-f", "s16le", str(out),
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert result.returncode == 0
    assert out.stat().st_size == 96000 * 2


def test_loudnorm_targets():
    assert "I=-14" in loudnorm_filter()
    assert "TP=-1" in loudnorm_filter()


def test_measure_and_report(tmp_path):
    class FakeRunner:
        def __init__(self):
            self.calls = []

        def __call__(self, command, **kwargs):
            self.calls.append((command, kwargs))
            return type("Result", (), {"stderr": b'{"input_i":"-14.0","input_tp":"-1.0","input_lra":"11.0","input_thresh":"-24.0"}'})()

    report = measure_loudness("input.mp4", runner=FakeRunner())
    assert report["input_i"] == -14.0
    assert report["input_tp"] == -1.0
    out_path = tmp_path / "loudness.json"
    write_loudness_report(report, out_path)
    assert json.loads(out_path.read_text())["input_tp"] == -1.0


def test_placeholder_logo():
    logo = Path(__file__).parent / "fixtures" / "placeholder-logo.png"
    assert logo.exists()
    assert logo.read_bytes().startswith(b"\x89PNG")


def test_duck_amount_maps_to_ratio_when_ratio_absent():
    assert "ratio=9" in build_duck_filter("[0:a]", "[1:a]", amount=9)
    assert "ratio=6" in build_duck_filter("[0:a]", "[1:a]", ratio=6, amount=9)


def test_duck_custom_speech_music_buses():
    fragment = build_duck_filter("[speech_0]", "[music_0]", threshold_db=-20, ratio=6,
                                 attack_ms=10, release_ms=100)
    assert fragment == (
        "[speech_0]asplit[v1][vsc];[music_0][vsc]sidechaincompress="
        "threshold=0.1:ratio=6:attack=10:release=100[mduck];"
        "[v1][mduck]amix=inputs=2:normalize=0[ducked]"
    )
    assert build_duck_filter("[speech_0]", "[music_0]") == build_duck_filter(
        "[speech_0]", "[music_0]", **DEFAULT_DUCK)
