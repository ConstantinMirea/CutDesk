import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio.duck import DEFAULT_DUCK, build_duck_filter
from audio.loudness import loudnorm_filter, measure_loudness, write_loudness_report
from visual.overlay import build_overlay_filter, overlay_geometry


def test_overlay_geometry_9x16():
    assert overlay_geometry(1080, 1920) == {"width": 300, "x": 752, "y": 240}


def test_overlay_filter_safe_zone():
    fragment = build_overlay_filter(1080, 1920, "logo.png", "top-right")
    assert "scale=w=300:-1" in fragment
    assert "overlay=x=752:y=240" in fragment


def test_overlay_opacity():
    assert "colorchannelmixer=aa=0.5" in build_overlay_filter(1080, 1920, "logo.png", opacity=0.5)
    assert "colorchannelmixer=aa=1" in build_overlay_filter(1080, 1920, "logo.png", opacity=1.0)


def test_duck_filter():
    fragment = build_duck_filter("[0:a]", "[1:a]", **DEFAULT_DUCK)
    assert "sidechaincompress=threshold=-30:ratio=8:attack=20:release=250" in fragment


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
