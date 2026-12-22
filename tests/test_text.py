"""A1943: lower thirds, animated text and progress bars."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.compose
from visual.text import (
    animated_text,
    build_ass_script,
    escape_ass_text,
    lower_third,
    progress_bar,
)

STYLE = {
    "font": "fonts/Anton-Regular.ttf",
    "fill": "#ffffff",
    "outline_color": "#000000",
    "highlight": "#ffd400",
    "backdrop": {"color": "#000000", "opacity": 0.60},
}


def _dialogue_text(script):
    line = next(line for line in script.splitlines() if line.startswith("Dialogue:"))
    return line.split(",", 9)[9]


def _fontsize(script):
    return int(re.search(r"^Style: [^,]+,[^,]+,(\d+)", script, re.M).group(1))


def _margin_v(script):
    line = next(line for line in script.splitlines() if line.startswith("Style:"))
    return int(line.split(",")[21])


def test_escape_ass_text_braces():
    assert escape_ass_text("hello {world}") == r"hello \{world\}"


def test_lower_third_ass_script_brand_and_animation():
    script = lower_third("Jane Doe", "Presenter", 0.0, 3.0, style=dict(STYLE))
    assert "[Script Info]" in script
    assert "Style: LowerThird," in script
    assert "Dialogue: 0,0:00:00.00,0:00:03.00,LowerThird," in script
    assert r"\fad(300,300)" in script
    assert r"\move(" in script
    assert "&H00FFFFFF" in script
    assert "&H00000000" in script
    assert "Anton-Regular" in script


def test_lower_third_escapes_ass_control_characters():
    script = lower_third("Jane Doe", r"{\fs200}evil", 0.0, 3.0, style=dict(STYLE))
    assert r"\{\\fs200\}evil" in _dialogue_text(script)
    assert r"{\fs200}" not in _dialogue_text(script)


def test_lower_third_shrinks_long_text():
    short = lower_third("Jane Doe", "short", 0.0, 3.0, style=dict(STYLE))
    long = lower_third("Jane Doe", "x" * 120, 0.0, 3.0, style=dict(STYLE))
    assert _fontsize(long) < _fontsize(short)
    assert _fontsize(long) >= 18


def test_animated_text_presets():
    assert r"\fscx0\fscy0" in animated_text("Hello", preset="pop")
    assert r"\t(0,200," in animated_text("Hello", preset="pop")
    assert r"\move(" in animated_text("Hello", preset="slide")
    assert r"\k" in animated_text("Hello", preset="typewriter")
    with pytest.raises(ValueError):
        animated_text("Hello", preset="bogus")


def test_progress_bar_drawbox():
    bar = progress_bar("#ffd400", 8, "bottom", duration=20.0, frame_height=1920)
    assert "w=iw*t/20" in bar
    assert "h=8" in bar
    assert "color=#ffd400" in bar
    assert "t=fill" in bar
    assert bar.startswith("drawbox=x=0:y=")
    with pytest.raises(ValueError):
        progress_bar("#ffd400", 8, "bogus")


def test_text_safe_zone():
    assert _margin_v(lower_third("Jane Doe", "Presenter", 0.0, 3.0, style=dict(STYLE))) == round(1920 * 0.20)
    assert _margin_v(animated_text("Hello")) == round(1920 * 0.20)
    bar = progress_bar("#ffffff", 8, "bottom", frame_height=1920)
    y = int(re.search(r":y=(\d+):", bar).group(1))
    h = int(re.search(r":h=(\d+):", bar).group(1))
    assert y + h <= round(1920 * 0.80)


def test_build_ass_script_and_stage_registered(tmp_path):
    script = build_ass_script([
        {"kind": "lower_third", "name": "Jane Doe", "title": "Presenter", "in": 0.0, "out": 3.0},
        {"kind": "animated_text", "text": "Hello", "preset": "pop"},
    ])
    assert script.count("Dialogue: 0,") == 2
    assert any(stage.get("name") == "text" for stage in engine.compose.STAGES)

    ctx = {
        "project": {
            "render_settings": {"text": [
                {"kind": "lower_third", "name": "Jane Doe", "title": "Presenter", "in": 0.0, "out": 3.0},
                {"kind": "progress_bar", "color": "#ffd400", "height": 8, "position": "bottom", "duration": 10.0},
            ]},
            "work_dir": str(tmp_path),
        },
        "preset": SimpleNamespace(width=1080, height=1920, fps=30),
    }
    engine.compose._stage_text(ctx)
    assert (tmp_path / "text" / "overlays.ass").is_file()
    assert ctx["text_filter"].startswith("ass=")
    assert any("drawbox=" in fragment for fragment in ctx["progress_filters"])

    ctx["assets"] = {}
    graph = engine.compose._assemble_filtergraph(ctx)
    assert "ass=" in graph
    assert "drawbox=" in graph
