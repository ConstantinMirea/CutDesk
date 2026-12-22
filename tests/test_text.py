"""Focused tests for visual/text.py lower thirds, animated text and progress bars."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.compose
from visual.text import animated_text, build_ass_script, escape_ass_text, lower_third, progress_bar


def _fontsize(script: str, style: str) -> int:
    match = re.search(r"Style: {},[^\n]*?,(\d+),".format(re.escape(style)), script)
    assert match, script
    return int(match.group(1))


def _margin_v(script: str, style: str) -> int:
    match = re.search(r"Style: {},[^\n]*".format(re.escape(style)), script)
    assert match, script
    fields = match.group(0).split(",")
    return int(fields[-2])


def _dialogue_text(script: str) -> str:
    lines = [line for line in script.splitlines() if line.startswith("Dialogue: 0,")]
    assert lines
    return lines[-1].split(",,", 1)[-1]


def test_escape_ass_text_braces():
    assert escape_ass_text("hello {world}") == r"hello \{world\}"


def test_lower_third_ass_script_brand_and_animation():
    script = lower_third("Jane Doe", "Flipper Pro", 1.0, 3.0)
    assert "[Script Info]" in script
    assert "Style: LowerThird," in script
    assert "Dialogue: 0," in script
    assert r"\fad(300,300)" in script
    assert r"\move(" in script

    branded = lower_third(
        "Jane Doe", "Flipper Pro", 1.0, 3.0,
        style={"font": "fonts/Anton-Regular.ttf", "fill": "#ffffff", "outline_color": "#000000",
               "highlight": "#ffd400", "backdrop": {"color": "#000000", "opacity": 0.60}},
    )
    assert "PrimaryColour,&H00FFFFFF" not in branded  # colour sits in a field, not the format line
    style_line = [line for line in branded.splitlines() if line.startswith("Style: LowerThird,")][0]
    fields = style_line.split(",")
    assert fields[3] == "&H00FFFFFF"
    assert fields[5] == "&H00000000"


def test_lower_third_escapes_ass_control_characters():
    script = lower_third("Jane Doe", r"{\fs200}evil", 1.0, 3.0)
    assert r"\{\\fs200\}evil" in _dialogue_text(script)
    assert r"{\fs200}" not in script


def test_lower_third_shrinks_long_text():
    long_size = _fontsize(lower_third("Jane", "x" * 120, 1.0, 3.0), "LowerThird")
    short_size = _fontsize(lower_third("Jane", "short", 1.0, 3.0), "LowerThird")
    assert long_size < short_size
    assert long_size >= 18


def test_text_safe_zone():
    assert _margin_v(lower_third("Jane", "Title", 1.0, 3.0, height=1920), "LowerThird") == round(1920 * 0.20)
    fragment = progress_bar("#ffffff", 8, "bottom", frame_height=1920)
    y = int(re.search(r":y=(\d+):", fragment).group(1))
    h = int(re.search(r":h=(\d+):", fragment).group(1))
    assert y + h <= round(1920 * 0.80)


def test_animated_text_presets():
    pop = animated_text("Hello", preset="pop")
    assert r"\fscx0\fscy0" in pop
    assert r"\t(0,200," in pop
    slide = animated_text("Hello", preset="slide")
    assert r"\move(" in slide
    typewriter = animated_text("Hi", preset="typewriter")
    assert r"\k" in typewriter
    with pytest.raises(ValueError):
        animated_text("x", preset="bogus")


def test_progress_bar_drawbox():
    fragment = progress_bar("#ffd400", 8, "bottom", duration=20.0, frame_height=1920)
    assert "w=iw*t/20" in fragment
    assert "h=8" in fragment
    assert "color=#ffd400" in fragment
    assert "t=fill" in fragment
    with pytest.raises(ValueError):
        progress_bar("#ffffff", 8, "bogus")


def test_build_ass_script_and_stage_registered(tmp_path):
    script = build_ass_script([
        {"kind": "lower_third", "name": "Jane", "title": "Pro", "in": 1.0, "out": 3.0},
        {"kind": "animated_text", "text": "Hello", "preset": "pop"},
    ])
    assert script.count("Dialogue: 0,") == 2
    assert any(stage.get("name") == "text" for stage in engine.compose.STAGES)

    ctx = {
        "project": {
            "render_settings": {"text": [
                {"kind": "lower_third", "name": "Jane", "title": "Pro", "in": 1.0, "out": 3.0},
                {"kind": "progress_bar", "color": "#ffd400", "height": 8, "position": "bottom", "duration": 20.0},
            ]},
            "work_dir": str(tmp_path),
        },
        "preset": SimpleNamespace(width=1080, height=1920, fps=30),
    }
    engine.compose._stage_text(ctx)
    assert (tmp_path / "text" / "overlays.ass").is_file()
    assert ctx["text_filter"].startswith("ass=")
    assert any("drawbox=" in fragment for fragment in ctx["progress_filters"])

    graph_ctx = dict(ctx, video_inputs=[], assets={}, project={"render_settings": {}})
    graph = engine.compose._assemble_filtergraph(graph_ctx)
    assert "ass=" in graph
    assert "drawbox=" in graph
