import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captions.burn import ass_colour, build_karaoke_ass, wrap_word_text

WORDS = [
    {"text": "hello", "start": 0.0, "end": 0.45},
    {"text": "world", "start": 0.45, "end": 0.75},
]

STYLE = {
    "font": "fonts/Anton-Regular.ttf",
    "uppercase": True,
    "fill": "#ffffff",
    "outline_width": 7,
    "outline_color": "#000000",
    "highlight": "#ffd400",
    "backdrop": {"color": "#000000", "opacity": 0.60},
}


def style_for(mode):
    style = dict(STYLE)
    style["caption_mode"] = mode
    return style


def test_karaoke_k_timings_in_centiseconds():
    script = build_karaoke_ass(style_for("karaoke"), WORDS, width=1080, height=1920)
    assert "{\\k45}HELLO" in script
    assert "{\\k30}WORLD" in script
    assert "\\kf" not in script


def test_word_pop_uses_kf():
    script = build_karaoke_ass(style_for("word-pop"), WORDS, width=1080, height=1920)
    assert "{\\kf45}HELLO" in script
    assert "{\\kf30}WORLD" in script
    assert not re.search(r"\{\\k(?![a-zA-Z])", script)


def test_static_mode_has_no_karaoke_tags():
    script = build_karaoke_ass(style_for("static"), WORDS, width=1080, height=1920)
    events = script.split("[Events]", 1)[1]
    assert "HELLO WORLD" in events
    assert "\\k" not in events


def test_active_word_uses_brand_highlight():
    assert ass_colour("#ffd400") == "&H0000D4FF"
    script = build_karaoke_ass(style_for("karaoke"), WORDS, width=1080, height=1920)
    style_line = next(line for line in script.splitlines() if line.startswith("Style: Caption,"))
    # ASS Style lines are comma-separated; parse by the V4+ Styles Format.
    header = next(line for line in script.splitlines() if line.startswith("Format: Name,"))
    names = [name.strip() for name in header.split(":", 1)[1].split(",")]
    fields = style_line.split(",")
    values = dict(zip(names, [fields[0].split(":", 1)[1].strip()] + fields[1:]))
    assert values["SecondaryColour"] == "&H0000D4FF"
    assert values["PrimaryColour"] == "&H00FFFFFF"


def test_zero_duration_word_gets_60ms_minimum():
    words = [{"text": "uh", "start": 1.0, "end": 1.0}]
    script = build_karaoke_ass(style_for("karaoke"), words, width=1080, height=1920)
    dialogue = next(line for line in script.splitlines() if line.startswith("Dialogue:"))
    assert "{\\k6}UH" in dialogue
    assert "0:00:01.00" in dialogue
    assert "0:00:01.06" in dialogue


def test_safe_zone_margin_v():
    script = build_karaoke_ass(style_for("karaoke"), WORDS, width=1080, height=1920)
    style_line = next(line for line in script.splitlines() if line.startswith("Style: Caption,"))
    fields = style_line.split(",")
    # Parse by the V4+ Styles Format order.
    header = next(line for line in script.splitlines() if line.startswith("Format: Name,"))
    names = [name.strip() for name in header.split(":", 1)[1].split(",")]
    values = dict(zip(names, [fields[0].split(":", 1)[1].strip()] + fields[1:]))
    assert values["Alignment"] == "2"
    assert values["MarginV"] == "384"
    assert "PlayResY: 1920" in script


def test_very_long_word_wraps():
    word = "a" * 40
    words = [{"text": word, "start": 0.0, "end": 1.0}]
    script = build_karaoke_ass(style_for("karaoke"), words, width=1080, height=1920)
    dialogue = next(line for line in script.splitlines() if line.startswith("Dialogue:"))
    text = dialogue.rsplit(",,", 1)[1]
    assert "\\N" in text
    segments = [re.sub(r"\{[^}]*\}", "", segment) for segment in text.split("\\N")]
    assert all(len(segment) <= 24 for segment in segments)
    assert "".join(segments) == word.upper()


def test_wrap_word_text_splits_long_words():
    chunks = wrap_word_text("a" * 40, max_chars=24)
    assert chunks == ["a" * 24, "a" * 16]
    assert wrap_word_text("hello world", max_chars=24) == ["hello world"]
