import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captions.burn import ass_colour, build_karaoke_ass, wrap_word_text


def _style(**overrides):
    style = {
        "font": "fonts/Anton-Regular.ttf",
        "uppercase": True,
        "fill": "#ffffff",
        "outline_width": 7,
        "outline_color": "#000000",
        "highlight": "#ffd400",
    }
    style.update(overrides)
    return style


def _words():
    return [
        {"text": "hello", "start": 0.0, "end": 0.45},
        {"text": "world", "start": 0.45, "end": 0.75},
    ]


def test_karaoke_k_timings_in_centiseconds():
    script = build_karaoke_ass(_style(caption_mode="karaoke"), _words())
    assert "{\\k45}HELLO" in script
    assert "{\\k30}WORLD" in script
    assert "\\kf" not in script


def test_word_pop_uses_kf():
    script = build_karaoke_ass(_style(caption_mode="word-pop"), _words())
    assert "{\\kf45}HELLO" in script
    assert "{\\kf30}WORLD" in script
    # No bare {\k tag (the \kf tag must not be mistaken for one).
    assert not re.search(r"\{\\k(?![a-zA-Z])", script)


def test_static_mode_has_no_karaoke_tags():
    script = build_karaoke_ass(_style(caption_mode="static"), _words())
    events = script.split("[Events]")[-1]
    assert "HELLO WORLD" in events
    assert "\\k" not in events


def test_active_word_uses_brand_highlight():
    assert ass_colour("#ffd400") == "&H0000D4FF"
    script = build_karaoke_ass(_style(fill="#ffffff", highlight="#ffd400"), _words())
    style_line = next(line for line in script.splitlines() if line.startswith("Style: Caption,"))
    fields = style_line.split(":")[1].split(",")
    assert fields[3] == "&H00FFFFFF"  # PrimaryColour
    assert fields[4] == "&H0000D4FF"  # SecondaryColour (active karaoke word)


def test_zero_duration_word_gets_60ms_minimum():
    script = build_karaoke_ass(_style(caption_mode="karaoke"),
                               [{"text": "uh", "start": 1.0, "end": 1.0}])
    dialogue = next(line for line in script.splitlines() if line.startswith("Dialogue:"))
    assert "{\\k6}UH" in dialogue
    assert "0:00:01.00" in dialogue
    assert "0:00:01.06" in dialogue


def test_safe_zone_margin_v():
    script = build_karaoke_ass(_style(), _words(), width=1080, height=1920)
    style_line = next(line for line in script.splitlines() if line.startswith("Style: Caption,"))
    fields = style_line.split(":")[1].split(",")
    # Format order: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour,
    # OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX,
    # ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment,
    # MarginL, MarginR, MarginV, Encoding.
    assert fields[0] == "Caption"
    assert fields[18] == "2"  # Alignment (bottom centre)
    assert fields[21] == "384"  # MarginV = round(1920 * 0.20)
    assert "PlayResY: 1920" in script
    assert "PlayResX: 1080" in script


def test_very_long_word_wraps():
    word = "a" * 40
    script = build_karaoke_ass(_style(caption_mode="karaoke"),
                               [{"text": word, "start": 0.0, "end": 1.0}])
    dialogue = next(line for line in script.splitlines() if line.startswith("Dialogue:"))
    text = dialogue.split(",,", 1)[-1]
    assert "\\N" in text
    segments = [re.sub(r"\{[^}]*\}", "", segment) for segment in text.split("\\N")]
    assert all(len(segment) <= 24 for segment in segments)
    assert "".join(segments).replace(" ", "") == word.upper()
    # wrap_word_text itself keeps every character, in order.
    chunks = wrap_word_text(word, 24)
    assert "".join(chunks) == word
    assert all(len(chunk) <= 24 for chunk in chunks)
