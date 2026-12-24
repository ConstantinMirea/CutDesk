import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captions.burn import ass_colour, build_karaoke_ass


WORDS = [
    {"text": "hello", "start": 0.0, "end": 0.45},
    {"text": "world", "start": 0.45, "end": 0.75},
]

STYLE = {
    "font": "fonts/Anton-Regular.ttf",
    "uppercase": True,
    "fill": "#ffffff",
    "highlight": "#ffd400",
    "outline_width": 7,
    "outline_color": "#000000",
}


def _style_line(script):
    return next(line for line in script.splitlines() if line.startswith("Style: Caption,"))


def _dialogue_texts(script):
    texts = []
    for line in script.splitlines():
        if line.startswith("Dialogue:"):
            parts = line.split(",", 9)
            assert len(parts) == 10, line
            texts.append(parts[9])
    return texts


def test_karaoke_k_timings_in_centiseconds():
    script = build_karaoke_ass({**STYLE, "caption_mode": "karaoke"}, WORDS, width=1080, height=1920)
    assert "{\\k45}HELLO" in script
    assert "{\\k30}WORLD" in script
    assert "\\kf" not in script


def test_word_pop_uses_kf():
    import re

    script = build_karaoke_ass({**STYLE, "caption_mode": "word-pop"}, WORDS, width=1080, height=1920)
    assert "{\\kf45}HELLO" in script
    assert "{\\kf30}WORLD" in script
    assert re.search(r"\{\\k[^f]", script) is None
    assert "{\\k45}" not in script
    assert "{\\k30}" not in script


def test_static_mode_has_no_karaoke_tags():
    script = build_karaoke_ass({**STYLE, "caption_mode": "static"}, WORDS, width=1080, height=1920)
    events = script.split("[Events]", 1)[1]
    assert "HELLO WORLD" in events
    assert "\\k" not in events


def test_active_word_uses_brand_highlight():
    assert ass_colour("#ffd400") == "&H0000D4FF"
    script = build_karaoke_ass(STYLE, WORDS, width=1080, height=1920)
    fields = _style_line(script).split(",")
    assert fields[0] == "Style: Caption"
    assert fields[3] == "&H00FFFFFF"
    assert fields[4] == "&H0000D4FF"


def test_zero_duration_word_gets_60ms_minimum():
    script = build_karaoke_ass({**STYLE, "caption_mode": "karaoke"}, [{"text": "uh", "start": 1.0, "end": 1.0}], width=1080, height=1920)
    dialogues = [line for line in script.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 1
    assert "{\\k6}UH" in dialogues[0]
    assert dialogues[0].startswith("Dialogue: 0,0:00:01.00,0:00:01.06,")


def test_safe_zone_margin_v():
    script = build_karaoke_ass(STYLE, WORDS, width=1080, height=1920)
    fields = _style_line(script).split(",")
    assert fields[0] == "Style: Caption"
    assert fields[18] == "2"
    assert fields[21] == "384"
    assert "PlayResY: 1920" in script
    assert "PlayResX: 1080" in script


def test_very_long_word_wraps():
    word = "a" * 40
    script = build_karaoke_ass({**STYLE, "caption_mode": "karaoke"}, [{"text": word, "start": 0.0, "end": 0.5}], width=1080, height=1920)
    texts = _dialogue_texts(script)
    assert len(texts) == 1
    text = texts[0]
    assert "\\N" in text
    import re

    segments = re.sub(r"\{[^}]*\}", "", text).split("\\N")
    assert all(len(segment) <= 24 for segment in segments)
    assert "".join(segments).replace(" ", "") == "A" * 40


def test_karaoke_two_adjacent_clips_produce_two_dialogues():
    words = [
        {"text": "hello", "start": 0.0, "end": 0.45, "src_clip_id": "c1"},
        {"text": "world", "start": 0.45, "end": 0.75, "src_clip_id": "c1"},
        {"text": "again", "start": 0.75, "end": 1.1, "src_clip_id": "c2"},
        {"text": "now", "start": 1.1, "end": 1.4, "src_clip_id": "c2"},
    ]
    dialogues = [line for line in build_karaoke_ass(STYLE, words, width=1080, height=1920).splitlines()
                 if line.startswith("Dialogue:")]
    assert len(dialogues) == 2
    assert "HELLO" in dialogues[0] and "WORLD" in dialogues[0] and "AGAIN" not in dialogues[0]
    assert "AGAIN" in dialogues[1] and "NOW" in dialogues[1] and "HELLO" not in dialogues[1]
    assert dialogues[0].startswith("Dialogue: 0,0:00:00.00,0:00:00.75,")
    assert dialogues[1].startswith("Dialogue: 0,0:00:00.75,0:00:01.40,")


def test_karaoke_crossfade_style_input_has_no_extra_shift():
    words = [
        {"text": "before", "start": 4.5, "end": 4.9, "src_clip_id": "c1"},
        {"text": "after", "start": 4.9, "end": 5.3, "src_clip_id": "c2"},
    ]
    dialogues = [line for line in build_karaoke_ass(STYLE, words, width=1080, height=1920).splitlines()
                 if line.startswith("Dialogue:")]
    assert len(dialogues) == 2
    assert dialogues[0].startswith("Dialogue: 0,0:00:04.50,0:00:04.90,")
    assert dialogues[1].startswith("Dialogue: 0,0:00:04.90,0:00:05.30,")
