import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captions.burn import (
    PUBLIC_PLACEHOLDER_STYLE,
    build_karaoke_ass,
    load_caption_style,
    stabilize_word_durations,
)

STYLE = {
    "font": "fonts/Anton-Regular.ttf",
    "uppercase": True,
    "fill": "#ffffff",
    "highlight": "#ffd400",
    "outline_width": 7,
    "outline_color": "#000000",
}


def _manifest(tmp_path, suggestion_font):
    manifest = tmp_path / "brand.json"
    manifest.write_text(json.dumps({
        "fonts": {
            "display_captions": {"family": "Anton", "file": "fonts/Anton-Regular.ttf"},
            "body_substitute": {"family": "Inter", "file": "fonts/Inter-Variable.ttf"},
        },
        "captions": {"suggestion": {"font": suggestion_font, "uppercase": True}},
    }), encoding="utf-8")
    return manifest


def test_load_caption_style_resolves_font_family_from_fonts_table(tmp_path):
    assert load_caption_style(_manifest(tmp_path, "Anton"))["font"] == str(
        tmp_path / "fonts" / "Anton-Regular.ttf")
    assert load_caption_style(_manifest(tmp_path, "Inter"))["font"] == str(
        tmp_path / "fonts" / "Inter-Variable.ttf")


def test_load_caption_style_direct_file_path_unchanged(tmp_path):
    assert load_caption_style(_manifest(tmp_path, "fonts/Anton-Regular.ttf"))["font"] == str(
        tmp_path / "fonts" / "Anton-Regular.ttf")


def test_load_caption_style_missing_manifest_fallback(tmp_path):
    assert load_caption_style(tmp_path / "missing.json") is PUBLIC_PLACEHOLDER_STYLE


def test_stabilize_word_durations_short_word_reaches_30():
    words = [
        {"text": "short", "start": 0.0, "end": 0.16},
        {"text": "next", "start": 0.40, "end": 0.56},
    ]
    stabilized = stabilize_word_durations(words)
    assert stabilized[0]["end"] == 0.30
    assert stabilized[1]["end"] == 0.46
    assert words[0]["end"] == 0.16
    assert words[1]["end"] == 0.56


def test_stabilize_word_durations_clamps_to_next_word_start():
    stabilized = stabilize_word_durations([
        {"text": "a", "start": 0.0, "end": 0.20},
        {"text": "b", "start": 0.25, "end": 0.55},
    ])
    assert stabilized[0]["end"] == 0.25
    assert stabilized[0]["end"] <= stabilized[1]["start"]


def test_build_karaoke_ass_short_word_30cs():
    script = build_karaoke_ass({**STYLE, "caption_mode": "karaoke"}, [
        {"text": "short", "start": 0.0, "end": 0.16},
        {"text": "next", "start": 0.40, "end": 0.56},
    ], width=1080, height=1920)
    assert "{\\k30}SHORT" in script
    assert "{\\k30}NEXT" in script


def test_build_karaoke_ass_zero_duration_keeps_60ms():
    script = build_karaoke_ass({**STYLE, "caption_mode": "karaoke"},
                               [{"text": "uh", "start": 1.0, "end": 1.0}],
                               width=1080, height=1920)
    dialogues = [line for line in script.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) == 1
    assert "{\\k6}UH" in dialogues[0]
    assert dialogues[0].startswith("Dialogue: 0,0:00:01.00,0:00:01.06,")


def test_build_karaoke_ass_short_last_word_extends():
    script = build_karaoke_ass({**STYLE, "caption_mode": "karaoke"},
                               [{"text": "last", "start": 0.0, "end": 0.18}],
                               width=1080, height=1920)
    assert "{\\k30}LAST" in script
    assert "0:00:00.00,0:00:00.30" in script
