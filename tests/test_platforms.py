"""Tests for the built-in output-platform presets."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from presets.platforms import PLATFORMS, get_preset


def test_short_form_platforms_are_vertical_nvenc_presets():
    for name in ("shorts", "reels", "tiktok"):
        preset = get_preset(name)
        assert (preset.width, preset.height, preset.aspect_ratio) == (1080, 1920, "9:16")
        assert preset.video_codec == "h264_nvenc"


def test_vertical_preset_is_first_and_unknown_platform_fails():
    first = next(iter(PLATFORMS.values()))
    assert first.aspect_ratio == "9:16"
    with pytest.raises(KeyError):
        get_preset("unknown")
