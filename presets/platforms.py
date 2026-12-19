"""Output presets supported by CutDesk."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str
    width: int
    height: int
    aspect_ratio: str
    fps: int
    video_codec: str
    container: str
    audio_codec: str
    # A1781: encoder preference for this preset ("auto" detects the GPU vendor).
    encoder: str = "auto"


_VERTICAL = Preset(
    name="shorts",
    width=1080,
    height=1920,
    aspect_ratio="9:16",
    fps=30,
    video_codec="h264_nvenc",
    container="mp4",
    audio_codec="aac",
)

# Insertion order is intentional: the vertical short-form preset is the default.
PLATFORMS: dict[str, Preset] = {
    "shorts": _VERTICAL,
    "reels": _VERTICAL,
    "tiktok": _VERTICAL,
}


def get_preset(name: str) -> Preset:
    """Return the output preset named by a supported platform."""
    return PLATFORMS[name]
