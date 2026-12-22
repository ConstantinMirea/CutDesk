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
    loudness_target: float | None = -14.0
    max_bytes: int | None = None
    video_bitrate_cap: str | None = None
    audio_bitrate_cap: str | None = None
    alt_video_codec: str | None = None
    audio: bool = True
    fast: bool = False
    cpu_allowed: bool = False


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
    "youtube-1080": Preset(name="youtube-1080", width=1920, height=1080, aspect_ratio="16:9", fps=30, video_codec="h264_nvenc", container="mp4", audio_codec="aac", loudness_target=-14.0, video_bitrate_cap="12M", audio_bitrate_cap="192k"),
    "youtube-4k": Preset(name="youtube-4k", width=3840, height=2160, aspect_ratio="16:9", fps=30, video_codec="h264_nvenc", container="mp4", audio_codec="aac", alt_video_codec="hevc_nvenc", loudness_target=-14.0, video_bitrate_cap="45M", audio_bitrate_cap="256k"),
    "x": Preset(name="x", width=1280, height=720, aspect_ratio="16:9", fps=30, video_codec="h264_nvenc", container="mp4", audio_codec="aac", loudness_target=-14.0, max_bytes=536870912, video_bitrate_cap="8M", audio_bitrate_cap="128k"),
    "instagram-4x5": Preset(name="instagram-4x5", width=1080, height=1350, aspect_ratio="4:5", fps=30, video_codec="h264_nvenc", container="mp4", audio_codec="aac", loudness_target=-14.0, video_bitrate_cap="8M", audio_bitrate_cap="128k"),
    "preview": Preset(name="preview", width=540, height=960, aspect_ratio="9:16", fps=30, video_codec="libx264", container="mp4", audio_codec="aac", loudness_target=-14.0, video_bitrate_cap="2M", audio_bitrate_cap="96k", fast=True, cpu_allowed=True),
    "shorts-silent": Preset(name="shorts-silent", width=1080, height=1920, aspect_ratio="9:16", fps=30, video_codec="h264_nvenc", container="mp4", audio_codec="", audio=False, loudness_target=None),
}


def get_preset(name: str) -> Preset:
    """Return the output preset named by a supported platform."""
    if name not in PLATFORMS:
        raise KeyError(f"unknown preset '{name}'; valid presets: {', '.join(PLATFORMS)}")
    return PLATFORMS[name]
