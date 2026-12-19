"""FFprobe-backed metadata extraction for source media."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def run_command(cmd: list[str]) -> str:
    """Run an external command and return its standard output as text.

    The single shared command runner for the engine layer: output is decoded
    as UTF-8 with replacement characters so foreign media filenames in tool
    output never raise UnicodeDecodeError.
    """
    return subprocess.run(
        cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace"
    ).stdout


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _rate_as_float(rate: str | None) -> float:
    if not rate or rate == "0/0":
        return 0.0
    numerator, separator, denominator = rate.partition("/")
    return float(numerator) / float(denominator) if separator else float(numerator)


def probe_asset(path: str | Path) -> dict[str, Any]:
    """Return selected ffprobe metadata and a chunked SHA-256 for *path*."""
    source = Path(path)
    payload = json.loads(
        run_command(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(source),
            ]
        )
    )
    streams = payload.get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    duration = payload.get("format", {}).get("duration", video.get("duration", 0.0))

    return {
        "duration": float(duration),
        "fps": _rate_as_float(video.get("avg_frame_rate") or video.get("r_frame_rate")),
        "width": int(video.get("width", 0)),
        "height": int(video.get("height", 0)),
        "video_codec": str(video.get("codec_name", "")),
        "audio_codec": str(audio["codec_name"]) if audio and audio.get("codec_name") else None,
        "audio_channels": int(audio["channels"]) if audio and audio.get("channels") is not None else None,
        "sha256": _sha256(source),
    }
