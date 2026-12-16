"""Local, word-level transcription helpers backed by faster-whisper."""

from __future__ import annotations

from pathlib import Path
import tomllib
from typing import Any


DEFAULT_WHISPER_CONFIG = {"model_name": "medium", "device": "cuda"}


def load_whisper_config(config_path: str | Path) -> dict[str, str]:
    """Read the local Whisper settings, retaining safe local defaults."""
    path = Path(config_path)
    if not path.is_file():
        return DEFAULT_WHISPER_CONFIG.copy()

    with path.open("rb") as config_file:
        whisper_config = tomllib.load(config_file).get("whisper", {})
    return {
        "model_name": str(whisper_config.get("model", DEFAULT_WHISPER_CONFIG["model_name"])),
        "device": str(whisper_config.get("device", DEFAULT_WHISPER_CONFIG["device"])),
    }


def transcribe(audio_path: str | Path, config: dict[str, str]) -> list[dict[str, str | float]]:
    """Transcribe *audio_path* locally and return its timestamped words."""
    from faster_whisper import WhisperModel

    model = WhisperModel(config["model_name"], device=config["device"])
    segments, _info = model.transcribe(str(audio_path), word_timestamps=True)
    words: list[dict[str, str | float]] = []
    for segment in segments:
        for word in segment.words or []:
            words.append({"text": str(word.word), "start": float(word.start), "end": float(word.end)})
    return sorted(words, key=lambda word: float(word["start"]))


def _srt_timestamp(seconds: float, separator: str) -> str:
    total_milliseconds = round(seconds * 1000)
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}{separator}{milliseconds:03}"


def _cue_lines(words: list[dict[str, Any]], separator: str) -> list[str]:
    lines: list[str] = []
    for index, word in enumerate(words, start=1):
        lines.extend((
            str(index),
            f"{_srt_timestamp(float(word['start']), separator)} --> {_srt_timestamp(float(word['end']), separator)}",
            str(word["text"]).upper(),
            "",
        ))
    return lines


def export_srt(words: list[dict[str, Any]], path: str | Path) -> None:
    """Write one uppercased word per classic SRT cue."""
    Path(path).write_text("\n".join(_cue_lines(words, ",")), encoding="utf-8")


def export_vtt(words: list[dict[str, Any]], path: str | Path) -> None:
    """Write one uppercased word per WebVTT cue."""
    Path(path).write_text("WEBVTT\n\n" + "\n".join(_cue_lines(words, ".")), encoding="utf-8")
