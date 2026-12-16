"""Local word-level transcription and subtitle export helpers."""

from __future__ import annotations

from pathlib import Path
import tomllib
from typing import Any


DEFAULT_WHISPER_CONFIG = {"model_name": "medium", "device": "cuda"}


def load_whisper_config(config_path: str | Path) -> dict[str, str]:
    """Load the local Whisper settings, falling back to the GPU-medium default."""
    path = Path(config_path)
    if not path.is_file():
        return DEFAULT_WHISPER_CONFIG.copy()

    with path.open("rb") as config_file:
        whisper = tomllib.load(config_file).get("whisper", {})

    return {
        "model_name": str(whisper.get("model", DEFAULT_WHISPER_CONFIG["model_name"])),
        "device": str(whisper.get("device", DEFAULT_WHISPER_CONFIG["device"])),
    }


def transcribe(audio_path: str | Path, config: dict[str, str]) -> list[dict[str, float | str]]:
    """Run faster-whisper locally and flatten its word timestamps."""
    from faster_whisper import WhisperModel

    model = WhisperModel(config["model_name"], device=config["device"])
    segments, _info = model.transcribe(str(audio_path), word_timestamps=True)
    words: list[dict[str, float | str]] = []
    for segment in segments:
        for word in segment.words or ():
            words.append(
                {"text": str(word.word).strip(), "start": float(word.start), "end": float(word.end)}
            )
    return sorted(words, key=lambda item: float(item["start"]))


def _timestamp(seconds: float, separator: str) -> str:
    milliseconds = round(float(seconds) * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}{separator}{milliseconds:03d}"


def _cues(words: list[dict[str, Any]], separator: str) -> list[str]:
    return [
        f"{index}\n{_timestamp(float(word['start']), separator)} --> "
        f"{_timestamp(float(word['end']), separator)}\n{str(word['text']).upper()}"
        for index, word in enumerate(words, start=1)
    ]


def export_srt(words: list[dict[str, Any]], path: str | Path) -> None:
    """Write one uppercased word per classic SRT cue."""
    Path(path).write_text("\n\n".join(_cues(words, ",")) + ("\n" if words else ""), encoding="utf-8")


def export_vtt(words: list[dict[str, Any]], path: str | Path) -> None:
    """Write one uppercased word per WebVTT cue."""
    body = "\n\n".join(_cues(words, "."))
    Path(path).write_text(f"WEBVTT\n\n{body}" + ("\n" if words else ""), encoding="utf-8")
