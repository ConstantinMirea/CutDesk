"""Local, word-level transcription helpers backed by faster-whisper."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import tomllib
from typing import Any


DEFAULT_WHISPER_CONFIG = {"model_name": "medium", "device": "cuda"}
CUDA_MISSING = 'CUDA device unavailable for Whisper; set [whisper] device = "cpu"'
PUNCTUATION = ",.!?;:"


def load_whisper_config(config_path: str | Path) -> dict[str, str]:
    """Read the local Whisper settings, retaining safe local defaults."""
    path = Path(config_path)
    if not path.is_file():
        return DEFAULT_WHISPER_CONFIG.copy()

    with path.open("rb") as config_file:
        data = tomllib.load(config_file)
    models_config = data.get("models", {}).get("whisper", {})
    if not isinstance(models_config, dict):
        models_config = {}
    whisper_config = data.get("whisper", {})
    if not isinstance(whisper_config, dict):
        whisper_config = {}
    if models_config:
        return {
            "model_name": str(models_config.get("name") or whisper_config.get("model", DEFAULT_WHISPER_CONFIG["model_name"])),
            "device": str(models_config.get("device") or whisper_config.get("device", DEFAULT_WHISPER_CONFIG["device"])),
        }
    return {
        "model_name": str(whisper_config.get("model", DEFAULT_WHISPER_CONFIG["model_name"])),
        "device": str(whisper_config.get("device", DEFAULT_WHISPER_CONFIG["device"])),
    }


def _av_incompatibility_error(installed_version: str) -> RuntimeError:
    return RuntimeError(
        f"av {installed_version} is incompatible with faster-whisper 1.2.1: "
        "av 19 refuses the metadata_errors argument; install av<19 "
        f"(installed av version: {installed_version})"
    )


def _check_av_compatibility() -> None:
    """Refuse av>=19: faster-whisper 1.2.1 passes metadata_errors, which av 19 rejects."""
    try:
        installed = importlib.metadata.version("av")
    except importlib.metadata.PackageNotFoundError:
        return
    try:
        major = int(str(installed).split(".")[0])
    except (ValueError, IndexError):
        return
    if major >= 19:
        raise _av_incompatibility_error(str(installed))


def _cuda_available() -> bool:
    """True when faster-whisper's CUDA runtime is usable on this machine."""
    try:
        import ctranslate2
    except ImportError:
        return True
    try:
        return int(ctranslate2.cuda_get_device_count()) > 0
    except Exception:
        return False


def resolve_whisper_config() -> dict[str, Any]:
    """Whisper settings from engine.config (model, device, compute_type) plus allow_cpu."""
    from engine import config as engine_config

    settings = dict(engine_config.whisper())
    settings["allow_cpu"] = bool(engine_config.get_config().get("whisper", {}).get("allow_cpu", True))
    return settings


def transcribe(audio_path: str | Path, config: dict[str, Any]) -> list[dict[str, str | float]]:
    """Transcribe *audio_path* locally and return its timestamped words."""
    _check_av_compatibility()
    from engine.models import get_model

    model_name = config.get('model') or config.get('model_name')
    device = str(config.get('device', 'cpu'))
    compute_type = config.get('compute_type', 'default')
    if 'allow_cpu' in config and device.lower().startswith('cuda') and not _cuda_available():
        if not config.get('allow_cpu', True):
            raise RuntimeError(f'{CUDA_MISSING}; set allow_cpu = true to fall back to CPU')
        device = 'cpu'
        compute_type = 'int8'
    loaded = get_model("whisper", settings={"backend": "faster-whisper", "name": model_name, "device": device, "compute_type": compute_type})
    model = loaded.instance
    with loaded.lease():
        try:
            segments, _info = model.transcribe(str(audio_path), word_timestamps=True)
        except TypeError as error:
            if "metadata_errors" in str(error):
                try:
                    installed = importlib.metadata.version("av")
                except Exception:
                    installed = "unknown"
                raise _av_incompatibility_error(str(installed)) from error
            raise
    words: list[dict[str, str | float]] = []
    for segment in segments:
        for word in segment.words or []:
            words.append({"text": str(word.word), "start": float(word.start), "end": float(word.end),
                          "prob": float(getattr(word, "probability", 1.0) or 1.0)})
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
    """Write phrase cues (grouped words) to a classic SRT file; one word stays one cue."""
    Path(path).write_text("\n".join(_cue_lines(group_cues(words), ",")), encoding="utf-8")


def export_vtt(words: list[dict[str, Any]], path: str | Path) -> None:
    """Write phrase cues (grouped words) to a WebVTT file; one word stays one cue."""
    Path(path).write_text("WEBVTT\n\n" + "\n".join(_cue_lines(group_cues(words), ".")), encoding="utf-8")


def group_cues(words: list[dict[str, Any]], uppercase: bool = True, max_gap: float = 0.6,
                max_chars: int = 32, max_lines: int = 2) -> list[dict[str, Any]]:
    """Group word dicts into phrase cues: max 2 lines, ~32 chars per line.

    A cue breaks on punctuation at the end of a word, on a gap of more than
    *max_gap* seconds between two words, when the line would exceed
    *max_chars* characters (the next word then opens the second line) and when
    *max_lines* lines are already open. Each cue carries text, start, end and
    lines.
    """
    cues: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    prev_end: float | None = None

    for word in words or []:
        text = str(word["text"]).strip()
        if not text:
            continue
        start = float(word["start"])
        end = float(word["end"])

        # A fresh cue starts on a gap > max_gap, on punctuation at the end of
        # the previous word, or when the word no longer fits and the open cue
        # already holds its maximum number of lines.
        fresh_cue = False
        if current is not None:
            gap_break = prev_end is not None and start - prev_end > max_gap
            punctuation_break = bool(current["lines"]) and \
                current["lines"][-1].strip()[-1:] in PUNCTUATION
            fits = not current["lines"] or \
                len(current["lines"][-1]) + 1 + len(text) <= max_chars
            line_overflow = bool(current["lines"]) and not fits and \
                len(current["lines"]) >= max_lines
            fresh_cue = gap_break or punctuation_break or line_overflow

        if fresh_cue:
            current = None

        if current is None:
            current = {"text": "", "start": start, "end": end, "lines": []}
            cues.append(current)
        current["end"] = max(current["end"], end)

        lines = current["lines"]
        if lines and len(lines[-1]) + 1 + len(text) <= max_chars:
            # The word still fits on the open line: pack it onto that line.
            lines[-1] = "{} {}".format(lines[-1], text)
        else:
            # Too long for the open line: it opens the next line (or a new cue).
            lines.append(text)

        prev_end = end

    for cue in cues:
        joined = " ".join(cue["lines"]).strip()
        cue["text"] = joined.upper() if uppercase else joined
    return cues


def write_transcript(project_dir: str | Path | None, asset_id: str, words: list[dict[str, Any]],
                     segments: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Write <project_dir>/transcripts/<asset_id>.json (words with prob) plus .srt and .vtt."""
    root = Path(str(project_dir))
    folder = root / "transcripts"
    folder.mkdir(parents=True, exist_ok=True)

    payload = {
        "asset_id": str(asset_id),
        "words": [{"text": str(word["text"]), "start": float(word["start"]),
                   "end": float(word["end"]), "prob": float(word.get("prob", 1.0))}
                  for word in words or []],
        "segments": segments or [],
    }
    json_path = folder / f"{asset_id}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    export_srt(words, folder / f"{asset_id}.srt")
    export_vtt(words, folder / f"{asset_id}.vtt")
    return payload
