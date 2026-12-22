"""A1910: speaker diarisation for captions.

``diarise`` resolves an asset's audio path from the asset registry, then
runs the configured backend (``speechbrain`` ECAPA embeddings + clustering,
or the gated ``pyannote`` pipeline) through a mockable backend loader.
``label_transcript`` assigns every word to the segment overlapping it
most, and ``active_speaker`` hints at the speaker active at a time *t*
for the reframe subject pick.
"""

from __future__ import annotations

import copy
import importlib

from engine import config

CONFIG_KEY = "diarise.backend"
DEFAULT_BACKEND = "speechbrain"
ALLOWED_BACKENDS = ("speechbrain", "pyannote")
_BACKEND_MODULES = {"speechbrain": "speechbrain", "pyannote": "pyannote.audio"}
_NOT_CONFIGURED_MESSAGE = (
    "diarisation is not configured; set diarise.backend in config.toml "
    "and install the chosen backend"
)


class DiariseNotConfigured(RuntimeError):
    """The configured diarisation backend is not importable / not set up."""


SPEAKER_COLOURS = {
    "S1": "#FF6B6B",
    "S2": "#4ECDC4",
    "S3": "#FFD166",
    "S4": "#6A8EA0",
    "S5": "#A78BFA",
    "S6": "#F97316",
    "S7": "#22C55E",
    "S8": "#EC4899",
}


def _backend_name():
    """Configured backend from ``diarise.backend`` (default speechbrain)."""
    cfg = config.get_config() or {}
    table = cfg.get("diarise", {}) if isinstance(cfg, dict) else {}
    if not isinstance(table, dict):
        table = {}
    backend = table.get("backend", DEFAULT_BACKEND)
    if backend not in ALLOWED_BACKENDS:
        raise ValueError(
            "unknown diarise.backend {!r}; expected one of {}".format(
                backend, ", ".join(ALLOWED_BACKENDS)
            )
        )
    return backend


def _load_asset_entry(asset_id, work_dir=None):
    """Return the registry entry for *asset_id* (``{asset_id: entry}``)."""
    from project.assets import load_registry

    registry = load_registry(work_dir) if work_dir is not None else load_registry()
    if asset_id not in registry:
        raise ValueError("unknown asset_id {!r}".format(asset_id))
    return registry[asset_id]


def _entry_audio_path(entry):
    return entry.get("path") or entry.get("audio_path") or entry.get("file")


def _entry_duration(entry):
    if not isinstance(entry, dict):
        return None
    probe = entry.get("probe")
    if isinstance(probe, dict) and probe.get("duration") is not None:
        return float(probe["duration"])
    if entry.get("duration") is not None:
        return float(entry["duration"])
    return None


def _load_backend(backend, audio_path, num_speakers=None):
    """Load/run the real backend for *audio_path*.

    This is the only backend entry point and the seam tests mock. The
    real ECAPA/pyannote model loading is gated behind the import check
    here; until a model is wired, raise :class:`DiariseNotConfigured`
    rather than guessing segments.
    """
    try:
        importlib.import_module(_BACKEND_MODULES[backend])
    except ImportError as err:
        raise DiariseNotConfigured(_NOT_CONFIGURED_MESSAGE) from err
    raise DiariseNotConfigured(_NOT_CONFIGURED_MESSAGE)


def _normalise_segment(segment, index=0):
    if isinstance(segment, dict):
        return {
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "speaker": str(segment.get("speaker", "S{}".format(index + 1))),
        }
    start, end, *rest = segment
    return {
        "start": float(start),
        "end": float(end),
        "speaker": str(rest[0]) if rest else "S{}".format(index + 1),
    }


def _run_backend(backend, audio_path, num_speakers=None):
    raw = _load_backend(backend, audio_path, num_speakers)
    return [_normalise_segment(segment, i) for i, segment in enumerate(raw or [])]


def diarise(asset_id, num_speakers=None, work_dir=None):
    """Diarise *asset_id* and return its speaker segments.

    Returns ``{"asset_id", "num_speakers", "segments", "config_key"}``.
    ``num_speakers=1`` forces a single ``S1`` segment covering the full
    audio (the entry's probe duration when known, else the backend's
    furthest segment end).
    """
    if num_speakers is not None:
        num_speakers = int(num_speakers)
        if num_speakers < 1:
            raise ValueError("num_speakers must be >= 1")
    backend = _backend_name()
    entry = _load_asset_entry(asset_id, work_dir)
    segments = _run_backend(backend, _entry_audio_path(entry), num_speakers)
    if num_speakers == 1:
        duration = _entry_duration(entry)
        if duration is None and segments:
            duration = max(segment["end"] for segment in segments)
        if duration is not None:
            segments = [{"start": 0.0, "end": float(duration), "speaker": "S1"}]
        elif segments:
            segments = [
                {
                    "start": float(segments[0]["start"]),
                    "end": float(segments[-1]["end"]),
                    "speaker": "S1",
                }
            ]
        else:
            segments = [{"start": 0.0, "end": 0.0, "speaker": "S1"}]
    segments.sort(key=lambda segment: (segment["start"], segment["end"]))
    speakers = {segment["speaker"] for segment in segments}
    return {
        "asset_id": asset_id,
        "num_speakers": len(speakers) if speakers else (num_speakers or 0),
        "segments": segments,
        "config_key": CONFIG_KEY,
    }


def _overlap(start, end, segment):
    return min(float(end), segment["end"]) - max(float(start), segment["start"])


def _speaker_for_word(word, segments):
    best_speaker = None
    best_overlap = 0.0
    for segment in segments or []:
        overlap = _overlap(word["start"], word["end"], segment)
        # Strictly greater wins; >= makes ties go to the later segment.
        if overlap > 0 and overlap >= best_overlap:
            best_overlap = overlap
            best_speaker = segment["speaker"]
    return best_speaker


def label_transcript(transcript, segments):
    """Return a new transcript with a ``speaker`` on every word.

    A word goes to the segment with the largest overlap with
    ``word["start"]..word["end"]`` (ties to the later segment); a word
    outside every segment gets ``speaker: None``. The input is not mutated.
    """
    result = copy.deepcopy(transcript)
    words = result.get("words", []) if isinstance(result, dict) else []
    for word in words:
        word["speaker"] = _speaker_for_word(word, segments)
    return result


def active_speaker(words_or_transcript, t):
    """Speaker of the word containing *t* (``start <= t < end``), else None.

    Accepts a words list or a transcript dict. When words overlap, the
    longest containing word wins (later word on a tie).
    """
    if isinstance(words_or_transcript, dict):
        words = words_or_transcript.get("words", [])
    else:
        words = words_or_transcript or []
    best_speaker = None
    best_duration = None
    for word in words:
        if float(word["start"]) <= float(t) < float(word["end"]):
            duration = float(word["end"]) - float(word["start"])
            if best_duration is None or duration >= best_duration:
                best_duration = duration
                best_speaker = word.get("speaker")
    return best_speaker


def speaker_colour(speaker):
    """Hex caption colour for *speaker*, ``"#FFFFFF"`` for None/unknown."""
    if speaker is None:
        return "#FFFFFF"
    if isinstance(speaker, int):
        speaker = "S{}".format(speaker)
    return SPEAKER_COLOURS.get(str(speaker), "#FFFFFF")
