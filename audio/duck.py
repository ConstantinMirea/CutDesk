"""FFmpeg filter construction for speech-led music ducking."""

DEFAULT_DUCK = {
    "threshold_db": -30,
    "ratio": 8,
    "attack_ms": 20,
    "release_ms": 250,
}


def _label(value: str) -> str:
    """Return an FFmpeg label with exactly one pair of brackets."""
    return value if value.startswith("[") and value.endswith("]") else f"[{value}]"


def _linear_threshold(threshold_db: float) -> str:
    """Convert a dB threshold to a linear value clamped to 0.00098..1.0."""
    value = min(max(10 ** (threshold_db / 20), 0.00098), 1.0)
    return f"{value:.6g}"


def build_duck_filter(
    voice_label: str,
    music_label: str,
    threshold_db: float = DEFAULT_DUCK["threshold_db"],
    ratio: float = DEFAULT_DUCK["ratio"],
    attack_ms: float = DEFAULT_DUCK["attack_ms"],
    release_ms: float = DEFAULT_DUCK["release_ms"],
) -> str:
    """Build the sidechain compressor which ducks *music* under *voice*."""
    voice = _label(voice_label)
    if not music_label:
        return f"{voice}anull[ducked]"
    music = _label(music_label)
    threshold = _linear_threshold(threshold_db)
    return (
        f"{voice}asplit[v1][vsc];"
        f"{music}[vsc]sidechaincompress=threshold={threshold}:ratio={ratio}:"
        f"attack={attack_ms}:release={release_ms}[mduck];"
        f"[v1][mduck]amix=inputs=2:normalize=0[ducked]"
    )
