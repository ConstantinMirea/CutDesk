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


def build_duck_filter(
    voice_label: str,
    music_label: str,
    threshold_db: float = DEFAULT_DUCK["threshold_db"],
    ratio: float = DEFAULT_DUCK["ratio"],
    attack_ms: float = DEFAULT_DUCK["attack_ms"],
    release_ms: float = DEFAULT_DUCK["release_ms"],
) -> str:
    """Build the sidechain compressor which ducks *music* under *voice*."""
    return (
        f"{_label(voice_label)}{_label(music_label)}sidechaincompress="
        f"threshold={threshold_db}:ratio={ratio}:attack={attack_ms}:"
        f"release={release_ms}[ducked]"
    )
