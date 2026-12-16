"""FFmpeg music ducking filter helpers."""

DEFAULT_DUCK = {
    "threshold_db": -30,
    "ratio": 8,
    "attack_ms": 20,
    "release_ms": 250,
}


def _label(value):
    value = str(value)
    return value if value.startswith("[") and value.endswith("]") else f"[{value}]"


def build_duck_filter(
    voice_label,
    music_label,
    threshold_db,
    ratio,
    attack_ms,
    release_ms,
):
    """Return a sidechain compressor that ducks music beneath speech."""
    return (
        f"{_label(voice_label)}{_label(music_label)}sidechaincompress="
        f"threshold={threshold_db}:ratio={ratio}:attack={attack_ms}:"
        f"release={release_ms}[ducked]"
    )
