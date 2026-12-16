"""Brand-logo overlay filter construction."""

import json
import subprocess
from pathlib import Path

from audio.duck import DEFAULT_DUCK, build_duck_filter
from audio.loudness import loudnorm_filter

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOGO_KEYS = {
    "logos.primary": "logos/pcflipper-shield-primary.png",
    "logos.watermark": "logos/pcflipper-shield-watermark-256w.png",
    "logos.white_mono": "logos/pcflipper-shield-white-mono.png",
}


def load_brand_manifest(manifest_path=None):
    """Load a JSON brand manifest, if an operator has configured one."""
    if manifest_path is None:
        config_path = _REPO_ROOT / "config.local.toml"
        if not config_path.is_file():
            return None
        try:
            import tomllib
            config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except (ImportError, OSError, ValueError):
            return None
        manifest_path = config.get("brand_manifest")
        if not manifest_path:
            return None
    try:
        return json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def resolve_logo_path(manifest, key):
    """Return a configured logo path, or the repository-safe placeholder."""
    if manifest is None:
        return str(_REPO_ROOT / "tests" / "fixtures" / "placeholder-logo.png")
    group, name = key.split(".", 1)
    relative_path = manifest.get(group, {}).get(name, _LOGO_KEYS[key])
    return str(Path(manifest["kit_path"]) / relative_path)


def overlay_geometry(frame_width, frame_height):
    """Return safe-zone geometry for the default, top-right logo overlay."""
    logo_width = round(0.278 * frame_width)
    side_margin = round(0.026 * frame_width)
    top_margin = round(0.125 * frame_height)
    positions = {
        "top-right": (frame_width - logo_width - side_margin, top_margin),
        "top-left": (side_margin, top_margin),
        "bottom-right": (frame_width - logo_width - side_margin, frame_height - logo_width - top_margin),
        "bottom-left": (side_margin, frame_height - logo_width - top_margin),
    }
    x, y = positions["top-right"]
    return {"width": logo_width, "x": x, "y": y, "positions": positions,
            "side_margin": side_margin, "top_margin": top_margin}


def build_overlay_filter(frame_width, frame_height, logo_path, position="top-right", opacity=1.0):
    """Build a proportional FFmpeg logo overlay fragment."""
    geometry = overlay_geometry(frame_width, frame_height)
    if position not in geometry["positions"]:
        raise ValueError(f"unsupported overlay position: {position}")
    x, y = geometry["positions"][position]
    alpha = format(float(opacity), "g")
    return (f"movie={logo_path},scale=w={geometry['width']}:-1,"
            f"colorchannelmixer=aa={alpha}[logo];"
            f"[0:v][logo]overlay=x={x}:y={y}")


def build_render_filtergraph(video_label, audio_labels, frame_width, frame_height, logo_path,
                             position="top-right", opacity=1.0, duck_params=None,
                             loudnorm_params=None, runner=None):
    """Compose logo overlay, music ducking, and loudness filters."""
    del runner
    duck_options = dict(DEFAULT_DUCK)
    if duck_params:
        duck_options.update(duck_params)
    if isinstance(audio_labels, dict):
        voice_label, music_label = audio_labels["voice"], audio_labels["music"]
    else:
        voice_label, music_label = audio_labels
    overlay = build_overlay_filter(frame_width, frame_height, logo_path, position, opacity)
    overlay = overlay.replace("[0:v]", video_label)
    duck = build_duck_filter(voice_label, music_label, **duck_options)
    return f"{overlay};{duck};[ducked]{loudnorm_filter(**(loudnorm_params or {}))}[audio]"
