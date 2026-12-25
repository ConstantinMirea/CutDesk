"""Brand-logo overlay filter construction."""

import json
import subprocess
import tomllib
from pathlib import Path

from audio.duck import DEFAULT_DUCK, build_duck_filter
from audio.loudness import loudnorm_filter


REPO_ROOT = Path(__file__).resolve().parents[1]
WIDTH_FRACTION = 0.278
SIDE_MARGIN_FRACTION = 0.026
TOP_MARGIN_FRACTION = 0.125


def escape_filter_path(path: str) -> str:
    """Escape a path for an FFmpeg filter *option value* (A1781).

    Backslashes are doubled and every option-level metacharacter (colon,
    comma, semicolon, bracket, equals, percent, quote, space) is
    backslash-escaped exactly once. This is one escaping level only; the
    filtergraph parser strips another level, so a filter string must embed
    the result via ``quote_filter_path`` (CutDesk P1 FAT fix).
    """
    text = str(path).replace("\\", "\\\\")
    escaped: list[str] = []
    for char in text:
        if char in ":;[]=%',\" \t":
            escaped.append("\\" + char)
        else:
            escaped.append(char)
    return "".join(escaped)


def quote_filter_path(path: str) -> str:
    """Return a filtergraph-safe, single-quoted, option-escaped path.

    FFmpeg unescapes a filter argument twice (filtergraph level, then option
    level). The single quotes protect the option-level escaping from the
    filtergraph level; a quote inside the path closes the quoting, emits a
    graph-escaped quote and reopens it (``'\\''``). Verified with ffmpeg
    9.0.1 for drive paths, UNC paths, spaces, commas, semicolons and quotes.
    """
    return "'" + escape_filter_path(path).replace("'", "'\\''") + "'"


def load_brand_manifest(manifest_path=None) -> dict | None:
    """Load the operator-selected brand manifest, if one has been configured."""
    if manifest_path is None:
        config_path = REPO_ROOT / "config.local.toml"
        if not config_path.exists():
            return None
        with config_path.open("rb") as config_file:
            manifest_path = tomllib.load(config_file).get("brand_manifest")
    if not manifest_path:
        return None
    with Path(manifest_path).open("r", encoding="utf-8") as manifest_file:
        return json.load(manifest_file)


def resolve_logo_path(manifest: dict | None, key: str) -> str:
    """Resolve a permitted logo entry, or use the repository placeholder."""
    if manifest is None:
        return str(REPO_ROOT / "tests" / "fixtures" / "placeholder-logo.png")
    logos = manifest.get("logos", {})
    relative_path = logos.get(key)
    if relative_path is None and key.startswith("logos."):
        relative_path = logos.get(key.split(".", 1)[1])
    if relative_path is None:
        raise KeyError(key)
    return str(Path(manifest["kit_path"]) / relative_path)


def overlay_geometry(frame_width: int, frame_height: int, position: str = "top-right") -> dict:
    """Return proportional logo dimensions and safe-zone placement.

    Sizes follow the shorter side, so a wide video does not get a logo almost twice as big. The large top margin keeps
    clear of the buttons that phone apps draw over portrait video; a wide video has none, so there it is the side margin.
    """
    short_side = min(frame_width, frame_height)
    width = round(WIDTH_FRACTION * short_side)
    side_margin = round(SIDE_MARGIN_FRACTION * short_side)
    top_margin = round(TOP_MARGIN_FRACTION * frame_height) if frame_height >= frame_width else side_margin
    positions = {
        "top-right": (frame_width - width - side_margin, top_margin),
        "top-left": (side_margin, top_margin),
        "bottom-right": (frame_width - width - side_margin, frame_height - width - side_margin),
        "bottom-left": (side_margin, frame_height - width - side_margin),
    }
    if position not in positions:
        raise ValueError(f"unsupported overlay position: {position}")
    x, y = positions[position]
    return {"width": width, "x": x, "y": y}


def build_overlay_filter(
    frame_width: int,
    frame_height: int,
    logo_path: str,
    position: str = "top-right",
    opacity: float = 1.0,
) -> str:
    """Build a proportional, alpha-adjusted FFmpeg logo overlay fragment."""
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    geometry = overlay_geometry(frame_width, frame_height, position)
    escaped_logo = quote_filter_path(logo_path)
    return (
        f"movie={escaped_logo},scale={geometry['width']}:-1,"
        f"colorchannelmixer=aa={opacity:g}[logo];[0:v][logo]overlay="
        f"x={geometry['x']}:y={geometry['y']}"
    )


def overlay_logo(timeline, logo_path, position="top-right", opacity=1.0) -> str:
    """Build a logo overlay filter for *timeline* using its frame size.

    Uses ``timeline.width`` / ``timeline.height`` (set from the project's
    preset by ``TimelineProject.from_project``), so a 1920x1080 project
    places the logo inside 1920x1080 rather than a portrait frame.
    """
    return build_overlay_filter(timeline.width, timeline.height, logo_path,
                               position=position, opacity=opacity)


def build_render_filtergraph(
    video_label,
    audio_labels,
    frame_width,
    frame_height,
    logo_path,
    position="top-right",
    opacity=1.0,
    duck_params=None,
    loudnorm_params=None,
    runner=None,
) -> str:
    """Compose video branding, music ducking, and audio normalisation filters."""
    del runner  # Kept injectable for callers that share an FFmpeg runner interface.
    duck_params = DEFAULT_DUCK if duck_params is None else duck_params
    loudnorm_params = {} if loudnorm_params is None else loudnorm_params
    voice_label, music_label = audio_labels
    geometry = overlay_geometry(frame_width, frame_height, position)
    escaped_logo = quote_filter_path(logo_path)
    overlay = (
        f"movie={escaped_logo},scale={geometry['width']}:-1,"
        f"colorchannelmixer=aa={opacity:g}[logo];{video_label}[logo]overlay="
        f"x={geometry['x']}:y={geometry['y']}[video]"
    )
    ducked = build_duck_filter(voice_label, music_label, **duck_params)
    return f"{overlay};{ducked};[ducked]{loudnorm_filter(**loudnorm_params)}[audio]"
