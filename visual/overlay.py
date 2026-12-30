"""Brand-logo overlay filter construction."""

import json
import subprocess
import tomllib
from pathlib import Path

from audio.duck import DEFAULT_DUCK, build_duck_filter
from audio.loudness import loudnorm_filter


REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_BRAND_MANIFEST = Path(r"\\CMSTORAGE\HotData\CodingAgents\brand-kits\pc-flipper\brand.json")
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
    """Load the canonical brand manifest by default, else the configured one.

    With no explicit path the current brand kit is
    ``\\\\CMSTORAGE\\HotData\\CodingAgents\\brand-kits\\pc-flipper\\brand.json``;
    a configured ``brand_manifest`` in ``config.local.toml`` still wins when
    the caller wants an operator-selected kit. Returns None when the manifest
    cannot be read (never a placeholder manifest).
    """
    if manifest_path is None:
        config_path = REPO_ROOT / "config.local.toml"
        if config_path.exists():
            try:
                with config_path.open("rb") as config_file:
                    configured = tomllib.load(config_file).get("brand_manifest")
            except Exception:
                configured = None
            if configured:
                manifest_path = configured
        if manifest_path is None:
            manifest_path = CANONICAL_BRAND_MANIFEST
    if not manifest_path:
        return None
    try:
        with Path(manifest_path).open("r", encoding="utf-8") as manifest_file:
            return json.load(manifest_file)
    except Exception:
        return None


def resolve_logo_path(manifest: dict | None, key: str) -> str:
    """Resolve a permitted logo entry relative to the manifest's own folder.

    ``logos.primary`` is ``logos/pcflipper-shield-primary.png`` and the
    watermark entry is ``logos/pcflipper-shield-watermark-256w.png`` in the
    canonical kit. The base is ``manifest["kit_path"]`` when present, else the
    manifest file's directory (``manifest["manifest_path"]`` / ``_path``), so
    a stored project logo path can never leak in. There is no placeholder
    fallback: a missing manifest or key raises instead of inventing one.
    """
    if not isinstance(manifest, dict):
        raise ValueError("resolve_logo_path: no brand manifest")
    logos = manifest.get("logos", {})
    if not isinstance(logos, dict):
        logos = {}
    relative_path = logos.get(key)
    if relative_path is None and key.startswith("logos."):
        relative_path = logos.get(key.split(".", 1)[1])
    if relative_path is None and key in ("primary", "watermark"):
        relative_path = logos.get(key)
    if isinstance(relative_path, dict):
        relative_path = relative_path.get("path") or relative_path.get("file")
    if not relative_path:
        raise KeyError(key)
    candidate = Path(str(relative_path))
    if candidate.is_absolute():
        return str(candidate)
    base = manifest.get("kit_path") or manifest.get("manifest_path") or manifest.get("_path") or manifest.get("path")
    if base:
        base_path = Path(str(base))
        if str(base).endswith((".json", ".toml")) or base_path.suffix:
            base_path = base_path.parent
        return str(base_path / candidate)
    return str(CANONICAL_BRAND_MANIFEST.parent / candidate)


def _rect(x, y, width, height):
    return {"x": int(x), "y": int(y), "width": int(width), "height": int(height)}


def _coerce_text_rect(entry):
    """Normalise one text-overlay rectangle (dict or 4-sequence) or None."""
    if isinstance(entry, (list, tuple)) and len(entry) >= 4:
        return _rect(entry[0], entry[1], entry[2], entry[3])
    if not isinstance(entry, dict):
        return None
    if "x0" in entry and "y0" in entry and "x1" in entry and "y1" in entry:
        return _rect(entry["x0"], entry["y0"], entry["x1"] - entry["x0"], entry["y1"] - entry["y0"])
    if "left" in entry and "top" in entry and "right" in entry and "bottom" in entry:
        return _rect(entry["left"], entry["top"], entry["right"] - entry["left"], entry["bottom"] - entry["top"])
    if "rect" in entry:
        return _coerce_text_rect(entry["rect"])
    if entry.get("x") is not None and entry.get("y") is not None and entry.get("width") is not None and entry.get("height") is not None:
        return _rect(entry["x"], entry["y"], entry["width"], entry["height"])
    return None


def _rectangles_intersect(a: dict, b: dict) -> bool:
    return (a["x"] < b["x"] + b["width"] and b["x"] < a["x"] + a["width"]
            and a["y"] < b["y"] + b["height"] and b["y"] < a["y"] + a["height"])


def text_rectangles_from_items(items, frame_width: int, frame_height: int) -> list[dict]:
    """Approximate on-screen rectangles for project text overlays.

    Explicit ``x/y/width/height`` (or ``rect``) entries win. Otherwise the
    kind decides the band the text occupies: lower thirds sit at the bottom
    (the ASS ``\\move`` target, 80% down), while hook / headline /
    animated_text headlines sit in the top band under the phone UI. This is
    the dry-run hook-headline placement used for logo clearance.
    """
    rects = []
    side = round(SIDE_MARGIN_FRACTION * min(frame_width, frame_height))
    for item in items or []:
        if not isinstance(item, dict):
            continue
        explicit = _coerce_text_rect(item)
        if explicit is not None:
            rects.append(explicit)
            continue
        kind = str(item.get("kind") or item.get("type") or "").lower()
        if "lower" in kind:
            height = max(32, round(frame_height * 0.12))
            rects.append(_rect(side, round(frame_height * 0.80), frame_width - 2 * side, height))
        elif kind in ("headline", "hook", "hook_headline", "animated_text", "caption"):
            height = max(32, round(frame_height * 0.12))
            rects.append(_rect(side, round(TOP_MARGIN_FRACTION * frame_height), frame_width - 2 * side, height))
    return rects


def logo_rectangle(geometry: dict) -> dict:
    """The logo's on-screen rectangle; the shield is square, so height == width."""
    return _rect(geometry["x"], geometry["y"], geometry["width"], geometry.get("height", geometry["width"]))


def overlay_geometry(frame_width: int, frame_height: int, position: str = "top-right", text_rects=None, safe_zone: bool = True, avoid_text: bool = True) -> dict:
    """Return proportional logo dimensions and safe-zone placement.

    Sizes follow the shorter side, so a wide video does not get a logo almost twice as big. The large top margin keeps
    clear of the buttons that phone apps draw over portrait video; a wide video has none, so there it is the side margin.
    The requested corner is tried first, then the other corners, then safe-zone
    grid positions, so an enabled logo stays inside the safe zones and does not
    intersect any ``text_rects`` (text-overlay / headline rectangles).
    """
    short_side = min(frame_width, frame_height)
    width = round(WIDTH_FRACTION * short_side)
    side_margin = round(SIDE_MARGIN_FRACTION * short_side)
    top_margin = round(TOP_MARGIN_FRACTION * frame_height) if frame_height >= frame_width else side_margin
    if safe_zone:
        bounds = (side_margin, top_margin, frame_width - width - side_margin, frame_height - width - side_margin)
        corners = {
            "top-right": (bounds[2], bounds[1]),
            "top-left": (bounds[0], bounds[1]),
            "bottom-right": (bounds[2], bounds[3]),
            "bottom-left": (bounds[0], bounds[3]),
        }
    else:
        bounds = (0, 0, frame_width - width, frame_height - width)
        corners = {
            "top-right": (frame_width - width, 0),
            "top-left": (0, 0),
            "bottom-right": (frame_width - width, frame_height - width),
            "bottom-left": (0, frame_height - width),
        }
    if position not in corners:
        raise ValueError(f"unsupported overlay position: {position}")
    rects = []
    if avoid_text:
        for entry in text_rects or []:
            rect = _coerce_text_rect(entry)
            if rect is not None:
                rects.append(rect)
    order = [position] + [name for name in ("top-right", "top-left", "bottom-right", "bottom-left") if name != position]
    candidates = [corners[name] for name in order]
    # Safe-zone grid fallbacks, ordered nearest-first to the requested corner.
    xs = sorted({bounds[0], bounds[2], max(bounds[0], (frame_width - width) // 2)})
    ys = sorted({bounds[1], bounds[3], max(bounds[1], (frame_height - width) // 2)})
    grid = sorted(((x, y) for x in xs for y in ys), key=lambda p: abs(p[0] - corners[position][0]) + abs(p[1] - corners[position][1]))
    for candidate in grid:
        if candidate not in candidates:
            candidates.append(candidate)
    for x, y in candidates:
        rect = _rect(x, y, width, width)
        if not (bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]):
            continue
        if any(_rectangles_intersect(rect, other) for other in rects):
            continue
        return {"width": width, "x": x, "y": y}
    # No safe, clear position exists: keep the requested corner inside the
    # safe zone rather than spilling outside the frame.
    x, y = corners[position]
    return {"width": width, "x": x, "y": y}


def build_overlay_filter(
    frame_width: int,
    frame_height: int,
    logo_path: str,
    position: str = "top-right",
    opacity: float = 1.0,
    text_rects=None,
    safe_zone: bool = True,
    avoid_text: bool = True,
) -> str:
    """Build a proportional, alpha-adjusted FFmpeg logo overlay fragment."""
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    geometry = overlay_geometry(frame_width, frame_height, position, text_rects=text_rects, safe_zone=safe_zone, avoid_text=avoid_text)
    escaped_logo = quote_filter_path(logo_path)
    return (
        f"movie={escaped_logo},scale={geometry['width']}:-1,"
        f"colorchannelmixer=aa={opacity:g}[logo];[0:v][logo]overlay="
        f"x={geometry['x']}:y={geometry['y']}"
    )


def overlay_logo(timeline, logo_path, position="top-right", opacity=1.0, text_rects=None, safe_zone: bool = True, avoid_text: bool = True) -> str:
    """Build a logo overlay filter for *timeline* using its frame size.

    Uses ``timeline.width`` / ``timeline.height`` (set from the project's
    preset by ``TimelineProject.from_project``), so a 1920x1080 project
    places the logo inside 1920x1080 rather than a portrait frame.
    """
    return build_overlay_filter(timeline.width, timeline.height, logo_path,
                                position=position, opacity=opacity, text_rects=text_rects,
                                safe_zone=safe_zone, avoid_text=avoid_text)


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
    text_rects=None,
    safe_zone: bool = True,
    avoid_text: bool = True,
) -> str:
    """Compose video branding, music ducking, and audio normalisation filters."""
    del runner  # Kept injectable for callers that share an FFmpeg runner interface.
    duck_params = DEFAULT_DUCK if duck_params is None else duck_params
    loudnorm_params = {} if loudnorm_params is None else loudnorm_params
    voice_label, music_label = audio_labels
    geometry = overlay_geometry(frame_width, frame_height, position, text_rects=text_rects, safe_zone=safe_zone, avoid_text=avoid_text)
    escaped_logo = quote_filter_path(logo_path)
    overlay = (
        f"movie={escaped_logo},scale={geometry['width']}:-1,"
        f"colorchannelmixer=aa={opacity:g}[logo];{video_label}[logo]overlay="
        f"x={geometry['x']}:y={geometry['y']}[video]"
    )
    ducked = build_duck_filter(voice_label, music_label, **duck_params)
    return f"{overlay};{ducked};[ducked]{loudnorm_filter(**loudnorm_params)}[audio]"
