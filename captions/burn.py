"""Generate ffmpeg drawtext filters for branded, vertical-video captions."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any


PUBLIC_PLACEHOLDER_STYLE: dict[str, Any] = {
    "font": "fonts/Anton-Regular.ttf",
    "uppercase": True,
    "fill": "#ffffff",
    "outline_width": 7,
    "outline_color": "#000000",
    "highlight": "#ffd400",
    "backdrop": {"color": "#000000", "opacity": 0.60},
    "text": "CAPTION",
}


def resolve_manifest_path(repo_root: Path | None = None) -> Path:
    """Resolve the brand manifest path.

    A1728 source order: the unified config (``engine.config``'s top-level
    ``brand_manifest`` value, relative values resolved against ``repo_root``)
    wins; a ``config.local.json`` ``manifest_path`` remains only as a
    deprecated fallback that emits a ``DeprecationWarning``; otherwise the
    placeholder ``brand-kits/pc-flipper/brand.json`` is returned.
    """
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    placeholder = Path("brand-kits") / "pc-flipper" / "brand.json"

    from engine import config as engine_config

    brand_manifest = engine_config.brand_manifest_path()
    if brand_manifest is not None:
        value = Path(str(brand_manifest))
        return value if value.is_absolute() else root / value

    config_path = root / "config.local.json"
    try:
        with config_path.open(encoding="utf-8") as config_file:
            manifest_path = json.load(config_file).get("manifest_path")
        if not isinstance(manifest_path, str) or not manifest_path:
            return placeholder
        warnings.warn(
            "config.local.json manifest_path is deprecated; use the top-level "
            "brand_manifest in config.toml (or config.local.toml) instead",
            DeprecationWarning,
            stacklevel=2,
        )
        value = Path(manifest_path)
        return value if value.is_absolute() else root / value
    except (OSError, ValueError, TypeError):
        return placeholder


def load_caption_style(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``captions.suggestion`` without copying private brand assets locally."""
    path = resolve_manifest_path() if manifest_path is None else Path(manifest_path)
    try:
        with path.open(encoding="utf-8") as manifest_file:
            style = json.load(manifest_file)["captions"]["suggestion"]
    except (OSError, ValueError, KeyError, TypeError):
        return PUBLIC_PLACEHOLDER_STYLE

    result = dict(style)
    font = result.get("font", PUBLIC_PLACEHOLDER_STYLE["font"])
    font_path = Path(str(font))
    result["font"] = str(font_path if font_path.is_absolute() else path.parent / font_path)
    return result


def _escape_drawtext(value: str) -> str:
    return value.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def build_burn_filter_graph(style: dict[str, Any], width: int = 1080, height: int = 1920) -> str:
    """Build a two-line-max, lower-middle caption graph outside platform UI space."""
    fontfile = _escape_drawtext(str(style.get("font", PUBLIC_PLACEHOLDER_STYLE["font"])))
    fill = style.get("fill", PUBLIC_PLACEHOLDER_STYLE["fill"])
    outline_width = int(style.get("outline_width", 7))
    outline_color = style.get("outline_color", "#000000")
    text = str(style.get("text", PUBLIC_PLACEHOLDER_STYLE["text"]))
    if style.get("uppercase", True):
        text = text.upper()
    escaped_text = _escape_drawtext(text)
    # h*0.72 remains safely above the start of the lower 20% UI exclusion zone.
    y = "h*0.72"
    drawtext = (
        f"drawtext=fontfile='{fontfile}':text='{escaped_text}':fontcolor={fill}:"
        f"bordercolor={outline_color}:borderw={outline_width}:fontsize={max(32, width // 18)}:"
        f"x=(w-text_w)/2:y={y}:line_spacing=8"
    )
    backdrop = style.get("backdrop")
    filters: list[str] = []
    if isinstance(backdrop, dict):
        color = backdrop.get("color", "#000000")
        opacity = float(backdrop.get("opacity", 0.60))
        filters.append(f"drawbox=x=0:y=h*0.66:w=w:h=h*0.14:color={color}@{opacity:.2f}:t=fill")
    if style.get("highlight"):
        # A transparent highlight-colour box preserves the colour in the graph
        # for word-level karaoke overlays without changing the white base cue.
        drawtext += f":box=1:boxcolor={style['highlight']}@0.0"
    filters.append(drawtext)
    return ",".join(filters)
