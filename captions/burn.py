"""Build local ffmpeg caption burn-in filters without copying brand assets."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any


DEFAULT_MANIFEST_PATH = Path("//CMSTORAGE/HotData/CodingAgents/brand-kits/pc-flipper/brand.json")
PUBLIC_PLACEHOLDER_STYLE: dict[str, Any] = {
    "font": "fonts/Anton-Regular.ttf",
    "uppercase": True,
    "fill": "#ffffff",
    "outline": {"color": "#000000", "width": 7},
    "highlight": "#ffd400",
    "backdrop": {"color": "#000000", "opacity": 0.6},
}


def _font_path(style: dict[str, Any], manifest_dir: Path | None = None) -> str:
    font = style.get("fontfile", style.get("font", PUBLIC_PLACEHOLDER_STYLE["font"]))
    if isinstance(font, dict):
        font = font.get("path", PUBLIC_PLACEHOLDER_STYLE["font"])
    path = Path(str(font))
    if not path.is_absolute() and manifest_dir is not None:
        path = manifest_dir / path
    return path.as_posix()


def load_caption_style(manifest_path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load the public caption suggestion, or use the public placeholder fallback."""
    path = Path(manifest_path)
    try:
        with path.open(encoding="utf-8") as manifest_file:
            suggestion = json.load(manifest_file)["captions"]["suggestion"]
        if not isinstance(suggestion, dict):
            raise ValueError("captions.suggestion must be an object")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return deepcopy(PUBLIC_PLACEHOLDER_STYLE)

    style = deepcopy(suggestion)
    style["fontfile"] = _font_path(style, path.parent)
    return style


def _filter_escape(value: str) -> str:
    return value.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def build_burn_filter_graph(style: dict[str, Any], width: int = 1080, height: int = 1920) -> str:
    """Return a lower-middle, two-line-safe 9:16 caption filter template."""
    del width, height  # The relative expressions remain correct for every frame size.
    fontfile = _filter_escape(_font_path(style))
    fill = str(style.get("fill", "#ffffff"))
    outline = style.get("outline", {})
    outline_color = str(outline.get("color", "#000000")) if isinstance(outline, dict) else "#000000"
    outline_width = int(outline.get("width", 7)) if isinstance(outline, dict) else 7
    uppercase = bool(style.get("uppercase", True))
    text = "CAPTION" if uppercase else "Caption"
    filters: list[str] = []

    backdrop = style.get("backdrop")
    if isinstance(backdrop, dict):
        color = str(backdrop.get("color", "#000000"))
        opacity = float(backdrop.get("opacity", 0.6))
        filters.append(f"drawbox=x=0:y=h*0.64:w=w:h=h*0.12:color={color}@{opacity:g}:t=fill")

    highlight = style.get("highlight")
    if highlight:
        filters.append(f"drawbox=x=0:y=h*0.70:w=w:h=h*0.008:color={highlight}@0.25:t=fill")

    filters.append(
        "drawtext="
        f"fontfile='{fontfile}':text='{text}':fontcolor={fill}:"
        f"bordercolor={outline_color}:borderw={outline_width}:"
        "x=(w-text_w)/2:y=h*0.72-text_h:line_spacing=8"
    )
    return ",".join(filters)
