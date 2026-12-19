"""Generate ffmpeg drawtext filters for branded, vertical-video captions."""

from __future__ import annotations

import json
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
    # A1778: no hardcoded caption text - every caption line carries timed
    # transcript text (group_cues cue text / build_ass Dialogue lines).
    "text": "",
}


def resolve_manifest_path(repo_root: Path | None = None) -> Path:
    """Resolve the brand manifest path.

    A1728 source order: the unified config (``engine.config``'s top-level
    ``brand_manifest`` value, relative values resolved against ``repo_root``)
    wins; otherwise the placeholder ``brand-kits/pc-flipper/brand.json`` is
    returned. A1778 removed the ``config.local.json`` fallback entirely.
    """
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    placeholder = Path("brand-kits") / "pc-flipper" / "brand.json"

    from engine import config as engine_config

    brand_manifest = engine_config.brand_manifest_path()
    if brand_manifest is not None:
        value = Path(str(brand_manifest))
        return value if value.is_absolute() else root / value

    # A1778: config.local.json is no longer read; the placeholder is returned.
    return placeholder


def load_caption_style(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Load the brand caption style without copying private brand assets locally.

    Accepts the brand.json schema keys ``color`` (fill), ``highlight_color``
    (highlight), ``outline`` (string outline colour) and ``backdrop`` (string
    box colour) alongside the existing ``captions.suggestion`` style with
    fill/highlight/outline_width/backdrop dict. A missing or unreadable
    manifest returns ``PUBLIC_PLACEHOLDER_STYLE``.
    """
    path = resolve_manifest_path() if manifest_path is None else Path(manifest_path)
    try:
        with path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, ValueError, KeyError, TypeError):
        return PUBLIC_PLACEHOLDER_STYLE

    suggestion = manifest.get("captions", {}).get("suggestion", {}) if isinstance(manifest, dict) else {}
    result = dict(suggestion)

    # Flat brand.json schema keys map onto the style vocabulary.
    if isinstance(manifest.get("color"), str):
        result["fill"] = manifest["color"]
    if isinstance(manifest.get("highlight_color"), str):
        result["highlight"] = manifest["highlight_color"]
    if isinstance(manifest.get("outline"), str):
        result["outline_color"] = manifest["outline"]
    if isinstance(manifest.get("backdrop"), str):
        result["backdrop"] = {"color": manifest["backdrop"], "opacity": 0.60}

    # A1778: the brand fonts folder holds the caption font referenced by
    # ``fonts.display_captions.file`` when the manifest carries that key.
    fonts_table = manifest.get("fonts", {}) if isinstance(manifest, dict) else {}
    display_font = fonts_table.get("display_captions", {}).get("file") if isinstance(fonts_table, dict) else None
    font = result.get("font", display_font if display_font else PUBLIC_PLACEHOLDER_STYLE["font"])
    font_path = Path(str(font))
    result["font"] = str(font_path if font_path.is_absolute() else path.parent / font_path)
    return result


def _escape_drawtext(value: str) -> str:
    return value.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _ass_color(hex_color: Any, default: str = "&H00000000") -> str:
    """Convert #rgb / #rrggbb (or &HAABBGGRR) to an ASS &HAABBGGRR colour."""
    value = str(hex_color).strip()
    if value.upper().startswith("&H"):
        return value.upper()
    if not value.startswith("#") or len(value) not in (4, 7):
        return default
    digits = value.lstrip("#")
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    red, green, blue = digits[0:2], digits[2:4], digits[4:6]
    return "&H00{}{}{}".format(blue, green, red).upper()


def _ass_timestamp(seconds: float) -> str:
    """ASS time H:MM:SS.cc (centiseconds)."""
    total_centiseconds = round(float(seconds) * 100)
    hours, remainder = divmod(total_centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    whole_seconds, centiseconds = divmod(remainder, 100)
    return "{}:{:02}:{:02}.{:02}".format(hours, minutes, whole_seconds, centiseconds)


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


def build_ass(words: list[dict[str, Any]], style: dict[str, Any], width: int = 1080,
              height: int = 1920, output_path: str | Path | None = None) -> str:
    """Write a timed ASS subtitle script; every Dialogue line is transcript text.

    The caption block sits in the h*0.72 lower-middle safe zone (MarginV =
    round(height * 0.28)), clear of the bottom 20% UI zone. The brand font is
    resolved from ``style['font']`` and its folder is named in a ``fontsdir``
    comment line; the font name is the font file stem.
    """
    from captions.whisper import group_cues

    style = style or {}
    font_path = Path(str(style.get("font", PUBLIC_PLACEHOLDER_STYLE["font"])))
    font_name = font_path.stem or PUBLIC_PLACEHOLDER_STYLE["font"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
    fill = style.get("fill", PUBLIC_PLACEHOLDER_STYLE["fill"])
    outline_color = style.get("outline_color", "#000000")
    outline_width = int(style.get("outline_width", 7))
    backdrop = style.get("backdrop")
    if not isinstance(backdrop, dict):
        backdrop = {"color": "#000000", "opacity": 0.60}
    opacity = float(backdrop.get("opacity", 0.60))
    # ASS alpha: fully opaque box is &H00; every step of 255 opacity.
    alpha = max(0, min(255, round((1.0 - opacity) * 255)))
    margin_v = round(height * 0.28)

    cues = group_cues(words, uppercase=bool(style.get("uppercase", True)))
    uppercase = bool(style.get("uppercase", True))

    lines = [
        "[Script Info]",
        "Title: CutDesk captions",
        "ScriptType: v4.00+",
        "PlayResX: {}".format(width),
        "PlayResY: {}".format(height),
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Captions,{},{},{},&H00000000,{},{},0,0,0,0,100,100,0,0,3,{},0,2,"
        "60,60,{},1".format(
            font_name,
            max(32, width // 18),
            _ass_color(fill, "&H00FFFFFF"),
            _ass_color(outline_color),
            "&H{}{}".format(
                "{0:02X}".format(alpha),
                _ass_color(str(backdrop.get("color", "#000000")), "&H00000000")[4:],
            ),
            outline_width,
            margin_v,
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        # fontsdir: the brand kit fonts folder holding the caption font.
        "; fontsdir: {}".format(font_path.parent),
    ]

    for cue in cues:
        start = float(cue["start"])
        end = float(cue["end"])
        cue_lines = cue["lines"] if isinstance(cue.get("lines"), list) and cue["lines"] \
            else [cue["text"]]
        # The caption text is the timed transcript text, cased by the style.
        text = "\\N".join(part.upper() if uppercase else part for part in cue_lines)
        lines.append("Dialogue: 0,{},{},Captions,,0,0,0,,{}".format(
            _ass_timestamp(start), _ass_timestamp(end), text))

    script = "\n".join(lines) + "\n"
    if output_path is not None:
        Path(output_path).write_text(script, encoding="utf-8")
    return script
