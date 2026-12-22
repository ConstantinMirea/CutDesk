"""Lower thirds, animated text and progress bars as ASS / drawbox fragments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from captions.burn import PUBLIC_PLACEHOLDER_STYLE, _ass_color, _ass_timestamp, load_caption_style

__all__ = ["escape_ass_text", "lower_third", "animated_text", "progress_bar", "build_ass_script"]


def escape_ass_text(text) -> str:
    return str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def _resolved_style(style) -> dict[str, Any]:
    if style is None:
        return load_caption_style()
    return dict(style)


def _font_name(style: dict[str, Any]) -> str:
    font_path = Path(str(style.get("font", PUBLIC_PLACEHOLDER_STYLE["font"])))
    return font_path.stem or PUBLIC_PLACEHOLDER_STYLE["font"].rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _backdrop_color(style: dict[str, Any]) -> Any:
    backdrop = style.get("backdrop")
    if isinstance(backdrop, dict):
        return backdrop.get("color", "#000000")
    if isinstance(backdrop, str):
        return backdrop
    return PUBLIC_PLACEHOLDER_STYLE["backdrop"].get("color", "#000000")


def _style_line(name: str, style: dict[str, Any], font_size: int, alignment: int, margin_v: int) -> str:
    fill = style.get("fill", PUBLIC_PLACEHOLDER_STYLE["fill"])
    outline_color = style.get("outline_color", "#000000")
    outline_width = int(style.get("outline_width", 7))
    return (
        "Style: {},{},{},{},{},{},{},0,0,0,0,100,100,0,0,3,{},0,{},60,60,{},1".format(
            name,
            _font_name(style),
            font_size,
            _ass_color(fill, "&H00FFFFFF"),
            _ass_color(style.get("highlight"), "&H00000000"),
            _ass_color(outline_color),
            _ass_color(_backdrop_color(style)),
            outline_width,
            alignment,
            margin_v,
        )
    )


def _header(width: int, height: int, style_lines: list[str]) -> list[str]:
    return [
        "[Script Info]",
        "Title: CutDesk text",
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
        *style_lines,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]


def _slide_tag(height: int) -> str:
    y = round(height * 0.80)
    return r"{{\fad(300,300)\move(-200,{},0,{},0,300)}}".format(y, y)


def _shrunk_font_size(name: str, title: str, width: int) -> int:
    font_size = max(32, width // 24)
    available = width - 2 * round(width * 0.10)
    longest = max(
        max((len(line) for line in str(name).splitlines()), default=0),
        max((len(line) for line in str(title).splitlines()), default=0),
    )
    estimated = longest * 0.55 * font_size
    if estimated > available:
        font_size = max(18, int(font_size * available / estimated))
    return font_size


def lower_third(name, title, in_time, out_time, style=None, width=1080, height=1920) -> str:
    resolved = _resolved_style(style)
    font_size = _shrunk_font_size(str(name), str(title), width)
    lines = _header(width, height, [
        _style_line("LowerThird", resolved, font_size, 1, round(height * 0.20)),
    ])
    text = escape_ass_text(name) + "\\N" + escape_ass_text(title)
    lines.append("Dialogue: 0,{},{},LowerThird,,0,0,0,,{}{}".format(
        _ass_timestamp(in_time), _ass_timestamp(out_time), _slide_tag(height), text))
    return "\n".join(lines) + "\n"


def _animated_dialogue_text(text, preset: str, height: int) -> str:
    if preset == "pop":
        return r"{\\fscx0\fscy0\t(0,200,\fscx100\fscy100)}" + escape_ass_text(text)
    if preset == "slide":
        return _slide_tag(height) + escape_ass_text(text)
    if preset == "typewriter":
        return "".join("{\\k20}" + escape_ass_text(ch) for ch in str(text))
    raise ValueError("unsupported preset: {}".format(preset))


def animated_text(text, preset="pop", style=None, width=1080, height=1920) -> str:
    resolved = _resolved_style(style)
    # Validate preset before building anything.
    dialogue_text = _animated_dialogue_text(text, preset, height)
    lines = _header(width, height, [
        _style_line("Animated", resolved, max(32, width // 24), 2, round(height * 0.20)),
    ])
    lines.append("Dialogue: 0,{},{},Animated,,0,0,0,,{}".format(
        _ass_timestamp(0.0), _ass_timestamp(2.0), dialogue_text))
    return "\n".join(lines) + "\n"


def progress_bar(color, height, position="bottom", duration=10.0, frame_width=1080, frame_height=1920) -> str:
    if position == "top":
        y = round(frame_height * 0.05)
    elif position == "bottom":
        y = round(frame_height * 0.80) - height
    else:
        raise ValueError("unsupported position: {}".format(position))
    return "drawbox=x=0:y={}:w=iw*t/{}:h={}:color={}:t=fill".format(
        y, "{:g}".format(float(duration)), height, color)


def build_ass_script(overlays, style=None, width=1080, height=1920) -> str:
    resolved = _resolved_style(style)
    font_size = max(32, width // 24)
    for overlay in overlays or []:
        if isinstance(overlay, dict) and overlay.get("kind") == "lower_third":
            font_size = _shrunk_font_size(str(overlay.get("name", "")), str(overlay.get("title", "")), width)
            break
    lines = _header(width, height, [
        _style_line("LowerThird", resolved, font_size, 1, round(height * 0.20)),
        _style_line("Animated", resolved, max(32, width // 24), 2, round(height * 0.20)),
    ])
    for overlay in overlays or []:
        if not isinstance(overlay, dict):
            continue
        kind = overlay.get("kind")
        if kind == "lower_third":
            start = overlay.get("in", overlay.get("in_time", 0.0))
            end = overlay.get("out", overlay.get("out_time", 0.0))
            text = escape_ass_text(overlay.get("name", "")) + "\\N" + escape_ass_text(overlay.get("title", ""))
            lines.append("Dialogue: 0,{},{},LowerThird,,0,0,0,,{}{}".format(
                _ass_timestamp(start), _ass_timestamp(end), _slide_tag(height), text))
        elif kind == "animated_text":
            start = overlay.get("in", overlay.get("in_time", 0.0))
            end = overlay.get("out", overlay.get("out_time", float(start) + 2.0))
            dialogue_text = _animated_dialogue_text(overlay.get("text", ""), overlay.get("preset", "pop"), height)
            lines.append("Dialogue: 0,{},{},Animated,,0,0,0,,{}".format(
                _ass_timestamp(start), _ass_timestamp(end), dialogue_text))
    return "\n".join(lines) + "\n"
