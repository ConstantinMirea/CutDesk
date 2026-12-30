"""A1943: lower thirds, animated text and progress bars as ASS / drawbox filters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from captions.burn import PUBLIC_PLACEHOLDER_STYLE, _ass_color, _ass_timestamp, load_caption_style

__all__ = ["escape_ass_text", "lower_third", "animated_text", "timed_text", "progress_bar", "build_ass_script"]


def escape_ass_text(text) -> str:
    return str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def _style_parts(style: dict[str, Any] | None, width: int, height: int):
    if style is None:
        style = load_caption_style()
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
    alpha = max(0, min(255, round((1.0 - opacity) * 255)))
    back_colour = "&H{}{}".format(
        "{0:02X}".format(alpha),
        _ass_color(str(backdrop.get("color", "#000000")), "&H00000000")[4:],
    )
    return font_name, fill, outline_color, outline_width, back_colour, round(height * 0.20)


def _style_line(name: str, font_name: str, fontsize: int, fill: str, outline_color: str,
                outline_width: int, back_colour: str, margin_v: int, alignment: int) -> str:
    return (
        "Style: {},{},{},{},&H00000000,{},{},0,0,0,0,100,100,0,0,3,{},0,{},"
        "60,60,{},1".format(
            name, font_name, fontsize, _ass_color(fill, "&H00FFFFFF"),
            _ass_color(outline_color), back_colour, outline_width, alignment, margin_v,
        )
    )


def _script_header(title: str, width: int, height: int, style_line: str) -> list[str]:
    return [
        "[Script Info]",
        "Title: {}".format(title),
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
        style_line,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]


def _fade_move_tag(height: int) -> str:
    y = round(height * 0.80)
    return r"\fad(300,300)\move(-200," + str(y) + ",0," + str(y) + ",0,300)"


def _shrink_fontsize(base: int, longest_line: int, width: int) -> int:
    available = width - 2 * round(width * 0.10)
    estimated = longest_line * 0.55 * base
    if estimated > available:
        return max(18, int(base * available / estimated))
    return base


def lower_third(name, title, in_time, out_time, style=None, width=1080, height=1920):
    """A complete ASS script with a single LowerThird dialogue line."""
    font_name, fill, outline_color, outline_width, back_colour, margin_v = _style_parts(style, width, height)
    base_fontsize = max(32, width // 24)
    longest = max(len(str(name)), len(str(title)), 1)
    fontsize = _shrink_fontsize(base_fontsize, longest, width)
    lines = _script_header("CutDesk text", width, height, _style_line(
        "LowerThird", font_name, fontsize, fill, outline_color, outline_width,
        back_colour, margin_v, 1))
    text = _fade_move_tag(height) + "}" + escape_ass_text(name) + r"\N" + escape_ass_text(title)
    # Dialogue text begins with the single-backslash opening tag brace.
    text = "{" + text
    lines.append("Dialogue: 0,{},{},LowerThird,,0,0,0,,{}".format(
        _ass_timestamp(in_time), _ass_timestamp(out_time), text))
    return "\n".join(lines) + "\n"


def _animated_dialogue_text(text: str, preset: str, height: int) -> str:
    if preset == "pop":
        return r"{\fscx0\fscy0\t(0,200,\fscx100\fscy100)}" + escape_ass_text(text)
    if preset == "slide":
        return "{" + _fade_move_tag(height) + "}" + escape_ass_text(text)
    if preset == "typewriter":
        return "".join(r"{\k20}" + escape_ass_text(char) for char in str(text))
    raise ValueError("unsupported preset: {}".format(preset))


def animated_text(text, preset="pop", style=None, width=1080, height=1920):
    """A complete ASS script with a single Animated dialogue line."""
    font_name, fill, outline_color, outline_width, back_colour, margin_v = _style_parts(style, width, height)
    fontsize = max(32, width // 24)
    lines = _script_header("CutDesk text", width, height, _style_line(
        "Animated", font_name, fontsize, fill, outline_color, outline_width,
        back_colour, margin_v, 2))
    dialogue = _animated_dialogue_text(text, preset, height)
    lines.append("Dialogue: 0,0:00:00.00,0:00:02.00,Animated,,0,0,0,,{}".format(dialogue))
    return "\n".join(lines) + "\n"


def _timed_text_dialogue(text, x, y, height):
    x = int(x)
    y = int(y)
    return ("{\\an7\\pos(" + str(x) + "," + str(y) + ")}"
            + escape_ass_text(text))


def timed_text(text, start, end, width=1080, height=1920, x=0, y=0, style=None):
    """A complete ASS script with a single timed Dialogue line.

    The dialogue is shown only over ``start``..``end`` seconds, positioned
    at (``x``, ``y``) on the ``width`` x ``height`` frame. ``text`` is
    escaped with :func:`escape_ass_text` so braces, backslashes and
    newlines survive ASS parsing.
    """
    if float(end) <= float(start):
        raise ValueError("timed_text 'end' must be greater than 'start'")
    font_name, fill, outline_color, outline_width, back_colour, margin_v = _style_parts(style, width, height)
    base_fontsize = max(32, width // 24)
    fontsize = _shrink_fontsize(base_fontsize, max(len(str(text)), 1), width)
    lines = _script_header("CutDesk text", width, height, _style_line(
        "TimedText", font_name, fontsize, fill, outline_color, outline_width,
        back_colour, margin_v, 7))
    dialogue = _timed_text_dialogue(text, x, y, height)
    lines.append("Dialogue: 0,{},{},TimedText,,0,0,0,,{}".format(
        _ass_timestamp(start), _ass_timestamp(end), dialogue))
    return "\n".join(lines) + "\n"


def progress_bar(color, height, position="bottom", duration=10.0, frame_width=1080, frame_height=1920):
    """A drawbox fragment whose width grows with t over ``duration`` seconds."""
    if position == "top":
        y = round(frame_height * 0.05)
    elif position == "bottom":
        y = round(frame_height * 0.80) - height
    else:
        raise ValueError("unsupported position: {}".format(position))
    return "drawbox=x=0:y={}:w=iw*t/{:g}:h={}:color={}:t=fill".format(y, duration, height, color)


def build_ass_script(overlays, style=None, width=1080, height=1920):
    """One complete ASS script with a LowerThird style and one Dialogue per overlay."""
    font_name, fill, outline_color, outline_width, back_colour, margin_v = _style_parts(style, width, height)
    longest = 1
    for item in overlays or []:
        if isinstance(item, dict):
            for key in ("name", "title", "text"):
                longest = max(longest, len(str(item.get(key, ""))))
    base_fontsize = max(32, width // 24)
    fontsize = _shrink_fontsize(base_fontsize, longest, width)
    lines = _script_header("CutDesk text", width, height, _style_line(
        "LowerThird", font_name, fontsize, fill, outline_color, outline_width,
        back_colour, margin_v, 1))
    # timed_text dialogues reference a TimedText style; without a defining
    # Style line in the [V4+ Styles] section libass drops them, so insert it
    # before [Events] (a Style line after [Events] is ignored).
    lines.insert(lines.index("[Events]"), _style_line(
        "TimedText", font_name, fontsize, fill, outline_color, outline_width,
        back_colour, margin_v, 7))
    for item in overlays or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if kind == "lower_third":
            in_time = item.get("in", item.get("in_time", 0))
            out_time = item.get("out", item.get("out_time", 0))
            text = "{" + _fade_move_tag(height) + "}" + escape_ass_text(item.get("name", "")) + r"\N" + escape_ass_text(item.get("title", ""))
            lines.append("Dialogue: 0,{},{},LowerThird,,0,0,0,,{}".format(
                _ass_timestamp(in_time), _ass_timestamp(out_time), text))
        elif kind == "animated_text":
            dialogue = _animated_dialogue_text(item.get("text", ""), item.get("preset", "pop"), height)
            lines.append("Dialogue: 0,0:00:00.00,0:00:02.00,LowerThird,,0,0,0,,{}".format(dialogue))
        elif kind == "timed_text":
            in_time = item.get("in", item.get("in_time", 0))
            out_time = item.get("out", item.get("out_time", 0))
            transform = item.get("transform") if isinstance(item.get("transform"), dict) else {}
            dialogue = _timed_text_dialogue(
                item.get("text", ""),
                transform.get("x", item.get("x", 0)),
                transform.get("y", item.get("y", 0)), height)
            lines.append("Dialogue: 0,{},{},TimedText,,0,0,0,,{}".format(
                _ass_timestamp(in_time), _ass_timestamp(out_time), dialogue))
    return "\n".join(lines) + "\n"
