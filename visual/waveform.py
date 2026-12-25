"""The animated audio waveform on the picture: settings, place and ffmpeg filters.

The settings are saved as ``render_settings["waveform"]`` in pixels of the project's own frame (``frame``). Another
output size gets the same waveform scaled with the picture, so a small preview shows what the finished video shows.
"""

from __future__ import annotations

import math
import re

MODES = ("cline", "line", "point", "p2p")
SCALES = ("sqrt", "lin", "cbrt", "log")
POSITIONS = ("bottom-right", "bottom-center", "bottom-left", "center", "top-right", "top-center", "top-left")
#: These sources are valid before the project has such a track.
STANDARD_SOURCES = ("mix", "voice", "music")
DEFAULTS = {"source": "mix", "width": 820, "height": 110, "mode": "cline", "colors": "0x00D4FF|0xFFB300",
            "scale": "sqrt", "opacity": 0.92}
# A colour goes into the filtergraph as it is, so nothing but a colour may pass.
_COLOR = re.compile(r"^(?:[A-Za-z]{2,30}|(?:0x|#)[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?)(?:@(?:0(?:\.\d+)?|1(?:\.0+)?))?$")


def _number(value, key: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if isinstance(value, bool) or not math.isfinite(number):
        raise ValueError("waveform_overlay: '{}' must be a number, got {!r}".format(key, value))
    return number


def _pixels(value, key: str) -> int:
    number = _number(value, key)
    if number != int(number):
        raise ValueError("waveform_overlay: '{}' must be whole pixels, got {!r}".format(key, value))
    return int(number)


def _choice(value, key: str, allowed) -> str:
    if value not in allowed:
        raise ValueError("waveform_overlay: unknown {} '{}'; use one of {}".format(key, value, ", ".join(allowed)))
    return value


def place(position: str, width: int, height: int, frame_width: int, frame_height: int) -> tuple[int, int]:
    """Top-left corner for a named position. 820x110 at bottom-right of 1920x1080 is 1052, 932."""
    unit = min(frame_width, frame_height) / 1080
    side, edge = round(48 * unit), round(38 * unit)
    if frame_height > frame_width:
        edge = round(frame_height * 0.125)  # phone apps draw their buttons over the ends of a portrait video
    row, _, column = position.partition("-")
    x = {"left": side, "right": frame_width - width - side}.get(column, (frame_width - width) // 2)
    y = {"top": edge, "bottom": frame_height - height - edge}.get(row, (frame_height - height) // 2)
    return x, y


def make_settings(args: dict, frame: tuple[int, int], track_names=()) -> dict:
    """Check the tool arguments and return the settings to save. Raises ValueError that says what to change."""
    values = {key: args[key] if args.get(key) is not None else default for key, default in DEFAULTS.items()}
    frame_width, frame_height = frame
    source = str(values["source"])
    allowed = list(dict.fromkeys([*STANDARD_SOURCES, *track_names]))
    _choice(source, "source", allowed)
    width, height = _pixels(values["width"], "width"), _pixels(values["height"], "height")
    if width < 16 or height < 16:
        raise ValueError("waveform_overlay: width and height must be at least 16 pixels")
    default_position = "bottom-center" if frame_height > frame_width else "bottom-right"
    position = _choice(str(args.get("position") or default_position), "position", POSITIONS)
    x, y = place(position, width, height, frame_width, frame_height)
    if args.get("x") is not None:
        x = _pixels(args["x"], "x")
    if args.get("y") is not None:
        y = _pixels(args["y"], "y")
    if x < 0 or y < 0 or x + width > frame_width or y + height > frame_height:
        raise ValueError(
            "waveform_overlay: {}x{} at x={}, y={} does not fit in the {}x{} picture of this project; make it smaller, "
            "move it, or leave out x and y".format(width, height, x, y, frame_width, frame_height))
    colors = str(values["colors"])
    parts = colors.split("|")
    if not all(_COLOR.match(part) for part in parts):
        raise ValueError("waveform_overlay: colors '{}' is not a list of colours; write them like "
                         "0x00D4FF|0xFFB300 or white|red".format(colors))
    opacity = _number(values["opacity"], "opacity")
    if not 0 <= opacity <= 1:
        raise ValueError("waveform_overlay: opacity must be between 0 and 1")
    settings = {
        "source": source, "width": width, "height": height, "x": x, "y": y,
        "mode": _choice(str(values["mode"]), "mode", MODES), "colors": "|".join(p.replace("#", "0x") for p in parts),
        "scale": _choice(str(values["scale"]), "scale", SCALES), "opacity": opacity,
        "frame": [frame_width, frame_height],
    }
    for key in ("start", "end"):
        if args.get(key) is not None:
            settings[key] = _number(args[key], key)
            if settings[key] < 0:
                raise ValueError("waveform_overlay: '{}' cannot be negative".format(key))
    if settings.get("end") is not None and settings["end"] <= settings.get("start", 0.0):
        raise ValueError("waveform_overlay: 'end' must be greater than 'start'")
    return settings


def box(settings: dict, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    """(width, height, x, y) of the waveform on a frame of this size."""
    own_width, own_height = settings.get("frame") or (frame_width, frame_height)
    across, down = frame_width / own_width, frame_height / own_height
    size = min(across, down)
    width, height = max(2, round(settings["width"] * size)), max(2, round(settings["height"] * size))
    x, y = round(settings["x"] * across), round(settings["y"] * down)
    return width, height, max(0, min(x, frame_width - width)), max(0, min(y, frame_height - height))


def build_filters(settings: dict, frame_width: int, frame_height: int, fps: float, start=None, end=None) -> tuple[str, str]:
    """(audio to picture, overlay options). *start* and *end* are seconds of the finished video."""
    width, height, x, y = box(settings, frame_width, frame_height)
    wave = ("aformat=channel_layouts=stereo,showwaves=s={}x{}:mode={}:rate={:g}:colors={}:scale={}:draw=full,"
            "format=rgba,colorchannelmixer=aa={:g}").format(
                width, height, settings["mode"], fps, settings["colors"], settings["scale"], settings["opacity"])
    # eof_action=pass: when the sound ends before the picture, the last wave must not stand still on the screen.
    overlay = "overlay=x={}:y={}:eof_action=pass".format(x, y)
    if start is not None and end is not None:
        overlay += ":enable='between(t,{:g},{:g})'".format(start, end)
    elif start is not None:
        overlay += ":enable='gte(t,{:g})'".format(start)
    elif end is not None:
        overlay += ":enable='lte(t,{:g})'".format(end)
    return wave, overlay


def shift(settings: dict, start: float, end: float) -> dict | None:
    """The settings for the part start..end of the timeline, or None when the waveform is not visible in it."""
    moved = dict(settings)
    if settings.get("start") is not None:
        if settings["start"] >= end:
            return None
        moved["start"] = max(0.0, settings["start"] - start)
    if settings.get("end") is not None:
        if settings["end"] <= start:
            return None
        moved["end"] = settings["end"] - start
    return moved
