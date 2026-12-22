"""Picture-in-picture and split-screen layout plans (A1941).

Rectangles are placed inside a 5% safe zone on every side of the frame.
Plans are plain dicts: ``{"frame_width", "frame_height", "duration",
"cells": [...]}`` where each cell carries its clip and rectangle. Cells
preserve input order, bottom layer first and top layer last.
"""

from __future__ import annotations

from typing import Any

SAFE_MARGIN_FRACTION = 0.05

_PIP_POSITIONS = ("top-right", "top-left", "bottom-right", "bottom-left", "center")
_SPLIT_LAYOUTS = ("h2", "v2", "grid4")


def safe_margins(frame_width, frame_height):
    return (round(SAFE_MARGIN_FRACTION * frame_width), round(SAFE_MARGIN_FRACTION * frame_height))


def pip(clip, position, scale, border, radius, frame_width=1920, frame_height=1080):
    if position not in _PIP_POSITIONS:
        raise ValueError(f"unknown pip position: {position!r}")
    if not 0 < scale <= 1:
        raise ValueError(f"scale must satisfy 0 < scale <= 1, got {scale!r}")
    if border < 0:
        raise ValueError(f"border must be >= 0, got {border!r}")
    if radius < 0:
        raise ValueError(f"radius must be >= 0, got {radius!r}")
    width = round(frame_width * scale)
    height = round(clip["height"] * width / clip["width"])
    mx, my = safe_margins(frame_width, frame_height)
    if width > frame_width - 2 * mx or height > frame_height - 2 * my:
        raise ValueError("scale leaves the safe zone")
    if radius > min(width, height) // 2:
        raise ValueError(f"radius must be <= min(width, height) // 2, got {radius!r}")
    if position == "top-right":
        x, y = frame_width - mx - width, my
    elif position == "top-left":
        x, y = mx, my
    elif position == "bottom-right":
        x, y = frame_width - mx - width, frame_height - my - height
    elif position == "bottom-left":
        x, y = mx, frame_height - my - height
    else:  # center
        x, y = round((frame_width - width) / 2), round((frame_height - height) / 2)
    return {
        "frame_width": frame_width,
        "frame_height": frame_height,
        "duration": float(clip.get("duration", 0.0)),
        "cells": [
            {
                "clip": clip,
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "border": int(border),
                "radius": int(radius),
            }
        ],
    }


def split_screen(clips, layout="h2", frame_width=1920, frame_height=1080, loop=False):
    if layout not in _SPLIT_LAYOUTS:
        raise ValueError(f"unknown split layout: {layout!r}")
    required = 4 if layout == "grid4" else 2
    if len(clips) != required:
        raise ValueError(f"layout '{layout}' requires {required} clips, got {len(clips)}")
    mx, my = safe_margins(frame_width, frame_height)
    uw = frame_width - 2 * mx
    vh = frame_height - 2 * my
    if layout == "h2":
        w = uw // 2
        rects = [(mx + i * w, my, w if i == 0 else uw - w, vh) for i in range(2)]
    elif layout == "v2":
        h = vh // 2
        rects = [(mx, my + i * h, uw, h if i == 0 else vh - h) for i in range(2)]
    else:  # grid4, row-major
        w, h = uw // 2, vh // 2
        rects = [
            (mx + (i % 2) * w, my + (i // 2) * h,
             w if i % 2 == 0 else uw - w, h if i // 2 == 0 else vh - h)
            for i in range(4)
        ]
    durs = [float(c.get("duration", 0.0)) for c in clips]
    layout_duration_mode = "shortest"
    duration = max(durs) if (loop or layout_duration_mode == "longest") else min(durs)
    cells = [
        {
            "clip": clip,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "loop": bool(loop and float(clip.get("duration", 0.0)) < duration),
        }
        for clip, (x, y, width, height) in zip(clips, rects)
    ]
    return {
        "frame_width": frame_width,
        "frame_height": frame_height,
        "layout": layout,
        "duration": duration,
        "cells": cells,
    }


def sample_pixel(plan, x, y, colors):
    result = None
    for cell in plan.get("cells", []):
        if cell["x"] <= x < cell["x"] + cell["width"] and cell["y"] <= y < cell["y"] + cell["height"]:
            result = colors[cell["clip"]["id"]]
    return result
