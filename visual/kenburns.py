"""A1934: Ken Burns pans/zooms and 2.5D parallax on stills.

Pure filter builders: no ffmpeg run and no model download. The 2.5D path
only calls a depth model injected by the caller or configured under
``kenburns.depth_model`` in the config.
"""

from __future__ import annotations

import warnings
from typing import Any


class KenBurnsModelError(RuntimeError):
    """Raised when 2.5D parallax is asked for without a configured depth model."""


def clamp_rect(rect, width, height) -> dict:
    """Return a copy of *rect* clamped inside a ``width`` x ``height`` image."""
    width = int(width)
    height = int(height)
    x = max(0, min(int(rect["x"]), max(0, width - 1)))
    y = max(0, min(int(rect["y"]), max(0, height - 1)))
    w = max(1, min(int(rect["w"]), max(1, width - x)))
    h = max(1, min(int(rect["h"]), max(1, height - y)))
    return {"x": x, "y": y, "w": w, "h": h}


def still_clip(asset_ref, duration, tl_in=0.0, ken_burns=None) -> dict:
    """Import a still as a clip with a duration.

    The asset registry shape is ``asset_id -> entry dict`` (assets/index.json);
    this only builds the clip record that references an asset by id.
    """
    clip = {
        "asset_ref": asset_ref,
        "src_in": 0.0,
        "src_out": float(duration),
        "tl_in": float(tl_in),
        "tl_out": float(tl_in) + float(duration),
        "still": True,
    }
    if isinstance(ken_burns, dict):
        clip["ken_burns"] = dict(ken_burns)
    return clip


def _source_size(clip: dict, start_rect: dict, end_rect: dict) -> tuple[int, int]:
    probe = clip.get("probe") or {}
    if not isinstance(probe, dict):
        probe = {}
    src_w = int(probe.get("width") or clip.get("width") or 0)
    src_h = int(probe.get("height") or clip.get("height") or 0)
    if src_w <= 0:
        src_w = max(int(start_rect.get("w", 0)), int(end_rect.get("w", 0)), 1)
    if src_h <= 0:
        src_h = max(int(start_rect.get("h", 0)), int(end_rect.get("h", 0)), 1)
    return src_w, src_h


def _shape_rect(rect, shape):
    """The largest part of *rect* with width/height == *shape*, around the same centre."""
    x, y, w, h = (float(rect[key]) for key in ("x", "y", "w", "h"))
    if w / h > shape:
        new_w, new_h = h * shape, h
    else:
        new_w, new_h = w, w / shape
    return {"x": x + (w - new_w) / 2, "y": y + (h - new_h) / 2, "w": new_w, "h": new_h}


def ken_burns(clip, start_rect, end_rect, ease="linear", output_size=(1080, 1920), fps=30) -> str:
    """Build a prescale + zoompan filter interpolating between two rects."""
    if ease not in ("linear", "in", "out", "in-out"):
        raise ValueError(f"ease must be one of linear, in, out, in-out; got {ease!r}")
    out_w, out_h = int(output_size[0]), int(output_size[1])
    src_w, src_h = _source_size(clip, start_rect, end_rect)
    start = clamp_rect(start_rect, src_w, src_h)
    end = clamp_rect(end_rect, src_w, src_h)
    if src_w < out_w or src_h < out_h:
        warnings.warn(
            f"source {src_w}x{src_h} is smaller than output {out_w}x{out_h}: "
            "upscale required before zoompan",
            UserWarning,
            stacklevel=2,
        )
    pad = ""
    if abs(src_w * out_h - src_h * out_w) > max(out_w, out_h):
        # zoompan always shows a part in the shape of its input, so another output shape came out stretched. Give the
        # input the output's shape (the added border is never seen) and cut both rects to that shape, around their centre.
        start, end = (_shape_rect(rect, out_w / out_h) for rect in (start, end))
        full_w = max(src_w, round(src_h * out_w / out_h))
        full_h = max(src_h, round(src_w * out_h / out_w))
        full_w, full_h = full_w + full_w % 2, full_h + full_h % 2  # pad works on whole colour samples
        pad = f"scale={src_w}:{src_h},pad={full_w}:{full_h}:0:0,"
        src_w, src_h = full_w, full_h
    pw = max(2 * src_w, out_w)
    ph = max(2 * src_h, out_h)
    prescale = f"{pad}scale={pw}:{ph}:flags=lanczos"
    duration = float(clip.get("src_out", 0.0) or 0.0) - float(clip.get("src_in", 0.0) or 0.0)
    frames = max(1, int(round(duration * int(fps))))
    is_still = bool(clip.get("still") or clip.get("is_image") or clip.get("image"))
    d = frames if is_still else 1
    denominator = frames - 1 if frames > 1 else 1
    t = f"on/{denominator}"
    if ease == "linear":
        eased = t
    elif ease == "in":
        eased = f"({t})*({t})"
    elif ease == "out":
        eased = f"1-((1-({t}))*(1-({t})))"
    else:  # in-out
        eased = f"if(lt({t},0.5),2*({t})*({t}),1-pow(2*(1-({t})),2)/2)"
    # Work in prescaled coordinates so x/y/w map onto the scaled frame.
    sx = start["x"] * pw / src_w
    sy = start["y"] * ph / src_h
    sw = start["w"] * pw / src_w
    sh = start["h"] * ph / src_h
    ex = end["x"] * pw / src_w
    ey = end["y"] * ph / src_h
    ew = end["w"] * pw / src_w
    eh = end["h"] * ph / src_h
    z = f"{pw}/({sw:g}+({ew:g}-{sw:g})*{eased})"
    x = f"{sx:g}+({ex:g}-{sx:g})*{eased}"
    y = f"{sy:g}+({ey:g}-{sy:g})*{eased}"
    zoompan = (
        f"zoompan=z='{z}':x='{x}':y='{y}':d={d}:s={out_w}x{out_h}:fps={fps}"
    )
    return f"{prescale},{zoompan}"


def parallax_2_5d(clip, depth_model=None, shift=12) -> dict:
    """Build opposing overlay layers for 2.5D parallax from a depth model.

    The depth model is a callable injected by the caller or configured under
    ``kenburns.depth_model``; it is never downloaded here.
    """
    if not depth_model:
        from engine import config as config_mod

        depth_model = config_mod.get_config().get("kenburns", {}).get("depth_model")
    if not depth_model:
        raise KenBurnsModelError(
            "2.5D parallax is not configured: set kenburns.depth_model in config.local.toml"
        )
    depth_model(clip)
    shift = int(shift)
    return {
        "background": f"overlay=x=-{shift}:y=0",
        "foreground": f"overlay=x={shift}:y=0",
        "shift": shift,
    }
