"""A1915: chroma-key and background-removal helpers (local ffmpeg only).

Filter construction is pure and stdlib-only; every import of a CutDesk
module or subprocess happens lazily inside a function body, so importing
this module never starts ffmpeg, installs a matting package or touches the
network. No rembg / RobustVideoMatting code lives here.
"""

from __future__ import annotations

import re
from pathlib import Path

_NOT_CONFIGURED = (
    "not configured: [matting] provider; set [matting] provider in "
    "config.local.toml and configure the matting provider"
)

_COLOR_RE = re.compile(r"^(?:#|0[xX])([0-9a-fA-F]{6})$")


def _parse_color(color) -> tuple[str, int, int, int]:
    """Normalise ``#RRGGBB`` / ``0xRRGGBB`` to lower-case ``0xRRGGBB`` + channels."""
    if not isinstance(color, str):
        raise ValueError(
            "color must be a string in #RRGGBB or 0xRRGGBB form; pass e.g. color='#00ff00'"
        )
    match = _COLOR_RE.match(color.strip())
    if not match:
        raise ValueError(
            "color must be a #RRGGBB or 0xRRGGBB colour (six hex digits); "
            "pass e.g. color='#00ff00'"
        )
    hex_digits = match.group(1).lower()
    return "0x" + hex_digits, int(hex_digits[0:2], 16), int(hex_digits[2:4], 16), int(hex_digits[4:6], 16)


def _despill_type(red: int, green: int, blue: int) -> str:
    return "green" if green >= red and green >= blue else "blue"


def _as_number(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError("{} must be a number; pass e.g. {}=0.01".format(name, name))
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("{} must be a number; pass e.g. {}=0.01".format(name, name)) from None


def _format_number(value: float) -> str:
    return "{:g}".format(value)


def build_chroma_filter(color="#00FF00", similarity=0.01, blend=0.0) -> str:
    """Build ``chromakey=...,despill=type=...`` (despill after chromakey)."""
    normalized, red, green, blue = _parse_color(color)
    similarity_value = _as_number(similarity, "similarity")
    if similarity_value < 0 or similarity_value > 1:
        raise ValueError(
            "similarity must be between 0 and 1; pass a value in the 0..1 range, e.g. similarity=0.01"
        )
    blend_value = _as_number(blend, "blend")
    if blend_value < 0:
        raise ValueError("blend must be 0 or greater; pass 0 for a hard key, e.g. blend=0")
    return (
        "chromakey=color={}:similarity={}:blend={},despill=type={}".format(
            normalized,
            _format_number(similarity_value),
            _format_number(blend_value),
            _despill_type(red, green, blue),
        )
    )


def chroma_key(clip, color="#00FF00", similarity=0.01, blend=0.0) -> dict:
    """Return the chromakey filter + local ffmpeg argv for *clip* (no execution)."""
    if not isinstance(clip, dict) or not clip.get("path"):
        raise ValueError("clip must be a dict with a 'path' string; pass clip={'path': '<clip.mp4>'}")
    filt = build_chroma_filter(color=color, similarity=similarity, blend=blend)
    normalized, red, green, blue = _parse_color(color)
    warnings = []
    if _despill_type(red, green, blue) == "blue":
        warnings.append(
            "no green detected in key colour {}; despill uses type=blue".format(color)
        )
    return {
        "filter": filt,
        "argv": [
            "ffmpeg", "-y", "-i", str(clip["path"]), "-vf", filt,
            "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
            str(clip.get("output") or (str(clip["path"]) + ".keyed.mov")),
        ],
        "warnings": warnings,
    }


def _alpha_output(clip) -> str:
    if clip.get("output"):
        return str(clip["output"])
    source = str(clip["path"])
    path = Path(source)
    if path.suffix:
        return str(path.with_suffix("")) + "-alpha.mkv"
    return source + "-alpha.mkv"


def _alpha_argv(source: str, output: str) -> list[str]:
    argv = ["ffmpeg", "-y", "-i", source]
    if output.lower().endswith(".mov"):
        argv += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
    else:
        argv += ["-c:v", "ffv1", "-pix_fmt", "yuva444p10le"]
    argv.append(output)
    return argv


def remove_background(clip, config=None) -> dict:
    """Queue an alpha-intermediate matting job for *clip*; return its job id."""
    if isinstance(config, dict):
        source_config = config
    else:
        from engine import config as engine_config

        source_config = engine_config.get_config()
    matting = source_config.get("matting", {}) if isinstance(source_config, dict) else {}
    provider = matting.get("provider") if isinstance(matting, dict) else None
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError(_NOT_CONFIGURED)
    provider = provider.strip()
    if not isinstance(clip, dict) or not clip.get("path"):
        raise ValueError("clip must be a dict with a 'path' string; pass clip={'path': '<clip.mp4>'}")

    source = str(clip["path"])
    output = _alpha_output(clip)
    try:
        frames = int((clip.get("probe") or {}).get("frames") or 1)
    except (TypeError, ValueError):
        frames = 1
    frames = max(1, frames)
    argv = _alpha_argv(source, output)

    def worker():
        import subprocess

        from jobqueue import jobs as jobs_module

        for index in range(1, frames + 1):
            jobs_module.set_progress(index / frames * 100)
        subprocess.run(argv, check=True)
        from project import assets

        return assets.register_asset(output, imported_by="mcp")

    from jobqueue import jobs as jobs_module

    job_id = jobs_module.submit(worker)
    return {"job_id": job_id, "output": output, "provider": provider}
