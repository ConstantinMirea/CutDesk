"""A1759: colour filter construction (LUTs, exposure, saturation).

Builds ffmpeg filter strings only; no ffmpeg call, no subprocess, no GPU.
Colour grading runs before the logo overlay: STAGE_ORDER declares that
order and build_color_stage emits the ``colored`` label that
visual.overlay.build_render_filtergraph then overlays the logo on.
"""

from __future__ import annotations

from pathlib import Path

STAGE_ORDER = ("color", "overlay")


def lut_dirs() -> list[Path]:
    """Return the configured LUT directories; ``[]`` when unset.

    Reads ``[resources] lut_dirs`` via engine.config; never creates folders.
    """
    from engine import config

    value = config.get_config().get("resources", {}).get("lut_dirs", [])
    if not value:
        return []
    return [Path(entry) for entry in value]


def available_luts(dirs=None) -> list[str]:
    """Sorted, de-duplicated ``.cube`` file names directly inside each dir."""
    if dirs is None:
        dirs = lut_dirs()
    names = set()
    for directory in dirs:
        path = Path(directory)
        if not path.is_dir():
            continue
        for entry in path.glob("*.cube"):
            if entry.is_file():
                names.add(entry.name)
    return sorted(names)


def find_lut(lut_name) -> Path:
    """Resolve *lut_name* (with or without ``.cube``) against lut_dirs, in order."""
    for directory in lut_dirs():
        candidates = [lut_name]
        if not str(lut_name).endswith(".cube"):
            candidates.append(str(lut_name) + ".cube")
        for candidate in candidates:
            path = Path(directory) / candidate
            if path.is_file():
                return path
    available = available_luts()
    raise LookupError(
        "LUT '" + str(lut_name) + "' not found in lut_dirs; available LUTs: "
        + (", ".join(available) or "none")
    )


def lut_format(path) -> str:
    """Return ``"3d"`` or ``"1d"`` from a ``.cube`` header line."""
    name = Path(path).name
    for raw_line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("LUT_3D_SIZE"):
            return "3d"
        if line.startswith("LUT_1D_SIZE"):
            return "1d"
        if line[0].isdigit() or line[0] in "+-.":
            break  # data has started before any LUT size header appeared
    raise ValueError(
        "LUT file " + name + " has no LUT_1D_SIZE or LUT_3D_SIZE header line; "
        "add one to make it a valid .cube LUT"
    )


def _escape_path(path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def apply_lut(target, lut_name) -> str:
    """Build a ``lut3d`` filter fragment for the clip/track *target* dict."""
    if not isinstance(target, dict):
        raise TypeError(
            "apply_lut target must be the clip or track dict; "
            "pass the edit dict from the timeline"
        )
    if not isinstance(lut_name, str) or not lut_name:
        raise ValueError(
            "lut_name is required; pass the name of a .cube file from lut_dirs"
        )
    path = find_lut(lut_name)
    return "lut3d=file='" + _escape_path(path) + "'"


def adjust(exposure=0.0, contrast=1.0, saturation=1.0, temperature=6500.0) -> str:
    """Build an ``eq`` / ``colortemperature`` fragment; ``"null"`` at defaults."""
    if contrast <= 0:
        raise ValueError("contrast must be greater than 0; pass 1.0 for no change")
    if saturation < 0:
        raise ValueError("saturation must be 0 or greater; pass 0 for black and white")
    eq_parts = []
    if contrast != 1.0:
        eq_parts.append("contrast={:g}".format(contrast))
    if exposure != 0.0:
        eq_parts.append("gamma={:g}".format(2 ** exposure))
    if saturation != 1.0:
        eq_parts.append("saturation={:g}".format(saturation))
    parts = []
    if eq_parts:
        parts.append("eq=" + ":".join(eq_parts))
    if temperature != 6500.0:
        parts.append("colortemperature=temperature={:g}".format(temperature))
    if not parts:
        return "null"
    return ",".join(parts)


def build_color_stage(video_label="0:v", lut_name=None, out_label="colored", **adjust_params) -> str:
    """Build the colour stage fragment ending in ``[out_label]``."""
    filters = []
    adjusted = adjust(**adjust_params)
    if adjusted != "null":
        filters.append(adjusted)
    if lut_name:
        filters.append(apply_lut({"label": video_label}, lut_name))
    fragment = ",".join(filters) if filters else "null"
    return "[" + video_label + "]" + fragment + "[" + out_label + "]"
