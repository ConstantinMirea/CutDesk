"""A1759: colour filter construction (LUTs, exposure, saturation, temperature).

No ffmpeg call, no GPU: this module only builds ffmpeg filter strings. Colour
grades the footage before the logo overlay, as declared by STAGE_ORDER.
"""

from __future__ import annotations

from pathlib import Path

STAGE_ORDER = ("color", "overlay")


def lut_dirs() -> list[Path]:
    """Return the configured LUT directories from ``[resources] lut_dirs``."""
    from engine import config as config_module

    value = config_module.get_config().get("resources", {}).get("lut_dirs", [])
    return [Path(entry) for entry in value]


def available_luts(dirs=None) -> list[str]:
    """Return sorted, de-duplicated ``*.cube`` names directly inside each LUT dir."""
    if dirs is None:
        dirs = lut_dirs()
    names = set()
    for directory in dirs:
        directory = Path(directory)
        if not directory.is_dir():
            continue
        for path in directory.glob("*.cube"):
            if path.is_file():
                names.add(path.name)
    return sorted(names)


def find_lut(lut_name) -> Path:
    """Find *lut_name* in the LUT dirs in order, appending ``.cube`` if needed."""
    candidates = [str(lut_name)]
    if not str(lut_name).endswith(".cube"):
        candidates.append(str(lut_name) + ".cube")
    for directory in lut_dirs():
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
    """Return ``"3d"`` or ``"1d"`` from the ``LUT_*_SIZE`` header line."""
    path = Path(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("LUT_3D_SIZE"):
            return "3d"
        if stripped.startswith("LUT_1D_SIZE"):
            return "1d"
        if stripped and not stripped.startswith("#"):
            # Header ends at the first data line.
            break
    raise ValueError(
        "LUT file " + path.name
        + " has no LUT_1D_SIZE or LUT_3D_SIZE header line; add one to make it a valid .cube LUT"
    )


def _escape_path(path) -> str:
    """Escape a path for embedding inside the ffmpeg filter string."""
    return str(path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def apply_lut(target, lut_name) -> str:
    """Build the ``lut3d`` filter fragment applying *lut_name* to *target*."""
    if not isinstance(target, dict):
        raise TypeError(
            "apply_lut target must be the clip or track dict; pass the edit dict from the timeline"
        )
    if not isinstance(lut_name, str) or not lut_name:
        raise ValueError(
            "lut_name is required; pass the name of a .cube file from lut_dirs"
        )
    path = find_lut(lut_name)
    return "lut3d=file='" + _escape_path(path) + "'"


def adjust(exposure=0.0, contrast=1.0, saturation=1.0, temperature=6500.0) -> str:
    """Build an ``eq``/``colortemperature`` filter for the given adjustments."""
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
    """Build ``[video_label]<filters>[out_label]``, colour before overlay."""
    filters = []
    adjusted = adjust(**adjust_params)
    if adjusted != "null":
        filters.append(adjusted)
    if lut_name:
        filters.append(apply_lut({"label": video_label}, lut_name))
    fragment = ",".join(filters) if filters else "null"
    return "[" + video_label + "]" + fragment + "[" + out_label + "]"
