"""A1759: colour filter construction (LUTs, exposure, saturation).

Filter-string construction only: no ffmpeg call, no subprocess, no GPU.
Colour grades the footage before the logo overlay is applied, so
``STAGE_ORDER`` declares colour first and the ``colored`` output label is
the ``video_label`` the overlay stage then consumes.
"""

from __future__ import annotations

from pathlib import Path

STAGE_ORDER = ("color", "overlay")


def lut_dirs() -> list[Path]:
    """Configured LUT directories from ``[resources] lut_dirs`` ([] unset)."""
    from engine import config

    value = config.get_config().get("resources", {}).get("lut_dirs", []) or []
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
    """Resolve *lut_name* in ``lut_dirs`` order, adding ``.cube`` if needed."""
    candidates = [lut_name] if str(lut_name).endswith(".cube") else [lut_name, str(lut_name) + ".cube"]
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
    """Return ``"3d"`` or ``"1d"`` from a ``.cube`` header size line."""
    name = Path(path).name
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("LUT_3D_SIZE"):
                return "3d"
            if stripped.startswith("LUT_1D_SIZE"):
                return "1d"
            if stripped[0].isdigit() or stripped[0] in "+-.":
                break
    raise ValueError(
        "LUT file " + name + " has no LUT_1D_SIZE or LUT_3D_SIZE header line; add one to make it a valid .cube LUT"
    )


def _escape_path(path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def apply_lut(target, lut_name) -> str:
    """Build a ``lut3d`` fragment applying *lut_name* to the *target* dict."""
    if not isinstance(target, dict):
        raise TypeError("apply_lut target must be the clip or track dict; pass the edit dict from the timeline")
    if not isinstance(lut_name, str) or not lut_name:
        raise ValueError("lut_name is required; pass the name of a .cube file from lut_dirs")
    path = find_lut(lut_name)
    return "lut3d=file='" + _escape_path(path) + "'"


def adjust(exposure=0.0, contrast=1.0, saturation=1.0, temperature=6500.0) -> str:
    """Build an ``eq``/``colortemperature`` fragment, or ``"null"`` at defaults."""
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
    return ",".join(parts) if parts else "null"


def build_color_stage(video_label="0:v", lut_name=None, out_label="colored", **adjust_params) -> str:
    """Build the colour stage fragment ending in ``[out_label]``."""
    filters = []
    adjustment = adjust(**adjust_params)
    if adjustment != "null":
        filters.append(adjustment)
    if lut_name:
        filters.append(apply_lut({"label": video_label}, lut_name))
    return "[" + video_label + "]" + (",".join(filters) if filters else "null") + "[" + out_label + "]"
