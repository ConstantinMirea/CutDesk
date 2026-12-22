"""Filter-string builders for stabilise, denoise and sharpen."""

from pathlib import Path

import tempfile

from engine.probe import run_command


def _escape_filter_path(path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def detect_support(runner=None):
    if runner is None:
        runner = run_command
    output = runner(["ffmpeg", "-hide_banner", "-filters"])
    names = set(output.split())
    return {
        "vidstab": "vidstabdetect" in names and "vidstabtransform" in names,
        "deshake": "deshake" in names,
        "hqdn3d": "hqdn3d" in names,
        "nlmeans": "nlmeans" in names,
        "unsharp": "unsharp" in names,
        "cas": "cas" in names,
    }


def stabilise(clip, transforms_path=None, support=None, runner=None) -> dict:
    if (
        not isinstance(clip, dict)
        or not clip.get("width")
        or not clip.get("height")
        or clip["width"] <= 0
        or clip["height"] <= 0
    ):
        raise ValueError("clip needs width and height")
    support = support if support is not None else detect_support(runner)
    if not support["vidstab"]:
        return {
            "mode": "deshake",
            "pass1_filter": "",
            "pass2_filter": "deshake",
            "transforms_path": str(transforms_path or ""),
            "note": "libvidstab not available in this ffmpeg build; using deshake fallback",
        }
    transforms_path = transforms_path or str(
        Path(tempfile.gettempdir()) / ("cutdesk-" + (clip.get("asset_id") or "clip") + ".trf")
    )
    rescale = (
        ",scale=" + str(clip["width"]) + ":" + str(clip["height"])
        + ":force_original_aspect_ratio=increase,crop="
        + str(clip["width"]) + ":" + str(clip["height"])
    )
    pass1_filter = "vidstabdetect=shakiness=5:accuracy=15:result=" + _escape_filter_path(transforms_path)
    pass2_filter = "vidstabtransform=input=" + _escape_filter_path(transforms_path) + ":zoom=1" + rescale
    return {
        "mode": "vidstab",
        "pass1_filter": pass1_filter,
        "pass2_filter": pass2_filter,
        "transforms_path": str(transforms_path),
        "note": "two-pass vidstab stabilisation",
    }


def denoise(level="medium", support=None, runner=None) -> str:
    if level == "light":
        return "hqdn3d=1.5:1.5:6:6"
    if level == "medium":
        return "hqdn3d=2:2:8:8"
    if level != "strong":
        raise ValueError("level must be one of light, medium, strong")
    support = support if support is not None else detect_support(runner)
    if support["nlmeans"]:
        return "nlmeans=s=1.5:p=7:r=15"
    return "hqdn3d=3:3:10:10"


def sharpen(strength="medium", support=None, runner=None) -> str:
    amounts = {"light": 0.5, "medium": 0.8, "strong": 1.2}
    if strength not in amounts:
        raise ValueError("strength must be one of light, medium, strong")
    amount = amounts[strength]
    support = support if support is not None else detect_support(runner)
    if support["cas"]:
        return "cas=" + format(amount, "g")
    return "unsharp=5:5:" + format(amount, "g") + ":5:5:0.0"
