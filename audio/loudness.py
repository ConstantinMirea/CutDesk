"""FFmpeg loudness normalisation helpers."""

import json
import math
import re
import subprocess
from pathlib import Path


def _number(value: float) -> str:
    return str(int(float(value))) if float(value).is_integer() else str(value)


TARGETS = {
    "default": {"integrated_lufs": -14.0, "true_peak_dbtp": -1.0, "lra": 11.0},
    "shorts": {"integrated_lufs": -14.0, "true_peak_dbtp": -1.0, "lra": 11.0},
    "reels": {"integrated_lufs": -14.0, "true_peak_dbtp": -1.0, "lra": 11.0},
    "tiktok": {"integrated_lufs": -14.0, "true_peak_dbtp": -1.0, "lra": 11.0},
}

MEASURED_KEYS = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")


def loudness_targets(preset=None) -> dict:
    """Return a copy of the CutDesk loudness targets for *preset*."""
    name = preset or "default"
    if name not in TARGETS:
        raise ValueError(f"unknown preset '{name}'; expected default, shorts, reels, tiktok")
    return dict(TARGETS[name])


def loudnorm_filter(
    integrated_lufs: float = None,
    true_peak_dbtp: float = None,
    lra: float = None,
    measured: dict = None,
    preset: str = None,
) -> str:
    """Return the one- or two-pass FFmpeg loudnorm filter with CutDesk targets."""
    targets = loudness_targets(preset)
    targets["integrated_lufs"] = integrated_lufs if integrated_lufs is not None else targets["integrated_lufs"]
    targets["true_peak_dbtp"] = true_peak_dbtp if true_peak_dbtp is not None else targets["true_peak_dbtp"]
    targets["lra"] = lra if lra is not None else targets["lra"]
    if measured is None:
        return (
            f"loudnorm=I={_number(targets['integrated_lufs'])}:"
            f"TP={_number(targets['true_peak_dbtp'])}:LRA={_number(targets['lra'])}"
        )
    missing = [key for key in MEASURED_KEYS if key not in measured]
    if missing:
        raise ValueError(
            "loudness measurement is missing " + ", ".join(missing)
            + "; expected keys " + ", ".join(MEASURED_KEYS)
        )
    return (
        f"loudnorm=I={_number(targets['integrated_lufs'])}:"
        f"TP={_number(targets['true_peak_dbtp'])}:LRA={_number(targets['lra'])}:"
        f"measured_I={_number(measured['input_i'])}:measured_TP={_number(measured['input_tp'])}:"
        f"measured_LRA={_number(measured['input_lra'])}:measured_thresh={_number(measured['input_thresh'])}:"
        f"offset={_number(measured['target_offset'])}:linear=true"
    )


def measure_loudness(media_path, runner=None) -> dict:
    """Measure FFmpeg loudnorm input values and return the parsed JSON object."""
    if runner is None:
        runner = subprocess.run
    result = runner(
        [
            "ffmpeg", "-hide_banner", "-i", str(media_path), "-af",
            f"{loudnorm_filter()}:print_format=json", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    output = getattr(result, "stderr", "") or getattr(result, "stdout", "")
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    matches = re.findall(r"\{\s*\"input_i\".*?\}", output, flags=re.DOTALL)
    if not matches:
        returncode = getattr(result, "returncode", None)
        raise ValueError(
            f"ffmpeg loudnorm output did not contain measurement JSON (exit {returncode}): "
            f"{output[-200:]}"
        )
    report = json.loads(matches[-1])
    for key in ("input_i", "input_tp", "input_lra", "input_thresh"):
        if key in report:
            report[key] = float(report[key])
    return report


def _silent_export_loudness() -> dict:
    return {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def measure_export_loudness(media_path, runner=None) -> dict:
    """Measure an exported file with ebur128; last Summary block wins.

    Returns {"integrated_lufs", "true_peak_dbtp", "silent"}. A -inf integrated
    value, missing output, or a runner failure means the file is treated as
    silent: both values are None and silent is True.
    """
    if runner is None:
        runner = subprocess.run
    try:
        result = runner(
            [
                "ffmpeg", "-hide_banner", "-i", str(media_path), "-vn",
                "-af", "ebur128=peak=true", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return _silent_export_loudness()
    output = getattr(result, "stderr", "") or getattr(result, "stdout", "")
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    sections = output.split("Summary:")
    if len(sections) < 2:
        return _silent_export_loudness()
    block = sections[-1]
    integrated_match = re.search(r"(?:Integrated|I):\s*(-?[\d.]+|-inf)\s*LUFS", block)
    if not integrated_match or integrated_match.group(1) == "-inf":
        return _silent_export_loudness()
    try:
        integrated = float(integrated_match.group(1))
    except ValueError:
        return _silent_export_loudness()
    if not math.isfinite(integrated):
        return _silent_export_loudness()
    true_peak = None
    peak_match = re.search(r"True Peak:\s*(-?[\d.]+|-inf)\s*dBTP", block)
    if peak_match and peak_match.group(1) != "-inf":
        try:
            candidate = float(peak_match.group(1))
        except ValueError:
            candidate = None
        if candidate is not None and math.isfinite(candidate):
            true_peak = candidate
    return {"integrated_lufs": integrated, "true_peak_dbtp": true_peak, "silent": False}


def gain_to_target_filter(gain_db: float, true_peak_dbtp: float = -1.0) -> str:
    """Volume gain plus a true-peak limiter capped 0.1 dB under the target."""
    gain = float(gain_db)
    peak = float(true_peak_dbtp)
    if not math.isfinite(gain) or not math.isfinite(peak):
        raise ValueError("loudness gain and true-peak target must be finite")
    limit = peak - 0.1
    return f"volume={_number(gain)}dB,alimiter=limit={_number(limit)}:level=false"


def make_loudness_report(input_measured: dict, output_measured: dict, preset: str = None) -> dict:
    """Build a loudness report carrying input and output measurements."""
    return {
        "preset": preset or "default",
        "targets": loudness_targets(preset),
        "input": dict(input_measured),
        "output": dict(output_measured),
    }


def write_loudness_report(report: dict, out_path, output_measured: dict = None) -> None:
    """Persist a loudness measurement report as UTF-8 JSON."""
    payload = dict(report)
    if "input" not in payload:
        payload["input"] = {key: value for key, value in report.items() if key.startswith("input_")}
    if output_measured is not None:
        payload["output"] = dict(output_measured)
    Path(out_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
