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


def _parse_ebur_value(raw: str):
    """Parse a dB value like ``-14.0 LUFS`` / ``-1.2 dBTP``; -inf -> None."""
    text = raw.strip()
    if text.lower().startswith("-inf"):
        return None
    match = re.match(r"(-?[0-9]*\.?[0-9]+)", text)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _last_ebur_summary_value(output: str, heading: str, value_label: str):
    """Return the last ebur128 summary value under *heading*.

    ffmpeg prints the summary with the value on the following line, e.g.::

        Integrated loudness:
            I:         -23.0 LUFS
        True peak:
            Peak:     -1.2 dBTP

    A single-line form (``Integrated loudness: -23.0 LUFS``) is also
    accepted. Returns ``None`` for ``-inf`` or a missing/non-finite value.
    """
    pattern = (
        rf"{re.escape(heading)}:[ \t]*"
        rf"(?:\n[ \t]*{re.escape(value_label)}:[ \t]*)?"
        rf"(-inf|-?[0-9]*\.?[0-9]+)"
    )
    value = None
    for match in re.finditer(pattern, output):
        value = _parse_ebur_value(match.group(1))
    return value


def measure_export_loudness(media_path, runner=None) -> dict:
    """Measure an exported file with ebur128.

    Returns ``{"integrated_lufs": float | None, "true_peak_dbtp": float | None,
    "silent": bool}`` from the final ebur128 summary. Silent when the summary
    reports ``-inf`` (or no finite integrated value) for the integrated loudness.
    """
    if runner is None:
        runner = subprocess.run
    try:
        result = runner(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(media_path),
             "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True, text=True, check=False,
        )
    except Exception:
        return {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
    output = getattr(result, "stderr", "") or getattr(result, "stdout", "")
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    integrated = _last_ebur_summary_value(output, "Integrated loudness", "I")
    true_peak = _last_ebur_summary_value(output, "True peak", "Peak")
    if integrated is None or true_peak is None or not math.isfinite(integrated) or integrated <= -70.0:
        return {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
    if true_peak is not None and not math.isfinite(true_peak):
        true_peak = None
    return {"integrated_lufs": integrated, "true_peak_dbtp": true_peak, "silent": False}


def gain_to_target_filter(gain_db: float, true_peak_dbtp: float) -> str:
    """Return an ffmpeg -af value: gain then a true-peak limiter.

    The limiter is capped 0.1 dB below the saved true-peak target so a
    correction pass never pushes the peak above it.
    """
    limit = 10 ** ((float(true_peak_dbtp) - 0.1) / 20)
    return f"volume={_number(float(gain_db))}dB,alimiter=limit={limit:g}:level=false"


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
