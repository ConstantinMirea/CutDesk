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


def gain_to_target_filter(gain_db: float, true_peak_dbtp: float = -1.0) -> str:
    """Return a ``volume`` + ``alimiter`` filter applying *gain_db*.

    The limiter caps the true peak at *true_peak_dbtp* minus 0.1 dB of
    headroom, so a correction pass that boosts a loud mix never clips.
    """
    gain = float(gain_db)
    limit = 10 ** ((float(true_peak_dbtp) - 0.1) / 20)
    return f"volume={gain:g}dB,alimiter=limit={limit:g}:level=false"


def measure_export_loudness(path, runner=None) -> dict:
    """Measure an exported file with ``ebur128``.

    Returns ``{"integrated_lufs": ..., "true_peak_dbtp": ..., "silent": bool}``.
    The last ebur128 summary block wins. A silent (``-inf`` integrated)
    programme, a missing summary, or a runner failure reports both values
    as None and ``silent=True``.
    """
    if runner is None:
        runner = subprocess.run
    try:
        result = runner(
            [
                "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                "-filter_complex", "ebur128", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
    output = getattr(result, "stderr", "") or getattr(result, "stdout", "")
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    # ebur128 prints a final Summary block; values after the last "Summary:"
    # win, so per-frame running I: / Peak: lines never shadow the final block.
    summary = output.rpartition("Summary:")[2] if "Summary:" in output else output
    blocks = re.findall(r"Integrated loudness:\s*\n\s*I:\s*(-?[\d.]+|-inf|inf)", summary)
    if not blocks:
        blocks = re.findall(r"I:\s*(-?[\d.]+|-inf|inf)\s*LUFS", summary)
    peak_blocks = re.findall(r"True Peak:\s*\n\s*Peak:\s*(-?[\d.]+|-inf|inf)", summary)
    if not peak_blocks:
        peak_blocks = re.findall(r"Peak:\s*(-?[\d.]+|-inf|inf)\s*dBFS", summary)
    if not blocks or not peak_blocks:
        return {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
    try:
        integrated = float(blocks[-1].strip())
    except (TypeError, ValueError):
        return {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
    if not math.isfinite(integrated):
        return {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
    try:
        true_peak = float(peak_blocks[-1].strip())
    except (TypeError, ValueError):
        return {"integrated_lufs": integrated, "true_peak_dbtp": None, "silent": False}
    if not math.isfinite(true_peak):
        return {"integrated_lufs": integrated, "true_peak_dbtp": None, "silent": False}
    return {"integrated_lufs": integrated, "true_peak_dbtp": true_peak, "silent": False}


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
