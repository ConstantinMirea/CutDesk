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
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        if key in report:
            report[key] = float(report[key])
    return report


def _parse_ebur128_summary(text: str) -> tuple[float, float] | None:
    """Return (integrated LUFS, true peak dBTP) from the LAST ebur128 summary.

    The Summary block (printed once at EOF, after the per-frame stats) carries
    the whole-programme integrated loudness and the True Peak; earlier
    per-frame blocks share the same I:/Peak: labels, so only the text after
    the last "Summary" marker is read. Returns None when no summary is present.
    """
    text = text or ""
    index = text.rfind("Summary")
    segment = text[index:] if index != -1 else text
    integrated = re.findall(r"(?<![A-Za-z])I:\s*(-?[\d.]+|-inf)\s+LUFS", segment)
    if not integrated:
        return None
    peaks = re.findall(r"True Peak:\s*(-?[\d.]+|-inf)\s+dBFS", segment)
    if not peaks:
        peaks = re.findall(r"(?<!True )Peak:\s*(-?[\d.]+|-inf)\s+dBFS", segment)
    if not peaks:
        return None

    def _to_float(raw: str) -> float:
        return float("-inf") if raw == "-inf" else float(raw)

    return _to_float(integrated[-1]), _to_float(peaks[-1])


def measure_export_loudness(media_path, runner=None) -> dict:
    """Measure the exported file with ebur128; silent-safe.

    Returns {"integrated_lufs": float, "true_peak_dbtp": float} for a finite
    mix, or {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
    when the mix is silent (-inf integrated) or the measurement fails for any
    reason (missing JSON, runner exception, no summary block).
    """
    silent = {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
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
        return dict(silent)
    output = getattr(result, "stderr", "") or getattr(result, "stdout", "")
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    parsed = _parse_ebur128_summary(output)
    if parsed is None:
        return dict(silent)
    integrated, peak = parsed
    if not math.isfinite(integrated):
        return dict(silent)
    return {
        "integrated_lufs": float(integrated),
        "true_peak_dbtp": float(peak),
        "silent": False,
    }


def gain_to_target_filter(gain_db: float, true_peak_dbtp: float = -1.0) -> str:
    """Audio filter applying *gain_db* and capping the true peak.

    The alimiter limit is *true_peak_dbtp* minus 0.1 dB of headroom, so the
    corrected export stays at or below the saved true-peak target.
    """
    limit_linear = 10 ** ((float(true_peak_dbtp) - 0.1) / 20.0)
    limit = str(int(limit_linear)) if float(limit_linear).is_integer() else str(limit_linear)
    return f"volume={float(gain_db):g}dB,alimiter=limit={limit}"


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
