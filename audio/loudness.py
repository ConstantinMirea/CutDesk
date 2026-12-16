"""FFmpeg loudness-normalisation helpers."""

import json
import subprocess
from pathlib import Path


def _format_number(value):
    return format(float(value), "g")


def loudnorm_filter(integrated_lufs=-14.0, true_peak_dbtp=-1.0, lra=11.0):
    """Return the one-pass ffmpeg loudnorm filter for CutDesk targets."""
    return (
        f"loudnorm=I={_format_number(integrated_lufs)}:"
        f"TP={_format_number(true_peak_dbtp)}:LRA={_format_number(lra)}"
    )


def measure_loudness(media_path, runner=None):
    """Measure *media_path* with ffmpeg and return its loudnorm JSON report."""
    if runner is None:
        runner = subprocess.run
    result = runner(
        ["ffmpeg", "-i", str(media_path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
        capture_output=True,
        check=False,
    )
    output = getattr(result, "stderr", b"") or getattr(result, "stdout", b"")
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    start, end = output.find("{"), output.rfind("}")
    if start < 0 or end < start:
        raise ValueError("ffmpeg loudnorm output did not contain JSON")
    report = json.loads(output[start : end + 1])
    for key in ("input_i", "input_tp", "input_lra", "input_thresh"):
        if key in report:
            report[key] = float(report[key])
    return report


def write_loudness_report(report, out_path):
    """Write a loudness measurement report as JSON."""
    Path(out_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
