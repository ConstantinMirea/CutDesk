"""FFmpeg loudness normalisation helpers."""

import json
import re
import subprocess
from pathlib import Path


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def loudnorm_filter(
    integrated_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
    lra: float = 11.0,
) -> str:
    """Return the one-pass FFmpeg loudnorm filter with CutDesk targets."""
    return (
        f"loudnorm=I={_number(integrated_lufs)}:TP={_number(true_peak_dbtp)}:"
        f"LRA={_number(lra)}"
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
        raise ValueError("ffmpeg loudnorm output did not contain measurement JSON")
    report = json.loads(matches[-1])
    for key in ("input_i", "input_tp", "input_lra", "input_thresh"):
        if key in report:
            report[key] = float(report[key])
    return report


def write_loudness_report(report: dict, out_path) -> None:
    """Persist a loudness measurement report as UTF-8 JSON."""
    Path(out_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
