"""A1935: ffmpeg quality checks for CutDesk media.

Five checks only: black frames, frozen frames, audio dropout (silence),
audio/video drift and audio clipping. Each check function takes a media
path and returns ``{"name": ..., "passed": bool, "detail": ...}``.
"""

from __future__ import annotations

import json
import re
import subprocess

CHECKS = [
    "check_black",
    "check_frozen",
    "check_audio_dropout",
    "check_av_drift",
    "check_clipping",
]

#: Silence longer than this (seconds) counts as an audio dropout.
DROPOUT_THRESHOLD = 0.5
#: Absolute audio/video duration difference above this (seconds) is drift.
DRIFT_THRESHOLD = 0.5
#: Overall Peak level dB at or above this counts as clipping.
CLIP_PEAK_DB = -0.1


def _run(cmd):
    """Run *cmd* and return the CompletedProcess (stderr captured)."""
    return subprocess.run(
        cmd, check=False, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )


def _result(name, passed, detail):
    return {"name": name, "passed": bool(passed), "detail": str(detail)}


def _pair_intervals(stderr, start_key, end_key):
    """Pair ``start_key``/``end_key`` values found in *stderr* lines.

    ffmpeg prints prefixed single-line pairs such as
    ``[Parsed_blackdetect @ ...] black_start: 0 black_end: 1.2 ...``,
    so each line is searched unanchored (no ``^`` anchor) for both keys.
    A start without an end on the same line is held pending until a
    later line supplies its end.
    """
    start_re = re.compile(re.escape(start_key) + r":\s*([0-9]+(?:\.[0-9]*)?)")
    end_re = re.compile(re.escape(end_key) + r":\s*([0-9]+(?:\.[0-9]*)?)")
    intervals = []
    pending_start = None
    for line in stderr.splitlines():
        start_match = start_re.search(line)
        end_match = end_re.search(line)
        if start_match:
            pending_start = float(start_match.group(1))
        if end_match and pending_start is not None:
            intervals.append((pending_start, float(end_match.group(1))))
            pending_start = None
    if pending_start is not None:
        intervals.append((pending_start, None))
    return intervals


def _format_interval(interval):
    start, end = interval
    if end is None:
        return "{:.3f}-to end".format(start)
    return "{:.3f}-{:.3f}".format(start, end)


def _filter_stderr(path, filter_spec, stream_type):
    proc = _run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
        "-filter:{}".format(stream_type), filter_spec,
        "-an" if stream_type == "v" else "-vn",
        "-f", "null", "-",
    ])
    return proc.stderr or ""


def check_black(path):
    try:
        stderr = _filter_stderr(path, "blackdetect=d=0.2", "v")
    except OSError as exc:
        return _result("check_black", False, "ffmpeg unavailable: {}".format(exc))
    intervals = _pair_intervals(stderr, "black_start", "black_end")
    if intervals:
        return _result(
            "check_black", False,
            "black intervals: {}".format(
                ", ".join(_format_interval(interval) for interval in intervals)),
        )
    return _result("check_black", True, "no black intervals detected")


def check_frozen(path):
    try:
        stderr = _filter_stderr(path, "freezedetect=duration=0.5:noise=0.003", "v")
    except OSError as exc:
        return _result("check_frozen", False, "ffmpeg unavailable: {}".format(exc))
    intervals = _pair_intervals(stderr, "freeze_start", "freeze_end")
    if intervals:
        return _result(
            "check_frozen", False,
            "freeze intervals: {}".format(
                ", ".join(_format_interval(interval) for interval in intervals)),
        )
    return _result("check_frozen", True, "no freeze intervals detected")


def check_audio_dropout(path):
    try:
        stderr = _filter_stderr(path, "silencedetect=noise=-50dB:d=0.5", "a")
    except OSError as exc:
        return _result("check_audio_dropout", False,
                       "ffmpeg unavailable: {}".format(exc))
    intervals = _pair_intervals(stderr, "silence_start", "silence_end")
    long_silences = [(s, e) for s, e in intervals if e is None or e - s >= DROPOUT_THRESHOLD]
    if long_silences:
        return _result(
            "check_audio_dropout", False,
            "silence >= {}s: {}".format(
                DROPOUT_THRESHOLD,
                ", ".join(_format_interval(interval) for interval in long_silences)),
        )
    return _result("check_audio_dropout", True, "no audio dropout detected")


def check_av_drift(path):
    try:
        proc = _run([
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", str(path),
        ])
    except OSError as exc:
        return _result("check_av_drift", False, "ffprobe unavailable: {}".format(exc))
    try:
        payload = json.loads(proc.stdout)
        durations = {}
        for stream in payload.get("streams", []):
            codec_type = stream.get("codec_type")
            if codec_type in ("video", "audio") and "duration" in stream:
                durations[codec_type] = float(stream["duration"])
    except (ValueError, TypeError, KeyError) as exc:
        return _result("check_av_drift", False, "could not probe streams: {}".format(exc))
    if "video" not in durations or "audio" not in durations:
        return _result("check_av_drift", False,
                       "missing audio or video stream duration: {}".format(sorted(durations)))
    drift = abs(durations["video"] - durations["audio"])
    if drift > DRIFT_THRESHOLD:
        return _result(
            "check_av_drift", False,
            "audio/video drift {:.3f}s exceeds {}s".format(drift, DRIFT_THRESHOLD),
        )
    return _result("check_av_drift", True,
                   "audio/video drift {:.3f}s within {}s".format(drift, DRIFT_THRESHOLD))


def check_clipping(path):
    try:
        proc = _run([
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-af", "astats=metadata=1", "-vn", "-f", "null", "-",
        ])
    except OSError as exc:
        return _result("check_clipping", False, "ffmpeg unavailable: {}".format(exc))
    flat_factor = None
    peak_db = None
    in_overall = False
    for line in (proc.stderr or "").splitlines():
        stripped = line.strip()
        # Section headers: a bare "Overall" (after the [Parsed_astats ...]
        # prefix) starts the Overall section; "Channel: N" ends it. Parse
        # only the Overall section -- never per-channel values.
        if re.search(r"\bOverall\s*$", stripped):
            in_overall = True
            continue
        if re.search(r"\bChannel:\s*\d+\s*$", stripped):
            in_overall = False
            continue
        if not in_overall:
            continue
        flat_match = re.search(r"Flat factor:\s*([0-9]+(?:\.[0-9]*)?)", stripped)
        if flat_match:
            flat_factor = float(flat_match.group(1))
        peak_match = re.search(r"Peak level dB:\s*(-?[0-9]+(?:\.[0-9]*)?|-inf)", stripped)
        if peak_match and peak_match.group(1) != "-inf":
            peak_db = float(peak_match.group(1))
    if flat_factor is None and peak_db is None:
        return _result("check_clipping", False, "no Overall astats section found")
    reasons = []
    if flat_factor is not None and flat_factor > 0:
        reasons.append("Overall Flat factor {:.6g} > 0".format(flat_factor))
    if peak_db is not None and peak_db >= CLIP_PEAK_DB:
        reasons.append("Overall Peak level dB {:.3f} >= {}".format(peak_db, CLIP_PEAK_DB))
    if reasons:
        return _result("check_clipping", False, "; ".join(reasons))
    return _result(
        "check_clipping", True,
        "no clipping (Flat factor {}, Peak level dB {})".format(flat_factor, peak_db),
    )


_CHECK_FUNCS = {
    "check_black": check_black,
    "check_frozen": check_frozen,
    "check_audio_dropout": check_audio_dropout,
    "check_av_drift": check_av_drift,
    "check_clipping": check_clipping,
}


def qc(path):
    """Run every check in :data:`CHECKS` order against *path*.

    Returns a dict with ``passed``/``overall`` (overall pass/fail) and a
    per-check breakdown keyed by check name under ``checks`` (also
    exposed as ``results`` as a list in CHECKS order).
    """
    checks = {}
    for name in CHECKS:
        try:
            checks[name] = _CHECK_FUNCS[name](path)
        except Exception as exc:  # a broken check fails, never crashes qc()
            checks[name] = _result(name, False, "check error: {}".format(exc))
    overall = all(item["passed"] for item in checks.values())
    return {
        "passed": overall,
        "overall": overall,
        "checks": checks,
        "results": [checks[name] for name in CHECKS],
    }
