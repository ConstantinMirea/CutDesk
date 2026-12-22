"""A1935: ffmpeg quality checks for CutDesk media.

Five checks only: black frames, frozen frames, audio dropout (silence),
audio/video drift and audio clipping. Each check function takes a media
path and returns ``{"name": ..., "passed": bool, "detail": ...}``.
"""

from __future__ import annotations

import json
import math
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
#: Absolute lip-sync offset above this (ms) fails check_lip_sync.
LIP_SYNC_TOLERANCE_MS = 80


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


def check_garbled_text(path, ocr=None, judge=None):
    if ocr is None or judge is None:
        result = _result("check_garbled_text", False,
                         "not configured: ocr and judge are required")
        result["skipped"] = True
        return result
    try:
        text = ocr(path)
    except Exception as exc:
        result = _result("check_garbled_text", False,
                         "ocr error: {}".format(exc))
        result["skipped"] = True
        return result
    if not text or not str(text).strip():
        result = _result("check_garbled_text", False, "no on-screen text")
        result["skipped"] = True
        return result
    try:
        verdict = judge(str(text))
    except Exception as exc:
        result = _result("check_garbled_text", False,
                         "judge error: {}".format(exc))
        result["skipped"] = True
        return result
    # judge may return bool, a mapping with garbled/passed, or a string.
    garbled = False
    if isinstance(verdict, dict):
        if "garbled" in verdict:
            garbled = bool(verdict["garbled"])
        elif "passed" in verdict:
            garbled = not bool(verdict["passed"])
        elif "ok" in verdict:
            garbled = not bool(verdict["ok"])
    elif isinstance(verdict, str):
        garbled = verdict.strip().lower() in ("garbled", "bad", "fail", "false", "no")
    else:
        garbled = not bool(verdict)
    if garbled:
        return _result("check_garbled_text", False,
                       "garbled on-screen text: {!r}".format(str(text)[:120]))
    return _result("check_garbled_text", True, "on-screen text looks fine")


def _grayscale(frame):
    """Convert a frame to grayscale rows of floats (numpy-free)."""
    rows = []
    for row in frame:
        out = []
        for px in row:
            if isinstance(px, (tuple, list)):
                if len(px) >= 3:
                    out.append(0.299 * float(px[0]) + 0.587 * float(px[1]) + 0.114 * float(px[2]))
                elif px:
                    out.append(float(px[0]))
                else:
                    out.append(0.0)
            else:
                out.append(float(px))
        rows.append(out)
    return rows


def _default_extract_envelope(path, frames, mouth_box, speech_samples, sample_rate, frame_ms=40):
    """Real envelope extraction over 40 ms windows stepped 40 ms.

    *frames* are sampled frames (sequences of pixel rows); the mouth signal
    is the mean absolute grayscale difference inside *mouth_box* between
    consecutive sampled frames, and the speech signal is the RMS of
    *speech_samples* in the same window. *mouth_box* is (x, y, w, h).
    Returns ``(speech_envelope, mouth_envelope)`` lists.
    """
    samples_per_window = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n_windows = len(speech_samples) // samples_per_window if samples_per_window else 0
    speech_env = []
    for i in range(n_windows):
        window = speech_samples[i * samples_per_window:(i + 1) * samples_per_window]
        if not window:
            speech_env.append(0.0)
            continue
        speech_env.append(math.sqrt(sum(float(s) * float(s) for s in window) / len(window)))
    x, y, w, h = (int(v) for v in mouth_box)
    mouth_env = []
    prev_gray = None
    for idx, frame in enumerate(frames):
        gray = _grayscale(frame)
        if prev_gray is not None and idx - 1 < n_windows:
            # Window idx-1 is the interval ending at this frame.
            total = 0.0
            count = 0
            for row in range(max(0, y), max(y, min(len(gray), y + h))):
                if row >= len(prev_gray):
                    break
                for col in range(max(0, x), max(x, min(len(gray[row]), x + w))):
                    if col >= len(prev_gray[row]):
                        break
                    total += abs(gray[row][col] - prev_gray[row][col])
                    count += 1
            mouth_env.append(total / count if count else 0.0)
        prev_gray = gray
    # Align lengths: one mouth value per window where possible.
    if len(mouth_env) > n_windows:
        mouth_env = mouth_env[:n_windows]
    while len(mouth_env) < n_windows and mouth_env:
        mouth_env.append(mouth_env[-1])
    if len(mouth_env) < n_windows:
        mouth_env = [0.0] * n_windows
    return speech_env, mouth_env


def _best_lag(speech, mouth, step_ms=40):
    """Cross-correlate equal-length envelopes; return best lag in samples.

    Positive lag means the mouth lags speech (mouth[i] ~ speech[i - lag]).
    Ties are broken toward the smallest absolute lag.
    """
    n = min(len(speech), len(mouth))
    if n == 0:
        return 0
    speech = [float(v) for v in speech[:n]]
    mouth = [float(v) for v in mouth[:n]]
    s_mean = sum(speech) / n
    m_mean = sum(mouth) / n
    s_c = [v - s_mean for v in speech]
    m_c = [v - m_mean for v in mouth]
    best_lag = 0
    best_score = None
    for lag in range(-(n - 1), n):
        score = 0.0
        for i in range(n):
            j = i - lag
            if 0 <= j < n:
                score += s_c[i] * m_c[j]
        key = (score, -abs(lag))
        if best_score is None or score > best_score[0] or (score == best_score[0] and abs(lag) < best_score[1]):
            best_score = (score, abs(lag))
            best_lag = lag
    return best_lag


def _default_detect_faces(path):
    return []


def check_lip_sync(path, detect_faces=None, extract_envelope=None):
    if detect_faces is None:
        detect_faces = _default_detect_faces
    if extract_envelope is None:
        extract_envelope = _default_extract_envelope
    try:
        faces = detect_faces(path) or []
    except Exception as exc:
        return {"name": "check_lip_sync", "passed": False, "offset_ms": 0, "confidence": 0.0, "detail": "face detection error: {}".format(exc)}
    if not faces:
        return {"name": "check_lip_sync", "passed": False, "offset_ms": 0, "confidence": 0.0, "detail": "no faces detected"}
    try:
        result = None
        last_exc = None
        for call in ((path, faces), (path, faces[0]), (path,), (faces,)):
            try:
                result = extract_envelope(*call)
                last_exc = None
                break
            except TypeError as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        # extract_envelope may return (speech, mouth) or a dict.
        if isinstance(result, dict):
            speech = result.get("speech", [])
            mouth = result.get("mouth", [])
        else:
            speech, mouth = result[0], result[1]
    except Exception as exc:
        return {"name": "check_lip_sync", "passed": False, "offset_ms": 0, "confidence": 0.0, "detail": "envelope extraction error: {}".format(exc)}
    speech = [float(v) for v in speech]
    mouth = [float(v) for v in mouth]
    if not speech or not mouth:
        return {"name": "check_lip_sync", "passed": False, "offset_ms": 0, "confidence": 0.0, "detail": "empty envelope"}
    if len(mouth) < len(speech):
        mouth = mouth + [mouth[-1]] * (len(speech) - len(mouth))
    mouth = mouth[:len(speech)]
    # Flat mouth envelope cannot be trusted / correlated.
    if max(mouth) - min(mouth) <= 1e-12:
        return {"name": "check_lip_sync", "passed": False, "offset_ms": 0, "confidence": 0.0, "detail": "flat mouth envelope"}
    lag = _best_lag(speech, mouth)
    offset_ms = lag * 40
    # Confidence: normalised correlation at best lag.
    n = len(speech)
    s_mean = sum(speech) / n
    m_mean = sum(mouth) / n
    num = 0.0
    ss = 0.0
    mm = 0.0
    for i in range(n):
        j = i - lag
        if 0 <= j < n:
            num += (speech[i] - s_mean) * (mouth[j] - m_mean)
        ss += (speech[i] - s_mean) ** 2
        mm += (mouth[j] - m_mean) ** 2 if 0 <= j < n else 0.0
    denom = math.sqrt(ss * mm) if ss > 0 and mm > 0 else 0.0
    confidence = abs(num / denom) if denom else 0.0
    passed = abs(offset_ms) <= LIP_SYNC_TOLERANCE_MS
    return {"name": "check_lip_sync", "passed": bool(passed), "offset_ms": offset_ms, "confidence": float(confidence), "detail": "lip-sync offset {} ms".format(offset_ms)}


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
