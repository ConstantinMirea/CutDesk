"""A1913: full quality checks for CutDesk outputs and projects.

Public API: ``CHECKS`` and ``qc``. Each check is its own function running
ffmpeg/ffprobe; filter statistics are parsed from ffmpeg *stderr* (the
single text-mode engine runner only returns stdout, which would hide
blackdetect/freezedetect/silencedetect/astats output). OCR, the vision-role
judge and face detection run only through the configured engine.models
registry under a GPU lease when they are not injected; an injected callable
replaces the real backend entirely.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import engine.models as _models
import engine.probe as _probe

CHECKS = ("black", "frozen", "audio_dropout", "clipping", "av_drift",
          "garbled_text", "lip_sync")

_PAIR_RE = re.compile(
    r"(?:^|\s|\])((?:lavfi\.[^.]+\.)?(black|freeze|silence))_(start|end):\s*([0-9.]+)")


def _call(fn, *candidates):
    """Call *fn* with the first candidate arg-set that does not TypeError."""
    last = None
    for args in candidates:
        try:
            return fn(*args)
        except TypeError as exc:
            last = exc
    raise last


def _entry(status, events=None, message="", *args, result=None):
    if args:
        result = args[0]
    return {"status": status, "events": list(events or []),
            "message": str(message or ""), "result": dict(result or {})}


def _event(start, end, message, **extra):
    event = {"start": float(start), "end": float(end), "message": str(message)}
    event.update(extra)
    return event


def _ffmpeg_stderr(cmd, timeout=180):
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    return (proc.stderr or "") + (proc.stdout or "")


def _parse_pairs(text, kind):
    """Pair ``kind_start``/``kind_end`` markers into (start, end) tuples.

    ffmpeg prints them prefixed, e.g. ``[Parsed_blackdetect_0 @ ...]
    black_start:1 black_end:1.52`` on one line, or on separate prefixed
    lines for freezedetect/silencedetect, so search anywhere in each
    line and pair both same-line and cross-line occurrences.
    """
    pairs, pending = [], None
    for line in text.splitlines():
        for m in _PAIR_RE.finditer(line):
            if m.group(2) != kind:
                continue
            if m.group(3) == "start":
                pending = float(m.group(4))
            elif pending is not None:
                pairs.append((pending, float(m.group(4))))
                pending = None
    if pending is not None:
        pairs.append((pending, pending))
    return pairs


def _duration_of(path, duration=None):
    if duration:
        return float(duration)
    try:
        return float(_probe.probe_asset(path).get("duration") or 0.0)
    except Exception:
        return 0.0


def check_black(path):
    text = _ffmpeg_stderr(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                           "-vf", "blackdetect=d=0.1:pix_th=0.10",
                           "-an", "-f", "null", "-"])
    pairs = _parse_pairs(text, "black")
    if pairs:
        events = [_event(s, e, "black segment from {}s to {}s".format(s, e))
                  for s, e in pairs]
        return _entry("fail", events, "black segment(s) detected",
                      {"count": len(pairs)})
    return _entry("pass", message="no black segments detected")


def check_frozen(path):
    text = _ffmpeg_stderr(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                           "-vf", "freezedetect=n=0.003:d=2",
                           "-an", "-f", "null", "-"])
    pairs = _parse_pairs(text, "freeze")
    if pairs:
        events = [_event(s, e, "frozen frame from {}s to {}s".format(s, e))
                  for s, e in pairs]
        return _entry("warn", events, "frozen segment(s) detected",
                      {"count": len(pairs)})
    return _entry("pass", message="no frozen segments detected")


def _speech_regions(project, path, duration):
    """Transcript segments when present, else the whole duration, else []."""
    if isinstance(project, dict):
        for key in ("transcript", "transcription", "segments"):
            data = project.get(key)
            if isinstance(data, dict):
                data = data.get("segments") or data.get("transcript") or []
            if isinstance(data, list) and data:
                regions = []
                for seg in data:
                    if isinstance(seg, dict) and "start" in seg and "end" in seg:
                        regions.append((float(seg["start"]), float(seg["end"])))
                if regions:
                    return regions
    if duration and duration > 0:
        return [(0.0, float(duration))]
    return []


def check_audio_dropout(path, project=None, duration=None):
    duration = _duration_of(path, duration)
    text = _ffmpeg_stderr(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                           "-vn", "-af", "silencedetect=noise=-40dB:d=0.2",
                           "-f", "null", "-"])
    pairs = _parse_pairs(text, "silence")
    regions = _speech_regions(project, path, duration)
    if not regions:
        return _entry("pass", message="no speech regions", result={"silences": len(pairs)})
    events = []
    for start, end in pairs:
        for region_start, region_end in regions:
            if start < region_end and end > region_start:
                events.append(_event(start, end,
                    "audio dropout from {}s to {}s overlapping speech".format(start, end)))
                break
    if events:
        return _entry("fail", events, "audio dropout overlapping speech",
                      {"count": len(events)})
    return _entry("pass", message="no audio dropout during speech",
                  result={"count": len(pairs)})


def check_clipping(path):
    text = _ffmpeg_stderr(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                           "-vn", "-af", "astats=metadata=1:reset=0",
                           "-f", "null", "-"])
    # Only the Overall section is authoritative; per-Channel sections
    # repeat the same keys, so only record values after an Overall header.
    peak_level = peak_count = None
    peak_ts = None
    current_ts = None
    in_overall = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Parsed_astats") and "t=" in stripped:
            try:
                current_ts = float(re.search(r"t=([0-9]*\.?[0-9]+)", stripped).group(1))
            except (AttributeError, ValueError):
                pass
            in_overall = False
        if stripped.endswith("Overall") or stripped.rstrip().endswith("] Overall"):
            in_overall = True
        if not in_overall:
            continue
        if "Peak level dB:" in stripped:
            try:
                peak_level = float(stripped.rsplit(":", 1)[1].strip())
            except ValueError:
                peak_level = None
        elif "Peak count:" in stripped:
            try:
                peak_count = int(float(stripped.rsplit(":", 1)[1].strip()))
            except ValueError:
                peak_count = None
            if peak_level is not None and peak_count is not None and current_ts is not None:
                peak_ts = current_ts
    result = {"peak_level_db": peak_level, "peak_count": peak_count}
    if peak_level is not None and peak_ts is not None:
        result["timestamp"] = peak_ts
    if (peak_level is not None and peak_level >= -0.1) or (peak_count or 0) > 0:
        ts = peak_ts if peak_ts is not None else 0.0
        return _entry("fail", [_event(ts, ts, "clipping: peak level {} dB, peak count {}".format(peak_level, peak_count))],
                      "audio clipping detected", result)
    return _entry("pass", message="no clipping detected", result=result)


def check_av_drift(path):
    try:
        raw = _ffmpeg_stderr([
            "ffprobe", "-v", "error", "-protocol_whitelist", "file",
            "-print_format", "json", "-show_streams", "-show_format", str(path)])
        payload = json.loads(raw)
    except Exception as exc:
        return _entry("fail", message="could not probe streams: {}".format(exc))
    video = next((s for s in payload.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in payload.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not video or not audio:
        return _entry("skipped", message="no audio or video stream to compare",
                      result={"has_video": bool(video), "has_audio": bool(audio)})
    def _f(stream, key, default=0.0):
        try:
            return float(stream.get(key, default))
        except (TypeError, ValueError):
            return float(default)
    start_delta = _f(audio, "start_time") - _f(video, "start_time")
    dur_delta = _f(audio, "duration") - _f(video, "duration")
    result = {"start_delta_ms": int(round(abs(start_delta) * 1000)),
              "duration_delta_ms": int(round(abs(dur_delta) * 1000)),
              "audio_start": _f(audio, "start_time"), "video_start": _f(video, "start_time"),
              "audio_duration": _f(audio, "duration"), "video_duration": _f(video, "duration")}
    if abs(start_delta) > 0.100 or abs(dur_delta) > 0.100:
        events = [_event(min(_f(audio, "start_time"), _f(video, "start_time")),
                         max(_f(audio, "start_time"), _f(video, "start_time")),
                         "A/V drift: start delta {} ms, duration delta {} ms".format(
                             result["start_delta_ms"], result["duration_delta_ms"]),
                         delta_ms=result["start_delta_ms"] if abs(start_delta) >= abs(dur_delta)
                         else result["duration_delta_ms"],
                         start_delta_ms=result["start_delta_ms"],
                         duration_delta_ms=result["duration_delta_ms"])]
        return _entry("fail", events, "audio/video drift exceeds 100 ms", result)
    return _entry("pass", message="audio and video are in sync", result=result)


# ---------------------------------------------------------------------------
# garbled text / lip sync: injected backends, else the model registry.
# ---------------------------------------------------------------------------

def _is_not_configured(exc):
    return isinstance(exc, _models.ModelConfigError) or "not configured" in str(exc).lower()


def _default_backend(ocr, judge):
    """Resolve any missing OCR/judge from the vision role."""
    if ocr is not None and judge is not None:
        return ocr, judge, None
    loaded = _models.get_model("vision")
    if ocr is None:
        ocr = getattr(loaded.instance, "ocr", None)
    if judge is None:
        judge = getattr(loaded.instance, "judge", None)
    if not callable(ocr) or not callable(judge):
        raise _models.ModelConfigError(
            "[models.vision] is not configured: vision model needs callable 'ocr' and 'judge' methods")
    return ocr, judge, loaded


def _extract_frame(path, seconds):
    """Return PPM bytes of the frame at *seconds* (binary-safe capture)."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", "{:g}".format(float(seconds)),
         "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"],
        capture_output=True)
    return proc.stdout or None


def _ppm_gray(data):
    """Parse PPM P6 bytes into (width, height, grayscale bytes)."""
    if not data or not data.startswith(b"P6"):
        return None
    parts, idx = [], 0
    while len(parts) < 4 and idx < len(data):
        while idx < len(data) and chr(data[idx]) in " \t\r\n":
            idx += 1
        if idx < len(data) and data[idx:idx + 1] == b"#":
            while idx < len(data) and data[idx] not in b"\n\r":
                idx += 1
            continue
        start = idx
        while idx < len(data) and chr(data[idx]) not in " \t\r\n":
            idx += 1
        parts.append(data[start:idx])
    if len(parts) < 4 or parts[0] != b"P6":
        return None
    width, height = int(parts[1]), int(parts[2])
    idx += 1  # single whitespace after maxval
    gray = bytes((int(data[idx + 3 * i]) + int(data[idx + 3 * i + 1]) + int(data[idx + 3 * i + 2])) // 3
                 for i in range(width * height) if idx + 3 * i + 2 < len(data))
    if len(gray) != width * height:
        return None
    return width, height, gray


def check_garbled_text(path, duration=None, *, ocr=None, judge=None):
    duration = _duration_of(path, duration)
    count = max(1, min(6, int(duration // 5) + 1)) if duration else 1
    times = [i * 5.0 for i in range(count)] if duration else [0.0]
    loaded = None
    if ocr is None or judge is None:
        try:
            ocr, judge, loaded = _default_backend(ocr, judge)
        except Exception as exc:
            return _entry("skipped", message="not configured: {}".format(exc))
    def _scan():
        events, found_text = [], False
        for t in times:
            frame = _extract_frame(path, t)
            if frame is None:
                continue
            texts = _call(ocr, (frame,), (frame, t), (str(path), t), ())
            if not texts:
                continue
            joined = " ".join(str(x) for x in texts if str(x).strip())
            if not joined:
                continue
            found_text = True
            verdict = _call(judge, (joined,), (joined, t), (joined, frame), ())
            garbled = bool(verdict) if isinstance(verdict, bool) else (
                str(verdict).strip().lower() in ("garbled", "true", "yes", "fail"))
            if garbled:
                events.append(_event(t, t, "garbled on-screen text at {}s: {}".format(t, joined)))
        return events, found_text
    try:
        if loaded is not None:
            with loaded.lease():
                events, found_text = _scan()
        else:
            events, found_text = _scan()
    except Exception as exc:
        return _entry("skipped", message="not configured: {}".format(exc))
    if events:
        return _entry("fail", events, "garbled on-screen text detected", result={"count": len(events)})
    if found_text:
        return _entry("pass", message="on-screen text looks clean")
    return _entry("skipped", message="no on-screen text")


def _mouth_envelope(path, box, duration):
    """Mean abs grayscale difference inside *box* between 1 s-spaced frames."""
    values = []
    prev = None
    count = max(2, min(12, int(duration) + 1)) if duration else 2
    for i in range(count):
        gray = _ppm_gray(_extract_frame(path, float(i)))
        if gray is None:
            continue
        width, height, data = gray
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        region = [data[y * width + x] for y in range(y0, y1) for x in range(x0, x1)]
        if prev is not None and len(region) == len(prev):
            values.append(sum(abs(a - b) for a, b in zip(region, prev)) / len(region))
        prev = region
    return values


def _audio_envelope(path, duration):
    """RMS per 40 ms window via ffmpeg astats (last reset segment per window)."""
    if not duration:
        return []
    # Decode to raw 8-bit mono and compute RMS per 40 ms window in Python.
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
         "-ac", "1", "-ar", "8000", "-f", "s8", "-"],
        capture_output=True)
    raw = proc.stdout or b""
    window = max(1, int(round(8000 * 0.040)))
    out = []
    for i in range(0, len(raw), window):
        chunk = raw[i:i + window]
        if chunk:
            out.append(math.sqrt(sum((b - 128) ** 2 for b in chunk) / len(chunk)))
    return out


def _best_lag(mouth, speech, window_ms=40):
    """Search lag -500..+500 ms; return (offset_ms, confidence)."""
    if not mouth or not speech:
        return 0, 0.0
    max_shift = max(1, int(round(500 / window_ms)))
    best = (0, -1.0)
    for shift in range(-max_shift, max_shift + 1):
        pairs = []
        for i, m in enumerate(mouth):
            j = i + shift
            if 0 <= j < len(speech):
                pairs.append((m, speech[j]))
        if len(pairs) < 2:
            continue
        mx = sum(p[0] for p in pairs) / len(pairs)
        my = sum(p[1] for p in pairs) / len(pairs)
        num = sum((a - mx) * (b - my) for a, b in pairs)
        den = math.sqrt(sum((a - mx) ** 2 for a, _ in pairs) * sum((b - my) ** 2 for _, b in pairs))
        corr = num / den if den else 0.0
        if corr > best[1]:
            best = (shift * window_ms, corr)
    return int(best[0]), max(0.0, min(1.0, float(best[1])))


def check_lip_sync(path, duration=None, *, detect_faces=None, extract_envelope=None):
    duration = _duration_of(path, duration)
    if detect_faces is None:
        try:
            loaded = _models.get_model("vision")
            detector = getattr(loaded.instance, "detect_faces", None)
            if not callable(detector):
                raise _models.ModelConfigError("[models.vision] is not configured: vision model needs a callable 'detect_faces'")
            detect_faces = detector
        except Exception as exc:
            return _entry("skipped", message="not configured: {}".format(exc))
    count = max(1, min(12, int(duration) + 1)) if duration else 1
    box = None
    try:
        for i in range(count):
            frame = _extract_frame(path, float(i))
            if frame is None:
                continue
            result = _call(detect_faces, (frame,), (frame, i), (str(path), float(i)), ())
            if result:
                if isinstance(result, (list, tuple)) and len(result) == 4 and all(
                        isinstance(v, (int, float)) for v in result):
                    box = tuple(result)
                elif isinstance(result, (list, tuple)):
                    if result and isinstance(result[0], (list, tuple)):
                        box = result[0]
                    elif result and isinstance(result[0], dict):
                        box = (result[0].get("x", 0), result[0].get("y", 0),
                               result[0].get("x2", result[0].get("x", 0) + 1),
                               result[0].get("y2", result[0].get("y", 0) + 1))
                elif isinstance(result, dict):
                    box = (result.get("x", 0), result.get("y", 0),
                           result.get("x2", result.get("x", 0) + 1),
                           result.get("y2", result.get("y", 0) + 1))
                if box:
                    break
    except Exception as exc:
        return _entry("skipped", message="not configured: {}".format(exc))
    if not box:
        return _entry("skipped", message="no faces detected")
    if extract_envelope is not None:
        env = _call(extract_envelope, (path, box, duration), (path, box), (path,), (),
                    (box,), (path, duration))
        if isinstance(env, (list, tuple)) and len(env) == 2:
            mouth, speech = list(env[0]), list(env[1])
        else:
            mouth, speech = [], []
    else:
        mouth = _mouth_envelope(path, box, duration)
        speech = _audio_envelope(path, duration)
    offset_ms, confidence = _best_lag(mouth, speech)
    result = {"offset_ms": int(offset_ms), "confidence": float(confidence)}
    event = _event(0.0, float(duration), "lip sync offset {} ms (confidence {})".format(offset_ms, confidence),
                   offset_ms=int(offset_ms), confidence=float(confidence))
    if abs(offset_ms) > 150:
        return _entry("fail", [event], "lip sync offset {} ms".format(offset_ms), result)
    if abs(offset_ms) > 100:
        return _entry("warn", [event], "lip sync offset {} ms".format(offset_ms), result)
    return _entry("pass", [event], "lip sync offset {} ms".format(offset_ms), result)


def _first_clip_ref(project_dict):
    for track in project_dict.get("tracks", []) or []:
        for clip in track.get("clips", []) or []:
            ref = clip.get("asset_ref")
            if ref:
                return ref
    refs = project_dict.get("asset_refs") or []
    return refs[0] if refs else None


def _resolve_project_path(project, project_data):
    """Resolve *project* to its first clip asset path.

    ``project_data`` is the asset registry ``{asset_id: {"path": ...}}``
    when supplied; otherwise the real project store / asset registry.
    """
    if isinstance(project, dict):
        project_dict = project
        source = str(project.get("name") or "project")
    else:
        source = str(project)
        try:
            from project import store
            project_dict = store.open_project(source)
        except Exception:
            project_dict = {}
    ref = _first_clip_ref(project_dict)
    if not ref:
        raise ValueError("project '{}' has no clips to QC".format(source))
    if isinstance(ref, str) and Path(ref).is_file():
        return str(ref), source
    if project_data is not None:
        entry = project_data.get(ref)
        if isinstance(entry, dict) and entry.get("path"):
            return str(entry["path"]), source
        if isinstance(entry, str):
            return entry, source
        raise ValueError("asset '{}' not in registry data".format(ref))
    from project import assets
    if isinstance(ref, str) and len(ref) == 64 and all(c in "0123456789abcdefABCDEF" for c in ref):
        return assets.resolve_asset_path(ref), source
    return str(ref), source


def qc(output=None, project=None, *, project_data=None, detect_faces=None,
       ocr=None, judge=None, extract_envelope=None):
    """Run all seven checks; return ``{"source", "overall", "checks"}``."""
    if output is not None:
        path, source = str(output), str(output)
    elif project is not None:
        path, source = _resolve_project_path(project, project_data)
    else:
        raise ValueError("qc requires 'output' or 'project'")
    project_dict = project if isinstance(project, dict) else None
    duration = _duration_of(path)
    checks = {
        "black": check_black(path),
        "frozen": check_frozen(path),
        "audio_dropout": check_audio_dropout(path, project=project_dict, duration=duration),
        "clipping": check_clipping(path),
        "av_drift": check_av_drift(path),
        "garbled_text": check_garbled_text(path, duration=duration, ocr=ocr, judge=judge),
        "lip_sync": check_lip_sync(path, duration=duration, detect_faces=detect_faces,
                                   extract_envelope=extract_envelope),
    }
    statuses = [entry["status"] for entry in checks.values()]
    overall = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")
    return {"source": source, "overall": overall, "checks": checks}
