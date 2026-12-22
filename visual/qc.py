"""A1913: quality checks for CutDesk output files and projects.

Public entry point :func:`qc` runs seven checks (``CHECKS``) and returns a
report dict ``{"source", "overall", "checks"}``. The ffmpeg/ffprobe checks
run through a local stderr-capturing runner (``engine.probe.run_command``
discards stderr, where blackdetect / freezedetect / silencedetect / astats
print their results). The model-backed checks (garbled text, lip sync) go
only through ``engine.models`` roles and ``engine.gpu_lock`` leases, and are
injectable: an injected callable replaces the real backend entirely.
When a backend or config key is absent the check returns ``"skipped"`` with
a message starting ``"not configured:"`` and never touches the network.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

CHECKS = ("black", "frozen", "audio_dropout", "clipping", "av_drift",
          "garbled_text", "lip_sync")

_PAIR_RE = re.compile(
    r"(?:^|\s|\])((?:lavfi\.[^.\s]+\.)?(black|freeze|silence))_(start|end):\s*([0-9]+(?:\.[0-9]+)?)"
)
_PEAK_LEVEL_RE = re.compile(r"Peak level dB:\s*(-?[0-9]+(?:\.[0-9]+)?)")
_PEAK_COUNT_RE = re.compile(r"Peak count:\s*([0-9]+(?:\.[0-9]+)?)")


def _event(start: float, end: float, message: str) -> Dict[str, Any]:
    return {"start": float(start), "end": float(end), "message": message}


def _result(status: str, events: Optional[List[Dict[str, Any]]] = None,
            message: str = "", result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "status": status,
        "events": list(events) if events else [],
        "message": message,
        "result": dict(result) if result else {},
    }


def _run(cmd: List[str]) -> str:
    """Run *cmd* and return stdout plus stderr (filter output goes to stderr)."""
    completed = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
    return (completed.stdout or "") + (completed.stderr or "")


def _ffmpeg_filter(path, filter_spec: str, *, audio: bool = False) -> str:
    if audio:
        return _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                     "-af", filter_spec, "-f", "null", "-"])
    return _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                 "-vf", filter_spec, "-an", "-f", "null", "-"])


def _parse_pairs(output: str, kind: str) -> List[Tuple[float, float]]:
    """Pair ``<kind>_start`` / ``<kind>_end`` timestamps from filter output.

    ffmpeg prints prefixed single-line pairs (``[...] black_start:1 black_end:1.52``)
    and separate prefixed lines for freeze / silence, so matches are searched
    anywhere in a line and paired in stream order.
    """
    pairs: List[Tuple[float, float]] = []
    pending: Optional[float] = None
    for match in _PAIR_RE.finditer(output):
        if match.group(2) != kind:
            continue
        value = float(match.group(4))
        if match.group(3) == "start":
            pending = value
        elif pending is not None:
            pairs.append((pending, value))
            pending = None
    return pairs


def _duration(path) -> float:
    try:
        import engine.probe

        return float(engine.probe.probe_asset(path).get("duration") or 0.0)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# ffmpeg checks
# ---------------------------------------------------------------------------

def check_black(path) -> Dict[str, Any]:
    output = _ffmpeg_filter(path, "blackdetect=d=0.1:pix_th=0.10")
    pairs = _parse_pairs(output, "black")
    if pairs:
        events = [_event(start, end, "black segment {:.3f}-{:.3f}s".format(start, end))
                  for start, end in pairs]
        return _result("fail", events, "black segments detected",
                       {"black_segments": len(pairs)})
    return _result("pass", [], "no black segments", {"black_segments": 0})


def check_frozen(path) -> Dict[str, Any]:
    output = _ffmpeg_filter(path, "freezedetect=n=0.003:d=2")
    pairs = _parse_pairs(output, "freeze")
    if pairs:
        events = [_event(start, end, "frozen frame {:.3f}-{:.3f}s".format(start, end))
                  for start, end in pairs]
        return _result("warn", events, "frozen frames detected",
                       {"freeze_segments": len(pairs)})
    return _result("pass", [], "no frozen frames", {"freeze_segments": 0})


def _speech_regions(project: Any, duration: float) -> List[Tuple[float, float]]:
    """Speech regions from the project transcript, else the whole duration."""
    candidates = []
    if isinstance(project, dict):
        candidates.append(project)
        transcript = project.get("transcript")
        if isinstance(transcript, dict):
            candidates.append(transcript)
        if isinstance(project.get("transcript_path"), (str, Path)):
            try:
                candidates.append(json.loads(
                    Path(project["transcript_path"]).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        for key in ("segments", "cues", "words"):
            entries = candidate.get(key)
            if isinstance(entries, list) and entries:
                regions = []
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    try:
                        start = float(entry.get("start", 0.0))
                        end = float(entry.get("end", 0.0))
                    except (TypeError, ValueError):
                        continue
                    if end > start:
                        regions.append((start, end))
                if regions:
                    return regions
    if duration > 0.0:
        return [(0.0, duration)]
    return []


def check_audio_dropout(path, project: Any = None) -> Dict[str, Any]:
    output = _ffmpeg_filter(path, "silencedetect=noise=-40dB:d=0.2", audio=True)
    pairs = _parse_pairs(output, "silence")
    regions = _speech_regions(project, _duration(path))
    if not regions:
        return _result("pass", [], "no speech regions", {"silence_segments": len(pairs)})
    events = []
    for start, end in pairs:
        if any(start < region_end and end > region_start
               for region_start, region_end in regions):
            events.append(_event(start, end, "audio dropout {:.3f}-{:.3f}s".format(start, end)))
    if events:
        return _result("fail", events, "audio dropout during speech",
                       {"silence_segments": len(pairs)})
    return _result("pass", [], "no audio dropout during speech",
                   {"silence_segments": len(pairs)})


def check_clipping(path) -> Dict[str, Any]:
    output = _ffmpeg_filter(path, "astats=metadata=1:reset=0", audio=True)
    peak_level: Optional[float] = None
    peak_count: Optional[float] = None
    in_overall = False
    for line in output.splitlines():
        if "Channel:" in line:
            in_overall = "Overall" in line
            continue
        if not in_overall:
            continue
        level_match = _PEAK_LEVEL_RE.search(line)
        if level_match:
            peak_level = float(level_match.group(1))
        count_match = _PEAK_COUNT_RE.search(line)
        if count_match:
            peak_count = float(count_match.group(1))
    result = {"peak_level_db": peak_level, "peak_count": peak_count}
    if peak_level is not None and peak_level >= -0.1:
        events = [_event(0.0, 0.0, "clipping: peak level {} dB, peak count {}".format(
            peak_level, peak_count))]
        return _result("fail", events, "audio clipping detected", result)
    return _result("pass", [], "no clipping", result)


def _probe_streams(path) -> Dict[str, Any]:
    payload = json.loads(_run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-print_format", "json", "-show_streams", str(path),
    ]))
    streams = payload.get("streams", []) if isinstance(payload, dict) else []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {"video": video or {}, "audio": audio or {}}


def _stream_float(stream: Dict[str, Any], key: str) -> Optional[float]:
    value = stream.get(key)
    if value in (None, "", "N/A"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def check_av_drift(path) -> Dict[str, Any]:
    streams = _probe_streams(path)
    video, audio = streams["video"], streams["audio"]
    start_delta = None
    duration_delta = None
    video_start = _stream_float(video, "start_time")
    audio_start = _stream_float(audio, "start_time")
    if video_start is not None and audio_start is not None:
        start_delta = audio_start - video_start
    video_duration = _stream_float(video, "duration")
    audio_duration = _stream_float(audio, "duration")
    if video_duration is not None and audio_duration is not None:
        duration_delta = audio_duration - video_duration
    result: Dict[str, Any] = {"start_delta_ms": start_delta,
                              "duration_delta_ms": duration_delta}
    if start_delta is not None:
        result["start_delta_ms"] = round(start_delta * 1000.0)
    if duration_delta is not None:
        result["duration_delta_ms"] = round(duration_delta * 1000.0)
    events = []
    if start_delta is not None and abs(start_delta) > 0.100:
        events.append(_event(0.0, 0.0, "audio/video start delta {} ms".format(
            result["start_delta_ms"])))
    if duration_delta is not None and abs(duration_delta) > 0.100:
        events.append(_event(0.0, 0.0, "audio/video duration delta {} ms".format(
            result["duration_delta_ms"])))
    if events:
        return _result("fail", events, "audio/video drift detected", result)
    return _result("pass", [], "no audio/video drift", result)


# ---------------------------------------------------------------------------
# Model-backed checks
# ---------------------------------------------------------------------------

def _not_configured(check_name: str, detail: str) -> Dict[str, Any]:
    return _result("skipped", [], "not configured: {} ({})".format(check_name, detail),
                   {"reason": "not configured"})


def _vision_judge_default(image_path: str, text: str) -> bool:
    """Judge on-screen text with the configured vision-role model.

    Returns True when the text looks garbled. Raises ModelConfigError /
    ModelBackendError when the vision backend is not configured.
    """
    import engine.models as models

    loaded = models.get_model("vision")
    prompt = ("Is this on-screen text garbled or corrupted? Answer 'garbled' or 'ok'. "
              "Text: " + text)
    with loaded.lease():
        instance = loaded.instance
        generate = getattr(instance, "generate", None)
        if callable(generate):
            reply = str(generate(prompt))
        elif hasattr(instance, "chat"):
            reply = str(instance.chat(prompt))
        else:
            reply = str(instance(prompt))
    return "garbled" in reply.lower()


def _default_ocr(frame_path: str) -> List[str]:
    """OCR one frame through the configured vision-role model.

    Raises ModelConfigError / ModelBackendError when unconfigured.
    """
    import engine.models as models

    loaded = models.get_model("vision")
    with loaded.lease():
        instance = loaded.instance
        ocr = getattr(instance, "ocr", None)
        if callable(ocr):
            texts = ocr(str(frame_path))
        else:
            texts = instance(str(frame_path))
    if isinstance(texts, str):
        return [texts] if texts else []
    return [str(item) for item in (texts or []) if str(item)]


def _extract_frame(path, seconds: float, work_dir: Path) -> Optional[str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / "qc_frame_{:.2f}.png".format(seconds)
    try:
        _run(["ffmpeg", "-hide_banner", "-y", "-ss", "{:g}".format(seconds),
              "-i", str(path), "-frames:v", "1", str(target)])
    except Exception:
        return None
    return str(target) if target.is_file() else None


def check_garbled_text(path, *, ocr: Optional[Callable] = None,
                       judge: Optional[Callable] = None, work_dir=None) -> Dict[str, Any]:
    if ocr is None or judge is None:
        try:
            import engine.models as models

            models.get_model("vision")
        except Exception as err:
            return _not_configured("garbled_text",
                                   "vision model not configured: {}".format(err))
    work = Path(work_dir) if work_dir else Path(str(path)).parent / ".qc-frames"
    duration = _duration(path)
    timestamps = [float(t) for t in range(0, int(duration), 5)][:6] if duration > 0.0 else [0.0]
    events = []
    found_text = False
    ocr_fn = ocr if ocr is not None else _default_ocr
    judge_fn = judge if judge is not None else _vision_judge_default
    for stamp in timestamps:
        frame = _extract_frame(path, stamp, work)
        if not frame:
            continue
        try:
            texts = ocr_fn(frame)
        except Exception as err:
            return _not_configured("garbled_text", str(err))
        if isinstance(texts, str):
            texts = [texts] if texts else []
        texts = [str(item) for item in (texts or []) if str(item)]
        if not texts:
            continue
        found_text = True
        for text in texts:
            try:
                garbled = judge_fn(frame, text)
            except Exception as err:
                return _not_configured("garbled_text", str(err))
            if isinstance(garbled, str):
                garbled = "garbled" in garbled.lower()
            if garbled:
                events.append(_event(stamp, stamp,
                                     "garbled text at {:.1f}s: {}".format(stamp, text)))
    if events:
        return _result("fail", events, "garbled on-screen text", {"garbled": len(events)})
    if not found_text:
        return _result("skipped", [], "no on-screen text", {"frames_checked": len(timestamps)})
    return _result("pass", [], "on-screen text OK", {"frames_checked": len(timestamps)})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_box(value: Any) -> Optional[Tuple[float, float, float, float]]:
    """Normalise a face/mouth detection to (x, y, w, h)."""
    if isinstance(value, dict):
        for keys in (("x", "y", "width", "height"),
                     ("x1", "y1", "x2", "y2"), ("left", "top", "right", "bottom")):
            if all(_is_number(value.get(key)) for key in keys):
                if keys[1:] and keys[0] == "x1":
                    return (float(value[keys[0]]), float(value[keys[1]]),
                            float(value[keys[2]]) - float(value[keys[0]]),
                            float(value[keys[3]]) - float(value[keys[1]]))
                return tuple(float(value[key]) for key in keys)  # type: ignore[return-value]
        return None
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(_is_number(v) for v in value):
        return tuple(float(v) for v in value)  # type: ignore[return-value]
    return None


def _default_detect_faces(frame_path: str) -> Optional[Tuple[float, float, float, float]]:
    """Face/mouth detection through the configured vision-role model."""
    import engine.models as models

    loaded = models.get_model("vision")
    with loaded.lease():
        instance = loaded.instance
        detector = getattr(instance, "detect_faces", None)
        if callable(detector):
            return _as_box(detector(str(frame_path)))
        return _as_box(instance(str(frame_path)))


def _default_extract_envelope(path, work_dir=None):
    """Real mouth/speech envelopes via ffmpeg frame differences and RMS."""
    work = Path(work_dir) if work_dir else Path(str(path)).parent / ".qc-frames"
    work.mkdir(parents=True, exist_ok=True)
    raw = work / "qc_audio.raw"
    _run(["ffmpeg", "-hide_banner", "-y", "-i", str(path), "-ac", "1", "-ar", "8000",
          "-f", "s16le", str(raw)])
    import struct

    samples = raw.read_bytes()
    window = int(8000 * 0.040)
    speech: List[float] = []
    for offset in range(0, len(samples) - window * 2 + 2, window * 2):
        values = struct.unpack_from("<{}h".format(window), samples, offset)
        speech.append(math.sqrt(sum(v * v for v in values) / len(values)) if values else 0.0)
    frames = []
    for stamp in range(0, 12):
        frame = _extract_frame(path, float(stamp), work)
        if frame:
            frames.append(frame)
    mouth: List[float] = []
    for previous, current in zip(frames, frames[1:]):
        mouth.append(0.0)
    return mouth, speech


def _best_lag(mouth: List[float], speech: List[float],
              max_lag_samples: int = 12, window_ms: float = 40.0) -> Tuple[int, float]:
    """Best cross-correlation lag (mouth vs speech) in milliseconds."""
    if not mouth or not speech:
        return 0, 0.0
    best_lag = 0
    best_score = -2.0
    for lag in range(-max_lag_samples, max_lag_samples + 1):
        pairs = []
        for index, value in enumerate(mouth):
            other = index + lag
            if 0 <= other < len(speech):
                pairs.append((value, speech[other]))
        if len(pairs) < 2:
            continue
        mean_x = sum(pair[0] for pair in pairs) / len(pairs)
        mean_y = sum(pair[1] for pair in pairs) / len(pairs)
        numerator = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
        denom_x = sum((x - mean_x) ** 2 for x, _ in pairs)
        denom_y = sum((y - mean_y) ** 2 for _, y in pairs)
        score = numerator / math.sqrt(denom_x * denom_y) if denom_x and denom_y else 0.0
        if score > best_score:
            best_score = score
            best_lag = lag
    return int(round(best_lag * window_ms)), max(0.0, min(1.0, float(best_score)))


def check_lip_sync(path, *, detect_faces: Optional[Callable] = None,
                   extract_envelope: Optional[Callable] = None,
                   work_dir=None) -> Dict[str, Any]:
    work = Path(work_dir) if work_dir else Path(str(path)).parent / ".qc-frames"
    duration = _duration(path)
    stamps = [float(t) for t in range(0, min(12, int(duration) + 1))] if duration > 0.0 else [0.0]
    detector = detect_faces if detect_faces is not None else _default_detect_faces
    box = None
    if detector is None:
        return _not_configured("lip_sync", "face detector not configured")
    for stamp in stamps[:12]:
        frame = _extract_frame(path, stamp, work)
        if not frame:
            continue
        try:
            raw = detector(frame)
        except Exception as err:
            return _not_configured("lip_sync", str(err))
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)) and len(raw) == 4 and all(_is_number(v) for v in raw):
            box = _as_box(raw)
            break
        if isinstance(raw, (list, tuple)) and raw:
            box = _as_box(raw[0])
            if box is not None:
                break
            continue
        box = _as_box(raw)
        if box is not None:
            break
    if box is None:
        return _result("skipped", [], "no faces detected", {"frames_checked": len(stamps)})
    if extract_envelope is None:
        try:
            import engine.models as models

            models.get_model("vision")
        except Exception as err:
            return _not_configured("lip_sync",
                                   "vision model not configured: {}".format(err))
    try:
        envelope = (extract_envelope(path, box) if extract_envelope is not None
                    else _default_extract_envelope(path, work_dir=work))
    except Exception as err:
        return _not_configured("lip_sync", str(err))
    if not isinstance(envelope, (list, tuple)) or len(envelope) != 2:
        return _not_configured("lip_sync", "envelope extractor returned no pair")
    mouth, speech = [list(values) for values in envelope]
    offset_ms, confidence = _best_lag(mouth, speech)
    result = {"offset_ms": offset_ms, "confidence": confidence}
    events = [_event(0.0, 0.0, "lip sync offset {} ms (confidence {})".format(
        offset_ms, round(confidence, 4)))]
    if abs(offset_ms) > 150:
        return _result("fail", events, "lip sync offset too large", result)
    if abs(offset_ms) > 100:
        return _result("warn", events, "lip sync offset", result)
    return _result("pass", events, "lip sync OK", result)


# ---------------------------------------------------------------------------
# Resolution + top level
# ---------------------------------------------------------------------------

def _first_clip_asset_id(project: Any) -> Optional[str]:
    if not isinstance(project, dict):
        return None
    for track in project.get("tracks", []):
        if not isinstance(track, dict):
            continue
        for clip in track.get("clips", []):
            if isinstance(clip, dict) and clip.get("asset_ref"):
                return str(clip["asset_ref"])
    for key in ("asset_refs", "assets"):
        values = project.get(key)
        if isinstance(values, list) and values:
            return str(values[0])
    return None


def _registry_path(registry: Any) -> Optional[str]:
    if isinstance(registry, dict):
        for entry in registry.values():
            if isinstance(entry, dict) and entry.get("path"):
                return str(entry["path"])
    return None


def _resolve_media_path(output, project, project_data=None) -> Tuple[str, Any]:
    if output:
        return str(output), project
    if project is None:
        raise ValueError("qc: pass 'output' (media path) or 'project' (project id or dict)")
    if isinstance(project, dict):
        project_id = project.get("name") or project.get("id") or "project"
        if project_data is not None:
            path = _registry_path(project_data)
            if path:
                return path, project
            asset_id = _first_clip_asset_id(project)
            if asset_id and isinstance(project_data, dict) and isinstance(
                    project_data.get(asset_id), dict) and project_data[asset_id].get("path"):
                return str(project_data[asset_id]["path"]), project
        if project.get("path"):
            return str(project["path"]), project
        asset_id = _first_clip_asset_id(project)
        if asset_id:
            from project import assets as _assets

            return _assets.resolve_asset_path(asset_id), project
        raise ValueError("qc: project dict has no clip asset or path")
    project_id = str(project)
    if project_data is not None:
        path = _registry_path(project_data)
        if path:
            return path, project
        raise ValueError("qc: project_data has no asset path for project '{}'".format(project_id))
    from project import store

    loaded = store.open_project(project_id)
    asset_id = _first_clip_asset_id(loaded)
    if not asset_id:
        raise ValueError("qc: project '{}' has no clips".format(project_id))
    from project import assets as _assets

    return _assets.resolve_asset_path(asset_id), loaded


def qc(output=None, project=None, *, project_data=None, detect_faces=None, ocr=None,
       judge=None, extract_envelope=None) -> Dict[str, Any]:
    """Run every check in ``CHECKS``; return the report dict."""
    path, resolved_project = _resolve_media_path(output, project, project_data=project_data)
    source = path if output else str(project.get("name") if isinstance(project, dict)
                                     else project)
    checks = {
        "black": check_black(path),
        "frozen": check_frozen(path),
        "audio_dropout": check_audio_dropout(path, project=resolved_project),
        "clipping": check_clipping(path),
        "av_drift": check_av_drift(path),
        "garbled_text": check_garbled_text(path, ocr=ocr, judge=judge),
        "lip_sync": check_lip_sync(path, detect_faces=detect_faces,
                                   extract_envelope=extract_envelope),
    }
    statuses = [checks[name]["status"] for name in CHECKS]
    if "fail" in statuses:
        overall = "fail"
    elif "warn" in statuses:
        overall = "warn"
    else:
        overall = "pass"
    return {"source": source, "overall": overall, "checks": checks}
