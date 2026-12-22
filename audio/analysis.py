"""A1901: silence detection/removal and beat detection.

Python 3.12 stdlib only. ffmpeg/ffprobe are invoked through subprocess and
librosa is imported lazily only when ``[analysis] beats_backend = "librosa"``.
"""

from __future__ import annotations

import json
import re
import subprocess

MIN_BEAT_CONFIDENCE = 0.5

_SILENCE_START = re.compile(r"silence_start:\s*([0-9]*\.?[0-9]+)")
_SILENCE_END = re.compile(r"silence_end:\s*([0-9]*\.?[0-9]+)")
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


def _media_duration(path) -> float:
    """Probe the media duration with ffprobe; return 0.0 when unavailable."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-print_format", "json", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        payload = json.loads(result.stdout)
        return float(payload.get("format", {}).get("duration", 0.0))
    except Exception:
        return 0.0


def detect_silence(path, threshold_db=-40.0, min_len=0.5, duration=None, start=0.0):
    """Return sorted ``[{"start": float, "end": float}]`` silence ranges.

    Runs ffmpeg ``silencedetect`` and parses ``silence_start:`` /
    ``silence_end:`` lines from stderr. A trailing ``silence_start`` without
    ``silence_end`` ends at *duration*, or at the probed media duration when
    *duration* is None. With *start* > 0 the scan is windowed at that media
    offset and returned times are absolute media times.
    """
    start = float(start or 0.0)
    cmd = ["ffmpeg", "-v", "info"]
    if start > 0.0:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(path)]
    if start > 0.0 and duration is not None and float(duration) > start:
        cmd += ["-t", str(float(duration) - start)]
    cmd += ["-af", "silencedetect=n={}dB:d={}".format(threshold_db, min_len),
            "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=120)
    ranges = []
    pending_start = None
    for line in (result.stderr or "").splitlines():
        start_match = _SILENCE_START.search(line)
        if start_match:
            pending_start = float(start_match.group(1)) + start
            continue
        end_match = _SILENCE_END.search(line)
        if end_match and pending_start is not None:
            ranges.append({"start": float(pending_start),
                           "end": float(end_match.group(1)) + start})
            pending_start = None
    if pending_start is not None:
        if duration is not None:
            end = float(duration)
        else:
            end = _media_duration(path)
        ranges.append({"start": float(pending_start), "end": float(end)})
    ranges.sort(key=lambda item: (item["start"], item["end"]))
    return ranges


def _pad_range(start, end, padding, duration):
    lo = max(0.0, start - padding)
    hi = min(duration, end + padding)
    return lo, hi


def _resolve_media_path(asset_ref):
    if _HEX64.match(str(asset_ref)):
        from project import assets

        return assets.get_asset_info(str(asset_ref))["path"]
    return str(asset_ref)


def _find_track(project, track_id):
    for track in project.get("tracks", []):
        if track.get("track_id") == track_id:
            return track
    return None


def remove_silence(project_id, track="audio", threshold_db=-40.0, min_len=0.5,
                   padding=0.1, dry_run=True):
    """Plan (or apply) ripple deletions of silence on *track*.

    Returns ``{"ops": [...], "removed_seconds": float, "track": track}``.
    With ``dry_run=True`` the project is not touched. Otherwise the ops are
    applied through ``timeline.edits.TimelineProject.ripple_delete`` in
    descending start order and saved with one ``save_project`` call.
    """
    from project import store

    project = store.open_project(project_id)
    track_data = _find_track(project, track)
    clips = track_data.get("clips", []) if track_data else []
    duration = max((float(clip["tl_out"]) for clip in clips), default=0.0)
    if duration <= 0.0 or not clips:
        return {"ops": [], "removed_seconds": 0.0, "track": track}

    widened = []
    for clip in clips:
        media_path = _resolve_media_path(clip["asset_ref"])
        try:
            ranges = detect_silence(media_path, threshold_db=threshold_db,
                                    min_len=min_len, duration=float(clip["src_out"]),
                                    start=float(clip["src_in"]))
        except TypeError:
            ranges = detect_silence(media_path, threshold_db=threshold_db,
                                    min_len=min_len, duration=float(clip["src_out"]))
        for item in ranges:
            timeline_start = float(clip["tl_in"]) + (float(item["start"]) - float(clip["src_in"]))
            timeline_end = float(clip["tl_in"]) + (float(item["end"]) - float(clip["src_in"]))
            widened.append(_pad_range(timeline_start, timeline_end, float(padding), duration))
    widened.sort()
    merged = []
    for lo, hi in widened:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    removed_seconds = float(sum(hi - lo for lo, hi in merged))
    if removed_seconds >= duration - 1e-6:
        raise ValueError(
            "refusing to remove silence: the silence covers the whole track "
            "('{}', duration {}s); no clips were changed".format(track, duration)
        )
    ops = [{"op": "ripple_delete", "start": round(lo, 3), "end": round(hi, 3),
            "track": track} for lo, hi in merged]
    if dry_run:
        return {"ops": ops, "removed_seconds": removed_seconds, "track": track}

    from timeline.edits import TimelineProject

    timeline = TimelineProject.from_project(project)
    for op in sorted(ops, key=lambda item: item["start"], reverse=True):
        timeline.ripple_delete(start=op["start"], end=op["end"], track=track)
    store.save_project(timeline.to_project(project))
    return {"ops": ops, "removed_seconds": removed_seconds, "track": track}


def _as_scalar_float(value):
    if hasattr(value, "flat"):
        if getattr(value, "size", 1) == 0:
            return 0.0
        return float(value.flat[0])
    if isinstance(value, (list, tuple)):
        if not value:
            return 0.0
        return _as_scalar_float(value[0])
    return float(value)


def detect_beats(path):
    """Return ``{"beats": [...], "bpm": float, "confidence": float}``.

    Requires ``[analysis] beats_backend = "librosa"`` in the merged config
    and the optional librosa dependency installed.
    """
    from engine import config

    backend = str(config.get_config().get("analysis", {}).get("beats_backend", "none") or "none").strip()
    if backend.lower() in ("", "none"):
        raise ValueError(
            "[analysis] beats_backend is not configured: beat detection needs "
            "[analysis] beats_backend set to 'librosa' and the optional librosa "
            "dependency installed"
        )
    if backend.lower() != "librosa":
        raise ValueError(
            "[analysis] beats_backend is set to '{}', not 'librosa': beat "
            "detection needs [analysis] beats_backend set to 'librosa' and the "
            "optional librosa dependency installed".format(backend)
        )
    import librosa

    try:
        y, sr = librosa.load(str(path))
    except Exception:
        y, sr = None, 22050
    try:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    except TypeError:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    beats = list(beats) if beats is not None else []
    if beats and hasattr(librosa, "frames_to_time") and all(
        _as_scalar_float(b).is_integer() for b in beats
    ):
        try:
            beats = [_as_scalar_float(b) for b in librosa.frames_to_time(beats, sr=sr)]
        except Exception:
            pass
    beats = sorted(_as_scalar_float(b) for b in beats)
    bpm = _as_scalar_float(tempo) if tempo is not None else 0.0
    if len(beats) < 2 or bpm <= 0.0:
        confidence = 0.0 if not beats else 0.5
    else:
        intervals = [b - a for a, b in zip(beats, beats[1:])]
        mean_interval = sum(intervals) / len(intervals)
        if mean_interval > 0.0 and all(abs(i - mean_interval) <= 0.15 * mean_interval for i in intervals):
            confidence = 0.9
        else:
            confidence = 0.6
    return {"beats": beats, "bpm": bpm, "confidence": float(confidence)}


def snap_cuts_to_beats(project_id, track="video", music_track="audio",
                       tolerance=0.05, dry_run=True):
    """Snap clip starts on *track* to detected beats of the music track."""
    from project import store

    project = store.open_project(project_id)
    music = _find_track(project, music_track)
    music_clips = music.get("clips", []) if music else []
    if not music_clips:
        raise ValueError("snap_cuts_to_beats: music track '{}' has no clips".format(music_track))
    first = music_clips[0]
    detected = detect_beats(_resolve_media_path(first["asset_ref"]))
    beats = list(detected.get("beats", []) or [])
    confidence = float(detected.get("confidence", 0.0))
    track_data = _find_track(project, track)
    cuts = [clip for clip in (track_data.get("clips", []) if track_data else [])
            if float(clip["tl_in"]) > 0]

    def _unsnapped():
        return [{"clip_id": clip["clip_id"], "from": float(clip["tl_in"])} for clip in cuts]

    if confidence < MIN_BEAT_CONFIDENCE or not beats:
        return {"snapped": [], "unsnapped": _unsnapped(), "beats": [],
                "bpm": 0.0, "confidence": confidence}

    snapped = []
    unsnapped = []
    for clip in cuts:
        tl_in = float(clip["tl_in"])
        nearest = min(beats, key=lambda beat: abs(beat - tl_in))
        if abs(nearest - tl_in) <= float(tolerance):
            snapped.append({"clip_id": clip["clip_id"], "from": tl_in, "to": float(nearest)})
        else:
            unsnapped.append({"clip_id": clip["clip_id"], "from": tl_in})
    result = {"snapped": snapped, "unsnapped": unsnapped, "beats": beats,
              "bpm": _as_scalar_float(detected.get("bpm", 0.0)), "confidence": confidence}
    if dry_run or not snapped:
        return result
    from timeline.edits import TimelineProject

    timeline = TimelineProject.from_project(project)
    for entry in snapped:
        timeline.move(entry["clip_id"], track, entry["to"])
    store.save_project(timeline.to_project(project))
    return result
