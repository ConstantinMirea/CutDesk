"""A1899: export CutDesk projects to OpenTimelineIO and import them back.

CutDesk times are seconds (floats); OTIO ``RationalTime.value`` values are
frames at ``fps``. ``opentimelineio`` is imported lazily inside the functions
only, so this module (and the MCP layer) loads without it installed.
"""

from __future__ import annotations

import os
from pathlib import Path

OTIO_FPS = 24.0


class OtioExportError(ValueError):
    """Raised for an unexportable project, output path or OTIO import."""


class _OtioApi:
    """Names from the real opentimelineio 0.18.1 API, resolved by _otio()."""

    def __init__(self, schema, opentime, adapters):
        self.Timeline = schema.Timeline
        self.Track = schema.Track
        self.Clip = schema.Clip
        self.Gap = schema.Gap
        self.Transition = schema.Transition
        self.Marker = schema.Marker
        self.ExternalReference = schema.ExternalReference
        self.LinearTimeWarp = schema.LinearTimeWarp
        self.RationalTime = opentime.RationalTime
        self.TimeRange = opentime.TimeRange
        self.adapters = adapters


def _otio():
    """Import opentimelineio lazily, naming the fix when it is missing."""
    try:
        import opentimelineio as otio
        from opentimelineio import adapters, opentime, schema
    except ImportError as err:
        raise OtioExportError(
            "otio_export: not configured: opentimelineio is not installed; "
            "install opentimelineio to enable OTIO export"
        ) from err
    return _OtioApi(schema, opentime, adapters)


def _media_path(project, asset_ref):
    """Resolve *asset_ref* to a media path, or return it unchanged."""
    text = str(asset_ref)
    if Path(text).is_absolute() or "/" in text or "\\" in text:
        return text
    return project.get("assets", {}).get(asset_ref, {}).get("path", asset_ref)


def _within_media_roots(path, roots) -> bool:
    """Same containment test as engine.export._within_roots."""
    try:
        resolved = os.path.normcase(str(Path(str(path)).resolve()))
    except (OSError, RuntimeError, ValueError):
        return False
    for root in roots:
        try:
            root_text = os.path.normcase(str(Path(str(root)).resolve()))
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved == root_text or resolved.startswith(root_text + os.sep):
            return True
    return False


def _frames(seconds, fps):
    return seconds * fps


def export_otio(project, path, fps=None) -> dict:
    """Export *project* (times in seconds) to an OTIO file at *path*."""
    api = _otio()
    fps = float(fps or project.get("fps") or OTIO_FPS)

    tracks = project.get("tracks", []) or []
    total_clips = sum(len(track.get("clips", []) or []) for track in tracks)
    if total_clips == 0:
        raise OtioExportError(
            "otio_export: project '{}' has no clips; "
            "add at least one clip before exporting".format(project.get("name", ""))
        )

    from engine import config

    if _within_media_roots(path, config.media_roots()):
        raise OtioExportError(
            "otio_export: output path '{}' is inside the media root; "
            "choose a path outside [paths] media_roots in the config".format(path)
        )

    warnings = []
    timeline = api.Timeline(name=project.get("name", ""), global_start_time=None)
    otio_tracks = []
    for track in tracks:
        otio_track = api.Track(
            name=track.get("track_id", ""),
            kind="Video" if track.get("kind") == "video" else "Audio",
        )
        cursor = 0.0
        for clip in track.get("clips", []) or []:
            tl_in = float(clip["tl_in"])
            src_in = float(clip["src_in"])
            src_out = float(clip["src_out"])
            tl_out = float(clip.get("tl_out", tl_in + (src_out - src_in)))
            if tl_in > cursor:
                otio_track.append(
                    api.Gap(
                        source_range=api.TimeRange(
                            start_time=api.RationalTime(_frames(cursor, fps), fps),
                            duration=api.RationalTime(_frames(tl_in - cursor, fps), fps),
                        )
                    )
                )
            media_reference = api.ExternalReference(
                target_url=_media_path(project, clip["asset_ref"])
            )
            speed = clip.get("speed")
            if isinstance(speed, dict) and "start" in speed and "end" in speed:
                start_speed = float(speed["start"])
                end_speed = float(speed["end"])
                if start_speed != end_speed:
                    warnings.append(
                        "speed ramp on clip '{}' approximated with LinearTimeWarp "
                        "per segment (start={}, end={})".format(
                            clip["clip_id"], speed["start"], speed["end"]
                        )
                    )
                    src_frames = _frames(src_out - src_in, fps)
                    tl_frames = _frames(tl_out - tl_in, fps)
                    half_src = int(round(src_frames / 2))
                    half_tl = int(round(tl_frames / 2))
                    first = api.Clip(
                        name="{}-1".format(clip["clip_id"]),
                        source_range=api.TimeRange(
                            start_time=api.RationalTime(_frames(src_in, fps), fps),
                            duration=api.RationalTime(half_src, fps),
                        ),
                        media_reference=media_reference,
                    )
                    first.effects.append(api.LinearTimeWarp(time_scalar=start_speed))
                    otio_track.append(first)
                    second = api.Clip(
                        name="{}-2".format(clip["clip_id"]),
                        source_range=api.TimeRange(
                            start_time=api.RationalTime(_frames(src_in, fps) + half_src, fps),
                            duration=api.RationalTime(int(round(src_frames)) - half_src, fps),
                        ),
                        media_reference=media_reference,
                    )
                    second.effects.append(api.LinearTimeWarp(time_scalar=end_speed))
                    otio_track.append(second)
                else:
                    single = api.Clip(
                        name=clip["clip_id"],
                        source_range=api.TimeRange(
                            start_time=api.RationalTime(_frames(src_in, fps), fps),
                            duration=api.RationalTime(_frames(src_out - src_in, fps), fps),
                        ),
                        media_reference=media_reference,
                    )
                    single.effects.append(api.LinearTimeWarp(time_scalar=start_speed))
                    otio_track.append(single)
            else:
                single = api.Clip(
                    name=clip["clip_id"],
                    source_range=api.TimeRange(
                        start_time=api.RationalTime(_frames(src_in, fps), fps),
                        duration=api.RationalTime(_frames(src_out - src_in, fps), fps),
                    ),
                    media_reference=media_reference,
                )
                if isinstance(speed, (int, float)) and not isinstance(speed, bool):
                    single.effects.append(api.LinearTimeWarp(time_scalar=float(speed)))
                otio_track.append(single)
            transition = clip.get("transition_out")
            if isinstance(transition, dict) and transition.get("name"):
                duration_frames = float(transition.get("duration_frames", 0))
                half = duration_frames / 2
                otio_track.append(
                    api.Transition(
                        name=transition["name"],
                        in_offset=api.RationalTime(half, fps),
                        out_offset=api.RationalTime(half, fps),
                    )
                )
            cursor = tl_out
        timeline.tracks.append(otio_track)
        otio_tracks.append(otio_track)

    for marker in project.get("markers", []) or []:
        if "frame" in marker:
            frame = int(marker["frame"])
        elif "seconds" in marker:
            frame = int(round(float(marker["seconds"]) * fps))
        else:
            continue
        target_track = None
        for wanted in (marker.get("track_id"), marker.get("track")):
            if wanted:
                target_track = next((t for t in otio_tracks if t.name == wanted), None)
                if target_track is not None:
                    break
        if target_track is None:
            target_track = next(
                (t for t in otio_tracks if str(getattr(t, "kind", "")) == "Video"),
                otio_tracks[0] if otio_tracks else None,
            )
        if target_track is None:
            continue
        target_track.markers.append(
            api.Marker(
                name=marker.get("name", ""),
                marked_range=api.TimeRange(
                    start_time=api.RationalTime(frame, fps),
                    duration=api.RationalTime(0, fps),
                ),
            )
        )

    not_representable = []
    for overlay in project.get("overlays", []) or []:
        overlay_id = overlay.get("overlay_id", "") if isinstance(overlay, dict) else overlay
        not_representable.append("overlay:{}".format(overlay_id))
    for key in project.get("render_settings", {}) or {}:
        not_representable.append("render_settings:{}".format(key))
    note = "OTIO export: {} track(s), {} clip(s); not representable: {}".format(
        len(tracks), total_clips, ", ".join(not_representable) or "none"
    )

    parent = Path(str(path)).parent
    if str(parent):
        parent.mkdir(parents=True, exist_ok=True)
    api.adapters.write_to_file(timeline, str(path))
    return {
        "path": str(path),
        "fps": fps,
        "tracks": len(tracks),
        "clips": total_clips,
        "warnings": warnings,
        "not_representable": not_representable,
        "note": note,
    }


def import_otio(path) -> dict:
    """Read an OTIO file at *path* and report its tracks, clips and markers."""
    api = _otio()
    if not Path(str(path)).is_file():
        raise OtioExportError(
            "otio_export: cannot import '{}': file does not exist; "
            "check the path and export the project first".format(path)
        )
    timeline = api.adapters.read_from_file(str(path))
    tracks = list(getattr(timeline, "tracks", []) or [])
    clips = 0
    for track in tracks:
        for child in track:
            if hasattr(child, "media_reference") and hasattr(child, "source_range"):
                clips += 1
    return {
        "timeline": timeline,
        "tracks": len(tracks),
        "clips": clips,
        "markers": sum(len(getattr(track, "markers", []) or []) for track in tracks),
    }


def _expected_clip_ranges(project, fps):
    """Flatten project clips into (name, src_start, src_duration, tl_start) frames."""
    expected = []
    for track in project.get("tracks", []) or []:
        for clip in track.get("clips", []) or []:
            src_in = float(clip["src_in"])
            src_out = float(clip["src_out"])
            tl_in = float(clip["tl_in"])
            tl_out = float(clip.get("tl_out", tl_in + (src_out - src_in)))
            speed = clip.get("speed")
            if isinstance(speed, dict) and "start" in speed and "end" in speed \
                    and float(speed["start"]) != float(speed["end"]):
                src_frames = _frames(src_out - src_in, fps)
                tl_frames = _frames(tl_out - tl_in, fps)
                half_src = int(round(src_frames / 2))
                half_tl = int(round(tl_frames / 2))
                expected.append(
                    ("{}-1".format(clip["clip_id"]), _frames(src_in, fps),
                     float(half_src), _frames(tl_in, fps))
                )
                expected.append(
                    ("{}-2".format(clip["clip_id"]), _frames(src_in, fps) + half_src,
                     float(int(round(src_frames)) - half_src),
                     _frames(tl_in, fps) + half_tl)
                )
            else:
                expected.append(
                    (clip["clip_id"], _frames(src_in, fps),
                     _frames(src_out - src_in, fps), _frames(tl_in, fps))
                )
    return expected


def compare_roundtrip(project, path, fps=None) -> dict:
    """Export *project* to *path*, re-import it and compare clip frames."""
    exported = export_otio(project, path, fps=fps)
    imported = import_otio(path)
    fps_value = float(exported["fps"])
    timeline = imported["timeline"]

    actual = []  # (name, src_start, src_duration, tl_start) in track order
    for track in getattr(timeline, "tracks", []) or []:
        cursor = 0
        for child in track:
            if hasattr(child, "media_reference") and hasattr(child, "source_range"):
                actual.append(
                    (
                        getattr(child, "name", ""),
                        child.source_range.start_time.value,
                        child.source_range.duration.value,
                        cursor,
                    )
                )
                cursor += child.source_range.duration.value
            elif hasattr(child, "source_range"):
                # A Gap advances the timeline cursor by its duration.
                cursor += child.source_range.duration.value
            # Transitions overlap neighbouring clips and do not advance it.

    differences = []
    expected = _expected_clip_ranges(project, fps_value)
    if len(expected) != len(actual):
        differences.append(
            "clip count expected {} clips, got {}".format(len(expected), len(actual))
        )
    for index, (exp_name, exp_src_start, exp_src_dur, exp_tl_start) in enumerate(expected):
        if index >= len(actual):
            break
        act_name, act_src_start, act_src_dur, act_tl_start = actual[index]
        if act_name != exp_name:
            differences.append(
                "clip '{}': expected name '{}', got '{}'".format(exp_name, exp_name, act_name)
            )
        if abs(act_src_start - exp_src_start) > 1e-6:
            differences.append(
                "clip '{}': source start expected {} frames, got {}".format(
                    exp_name, round(exp_src_start), act_src_start
                )
            )
        if abs(act_src_dur - exp_src_dur) > 1e-6:
            differences.append(
                "clip '{}': source duration expected {} frames, got {}".format(
                    exp_name, round(exp_src_dur), act_src_dur
                )
            )
        if abs(act_tl_start - exp_tl_start) > 1e-6:
            differences.append(
                "clip '{}': timeline start expected {} frames, got {}".format(
                    exp_name, round(exp_tl_start), act_tl_start
                )
            )
    return {
        "ok": not differences,
        "differences": differences,
        "warnings": list(exported.get("warnings", [])),
    }
