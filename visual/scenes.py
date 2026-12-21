"""A1843: scene/shot detection for the CutDesk visual pipeline.

Builds on engine/probe.py (run_command / probe_asset), engine/config.py
(work_dir), timeline/edits.py (TimelineProject) and project/store.py
(save_project). The ffmpeg scene-score detector (libavfilter's scene
detection, via ``select='gte(scene,0)'`` + ``metadata=print``) is the
default and works out of the box; PySceneDetect is reachable only by
naming detector ``"pyscenedetect"`` and its absence raises the named
RuntimeError, never a bare ImportError.

Asset registry contract (A1763, kept scenes-local on purpose): ``<work_dir>/assets/index.json``
is a JSON object mapping asset_id -> file name under ``<work_dir>/assets/``.
project/assets.py at BASE carries a different registry shape; do not repoint it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from engine import config as engine_config
from engine import probe as engine_probe


def _frame_at(seconds, fps):
    return int(round(seconds * fps))


def resolve_asset_path(asset_id, work_dir=None):
    """Return the Path of *asset_id* from ``<work_dir>/assets/index.json``.

    The index is a JSON object mapping asset_id -> file name under the assets
    directory. A missing index, an unknown asset_id or a file name that escapes
    the assets dir all raise ValueError naming what to fix.
    """
    root = Path(engine_config.work_dir() if work_dir is None else work_dir)
    assets_dir = root / "assets"
    index = assets_dir / "index.json"
    if not index.is_file():
        raise ValueError(
            "unknown asset_id '{}': add it to {}/index.json (assets registry)".format(asset_id, assets_dir)
        )
    try:
        mapping = json.loads(index.read_text(encoding="utf-8"))
    except ValueError:
        raise ValueError(
            "unknown asset_id '{}': add it to {}/index.json (assets registry)".format(asset_id, assets_dir)
        ) from None
    if not isinstance(mapping, dict) or asset_id not in mapping:
        raise ValueError(
            "unknown asset_id '{}': add it to {}/index.json (assets registry)".format(asset_id, assets_dir)
        )
    path = Path(str(mapping[asset_id]))
    if not path.is_absolute():
        path = assets_dir / path
    resolved = path.resolve()
    if assets_dir.resolve() not in resolved.parents:
        raise ValueError(
            "unknown asset_id '{}': add it to {}/index.json (assets registry)".format(asset_id, assets_dir)
        )
    return resolved


class FfmpegSceneDetector:
    """Default scene detector: libavfilter scene scores through engine.probe.run_command."""

    name = "ffmpeg"

    def scores(self, path):
        """Return [(pts_time, scene_score)] from one ffmpeg scene-detection pass."""
        output = engine_probe.run_command([
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-filter:v", "select='gte(scene,0)',metadata=print:file=-",
            "-an", "-f", "null", "-",
        ])
        return _parse_scene_scores(output)


class PySceneDetectDetector:
    """Optional PySceneDetect detector, selected only by the name 'pyscenedetect'."""

    name = "pyscenedetect"

    def scores(self, path):
        try:
            from scenedetect import open_video
            from scenedetect.detectors import ContentDetector
            from scenedetect.video_manager import VideoManager
        except ImportError:
            raise RuntimeError(
                "scene detector 'pyscenedetect' needs the 'scenedetect' package: "
                "install it with pip install scenedetect[opencv] or set detector = \"ffmpeg\""
            ) from None
        video_manager = VideoManager([str(path)])
        detector = ContentDetector()
        video_manager.start()
        try:
            detector.process_video(video_manager)
        finally:
            video_manager.release()
        return [(float(frame.get_seconds()), float(frame.get_score()))
                for frame in detector.get_frames()]


def _parse_scene_scores(output):
    """Parse ffmpeg's metadata=print stdout into (pts_time, scene_score) pairs."""
    pairs = []
    pts_time = None
    for line in output.splitlines():
        line = line.strip()
        if "pts_time:" in line:
            pts_time = _tail_after(line, "pts_time:")
        elif "lavfi.scene_score=" in line:
            raw = _tail_after(line, "lavfi.scene_score=")
            pairs.append((float(pts_time), float(raw)))
    return pairs


def _tail_after(line, marker):
    index = line.index(marker) + len(marker)
    return line[index:].strip()


_DETECTOR_CLASSES = {
    "ffmpeg": FfmpegSceneDetector,
    "pyscenedetect": PySceneDetectDetector,
}


def _get_detector(detector):
    detector_class = _DETECTOR_CLASSES.get(str(detector))
    if detector_class is None:
        raise ValueError(
            "unknown scene detector '{}': use 'ffmpeg' (default) or 'pyscenedetect'".format(detector)
        )
    return detector_class()


def select_cuts(scores, threshold, adaptive=False):
    """Return [(frame, seconds)] cut points from (pts_time, scene_score) pairs.

    A frame counts when its score is greater than *threshold*; with adaptive=True
    a frame also counts when it is a local maximum (higher than both neighbours)
    and its score is greater than half the threshold (the fade path). Frames are
    mapped through _frame_at(seconds, fps); results are deduplicated and sorted
    ascending. *fps* rides on the scores list as ``scores.fps`` (set by
    detect_scenes) and falls back to the pair count.
    """
    if not scores:
        return []
    fps = float(getattr(scores, "fps", 0) or 0) or len(scores)
    values = [float(score) for _pts, score in scores]
    times = [float(pts) for pts, _score in scores]
    picked = {}
    for index, value in enumerate(values):
        is_cut = value > threshold
        if not is_cut and adaptive:
            left = values[index - 1] if index > 0 else float("-inf")
            right = values[index + 1] if index < len(values) - 1 else float("-inf")
            is_cut = value > 0.5 * threshold and value > left and value > right
        if is_cut:
            picked[index] = (times[index], _frame_at(times[index], fps))
    return sorted(picked.values(), key=lambda pair: pair[1])


def _cache_path(work_dir, sha256):
    return Path(work_dir) / "cache" / "scenes" / "{}.json".format(sha256)


def _atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def detect_scenes(asset_id, threshold=0.3, adaptive=False, detector="ffmpeg", work_dir=None):
    """Detect scene shots of *asset_id*; sha-keyed cache under <work_dir>/cache/scenes.

    Returns {"asset_id", "sha256", "fps", "frame_count", "threshold", "detector",
    "cached", "shots": [{"start_frame", "start", "end_frame", "end"}]}. The first
    shot starts at frame 0, the last ends at frame_count = int(round(duration * fps)).
    """
    root = Path(engine_config.work_dir() if work_dir is None else work_dir)
    path = resolve_asset_path(asset_id, work_dir=root)
    info = engine_probe.probe_asset(path)
    fps = float(info.get("fps") or 0)
    duration = float(info.get("duration") or 0)
    frame_count = int(round(duration * fps))

    cache = _cache_path(root, info["sha256"])
    cache_key = {"sha256": info["sha256"], "threshold": threshold,
                 "adaptive": bool(adaptive), "detector": str(detector)}
    if cache.is_file():
        try:
            stored = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:
            stored = None
        if isinstance(stored, dict) and stored.get("cache_key") == cache_key:
            result = dict(stored["result"])
            result["cached"] = True
            return result

    raw_scores = _get_detector(detector).scores(path)

    class _ScoredScores(list):
        """Score list that carries the asset fps for select_cuts."""

    scored = _ScoredScores((float(pts), float(score)) for pts, score in raw_scores)
    scored.fps = fps
    cuts = select_cuts(scored, threshold, adaptive=adaptive)

    shots = []
    for index, (frame, _seconds) in enumerate(cuts):
        end_frame = cuts[index + 1][0] if index + 1 < len(cuts) else frame_count
        shots.append({
            "start_frame": frame,
            "start": frame / fps if fps else 0.0,
            "end_frame": end_frame,
            "end": end_frame / fps if fps else 0.0,
        })

    result = {
        "asset_id": str(asset_id),
        "sha256": info["sha256"],
        "fps": fps,
        "frame_count": frame_count,
        "threshold": threshold,
        "detector": str(detector),
        "cached": False,
        "shots": shots,
    }
    _atomic_write_json(cache, {"cache_key": cache_key, "result": result})
    return result


def split_at_scenes(project, clip_id, threshold=0.3, adaptive=False, save=True, work_dir=None):
    """Split *clip_id* in *project* at the detected scene cuts; saves one version.

    Cut boundaries with src_in < b < src_out become timeline points tl_in + (b -
    src_in) and are applied through TimelineProject in descending order; only the
    saved path touches project.store.save_project (exactly one version bump).
    """
    from timeline.edits import TimelineProject

    track = None
    for candidate in project.get("tracks", []):
        for clip in candidate.get("clips", []):
            if clip.get("clip_id") == clip_id:
                track = candidate
                break
        if track is not None:
            break
    if track is None:
        raise KeyError(clip_id)

    clip = next(candidate for candidate in track["clips"]
                if candidate["clip_id"] == clip_id)
    src_in = float(clip["src_in"])
    src_out = float(clip["src_out"])
    tl_in = float(clip["tl_in"])

    detection = detect_scenes(clip["asset_ref"], threshold=threshold,
                              adaptive=adaptive, work_dir=work_dir)
    fps = float(detection.get("fps") or 0)
    boundaries = sorted({shot["start"] for shot in detection["shots"]
                        if src_in < shot["start"] < src_out})
    timeline = TimelineProject.from_project(project)
    for boundary in sorted(boundaries, reverse=True):
        timeline.split(clip_id, tl_in + (boundary - src_in))
    timeline.to_project(project)

    clips_on_track = len(track["clips"])
    if not boundaries:
        return {
            "clip_id": clip_id,
            "cuts": [],
            "splits": 0,
            "clips": clips_on_track,
            "saved": False,
            "version": project["version"],
        }

    if save:
        from project import store
        store.save_project(project, work_dir=work_dir)

    return {
        "clip_id": clip_id,
        "cuts": [tl_in + (boundary - src_in) for boundary in boundaries],
        "splits": len(boundaries),
        "clips": clips_on_track,
        "saved": bool(save),
        "version": project["version"],
    }