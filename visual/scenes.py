"""A1843: scene / shot detection for registered CutDesk assets.

The default detector is ffmpeg's lavfi ``scene`` filter, run through the
single engine-layer command runner (``engine.probe.run_command``). A
PySceneDetect detector is selectable only by the name ``"pyscenedetect"``
and raises a clear RuntimeError when the package is absent. Detection
results are cached per content hash under ``<work_dir>/cache/scenes/``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import engine.probe


def _frame_at(seconds, fps):
    return int(round(seconds * fps))


def _resolve_work_dir(work_dir=None):
    if work_dir is not None:
        return Path(work_dir)
    from engine import config

    return Path(config.work_dir())


def resolve_asset_path(asset_id, work_dir=None):
    """Resolve *asset_id* through ``<work_dir>/assets/index.json``.

    The registry maps a 64-hex sha256 asset id to an entry dict with a
    ``"path"`` key (see ``project.assets.register_asset``). A missing or
    unreadable index, a non-object index, an unknown id or an entry that is
    not a dict with a non-empty string ``"path"`` all raise the same fix-it
    ValueError. A valid entry is delegated to
    ``project.assets.resolve_asset_path`` so the file is re-hashed and any
    changed-since-import ValueError surfaces unchanged.
    """
    base = _resolve_work_dir(work_dir)
    index_path = base / "assets" / "index.json"
    error = ValueError(
        "unknown asset_id '{}': add it to {} (assets registry)".format(asset_id, index_path)
    )
    try:
        registry = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise error from None
    if not isinstance(registry, dict):
        raise error
    entry = registry.get(asset_id)
    if not isinstance(entry, dict):
        raise error
    path_value = entry.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise error
    from project import assets as _assets

    return Path(_assets.resolve_asset_path(asset_id, work_dir))


class FfmpegSceneDetector:
    """Return ``(pts_time, scene_score)`` pairs from ffmpeg's scene filter."""

    def scores(self, path):
        output = engine.probe.run_command([
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-filter:v", "select='gte(scene,0)',metadata=print:file=-",
            "-an", "-f", "null", "-",
        ])
        results = []
        current_pts = None
        for line in output.splitlines():
            if "pts_time:" in line:
                try:
                    current_pts = float(line.split("pts_time:", 1)[1].split()[0])
                except (IndexError, ValueError):
                    current_pts = None
            if "lavfi.scene_score=" in line:
                if current_pts is None:
                    continue
                try:
                    score = float(line.split("lavfi.scene_score=", 1)[1].split()[0])
                except (IndexError, ValueError):
                    continue
                results.append((current_pts, score))
        return results


class PySceneDetectDetector:
    """PySceneDetect detector, selectable only by name; ffmpeg stays default."""

    def scores(self, path):
        try:
            from scenedetect import ContentDetector, SceneManager, open_video
        except ImportError:
            raise RuntimeError(
                "scene detector 'pyscenedetect' needs the 'scenedetect' package: "
                'install it with pip install scenedetect[opencv] or set detector = "ffmpeg"'
            ) from None
        video = open_video(str(path))
        manager = SceneManager()
        manager.add_detector(ContentDetector())
        manager.cut_all(video)
        results = []
        for _start, end in manager.get_scene_list():
            results.append((float(end.get_seconds()), 1.0))
        return results


def select_cuts(scores, threshold, adaptive=False, fps=25):
    """Return deduplicated ``(frame, seconds)`` cut points, ascending.

    A frame counts when its score is greater than *threshold*; with
    ``adaptive`` it also counts when it is a local maximum above half the
    threshold (the fade path).
    """
    cut_seconds = set()
    for index, (seconds, score) in enumerate(scores):
        if score > threshold:
            cut_seconds.add(float(seconds))
        elif adaptive and 0 < index < len(scores) - 1 and score > 0.5 * threshold:
            if score > scores[index - 1][1] and score > scores[index + 1][1]:
                cut_seconds.add(float(seconds))
    return [(_frame_at(seconds, fps), seconds) for seconds in sorted(cut_seconds)]


def _detector_for(name):
    if name == "ffmpeg":
        return FfmpegSceneDetector()
    if name == "pyscenedetect":
        return PySceneDetectDetector()
    raise ValueError(
        "unknown scene detector '{}': use detector 'ffmpeg' (default) or 'pyscenedetect'".format(name)
    )


def detect_scenes(asset_id, threshold=0.3, adaptive=False, detector="ffmpeg", work_dir=None):
    """Detect shots for a registered asset, cached on its SHA-256."""
    base = _resolve_work_dir(work_dir)
    path = resolve_asset_path(asset_id, work_dir=base)
    probe = engine.probe.probe_asset(path)
    sha = probe["sha256"]
    fps = float(probe["fps"])
    duration = float(probe["duration"])
    frame_count = int(round(duration * fps))
    cache_dir = base / "cache" / "scenes"
    cache_path = cache_dir / "{}.json".format(sha)
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if (isinstance(cached, dict) and cached.get("threshold") == threshold
                and cached.get("adaptive") == adaptive
                and cached.get("detector") == detector
                and cached.get("sha256") == sha):
            result = dict(cached)
            result["cached"] = True
            return result
    scores = _detector_for(detector).scores(path)
    frames = [frame for frame, _seconds in select_cuts(scores, threshold, adaptive, fps=fps)
              if 0 < frame < frame_count]
    boundaries = [0] + sorted(set(frames)) + [frame_count]
    shots = []
    for start_frame, end_frame in zip(boundaries, boundaries[1:]):
        shots.append({
            "start_frame": start_frame,
            "start": start_frame / fps,
            "end_frame": end_frame,
            "end": end_frame / fps,
        })
    result = {
        "asset_id": asset_id,
        "sha256": sha,
        "fps": fps,
        "frame_count": frame_count,
        "threshold": threshold,
        "adaptive": adaptive,
        "detector": detector,
        "cached": False,
        "shots": shots,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name("{}.tmp".format(cache_path.name))
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(temporary, cache_path)
    return result


def split_at_scenes(project, clip_id, threshold=0.3, adaptive=False, save=True, work_dir=None):
    """Split the clip *clip_id* at detected scene boundaries."""
    from project import store
    from timeline.edits import TimelineProject

    target = None
    target_track = None
    for track in project.get("tracks", []):
        for clip in track.get("clips", []):
            if clip.get("clip_id") == clip_id:
                target = clip
                target_track = track
                break
        if target is not None:
            break
    if target is None:
        raise KeyError(clip_id)
    detection = detect_scenes(target["asset_ref"], threshold=threshold,
                              adaptive=adaptive, work_dir=work_dir)
    src_in = float(target["src_in"])
    src_out = float(target["src_out"])
    tl_in = float(target["tl_in"])
    points = []
    for shot in detection.get("shots", [])[1:]:
        boundary = float(shot["start"])
        if src_in < boundary < src_out:
            points.append(tl_in + (boundary - src_in))
    points = sorted(set(points))
    if not points:
        return {
            "clip_id": clip_id,
            "cuts": [],
            "splits": 0,
            "clips": len(target_track.get("clips", [])),
            "saved": False,
            "version": project["version"],
        }
    timeline = TimelineProject.from_project(project)
    for point in sorted(points, reverse=True):
        timeline.split(clip_id, point)
    timeline.to_project(project)
    if save:
        store.save_project(project, work_dir=work_dir)
        saved = True
    else:
        saved = False
    # Count clips on the track holding clip_id after the split.
    clips = 0
    for track in project.get("tracks", []):
        if any(clip.get("clip_id") == clip_id for clip in track.get("clips", [])):
            clips = len(track.get("clips", []))
            break
    return {
        "clip_id": clip_id,
        "cuts": points,
        "splits": len(points),
        "clips": clips,
        "saved": saved,
        "version": project["version"],
    }
