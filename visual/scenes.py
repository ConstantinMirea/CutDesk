"""A1843: scene/shot detection for CutDesk assets.

Detects shot boundaries with ffmpeg's lavfi scene filter by default; the
PySceneDetect backend is selectable only by detector name. Results are cached
per content hash, and ``split_at_scenes`` splits a timeline clip at the
detected boundaries through :class:`timeline.edits.TimelineProject`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def _frame_at(seconds, fps):
    return int(round(seconds * fps))


def _default_work_dir():
    from engine import config

    return Path(config.work_dir())


def resolve_asset_path(asset_id, work_dir=None):
    """Resolve *asset_id* through ``<work_dir>/assets/index.json``.

    The registry maps an asset id to a file name under ``<work_dir>/assets/``.
    A missing index, an unknown id, or a name that escapes the assets dir
    raises the same fix-it :class:`ValueError`.
    """
    base = Path(work_dir) if work_dir is not None else _default_work_dir()
    assets_dir = base / "assets"
    index_path = assets_dir / "index.json"
    message = "unknown asset_id '{}': add it to {}/index.json (assets registry)".format(
        asset_id, assets_dir)
    if not index_path.is_file():
        raise ValueError(message)
    try:
        registry = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(message) from None
    if not isinstance(registry, dict) or asset_id not in registry:
        raise ValueError(message)
    candidate = (assets_dir / str(registry[asset_id])).resolve()
    root = assets_dir.resolve()
    if os.path.commonpath((str(root), str(candidate))) != str(root):
        raise ValueError(message)
    return candidate


class FfmpegSceneDetector:
    """Scene scores from ffmpeg's lavfi ``scene`` filter."""

    def scores(self, path):
        import engine.probe

        output = engine.probe.run_command([
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-filter:v", "select='gte(scene,0)',metadata=print:file=-",
            "-an", "-f", "null", "-",
        ])
        results = []
        pending_time = None
        for line in output.splitlines():
            stripped = line.strip()
            if stripped.startswith("pts_time:"):
                try:
                    pending_time = float(stripped.split(":", 1)[1].strip())
                except ValueError:
                    pending_time = None
            elif "lavfi.scene_score=" in stripped:
                if pending_time is None:
                    continue
                try:
                    score = float(stripped.rsplit("lavfi.scene_score=", 1)[1].strip())
                except ValueError:
                    continue
                results.append((pending_time, score))
                pending_time = None
        return results


class PySceneDetectDetector:
    """PySceneDetect backend, selected only by detector name."""

    def scores(self, path):
        try:
            from scenedetect import ContentDetector, SceneManager, open_video
        except ImportError:
            raise RuntimeError(
                "scene detector 'pyscenedetect' needs the 'scenedetect' package: "
                "install it with pip install scenedetect[opencv] or set "
                'detector = "ffmpeg"'
            ) from None
        video = open_video(str(path))
        manager = SceneManager()
        manager.add_detector(ContentDetector())
        manager.cut_all(video)
        return [(start.get_seconds(), 1.0) for start, _end in manager.get_scene_list()]


def select_cuts(scores, threshold, adaptive=False, fps=25):
    """Return sorted, deduplicated ``(frame, seconds)`` cuts above *threshold*.

    With ``adaptive=True`` a frame also counts when it is a local maximum
    (higher than both neighbours) and its score exceeds ``0.5 * threshold``.
    """
    found = set()
    for index, (seconds, score) in enumerate(scores):
        counts = score > threshold
        if not counts and adaptive:
            if 0 < index < len(scores) - 1:
                counts = (score > scores[index - 1][1] and score > scores[index + 1][1]
                          and score > 0.5 * threshold)
        if counts:
            found.add((_frame_at(seconds, fps), float(seconds)))
    return sorted(found)


def _get_detector(name):
    if name == "ffmpeg":
        return FfmpegSceneDetector()
    if name == "pyscenedetect":
        return PySceneDetectDetector()
    raise ValueError(
        "unknown scene detector '{}': use detector = \"ffmpeg\" (default) or "
        'detector = "pyscenedetect"'.format(name)
    )


def detect_scenes(asset_id, threshold=0.3, adaptive=False, detector="ffmpeg", work_dir=None):
    """Detect shots for *asset_id* and return the shot list, cached by hash."""
    base = Path(work_dir) if work_dir is not None else _default_work_dir()
    path = resolve_asset_path(asset_id, work_dir=base)
    import engine.probe

    probe = engine.probe.probe_asset(path)
    sha256 = probe["sha256"]
    fps = float(probe["fps"])
    duration = float(probe["duration"])
    frame_count = int(round(duration * fps))
    cache_dir = base / "cache" / "scenes"
    cache_path = cache_dir / "{}.json".format(sha256)
    cache_key = {"sha256": sha256, "threshold": threshold,
                 "adaptive": bool(adaptive), "detector": detector}
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, dict) and payload.get("cache_key") == cache_key \
                and isinstance(payload.get("result"), dict):
            stored = dict(payload["result"])
            stored["cached"] = True
            return stored
    scores = _get_detector(detector).scores(path)
    boundaries = [frame for frame, _seconds in
                  select_cuts(scores, threshold, adaptive, fps=fps)
                  if 0 < frame < frame_count]
    points = [0] + boundaries + [frame_count]
    shots = [{"start_frame": points[i], "start": points[i] / fps,
              "end_frame": points[i + 1], "end": points[i + 1] / fps}
             for i in range(len(points) - 1)]
    result = {"asset_id": asset_id, "sha256": sha256, "fps": fps,
              "frame_count": frame_count, "threshold": threshold,
              "detector": detector, "cached": False, "shots": shots}
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(cache_path.name + ".tmp")
    temporary.write_text(json.dumps({"cache_key": cache_key, "result": result}),
                         encoding="utf-8")
    os.replace(temporary, cache_path)
    return result


def _find_clip(project, clip_id):
    for track in project.get("tracks", []):
        for clip in track.get("clips", []):
            if clip.get("clip_id") == clip_id:
                return track, clip
    return None, None


def split_at_scenes(project, clip_id, threshold=0.3, adaptive=False, save=True, work_dir=None):
    """Split *clip_id* at its asset's detected scene boundaries.

    Returns the cut (timeline) points, split count, clip count on the track
    and whether the project was saved. With no cuts nothing is saved.
    """
    track, clip = _find_clip(project, clip_id)
    if clip is None:
        raise KeyError(clip_id)
    detected = detect_scenes(clip["asset_ref"], threshold=threshold,
                             adaptive=adaptive, work_dir=work_dir)
    src_in = float(clip["src_in"])
    src_out = float(clip["src_out"])
    tl_in = float(clip["tl_in"])
    cuts = []
    for shot in detected["shots"][1:]:
        boundary = float(shot["start"])
        if src_in < boundary < src_out:
            cuts.append(tl_in + (boundary - src_in))
    cuts = sorted(set(cuts))
    if not cuts:
        return {"clip_id": clip_id, "cuts": [], "splits": 0,
                "clips": len(track.get("clips", [])), "saved": False,
                "version": project["version"]}
    from timeline.edits import TimelineProject

    timeline = TimelineProject.from_project(project)
    for point in sorted(cuts, reverse=True):
        timeline.split(clip_id, point)
    timeline.to_project(project)
    track_after, _ = _find_clip(project, clip_id)
    saved = False
    if save:
        from project import store

        store.save_project(project, work_dir=work_dir)
        saved = True
    return {"clip_id": clip_id, "cuts": cuts, "splits": len(cuts),
            "clips": len(track_after.get("clips", [])) if track_after else 0,
            "saved": saved, "version": project["version"]}
