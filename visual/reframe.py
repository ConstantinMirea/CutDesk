"""A1753: reframe a source clip to a target aspect with optional tracking."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

ASPECTS = {"9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5), "16:9": (16, 9)}
MODES = ("crop", "pad", "blur-pad", "fill")
TRACKS = ("none", "face", "subject")


class ReframeDependencyError(RuntimeError):
    """Raised when a reframe feature needs a dependency that is not installed."""


def _load_cv2():
    try:
        import cv2
    except ImportError:
        return None
    return cv2


def _first_asset_ref(project: dict) -> str:
    for track in project.get("tracks", []):
        clips = track.get("clips", [])
        if clips:
            return clips[0]["asset_ref"]
    raise ValueError("project has no clips to reframe")


def target_size(src_w: int, src_h: int, aspect: str) -> tuple[int, int]:
    aw, ah = ASPECTS[aspect]
    width = int(round((src_h * aw / ah) / 2.0)) * 2
    return (width, src_h)


def sample_times(duration: float, sample_fps: float = 3.0) -> list[float]:
    if not 2 <= sample_fps <= 5:
        raise ValueError("sample_fps must be between 2 and 5")
    times: list[float] = []
    index = 0
    while index / sample_fps < duration:
        times.append(index / sample_fps)
        index += 1
    return times


def _sample_frames(source, times: list[float], frame_dir) -> list[tuple[float, Path]]:
    directory = Path(frame_dir)
    directory.mkdir(parents=True, exist_ok=True)
    sampled: list[tuple[float, Path]] = []
    for index, t in enumerate(times):
        path = directory / f"frame_{index:03d}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", str(source),
             "-frames:v", "1", "-q:v", "2", str(path)],
            check=True, capture_output=True, text=True,
        )
        sampled.append((t, path))
    return sampled


def _yunet_model_path(model_path=None):
    if model_path is not None:
        return model_path
    from engine import config as config_mod

    value = config_mod.get_config().get("reframe", {}).get("yunet_model")
    if not value:
        raise ReframeDependencyError("set reframe.yunet_model in config.local.toml")
    return value


def detect_faces(frame_path, model_path=None) -> list[dict]:
    cv2 = _load_cv2()
    if cv2 is None:
        raise ReframeDependencyError("face tracking needs opencv-python: pip install opencv-python")
    model = _yunet_model_path(model_path)
    frame = cv2.imread(str(frame_path))
    if frame is None:
        return []
    height, width = frame.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(model), "", (width, height), 0.6, 0.3, 5000)
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    return [
        {"x": int(face[0]), "y": int(face[1]), "w": int(face[2]), "h": int(face[3])}
        for face in faces
    ]


def detect_subject(frame_path):
    cv2 = _load_cv2()
    if cv2 is None:
        raise ReframeDependencyError("face tracking needs opencv-python: pip install opencv-python")
    frame = cv2.imread(str(frame_path))
    if frame is None:
        return None
    height, width = frame.shape[:2]
    saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
    _, saliency_map = saliency.apply(frame)
    if saliency_map is None:
        return None
    _, max_value, _, _ = cv2.minMaxLoc(saliency_map)
    if not max_value:
        return None
    threshold = max_value * 0.5
    import numpy as np

    mask = (saliency_map >= threshold).astype("uint8")
    rows, cols = np.nonzero(mask)
    if len(cols) == 0:
        return None
    x0, x1 = int(cols.min()), int(cols.max())
    y0, y1 = int(rows.min()), int(rows.max())
    return {"x": x0, "y": y0, "w": max(1, x1 - x0 + 1), "h": max(1, y1 - y0 + 1)}


def smooth_path(centres: list[float | None], alpha: float = 0.25, dead_zone: float = 0.03) -> list[float]:
    out = []
    prev = 0.5
    for c in centres:
        if c is None:
            c = prev
        cur = prev + alpha * (c - prev)
        if abs(cur - prev) < dead_zone:
            cur = prev
        out.append(cur)
        prev = cur
    return out


def tracking_cache_path(asset_sha: str, cache_dir=None) -> Path:
    if cache_dir:
        root = Path(cache_dir)
    else:
        from engine import config as config_mod

        root = config_mod.work_dir() / "reframe_cache"
    return root / f"{asset_sha}.json"


def _write_tracking_cache(path: Path, source: str, track_centres: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps({"source": source, "track_centres": track_centres}),
        encoding="utf-8",
    )
    tmp.replace(path)


def _read_tracking_cache(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _centre_segment(meta: dict, W: int, H: int) -> dict:
    return {"t": 0.0, "x": (meta["width"] - W) // 2, "y": 0, "w": W, "h": H}


def reframe(project, aspect="9:16", mode="crop", track="none", *, probe=None,
            frame_dir=None, cache_dir=None, sample_fps=3.0) -> dict:
    if aspect not in ASPECTS:
        raise ValueError("aspect must be one of 9:16, 1:1, 4:5, 16:9")
    if mode not in MODES:
        raise ValueError("mode must be one of crop, pad, blur-pad, fill")
    if track not in TRACKS:
        raise ValueError("track must be one of none, face, subject")
    if not 2 <= sample_fps <= 5:
        raise ValueError("sample_fps must be between 2 and 5")

    from engine import probe as probe_mod

    source = _first_asset_ref(project)
    meta = (probe or probe_mod.probe_asset)(source)
    W, H = target_size(meta["width"], meta["height"], aspect)

    if W >= meta["width"]:
        return {
            "aspect": aspect, "mode": mode, "track": track, "source": "none",
            "filter": "", "segments": [], "cached": False,
            "asset_sha": meta["sha256"], "track_centres": [],
        }

    if track != "none" and mode != "crop":
        raise ValueError("tracked reframe requires mode='crop'")

    if track == "none":
        segment = _centre_segment(meta, W, H)
        x = segment["x"]
        if mode == "crop":
            filter_str = f"crop={W}:{H}:x={x}:y=0"
        elif mode == "pad":
            filter_str = (
                f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
            )
        elif mode == "blur-pad":
            filter_str = (
                f"split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H},gblur=sigma=20[bg];[b]scale={W}:{H}:"
                f"force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
            )
        else:  # fill
            filter_str = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
        return {
            "aspect": aspect, "mode": mode, "track": track, "source": "centre",
            "filter": filter_str, "segments": [segment], "cached": False,
            "asset_sha": meta["sha256"], "track_centres": [],
        }

    if _load_cv2() is None:
        raise ReframeDependencyError("face tracking needs opencv-python: pip install opencv-python")

    cache_path = tracking_cache_path(meta["sha256"], cache_dir)
    cached = False
    times: list[float] = []
    track_centres: list = []
    cached_data = _read_tracking_cache(cache_path) if cache_path.is_file() else None
    if cached_data is not None and "track_centres" in cached_data:
        cached = True
        track_centres = list(cached_data["track_centres"])
    else:
        times = sample_times(meta["duration"], sample_fps)
        effective_frame_dir = frame_dir
        if effective_frame_dir is None:
            import tempfile

            effective_frame_dir = Path(tempfile.gettempdir()) / "cutdesk_reframe_frames"
        frames = _sample_frames(source, times, effective_frame_dir)
        for _t, frame_path in frames:
            if track == "face":
                boxes = detect_faces(frame_path)
                box = max(boxes, key=lambda b: b["w"] * b["h"], default=None)
            else:
                box = detect_subject(frame_path)
            if box is None:
                track_centres.append(None)
            else:
                track_centres.append((box["x"] + box["w"] / 2) / meta["width"])
        _write_tracking_cache(cache_path, track, track_centres)

    if cached:
        times = sample_times(meta["duration"], sample_fps)

    if not track_centres or all(c is None for c in track_centres):
        segment = _centre_segment(meta, W, H)
        return {
            "aspect": aspect, "mode": mode, "track": track, "source": "centre",
            "filter": f"crop={W}:{H}:x={segment['x']}:y=0",
            "segments": [segment], "cached": cached,
            "asset_sha": meta["sha256"], "track_centres": track_centres,
        }

    smoothed = smooth_path(track_centres)
    segments = [
        {"t": t, "x": round(cx * (meta["width"] - W)), "y": 0, "w": W, "h": H}
        for t, cx in zip(times, smoothed)
    ]
    filter_str = (
        "sendcmd=c='" + "; ".join(f"{seg['t']:.2f} crop x {seg['x']}" for seg in segments)
        + f"',crop={W}:{H}:x={segments[0]['x']}:y=0"
    )
    return {
        "aspect": aspect, "mode": mode, "track": track, "source": track,
        "filter": filter_str, "segments": segments, "cached": cached,
        "asset_sha": meta["sha256"], "track_centres": track_centres,
    }
