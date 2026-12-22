"""A1898: thumbnail picking and composition for registered CutDesk assets.

``pick_thumbnails`` samples frames with ffmpeg, scores each frame by
sharpness (Laplacian variance), optional face/eyes scorers and
Hasler-Suesstrunk colourfulness, and returns the best candidates.
``compose_thumbnail`` burns a brand title with plain ffmpeg ``drawtext``
plus a logo overlay into 1280x720 and 1080x1920 PNGs. ffmpeg runs through
the single engine-layer runner (``engine.probe.run_command``) and assets
resolve through ``visual.scenes.resolve_asset_path``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import engine.probe

BLUR_THRESHOLD = 100.0
DEFAULT_N = 5
OUTPUT_SIZES = ((1280, 720), (1080, 1920))
DEFAULT_LOGO = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "placeholder-logo.png"


def _resolve_asset_path(asset, work_dir=None):
    candidate = Path(str(asset))
    if candidate.is_file():
        return candidate
    from visual import scenes

    return Path(scenes.resolve_asset_path(str(asset), work_dir=work_dir))


def _sharpness(gray) -> float:
    """Laplacian variance of a 2-D grayscale array."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    centre = gray[1:-1, 1:-1].astype("float64")
    laplacian = (
        -4.0 * centre
        + gray[:-2, 1:-1].astype("float64")
        + gray[2:, 1:-1].astype("float64")
        + gray[1:-1, :-2].astype("float64")
        + gray[1:-1, 2:].astype("float64")
    )
    return float(laplacian.var())


def _colorfulness(rgb) -> float:
    """Hasler-Suesstrunk colourfulness of an RGB array."""
    array = rgb.astype("float64")
    red = array[:, :, 0]
    green = array[:, :, 1]
    blue = array[:, :, 2]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    std_rg = float(rg.std())
    std_yb = float(yb.std())
    mean_rg = float(rg.mean())
    mean_yb = float(yb.mean())
    return (std_rg ** 2 + std_yb ** 2) ** 0.5 + 0.3 * (mean_rg ** 2 + mean_yb ** 2) ** 0.5


def _score_frame(frame_path, face_scorer=None, eyes_scorer=None):
    from PIL import Image
    import numpy as np

    with Image.open(frame_path) as image:
        rgb = np.asarray(image.convert("RGB"))
        gray = np.asarray(image.convert("L"))
    sharpness = _sharpness(gray)
    colorfulness = _colorfulness(rgb)
    face = float(face_scorer(str(frame_path))) if face_scorer is not None else 0.0
    eyes = float(eyes_scorer(str(frame_path))) if eyes_scorer is not None else 0.0
    score = sharpness * 1.0 + face * 100.0 + eyes * 100.0 + colorfulness * 0.5
    return {
        "sharpness": float(sharpness),
        "face": float(face),
        "eyes": float(eyes),
        "colorfulness": float(colorfulness),
        "score": float(score),
    }


def pick_thumbnails(asset, n=DEFAULT_N, work_dir=None, face_scorer=None, eyes_scorer=None):
    """Sample *asset* and return the best-scoring thumbnail candidates."""
    path = _resolve_asset_path(asset, work_dir=work_dir)
    duration = float(engine.probe.probe_asset(path)["duration"])
    count = max(int(n), 8)
    fps = count / duration if duration > 0 else 1.0
    if work_dir is not None:
        frame_dir = Path(work_dir) / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        return _pick_from_frames(path, frame_dir, fps, count, n, face_scorer, eyes_scorer)
    with tempfile.TemporaryDirectory(prefix="cutdesk-thumbnails-") as tmp:
        return _pick_from_frames(path, Path(tmp), fps, count, n, face_scorer, eyes_scorer)


def _pick_from_frames(path, frame_dir, fps, count, n, face_scorer, eyes_scorer):
    engine.probe.run_command([
        "ffmpeg", "-hide_banner", "-y", "-i", str(path),
        "-vf", "fps={:.3f}".format(fps), "-frames:v", str(count),
        "-pix_fmt", "rgb24", str(frame_dir / "frame_%03d.png"),
    ])
    candidates = []
    for index, frame_path in enumerate(sorted(frame_dir.glob("frame_*.png"))):
        metrics = _score_frame(frame_path, face_scorer=face_scorer, eyes_scorer=eyes_scorer)
        candidates.append({"time": float(index) / float(fps), **metrics})
    candidates.sort(key=lambda item: item["score"], reverse=True)
    if candidates and all(item["sharpness"] < BLUR_THRESHOLD for item in candidates):
        return {
            "candidates": candidates[:1],
            "warning": "All sampled frames are blurry (sharpness below {}); "
                       "the best-scoring candidate was kept.".format(BLUR_THRESHOLD),
        }
    return {"candidates": candidates[: int(n)], "warning": None}


def _escape_drawtext_text(value: str) -> str:
    return (value.replace("\\", "\\\\")
                 .replace(":", "\\:")
                 .replace("'", "\\'")
                 .replace("%", "%%"))


def _find_font():
    candidates = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def compose_thumbnail(frame, title=None, template="youtube", logo_path=None,
                      work_dir=None, time=None):
    """Compose 1280x720 and 1080x1920 thumbnails from *frame* at *time*."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("compose_thumbnail requires 'title'; pass a non-empty title string")
    if time is None:
        time = 0.0
    time = float(time)
    path = _resolve_asset_path(frame, work_dir=work_dir)
    duration = float(engine.probe.probe_asset(path)["duration"])
    if time < 0 or time > duration:
        raise ValueError(
            "time {} is outside asset duration {}s; choose a timestamp between 0 and {}".format(
                time, duration, duration)
        )
    logo = Path(logo_path) if logo_path is not None else DEFAULT_LOGO
    if work_dir is not None:
        out_dir = Path(work_dir) / "thumbnails"
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="cutdesk-thumbnails-")) / "thumbnails"
    out_dir.mkdir(parents=True, exist_ok=True)
    escaped_text = _escape_drawtext_text(title)
    font = _find_font()
    font_part = ""
    if font is not None:
        font_part = "fontfile='{}':".format(
            str(font).replace("\\", "/").replace(":", "\\\\:"))
    outputs = []
    argvs = []
    for width, height in OUTPUT_SIZES:
        output = out_dir / "thumbnail-{}x{}.png".format(width, height)
        logo_width = max(64, width // 5)
        drawtext = (
            "drawtext={}text='{}':fontcolor=white:box=1:boxcolor=black@0.6:"
            "fontsize={}:x=(w-text_w)/2:y=h*0.15".format(
                font_part, escaped_text, max(24, width // 16))
        )
        filtergraph = (
            "[0:v]scale={}:{}[base];[base]{}[texted];"
            "[1:v]scale={}:-1[logo];"
            "[texted][logo]overlay=x=W-w-20:y=20[out]".format(
                width, height, drawtext, logo_width)
        )
        argv = [
            "ffmpeg", "-hide_banner", "-y", "-ss", str(time), "-i", str(path),
            "-loop", "1", "-i", str(logo),
            "-filter_complex", filtergraph, "-map", "[out]",
            "-frames:v", "1", "-pix_fmt", "rgb24", str(output),
        ]
        engine.probe.run_command(argv)
        outputs.append(str(output))
        argvs.append(argv)
    return {"outputs": outputs, "sizes": [list(size) for size in OUTPUT_SIZES], "argv": argvs}
