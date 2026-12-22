"""A1898: thumbnail picker and composer for CutDesk.

``pick_thumbnails`` samples frames with ffmpeg lavfi and scores them with
Laplacian-variance sharpness (dominant), optional face/eyes scorers and
Hasler-Suesstrunk colourfulness. ``compose_thumbnail`` burns a title with
plain ffmpeg drawtext and overlays a logo at 1280x720 and 1080x1920.
Frame decoding is pure Python (rawvideo / PPM), so no imaging dependency
is required.
"""

from __future__ import annotations

import math
import struct
import tempfile
from pathlib import Path

import engine.probe

BLUR_THRESHOLD = 100.0
DEFAULT_LOGO = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "placeholder-logo.png"
_SIZES = ((1280, 720), (1080, 1920))


def _resolve_path(asset, work_dir=None):
    candidate = Path(str(asset))
    if candidate.is_file():
        return candidate
    from visual.scenes import resolve_asset_path

    try:
        return Path(resolve_asset_path(str(asset), work_dir=work_dir))
    except Exception:
        if candidate.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
            raise ValueError(
                "thumbnail: asset '{}' is not an existing file and could not be "
                "resolved from the assets registry; pass an existing file path or "
                "a registered asset_id".format(asset)
            ) from None
        raise


def _decode_frame(path, width, height):
    """Decode a PNG/PPM-ish frame into rows of (r, g, b) ints, or None."""
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        return _decode_ppm(path)
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            w, h = image.size
            data = image.tobytes()
        return [tuple(data[(y * w + x) * 3:(y * w + x) * 3 + 3]) for y in range(h) for x in range(w)], w, h
    except Exception:
        return None


def _decode_ppm(path):
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if raw[:2] != b"P6":
        return None
    parts = raw.split(b"\n", 3)
    # Header: magic, dimensions, maxval; handle comments simply.
    tokens = []
    idx = 0
    while len(tokens) < 4:
        if idx >= len(parts):
            return None
        tokens.extend(parts[idx].split())
        idx += 1
    if len(tokens) < 4:
        return None
    try:
        width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    except (ValueError, IndexError):
        return None
    if maxval != 255 or width <= 0 or height <= 0:
        return None
    data = parts[idx] if idx < len(parts) else b""
    if len(data) < width * height * 3:
        return None
    pixels = []
    for i in range(width * height):
        pixels.append(tuple(data[i * 3:i * 3 + 3]))
    return pixels, width, height


def _laplacian_variance(pixels, width, height):
    if width < 3 or height < 3:
        return 0.0
    gray = [0.299 * r + 0.587 * g + 0.114 * b for (r, g, b) in pixels]

    def at(x, y):
        return gray[y * width + x]
    values = []
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            values.append(4.0 * at(x, y) - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1))
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def _colourfulness(pixels):
    if not pixels:
        return 0.0
    rg, yb, rg_mean, yb_mean = [], [], 0.0, 0.0
    for (r, g, b) in pixels:
        rg.append(r - g)
        yb.append((r + g) / 2.0 - b)
    n = len(pixels)
    rg_mean = sum(rg) / n
    yb_mean = sum(yb) / n
    rg_std = math.sqrt(sum((v - rg_mean) ** 2 for v in rg) / n)
    yb_std = math.sqrt(sum((v - yb_mean) ** 2 for v in yb) / n)
    rg_prod = (rg_mean * yb_mean) ** 2
    return math.sqrt(rg_std ** 2 + yb_std ** 2) + 0.3 * math.sqrt(abs(rg_prod))


def _score_frame(frame_path, face_scorer=None, eyes_scorer=None):
    decoded = _decode_frame(frame_path, 0, 0)
    if decoded is None:
        raise ValueError("thumbnail: could not decode sampled frame {}".format(frame_path))
    pixels, width, height = decoded
    sharpness = float(_laplacian_variance(pixels, width, height))
    colourfulness = float(_colourfulness(pixels))
    face = float(face_scorer(str(frame_path))) if face_scorer is not None else 0.0
    eyes = float(eyes_scorer(str(frame_path))) if eyes_scorer is not None else 0.0
    score = 0.7 * sharpness + 20.0 * face + 20.0 * eyes + 0.05 * colourfulness
    return sharpness, face, eyes, colourfulness, float(score)


def pick_thumbnails(asset, n=5, work_dir=None, face_scorer=None, eyes_scorer=None):
    """Sample and score frames for *asset*; return the best *n* candidates."""
    if n is None or int(n) < 1:
        raise ValueError("pick_thumbnails requires 'n' to be at least 1")
    n = int(n)
    path = _resolve_path(asset, work_dir=work_dir)
    probe = engine.probe.probe_asset(path)
    duration = float(probe.get("duration") or 0.0)
    if duration <= 0:
        raise ValueError("pick_thumbnails: asset '{}' has no measurable duration".format(asset))
    fps = float(probe.get("fps") or 25.0) or 25.0
    count = max(1, min(n * 2, int(round(duration * fps))))
    times = [i * duration / count for i in range(count)]
    sample_dir = Path(work_dir) / "thumbnails" / "samples" if work_dir is not None else Path(tempfile.mkdtemp(prefix="cutdesk-thumbnails-"))
    sample_dir.mkdir(parents=True, exist_ok=True)
    # Extract frames at the requested times via a single ffmpeg pass.
    for index, t in enumerate(times):
        out = sample_dir / "frame_{:04d}.ppm".format(index)
        engine.probe.run_command([
            "ffmpeg", "-hide_banner", "-y", "-ss", "{:g}".format(t), "-i", str(path),
            "-frames:v", "1", "-vf", "scale=320:180", "-f", "image2", "-pix_fmt", "rgb24", str(out),
        ])
    candidates = []
    for index, t in enumerate(times):
        frame_path = sample_dir / "frame_{:04d}.ppm".format(index)
        sharpness, face, eyes, colourfulness, score = _score_frame(frame_path, face_scorer, eyes_scorer)
        candidates.append({
            "time": float(t), "score": score, "sharpness": sharpness,
            "face": face, "eyes": eyes, "colorfulness": colourfulness,
        })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    warning = None
    if candidates and all(item["sharpness"] < BLUR_THRESHOLD for item in candidates):
        warning = "All frames are blurry; kept the best-scoring candidate anyway."
    return {"candidates": candidates[:n], "warning": warning}


def escape_drawtext(text):
    """Escape *text* for an ffmpeg drawtext text='...' option value."""
    result = str(text).replace("\\", "\\\\")
    for char in (":", "'", "%"):
        result = result.replace(char, "\\" + char)
    return result


def _find_font():
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.is_file():
            return candidate
    return None


def _duration_of(path):
    probe = engine.probe.probe_asset(path)
    return float(probe.get("duration") or 0.0)


def compose_thumbnail(frame, title, template="youtube", logo_path=None, work_dir=None, time=0.0):
    """Compose 1280x720 and 1080x1920 thumbnails for *frame* at *time*."""
    if title is None or not str(title).strip():
        raise ValueError("compose_thumbnail requires 'title'; pass a non-empty title string")
    if time is None:
        time = 0.0
    try:
        seek = float(time)
    except (TypeError, ValueError):
        raise ValueError("compose_thumbnail requires 'time' to be a number (seconds)") from None
    path = _resolve_path(frame, work_dir=work_dir)
    duration = _duration_of(path)
    if duration > 0 and not (0.0 <= seek < duration):
        raise ValueError(
            "time {} is outside asset duration {}s; choose a timestamp between 0 and {}".format(
                float(seek), duration, duration))
    if logo_path is None:
        logo = DEFAULT_LOGO
    else:
        logo = Path(str(logo_path))
        if not logo.is_file():
            raise ValueError("compose_thumbnail: logo_path '{}' does not exist; pass an existing logo image".format(logo_path))
    out_dir = Path(work_dir) / "thumbnails" if work_dir is not None else Path(tempfile.mkdtemp(prefix="cutdesk-thumbnails-")) / "thumbnails"
    out_dir.mkdir(parents=True, exist_ok=True)
    escaped = escape_drawtext(str(title))
    font = _find_font()
    font_part = "fontfile={}:".format(str(font).replace("\\", "/").replace(":", "\\:")) if font else ""
    outputs, argv_list = [], []
    for width, height in _SIZES:
        output = out_dir / "thumbnail_{}x{}.png".format(width, height)
        drawtext = "drawtext={}text='{}':fontsize={}:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=12:x=(w-text_w)/2:y=(h-text_h)/2".format(
            font_part, escaped, 48 if width >= 1280 else 64)
        filtergraph = (
            "[0:v]scale={}:{}[base];[base]{}[texted];"
            "[1:v]scale={}:-1[logo];[texted][logo]overlay=x=w-overlay_w-20:y=20".format(
                width, height, drawtext, max(16, width // 6)))
        argv = [
            "ffmpeg", "-hide_banner", "-y", "-ss", "{:g}".format(seek), "-i", str(path),
            "-loop", "1", "-i", str(logo), "-filter_complex", filtergraph,
            "-frames:v", "1", "-an", str(output),
        ]
        engine.probe.run_command(argv)
        outputs.append(str(output))
        argv_list.append(argv)
    return {"outputs": outputs, "sizes": [[w, h] for w, h in _SIZES], "argv": argv_list, "template": template}
