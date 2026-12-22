"""A1898: thumbnail picker and composer.

Pure stdlib plus the real ffmpeg binary: frames are captured as raw PPM
bytes on stdout (never through the text-mode ``engine.probe.run_command``,
which would corrupt binary payloads), sharpness is a Laplacian variance
computed in pure Python, and composition is a single ffmpeg filtergraph.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import engine.probe
from visual.scenes import resolve_asset_path

BLURRY_SHARPNESS_THRESHOLD = 100.0
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGO = REPO_ROOT / "tests" / "fixtures" / "placeholder-logo.png"
LANDSCAPE_SIZE = (1280, 720)
PORTRAIT_SIZE = (1080, 1920)


def _resolve_work_dir(work_dir):
    if work_dir is not None:
        return Path(work_dir)
    return Path(tempfile.mkdtemp(prefix="cutdesk-thumbnails-"))


def _read_ppm_rgb24(data):
    """Parse a P6 PPM payload into (width, height, rgb bytes) or None."""
    if not data or not data.startswith(b"P6"):
        return None
    pos = 2
    tokens = []
    while len(tokens) < 3:
        # Skip whitespace and comments between header tokens.
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] not in (b"\n", b"\r"):
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        if start == pos:
            return None
        tokens.append(data[start:pos])
    try:
        width, height, maxval = (int(token) for token in tokens)
    except ValueError:
        return None
    if width <= 0 or height <= 0 or maxval != 255:
        return None
    pos += 1  # single whitespace after maxval
    pixels = data[pos:pos + width * height * 3]
    if len(pixels) < width * height * 3:
        return None
    return width, height, pixels


def _sharpness(width, height, pixels):
    """Laplacian variance of the greyscale frame (0.0 for a flat frame)."""
    grey = [0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2]
            for i in range(0, width * height * 3, 3)]
    total = 0.0
    count = 0
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            lap = (grey[row + x - 1] + grey[row + x + 1]
                   + grey[row - width + x] + grey[row + width + x]
                   - 4 * grey[row + x])
            total += lap * lap
            count += 1
    if not count:
        return 0.0
    mean = total / count
    return float(mean)


def _sample_frame(path, seconds, index, frame_dir=None):
    """Capture one frame as raw PPM bytes via binary subprocess capture."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", str(float(seconds)),
           "-i", str(path), "-frames:v", "1", "-vf", "scale=160:90",
           "-f", "image2pipe", "-pix_fmt", "rgb24", "-vcodec", "ppm", "-"]
    data = subprocess.run(cmd, check=True, capture_output=True).stdout
    parsed = _read_ppm_rgb24(data)
    if parsed is None:
        return None
    width, height, pixels = parsed
    if frame_dir is not None:
        frame_dir = Path(frame_dir)
        frame_dir.mkdir(parents=True, exist_ok=True)
        (frame_dir / "frame-{}.ppm".format(index)).write_bytes(data)
    return {"width": width, "height": height, "pixels": pixels, "raw": data}


def escape_drawtext_text(text):
    """Escape brand/title text for a single-quoted drawtext text= option."""
    escaped = str(text).replace("\\", "\\\\")
    escaped = escaped.replace(":", "\\:")
    escaped = escaped.replace("%", "%%")
    escaped = escaped.replace("'", "'\\''")
    return escaped


def _fontfile_part(font):
    """Return fontfile='...' with the drive colon double-escaped (Windows)."""
    inner = str(font).replace("\\", "/").replace(":", chr(92) * 2 + ":")
    return "fontfile='{}'".format(inner)


def _find_font():
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def pick_thumbnails(asset_id, n=5, work_dir=None, face_scorer=None,
                    eyes_scorer=None, **kwargs):
    """Rank sampled frames by sharpness (+ optional face/eyes terms).

    A frame is blurry when sharpness < 100.0; face and eyes default to 0.0
    when no scorer is passed. When every sample is blurry, return only the
    best candidate with a warning.
    """
    face_scorer = face_scorer if face_scorer is not None else kwargs.get("face_score")
    eyes_scorer = eyes_scorer if eyes_scorer is not None else kwargs.get("eyes_score")
    if n is None:
        n = 5
    n = max(1, int(n))
    path = resolve_asset_path(asset_id, work_dir=work_dir)
    probe = engine.probe.probe_asset(path)
    duration = float(probe.get("duration", 0.0))
    if duration <= 0:
        return {"asset_id": asset_id, "duration": duration, "candidates": [],
                "warning": "asset duration is {}s; choose an asset with a positive duration".format(duration)}
    sample_count = max(2 * n, 4)
    sample_count = min(sample_count, 20)
    frame_dir = None
    if face_scorer is not None or eyes_scorer is not None:
        frame_dir = _resolve_work_dir(work_dir) / "thumbnails" / "frames"
    candidates = []
    for index in range(sample_count):
        seconds = index * duration / sample_count
        frame = _sample_frame(path, seconds, index, frame_dir=frame_dir)
        if frame is None:
            continue
        sharpness = _sharpness(frame["width"], frame["height"], frame["pixels"])
        face = 0.0
        eyes = 0.0
        if frame_dir is not None:
            frame_path = frame_dir / "frame-{}.ppm".format(index)
            if face_scorer is not None:
                face = float(face_scorer(frame_path))
            if eyes_scorer is not None:
                eyes = float(eyes_scorer(frame_path))
        candidates.append({
            "time": float(seconds), "sharpness": float(sharpness),
            "face": float(face), "eyes": float(eyes),
            "score": float(sharpness + 100.0 * face + 100.0 * eyes),
            "blurry": sharpness < BLURRY_SHARPNESS_THRESHOLD,
        })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    warning = None
    if candidates and all(item["blurry"] for item in candidates):
        warning = ("all sampled frames are blurry (sharpness below {}); returning the "
                   "best-scoring candidate - choose a sharper source asset".format(
                       BLURRY_SHARPNESS_THRESHOLD))
        candidates = candidates[:1]
    else:
        candidates = candidates[:n]
    return {"asset_id": asset_id, "duration": duration,
            "candidates": candidates, "warning": warning}


def _build_filtergraph(title, brand, logo, out_width, out_height, font):
    """One base + one logo per output size, built around [base]."""
    segments = ["[0:v]split=2[landscape_base][portrait_base]"]
    for label, (width, height) in (("landscape", LANDSCAPE_SIZE),
                                   ("portrait", PORTRAIT_SIZE)):
        logo_width = max(1, int(round(width * 0.2)))
        logo_x = width - logo_width - 20
        logo_y = 20
        text_y = "h-text_h-20" if label == "portrait" else "h-text_h-20"
        parts = []
        if brand:
            parts.append("[{}_base]drawtext={}:text='{}':fontsize=36:fontcolor=white:x=20:y=20[{}_brand]".format(
                label, _fontfile_part(font), escape_drawtext_text(brand), label))
        else:
            parts.append("[{}_base]null[{}_brand]".format(label, label))
        parts.append("[{}_brand]drawtext={}:text='{}':fontsize=48:fontcolor=white:x=20:y={}[{}_titled]".format(
            label, _fontfile_part(font), escape_drawtext_text(title), text_y, label))
        if logo:
            # Single leading ':' inside scale= (iw:{w}:-2) and valid pairs.
            parts.append("[1:v]scale={}:-2,format=rgba[{}_logo]".format(logo_width, label))
            parts.append("[{}_titled][{}_logo]overlay=x={}:y={}[{}_out]".format(
                label, label, logo_x, logo_y, label))
        else:
            parts.append("[{}_titled]null[{}_out]".format(label, label))
        parts.append("[{}_out]scale={}:{}:force_original_aspect_ratio=decrease,pad={}:{}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[{}]".format(
            label, width, height, width, height, label))
        segments.extend(parts)
    return ";".join(segments)


def compose_thumbnail(asset_id, title, brand="", time=0.0, logo=None,
                      work_dir=None, font=None, **kwargs):
    """Compose 1280x720 and 1080x1920 PNGs from *asset_id* at *time*."""
    if title is None or str(title).strip() == "":
        raise ValueError("compose_thumbnail requires a non-empty 'title'; "
                         "pass a title string to compose a thumbnail")
    title = str(title)
    brand = str(brand or "")
    time = float(kwargs.get("timestamp", kwargs.get("t", time)))
    base = _resolve_work_dir(work_dir)
    out_dir = base / "thumbnails"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = resolve_asset_path(asset_id, work_dir=work_dir)
    probe = engine.probe.probe_asset(path)
    duration = float(probe.get("duration", 0.0))
    if time < 0 or time >= duration:
        raise ValueError("time {} is outside asset duration {}s; choose a timestamp "
                         "between 0 and {}".format(time, duration, duration))
    if font is None:
        font = _find_font()
    if font is None:
        raise ValueError("compose_thumbnail needs a TrueType font file for drawtext; "
                         "pass font= with a path to a .ttf (e.g. arial.ttf on Windows)")
    if logo is None:
        logo = kwargs.get("logo_path")
    if logo is None:
        logo = str(DEFAULT_LOGO)
    logo = str(logo)
    graph = _build_filtergraph(title, brand, logo, LANDSCAPE_SIZE[0],
                               LANDSCAPE_SIZE[1], font)
    landscape = out_dir / "thumbnail-1280x720.png"
    portrait = out_dir / "thumbnail-1080x1920.png"
    argv = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", str(time),
            "-i", str(path), "-loop", "1", "-i", logo,
            "-filter_complex", graph, "-map", "[landscape]", "-frames:v", "1",
            str(landscape), "-map", "[portrait]", "-frames:v", "1", str(portrait)]
    subprocess.run(argv, check=True, capture_output=True)
    outputs = [str(landscape), str(portrait)]
    return {"asset_id": asset_id, "title": title, "brand": brand, "time": time,
            "duration": duration, "outputs": outputs,
            "sizes": [list(LANDSCAPE_SIZE), list(PORTRAIT_SIZE)],
            "argv": argv, "filtergraph": graph}
