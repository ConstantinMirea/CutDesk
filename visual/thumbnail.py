"""A1898: thumbnail picker and composer for registered CutDesk assets.

Frames are sampled as binary PPM on ffmpeg's ``image2pipe`` stdout and scored
in pure Python (stdlib only; the real ffmpeg binary does the decoding). A
frame is blurry when its Laplacian-variance sharpness is below 100.0. The
composer renders 1280x720 and 1080x1920 PNGs with a logo overlay and a
drawtext title, running ffmpeg through ``engine.probe.run_command``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import engine.probe
from visual import scenes

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGO = REPO_ROOT / "tests" / "fixtures" / "placeholder-logo.png"
OUTPUT_SIZES = ((1280, 720), (1080, 1920))
BLUR_SHARPNESS_THRESHOLD = 100.0
_DEFAULT_FONT = Path("C:/Windows/Fonts/arial.ttf")


def _resolve_work_dir(work_dir=None):
    if work_dir is not None:
        return Path(work_dir)
    from engine import config

    return Path(config.work_dir())


def _read_ppm_rgb24(data):
    """Parse a P6 PPM byte string into ``(width, height, rgb)`` or None."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 4 or data[:2] != b"P6":
        return None
    pos = 2

    def next_token():
        nonlocal pos
        while pos < len(data):
            byte = data[pos:pos + 1]
            if byte.isspace():
                pos += 1
                continue
            if byte == b"#":
                while pos < len(data) and data[pos:pos + 1] not in (b"\n", b"\r"):
                    pos += 1
                continue
            start = pos
            while pos < len(data) and not data[pos:pos + 1].isspace():
                pos += 1
            return data[start:pos]
        return None

    try:
        width = int(next_token())
        height = int(next_token())
        maxval = int(next_token())
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0 or maxval != 255:
        return None
    if pos < len(data) and data[pos:pos + 1].isspace():
        pos += 1
    raster = bytes(data[pos:pos + width * height * 3])
    if len(raster) < width * height * 3:
        return None
    return width, height, raster


def _sharpness(rgb, width, height):
    """Variance of the Laplacian on the grayscale frame (higher is sharper)."""
    if width < 3 or height < 3:
        return 0.0
    gray = [0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2]
            for i in range(0, width * height * 3, 3)]
    values = []
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            centre = gray[row + x]
            values.append(gray[row + x - 1] + gray[row + x + 1]
                          + gray[row - width + x] + gray[row + width + x] - 4.0 * centre)
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def _sample_frame(path, seconds, index=0, frames_dir=None, write=False):
    """Capture one frame as raw PPM bytes; optionally write ``frame-<index>.ppm``.

    Binary stdout is captured with ``subprocess.run`` directly: routing it
    through ``engine.probe.run_command`` (text mode, UTF-8 with replacement)
    would corrupt every PPM byte before parsing.
    """
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", "{:g}".format(seconds),
           "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"]
    try:
        data = subprocess.run(cmd, check=True, capture_output=True).stdout
    except (subprocess.CalledProcessError, OSError):
        return None, None
    frame_path = None
    if write and frames_dir is not None:
        directory = Path(frames_dir)
        directory.mkdir(parents=True, exist_ok=True)
        frame_path = directory / "frame-{}.ppm".format(index)
        frame_path.write_bytes(data)
    return data, frame_path


def pick_thumbnails(asset_id, n=5, work_dir=None, face_scorer=None, eyes_scorer=None):
    """Sample *asset_id* evenly and return the top *n* scored candidates.

    Each candidate is ``{"time", "sharpness", "face", "eyes", "score"}``.
    ``face_scorer``/``eyes_scorer`` are callables taking a frame file path and
    returning a 0..1 confidence; both terms default to 0.0 when no scorer is
    passed. When every returned candidate is blurry (sharpness below 100.0)
    only the single best-scoring candidate is returned, with a warning.
    """
    base = _resolve_work_dir(work_dir)
    path = scenes.resolve_asset_path(asset_id, work_dir=base)
    duration = float(engine.probe.probe_asset(path)["duration"])
    sample_count = max(int(n) * 2, 10)
    write_frames = face_scorer is not None or eyes_scorer is not None
    frames_dir = base / "thumbnails" / "frames" if write_frames else None
    scored = []
    for index in range(sample_count):
        seconds = duration * (index + 0.5) / sample_count
        data, frame_path = _sample_frame(path, seconds, index=index,
                                         frames_dir=frames_dir, write=write_frames)
        if data is None:
            continue
        decoded = _read_ppm_rgb24(data)
        if decoded is None:
            continue
        width, height, rgb = decoded
        sharpness = _sharpness(rgb, width, height)
        face = float(face_scorer(frame_path)) if face_scorer is not None else 0.0
        eyes = float(eyes_scorer(frame_path)) if eyes_scorer is not None else 0.0
        scored.append({
            "time": seconds,
            "sharpness": sharpness,
            "face": face,
            "eyes": eyes,
            "score": sharpness + 100.0 * face + 100.0 * eyes,
        })
    scored.sort(key=lambda candidate: (-candidate["score"], candidate["time"]))
    candidates = scored[:max(int(n), 0)]
    warning = None
    if candidates and all(candidate["sharpness"] < BLUR_SHARPNESS_THRESHOLD
                          for candidate in candidates):
        warning = ("all sampled frames are blurry (sharpness below 100.0); "
                   "returning the single best-scoring candidate")
        candidates = candidates[:1]
    return {"asset_id": asset_id, "candidates": candidates, "warning": warning}


def _escape_drawtext_text(text):
    """Return the drawtext ``text`` option value, single-quoted and escaped.

    Backslashes are doubled, colons are backslash-escaped (they separate
    filter options), percent signs are doubled (drawtext expansion), and an
    embedded single quote uses the close-quote/backslash-quote/reopen-quote
    idiom inside the surrounding quotes.
    """
    escaped = str(text).replace("\\", "\\\\")
    escaped = escaped.replace(":", "\\:")
    escaped = escaped.replace("%", "%%")
    escaped = escaped.replace("'", "'\\''")
    return "'" + escaped + "'"


def _escape_fontfile(path):
    """Escape a fontfile option value: forward slashes, colon as ``\\\\:``."""
    return str(path).replace("\\", "/").replace(":", "\\\\:")


def _output_paths(base):
    out_dir = Path(base) / "thumbnails"
    return [out_dir / "thumbnail-{}x{}.png".format(width, height)
            for width, height in OUTPUT_SIZES]


def compose_thumbnail(asset_id, title=None, time=0.0, logo=None, work_dir=None, dry_run=False):
    """Compose 1280x720 and 1080x1920 PNG thumbnails from *asset_id*.

    The frame at *time* (default 0.0) gets a logo overlay and a drawtext
    *title*. Outputs land in ``<work_dir>/thumbnails`` (a temp dir when
    *work_dir* is None) and are returned with their sizes and ffmpeg argv.
    With ``dry_run`` the plan is returned before any asset resolution.
    """
    if not title or not str(title).strip():
        raise ValueError(
            "compose_thumbnail requires a non-empty 'title' (brand text); "
            "pass title='...' with the text to draw on the thumbnail")
    base = _resolve_work_dir(work_dir)
    logo_path = Path(logo) if logo else DEFAULT_LOGO
    outputs = _output_paths(base)
    if dry_run:
        return {"dry_run": True, "asset_id": asset_id, "title": str(title),
                "time": float(time), "logo": str(logo_path),
                "sizes": [[width, height] for width, height in OUTPUT_SIZES],
                "outputs": [str(path) for path in outputs], "argv": []}
    path = scenes.resolve_asset_path(asset_id, work_dir=base)
    duration = float(engine.probe.probe_asset(path)["duration"])
    time_value = float(time)
    if time_value < 0 or time_value > duration:
        raise ValueError(
            "time {} is outside asset duration {}s; choose a timestamp "
            "between 0 and {}".format(time_value, duration, duration))
    if not logo_path.is_file():
        raise ValueError(
            "logo '{}' does not exist; pass logo=... with a readable image "
            "path or omit it to use the default placeholder logo".format(logo_path))
    font_path = _DEFAULT_FONT if _DEFAULT_FONT.is_file() else None
    argv_list = []
    for size, output_path in zip(OUTPUT_SIZES, outputs):
        argv_list.append(_compose_argv(path, logo_path, output_path, time_value,
                                       str(title), size, font_path))
    outputs_dir = Path(outputs[0]).parent
    outputs_dir.mkdir(parents=True, exist_ok=True)
    for argv in argv_list:
        engine.probe.run_command(argv)
    return {"asset_id": asset_id, "title": str(title), "time": time_value,
            "logo": str(logo_path),
            "sizes": [[width, height] for width, height in OUTPUT_SIZES],
            "outputs": [str(path) for path in outputs], "argv": argv_list}


def _compose_argv(path, logo_path, output_path, seconds, title, size, font_path):
    width, height = size
    logo_height = max(2, (round(height * 0.10) // 2) * 2)
    font_size = max(28, int(round(height * 0.045)))
    graph = ";".join([
        "[0:v]scale={}:{}:force_original_aspect_ratio=decrease,"
        "pad={}:{}:(ow-iw)/2:(oh-ih)/2[base]".format(width, height, width, height),
        "[1:v]scale=-2:{logo_height}[logo]".format(logo_height=logo_height),
        "[base][logo]overlay=x=W-w-16:y=16[composed]",
        "[composed]drawtext=text=" + _escape_drawtext_text(title)
        + ":fontsize={}:fontcolor=white:x=16:y=H-th-16:box=1:boxcolor=black@0.5:boxborderw=8{}".format(
            font_size,
            ":fontfile=" + _escape_fontfile(font_path) if font_path else ""),
    ]) + "[out]"
    return ["ffmpeg", "-hide_banner", "-nostats", "-y", "-ss", "{:g}".format(seconds),
            "-i", str(path), "-loop", "1", "-i", str(logo_path),
            "-filter_complex", graph, "-map", "[out]", "-an", "-frames:v", "1",
            str(output_path)]
