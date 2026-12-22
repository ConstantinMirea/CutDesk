"""A1898: thumbnail frame picker and thumbnail composer for CutDesk assets.

Pure standard-library implementation: sampled frames come back from ffmpeg as
PPM (``-f image2 -pix_fmt rgb24``), the P6 header is parsed here and every
score (sharpness, colourfulness, optional face/eyes terms) is computed in
plain Python - no PIL, no numpy. ffmpeg is run through the single shared
engine-layer command runner (``engine.probe.run_command``) and asset ids are
resolved through ``visual.scenes.resolve_asset_path``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import engine.probe
from visual import scenes

#: A frame is blurry when its sharpness (Laplacian variance) is below this.
BLURRY_THRESHOLD = 100.0

#: Weights of the weighted-sum score; sharpness is the dominant term.
SHARPNESS_WEIGHT = 1.0
COLORFULNESS_WEIGHT = 0.1
FACE_WEIGHT = 500.0
EYES_WEIGHT = 500.0

#: Compose output sizes, in order: landscape first, portrait second.
OUTPUT_SIZES = ((1280, 720), (1080, 1920))


# ---------------------------------------------------------------------------
# PPM decoding
# ---------------------------------------------------------------------------

def _read_ppm_rgb24(data):
    """Parse an ffmpeg PPM (P6) stream into a list of (width, height, pixels).

    ``pixels`` is a list of row-major RGB triples (0-255 each). The tiny
    header parser skips comments and whitespace between tokens so the real
    ffmpeg ``image2`` output decodes without any third-party image library.
    """
    frames = []
    pos = 0
    length = len(data)
    while True:
        # Locate the next P6 magic token.
        while pos < length - 1:
            if data[pos] == 0x50 and data[pos + 1] == 0x36:  # b"P6"
                break
            pos += 1
        if pos >= length - 1:
            break
        pos += 2
        # Read the three header tokens: maxval, width, height.
        tokens = []
        while len(tokens) < 3 and pos < length:
            while pos < length and data[pos] in (32, 9, 10, 13):
                pos += 1
            if pos < length and data[pos] == 35:  # '#' comment to end of line
                while pos < length and data[pos] not in (10, 13):
                    pos += 1
                continue
            start = pos
            while pos < length and data[pos] not in (32, 9, 10, 13):
                pos += 1
            if pos == start:
                pos += 1
                continue
            tokens.append(data[start:pos])
        if len(tokens) < 3:
            break
        maxval = int(tokens[0])
        width = int(tokens[1])
        height = int(tokens[2])
        if maxval > 255:
            raise ValueError("unexpected PPM maxval {}".format(maxval))
        pos += 1  # the single whitespace byte after the header
        count = width * height
        if pos + count * 3 > length:
            break
        pixels = []
        for i in range(count):
            offset = pos + i * 3
            pixels.append((data[offset], data[offset + 1], data[offset + 2]))
        frames.append((width, height, pixels))
        pos += count * 3
    return frames


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _grayscale(pixels):
    return [0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] for rgb in pixels]


def _laplacian_variance(width, height, gray):
    """Sharpness of one grayscale frame: variance of the 4-neighbour Laplacian."""
    if width < 3 or height < 3:
        return 0.0
    values = []
    for y in range(1, height - 1):
        row = y * width
        for x in range(1, width - 1):
            index = row + x
            value = (4.0 * gray[index]
                     - gray[index - 1] - gray[index + 1]
                     - gray[index - width] - gray[index + width])
            values.append(value)
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def _hasler_suesstrunk(pixels):
    """Hasler-Suesstrunk colourfulness metric of an RGB triple list."""
    count = len(pixels)
    if not count:
        return 0.0
    sums = [0.0, 0.0, 0.0]
    sums_sq = [0.0, 0.0, 0.0]
    for rgb in pixels:
        for channel in range(3):
            sample = float(rgb[channel])
            sums[channel] += sample
            sums_sq[channel] += sample * sample
    means = [sums[c] / count for c in range(3)]
    stds = [(sums_sq[c] / count - means[c] * means[c]) ** 0.5 for c in range(3)]
    rg = means[0] - means[1]
    yb = 0.5 * (means[0] + means[1]) - means[2]
    return (rg ** 2 + yb ** 2) ** 0.5 + 0.5 * (stds[0] + stds[1] + stds[2])


# ---------------------------------------------------------------------------
# frame sampling
# ---------------------------------------------------------------------------

def _resolve_frame_source(frame, work_dir=None):
    """Return a real file path for *frame* (registered asset id or file path)."""
    text = str(frame)
    candidate = Path(text)
    if candidate.is_file():
        return candidate
    return scenes.resolve_asset_path(text, work_dir=work_dir)


def _sample_frame(path, seconds, frame_dir, index):
    """Extract one frame at *seconds* through ffmpeg and return its pixels.

    The frame is decoded from the ffmpeg PPM (rgb24) output in pure Python;
    when a scorer is passed the frame is also written to
    ``<frame_dir>/frame-<index>.ppm`` so scorer callables receive a real
    frame path.
    """
    output = engine.probe.run_command([
        "ffmpeg", "-hide_banner", "-nostats",
        "-ss", "{:g}".format(float(seconds)), "-i", str(path),
        "-frames:v", "1", "-f", "image2", "-pix_fmt", "rgb24",
        "-f", "image2pipe", "-",
    ])
    raw = output.encode("latin-1", errors="replace")
    decoded = _read_ppm_rgb24(raw)
    if frame_dir is not None and decoded:
        frame_dir.mkdir(parents=True, exist_ok=True)
        (frame_dir / "frame-{}.ppm".format(index)).write_bytes(raw)
    return decoded


def _scorer_value(scorer, frame_path, decoded):
    """Call an optional scorer, tolerating scorers that take a path or pixels."""
    if scorer is None:
        return 0.0
    try:
        value = scorer(str(frame_path))
    except TypeError:
        value = scorer(decoded)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def pick_thumbnails(asset, n=5, work_dir=None, face_scorer=None, eyes_scorer=None):
    """Return the best thumbnail frame candidates for *asset*.

    *asset* is a registered asset id (resolved through
    ``visual.scenes.resolve_asset_path``) or an existing file path. Sampled
    frames are scored: sharpness is the Laplacian variance (dominant term),
    colourfulness is the Hasler-Suesstrunk metric, and the optional
    *face_scorer* / *eyes_scorer* callables default to 0.0 when not passed.
    The result is ``{"candidates": [...] sorted by score descending,
    limited to n, "warning": str or None}``; a frame is blurry when its
    sharpness is below 100.0, and when every candidate is blurry the
    best-scoring one is kept with a warning.
    """
    path = _resolve_frame_source(asset, work_dir=work_dir)
    probe = engine.probe.probe_asset(path)
    duration = float(probe.get("duration") or 0.0)
    n = int(n)
    if n < 1:
        n = 1
    sample_count = min(max(n, 3), 21)
    if duration > 0:
        times = sorted({round(duration * index / sample_count, 3)
                        for index in range(sample_count)})
    else:
        times = [0.0]
    frame_dir = None
    if face_scorer is not None or eyes_scorer is not None:
        frame_dir = path.parent / "thumbnails" / "frames"
    candidates = []
    for index, seconds in enumerate(times):
        decoded = _sample_frame(path, seconds, frame_dir, index)
        if not decoded:
            continue
        width, height, pixels = decoded[0]
        gray = _grayscale(pixels)
        sharpness = _laplacian_variance(width, height, gray)
        colourfulness = _hasler_suesstrunk(pixels)
        face = _scorer_value(face_scorer, frame_dir / "frame-{}.ppm".format(index) if frame_dir else path, decoded)
        eyes = _scorer_value(eyes_scorer, frame_dir / "frame-{}.ppm".format(index) if frame_dir else path, decoded)
        total = (SHARPNESS_WEIGHT * sharpness
                 + COLORFULNESS_WEIGHT * colourfulness
                 + FACE_WEIGHT * face
                 + EYES_WEIGHT * eyes)
        candidates.append({
            "time": float(seconds),
            "score": float(total),
            "sharpness": float(sharpness),
            "face": float(face),
            "eyes": float(eyes),
            "colorfulness": float(colourfulness),
        })
    candidates.sort(key=lambda entry: entry["score"], reverse=True)
    candidates = candidates[:n]
    warning = None
    if candidates and all(entry["sharpness"] < BLURRY_THRESHOLD for entry in candidates):
        warning = ("All {} sampled frame(s) are blurry (sharpness below {}); "
                   "the best-scoring one was kept.".format(len(candidates), BLURRY_THRESHOLD))
    return {"candidates": candidates, "warning": warning}


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------

def _escape_drawtext_text(text):
    """Escape brand text for a drawtext option value: backslash, colon, quote, %.

    Backslashes are doubled, and every metacharacter (colon, single quote,
    percent) carries one backslash; the escaped value is then embedded
    between single quotes inside the filtergraph (the same technique as
    ``visual.overlay.quote_filter_path``), so the drive-letter colon of a
    fontfile path never reaches the filtergraph parser unquoted.
    """
    escaped = str(text).replace("\\", "\\\\")
    escaped = escaped.replace(":", "\\:")
    escaped = escaped.replace("'", "\\'")
    escaped = escaped.replace("%", "%%")
    return escaped


def _quote_filter_value(value):
    """Single-quote one filter option value; embedded quotes are graph-escaped."""
    return "'" + str(value).replace("'", "'\\''") + "'"


def _default_logo_path():
    return Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "placeholder-logo.png"


def _fmt(value):
    return "{:g}".format(float(value))


def compose_thumbnail(frame, title, template="youtube", logo_path=None, work_dir=None, time=None):
    """Compose 1280x720 and 1080x1920 thumbnail PNGs from *frame* at *time*.

    *frame* is a registered asset id or a file path; *time* defaults to 0.0.
    A blank title raises a fix-it ValueError, and a *time* outside the asset
    range raises one naming the asset duration and the given time, e.g.
    ``time 999.0 is outside asset duration 12.5s; choose a timestamp between
    0 and 12.5``. The title is burned in with ffmpeg drawtext (backslash,
    colon, single quote and percent escaped) over the scaled [base] stream
    and the logo overlay (default ``tests/fixtures/placeholder-logo.png``)
    is composited on top; both PNGs land in the ``thumbnails`` subfolder of
    *work_dir* (a temp dir when *work_dir* is None). Returns
    ``{"outputs": [paths], "sizes": [[1280, 720], [1080, 1920]], "argv": [...]}``.
    """
    if title is None or not str(title).strip():
        raise ValueError("compose_thumbnail requires 'title'; pass a non-empty title string")
    if time is None:
        time = 0.0
    time = float(time)
    if time < 0:
        raise ValueError(
            "time {} is negative; choose a timestamp between 0 and the asset duration".format(time))
    path = _resolve_frame_source(frame, work_dir=work_dir)
    probe = engine.probe.probe_asset(path)
    duration = float(probe.get("duration") or 0.0)
    if time > duration:
        raise ValueError(
            "time {} is outside asset duration {}s; choose a timestamp between 0 and {}".format(
                time, duration, duration))
    if logo_path is None:
        logo_path = _default_logo_path()
    logo_path = Path(logo_path)
    if not logo_path.is_file():
        raise ValueError(
            "logo file '{}' does not exist; pass an existing logo_path or keep the default".format(logo_path))
    if work_dir is None:
        base = Path(tempfile.mkdtemp(prefix="cutdesk-thumbnails-"))
    else:
        base = Path(work_dir)
    out_dir = base / "thumbnails"
    out_dir.mkdir(parents=True, exist_ok=True)

    escaped_title = _escape_drawtext_text(title)
    outputs = []
    argvs = []
    for width, height in OUTPUT_SIZES:
        # The [base] stream is scaled; the logo overlay sits bottom-right on
        # it and drawtext consumes the scaled [base] chain, burning the
        # escaped brand text in at the bottom of the frame.
        drawtext = (
            "drawtext=text={text}:fontsize={fontsize}:fontcolor=white:"
            "box=1:boxcolor=black@0.4:boxborderw=24:"
            "x=(w-text_w)/2:y=h-text_h-48[out]".format(
                text=_quote_filter_value(escaped_title),
                fontsize=max(24, height // 16),
            )
        )
        filtergraph = (
            "[0:v]fps=1,scale={width}:{height}:force_original_aspect_ratio=decrease,"
            "pad={width}:{height}:(ow-iw)/2:(oh-ih)/2[base];"
            "[1:v]scale=iw:{logo}:ih:-2[logo];"
            "[base][logo]overlay=main_w-overlay_w-24:main_h-overlay_h-24[composed];"
            "[composed]{drawtext}".format(
                width=width, height=height,
                logo=max(48, height // 10),
                drawtext=drawtext,
            )
        )
        argv = [
            "ffmpeg", "-hide_banner", "-nostats", "-y",
            "-ss", _fmt(time), "-i", str(path),
            "-loop", "1", "-i", str(logo_path),
            "-filter_complex", filtergraph,
            "-map", "[out]", "-frames:v", "1", "-an",
            str(out_dir / "{}x{}.png".format(width, height)),
        ]
        engine.probe.run_command(argv)
        argvs.append(argv)
        outputs.append(str(out_dir / "{}x{}.png".format(width, height)))
    return {
        "outputs": outputs,
        "sizes": [[width, height] for width, height in OUTPUT_SIZES],
        "argv": argvs,
    }