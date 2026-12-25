"""A1979: export the project's final audio mix without picture.

The audio mix is built by :mod:`engine.compose` (``build_render_plan``) exactly
as a video render builds it - never a hand-written filter graph. The video
mapping and muxing of the render argv are replaced here with an audio-only
argv (``-map [audioout] -vn``), the requested audio codec (wav = pcm_s16le,
mp3 = libmp3lame, m4a = aac) at 48000 Hz, and the output path is guarded by
:func:`engine.render._refuse_bad_output` so an export never lands inside a
media root. Jobs run through the normal queue (:func:`jobqueue.jobs.submit`).
"""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

from engine import compose

#: Export container formats supported by the export_audio tool, in the order
#: the tool lists them in its validation error message.
FORMATS = ("wav", "mp3", "m4a")

#: format -> (file extension, ffmpeg muxer, audio codec, audio bitrate).
_FORMAT_SPECS = {
    "wav": ("wav", "wav", "pcm_s16le", None),
    "mp3": ("mp3", "mp3", "libmp3lame", "192k"),
    "m4a": ("m4a", "ipod", "aac", "192k"),
}


def _check_format(output_format) -> str:
    """Return the lower-cased format name, raising on an unknown one."""
    fmt = str(output_format).lower()
    if fmt not in FORMATS:
        raise ValueError(
            "export_audio: unknown format '{}'; valid formats are m4a, mp3, wav".format(fmt)
        )
    return fmt


def _check_has_clips(project: dict, project_id) -> None:
    """Raise when no track carries any clip."""
    if not any(track.get("clips") for track in project.get("tracks", []) or []):
        raise ValueError("export_audio: project '{}' has no clips to export".format(project_id))


def build_audio_export_plan(project: dict, output_format, loudness, output_path) -> list[str]:
    """Return the ffmpeg argv list exporting the project's audio mix.

    The filter graph is the very ``-filter_complex`` a video render would use
    (built by :func:`engine.compose.build_render_plan` with the "shorts"
    preset and the resolved render assets); only the output mapping is audio
    here: ``-map [audioout] -vn`` replaces ``-map [_videoout]``, ``-c:v`` and
    ``-r``. When *loudness* is not None, the graph's ``loudnorm=I=<old>``
    target is rewritten to ``loudnorm=I=<loudness>`` (same rewrite as
    :func:`engine.render.apply_preset_options`).
    """
    from presets import platforms

    fmt = _check_format(output_format)
    project_id = project.get("project_id", project.get("id", "?"))
    _check_has_clips(project, project_id)
    ext, muxer, codec, bitrate = _FORMAT_SPECS[fmt]

    from engine import render as engine_render

    settings = {key: value for key, value in (project.get("render_settings") or {}).items() if key != "waveform"}
    project = {**project, "render_settings": settings}  # a sound file has no picture for the waveform
    assets = engine_render._resolve_render_assets(project)
    plan = compose.build_render_plan(project, platforms.get_preset("shorts"), assets)
    idx = plan.index("-filter_complex")
    prefix = plan[:idx]
    graph = plan[idx + 1]
    # Drop only picture chains nothing uses: split the graph on ";" and
    # keep a chain only when its output label is consumed by another kept
    # chain, starting from the [audioout] chain. Picture chains (whose
    # outputs only feed other picture chains, ending in [_videoout]) are
    # therefore dropped, while every audio chain and its input labels are
    # kept. This also drops the ";" that ends the picture part, so the
    # result has no leading/trailing/doubled ";", no empty chain and no
    # unconnected output label.
    chains = [chain.strip() for chain in graph.split(";") if chain.strip()]
    output_of = []
    for chain in chains:
        match = re.search(r"\[([^\]]+)\]\s*$", chain)
        output_of.append(match.group(1) if match else None)
    keep = [False] * len(chains)
    # Seed with the chain producing [audioout] (mapped by the argv below).
    for position, label in enumerate(output_of):
        if label == "audioout":
            keep[position] = True
    changed = True
    while changed:
        changed = False
        for position, label in enumerate(output_of):
            if label is None or keep[position]:
                continue
            needed = f"[{label}]"
            if any(keep[other] and needed in chains[other]
                   for other in range(len(chains)) if other != position):
                keep[position] = True
                changed = True
    # Chains with no output label cannot be dropped on label grounds; keep
    # them only if some kept chain would otherwise be left unconnected is
    # not decidable here, and in practice every compose chain ends in a
    # label, so keep no-output chains as-is.
    for position, label in enumerate(output_of):
        if label is None:
            keep[position] = True
    graph = ";".join(chain for chain, kept in zip(chains, keep) if kept)
    if loudness is not None:
        def _fmt(value):
            return str(int(value)) if float(value).is_integer() else str(value)

        graph = re.sub(r"loudnorm=I=[^:;,]+", f"loudnorm=I={_fmt(loudness)}", graph)
    return prefix + [
        "-filter_complex", graph,
        "-map", "[audioout]",
        "-vn",
        "-c:a", codec,
        "-ar", "48000",
    ] + (["-b:a", bitrate] if bitrate else []) + ["-f", muxer, str(output_path)]


def export_audio(project: dict, output_format: str = "wav", loudness=None) -> str:
    """Queue an audio export job for *project* and return its job id.

    The output path is ``<config.output_dir()>/<sanitised project
    name>-<uuid4>.<ext>`` and is refused when it equals an input file or sits
    inside a media root outside the output directory. The job output carries
    ``output_path``, ``format``, ``sha256``, ``size_bytes`` and
    ``duration_seconds``.
    """
    from engine import config
    from engine import render as engine_render
    from jobqueue import jobs

    fmt = _check_format(output_format)
    project_id = project.get("project_id", project.get("id", "?"))
    _check_has_clips(project, project_id)
    ext, _muxer, _codec, _bitrate = _FORMAT_SPECS[fmt]

    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(project.get("name", "render"))).strip("._") or "render"
    output_path = config.output_dir() / f"{name}-{uuid4().hex}.{ext}"

    render_assets = engine_render._resolve_render_assets(project)
    inputs = engine_render._input_files(render_assets)
    engine_render._refuse_bad_output(output_path, inputs)

    def work() -> dict:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = build_audio_export_plan(project, fmt, loudness, output_path)
        engine_render.run_ffmpeg(command, lambda *_: None, jobs.checkpoint)
        if not output_path.exists() or output_path.stat().st_size == 0:
            output_path.unlink(missing_ok=True)
            raise RuntimeError(f"audio export produced no output: {output_path}")
        digest = engine_render._sha256_file(output_path)
        size_bytes = output_path.stat().st_size
        return {
            "output_path": str(output_path),
            "format": fmt,
            "sha256": digest,
            "size_bytes": size_bytes,
            "duration_seconds": engine_render._duration_seconds(project),
        }

    return jobs.submit(work)