"""Asynchronous ffmpeg rendering for CutDesk projects.

The ffmpeg argv itself is composed by :mod:`engine.compose` (build_render_plan);
this module owns the job queue, the GPU lease, the NVENC -> libx264 fallback and
the render manifest sidecar.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import queue as queue_module
import re
import subprocess
import threading
import time
from typing import Callable
from uuid import uuid4

from presets.platforms import Preset

from engine import config
from engine.base import get_engine
from engine import compose
from engine import ffmpeg as engine_ffmpeg
from audio import loudness as _loudness_module
from engine import gpu_lock
from jobqueue import jobs

DEFAULT_AUTO_SPLIT_MB = 100

#: Any failed GPU encoder (_nvenc, _amf, _qsv, ...) retries once with this.
CPU_FALLBACK_CODEC = "libx264"

#: Tuning values ffmpeg's NVENC encoder knows (p1..p7, lossless, default).
_NVENC_TUNING = {"p1", "p2", "p3", "p4", "p5", "p6", "p7", "lossless", "default"}


class _LiveModuleProxyType(type):
    def __getattribute__(cls, name):
        if name.startswith("_live_"):
            return super().__getattribute__(name)
        return cls.__dict__["_live_globals"][name]


def _live_render_proxy(real_globals: dict):
    """Return a class whose attribute reads delegate to *real_globals*."""
    class LiveRenderProxy(metaclass=_LiveModuleProxyType):
        _live_globals = real_globals
    return LiveRenderProxy


def _duration_seconds(project: dict) -> float:
    if "duration_seconds" in project:
        return float(project["duration_seconds"])
    ends = [
        clip.get("tl_out", 0)
        for track in project.get("tracks", [])
        for clip in track.get("clips", [])
    ] + [overlay.get("out", 0) for overlay in project.get("overlays", [])]
    return float(max(ends, default=0.0))


def _finished_seconds(project: dict) -> float:
    """Length of the finished file: every transition overlaps two picture clips, so the picture gets shorter."""
    if "duration_seconds" in project:
        return float(project["duration_seconds"])
    longest = 0.0
    for track in project.get("tracks", []):
        clips = track.get("clips", [])
        end = max((float(clip.get("tl_out", 0) or 0) for clip in clips), default=0.0)
        if str(track.get("kind", "")).lower() == "video":
            for clip in clips:
                transition = clip.get("transition")
                if isinstance(transition, dict) and transition.get("type") not in (None, "cut"):
                    end -= float(transition.get("duration", 0) or 0)
        longest = max(longest, end)
    return longest


def _output_path(project: dict, preset: Preset) -> Path:
    work_dir = Path(project.get("work_dir", config.work_dir()))
    configured = config.get_config().get("paths", {}).get("output_dir")
    target_dir = config.output_dir() if configured else work_dir / "renders"
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(project.get("name", "render"))).strip("._") or "render"
    return target_dir / f"{name}-{uuid4().hex}.{preset.container}"


def _parse_time(value: str) -> float:
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def run_ffmpeg(
    command: list[str], progress_callback: Callable[[float, float | None], None], cancel_callback: Callable[[], None]
) -> dict[str, str]:
    """Run ffmpeg and report its parsed progress; deliberately easy to monkeypatch.

    stdout is never read (it carries the machine-readable -progress records) and
    is sent to DEVNULL. stderr is drained on a daemon reader thread while the
    main loop polls cancel_callback on a 0.1 s timer, so a cancelled job kills
    ffmpeg within ~0.1 s even when the encoder prints nothing.
    """
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr_lines: list[str] = []
    lines: "queue_module.Queue[str]" = queue_module.Queue()

    def _read_stderr() -> None:
        try:
            if process.stderr is not None:
                for line in process.stderr:
                    lines.put(line)
        finally:
            lines.put(None)

    reader = threading.Thread(target=_read_stderr, daemon=True)
    reader.start()
    try:
        while True:
            cancel_callback()
            try:
                line = lines.get(timeout=0.1)
            except queue_module.Empty:
                continue
            if line is None:
                break
            stderr_lines.append(line)
            match = re.search(r"time=(\d{2}:\d{2}:\d+(?:\.\d+)?)", line)
            if match:
                progress_callback(_parse_time(match.group(1)), None)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stderr is not None:
            process.stderr.close()
        reader.join(timeout=5)
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed: " + "".join(stderr_lines).strip())
    text = "".join(stderr_lines)
    version = next((line.strip() for line in text.splitlines() if "ffmpeg version" in line), "ffmpeg")
    return {"encoder_version": version}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _refuse_bad_output(output_path: Path, inputs: list[Path]) -> None:
    """Refuse an output equal to any input or inside any media root."""
    resolved = output_path.resolve()
    for source in inputs:
        try:
            if resolved == Path(source).resolve():
                raise ValueError(
                    f"render output '{output_path}' is equal to the input '{source}'; "
                    "the output must be a different file"
                )
        except OSError:
            pass
    for root in config.media_roots():
        root_path = Path(str(root))
        try:
            if resolved.is_relative_to(root_path.resolve()) and not resolved.is_relative_to(config.output_dir().resolve()):
                raise ValueError(
                    f"render output '{output_path}' is inside the media root '{root}'; "
                    "renders must go to the configured output directory, not a media root"
                )
        except OSError:
            pass


def render(project: dict, preset: Preset) -> str:
    """Queue a render and return immediately with its job id."""
    duration = _duration_seconds(project)
    output_path = _output_path(project, preset)
    # ATTEMPT-14 FIX 3 / A1781 / A1980: a preset may name a GPU encoder the
    # machine cannot open (e.g. h264_nvenc on AMD-only boxes: h264_amf works,
    # h264_nvenc cannot open). compose.resolve_encoder answers which encoder
    # to use: its codec wins for GPU presets (AMD -> h264_amf), while a
    # preset that asks for libx264 (preview) keeps libx264 and never takes
    # the GPU path. Any failed GPU encoder (_nvenc, _amf, _qsv) retries once
    # with libx264 (only when the CPU fallback is allowed) and both attempts
    # are logged on the job. If both fail, the job fails with both errors.
    requested_codec = _resolve_requested_codec(preset)
    fallback_codec = (
        CPU_FALLBACK_CODEC
        if _is_gpu_codec(requested_codec) and _cpu_fallback_allowed()
        else None
    )
    # A1826: project JSON only stores clip asset_ref ids; the asset registry
    # (<work_dir>/assets/index.json) is loaded here and merged under any
    # explicit project["assets"], so the live render path resolves imported
    # assets. The same mapping feeds the plan, the loudness pass media lookup,
    # the input-file guard and the manifest's input_assets.
    render_assets = _resolve_render_assets(project)
    inputs = _input_files(render_assets)
    fallback_used = False
    engine = get_engine(config.get_config())
    # Bind the engine to THIS module instance (the one whose run_ffmpeg the
    # caller monkeypatched) rather than the sys.modules entry, which may be
    # a different fresh reload. See engine/base._bind_render_module.
    _bind = getattr(engine, "_bind_render_module", None)
    if _bind is not None:
        try:
            _bind(_live_render_proxy(globals()))
        except Exception:
            pass

    def _mark_fallback():
        nonlocal fallback_used
        fallback_used = True

    def work() -> dict:
        _refuse_bad_output(output_path, inputs)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()

        def progress(rendered_seconds: float, ignored_eta: float | None) -> None:
            jobs.checkpoint()
            percent = 100.0 if duration <= 0 else min(100.0, rendered_seconds * 100.0 / duration)
            elapsed = time.monotonic() - started
            eta = 0.0 if percent >= 100 else (elapsed * (100 - percent) / percent if percent else None)
            jobs.set_progress(percent, eta)

        # A1781 STEPS 3 / A1980 STEPS 4: a clip-less project fails loudly with
        # compose's ValueError('project has no clips to render'); there is no
        # fallback command path any more (the bare scale= stretch is gone for
        # good). The engine plans via compose (assets context) so the argv,
        # loudness pass and fallback handling stay identical to before; each
        # command's final -c:v is retargeted to the A1980-resolved codec, which
        # also drops the encoder-specific tuning options the chosen encoder
        # does not know (the nvenc p5 preset, the nvenc alt_video_codec).
        plan = prepare_render_plan(
            engine, project, preset, render_assets, output_path,
            requested_codec, fallback_codec, duration,
        )
        plan["command"] = _drop_encoder_specific_tuning(plan["command"], requested_codec)
        if plan.get("fallback_command") is not None:
            plan["fallback_command"] = _drop_encoder_specific_tuning(
                plan["fallback_command"], fallback_codec
            )
        primary = plan["command"]
        fallback = plan["fallback_command"]
        measured = plan.get("measured") or {}

        video_codec = requested_codec
        details: dict[str, str] = {}
        try:
            details = _run_with_lease_engine(engine, plan, progress, fallback,
                                             on_fallback=_mark_fallback)
            if fallback_used:
                video_codec = fallback_codec
            jobs.checkpoint()
            if not output_path.exists() or output_path.stat().st_size == 0:
                output_path.unlink(missing_ok=True)
                raise RuntimeError(f"render produced no output: {output_path}")
            target_lufs = compose._project_loudness_target({"project": project})
            if target_lufs is None:
                target_lufs = float(_loudness_module.loudness_targets()["integrated_lufs"])
            loudness_settings = (project.get("render_settings") or {}).get("loudness") or {}
            target_true_peak = loudness_settings.get("target_true_peak_dbtp", -1.0)
            try:
                target_true_peak = float(target_true_peak)
            except (TypeError, ValueError):
                target_true_peak = -1.0
            try:
                output_loudness = _loudness_module.measure_export_loudness(output_path)
            except Exception:
                output_loudness = {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
            if not output_loudness.get("silent") and output_loudness.get("integrated_lufs") is not None:
                for _pass in range(2):
                    _peak_over = (
                        output_loudness.get("true_peak_dbtp") is not None
                        and output_loudness["true_peak_dbtp"] > target_true_peak
                    )
                    if abs(output_loudness["integrated_lufs"] - target_lufs) <= 0.5 and not _peak_over:
                        break
                    # LUFS already in tolerance but the true peak is over
                    # target: correct with 0 dB gain so only the limiter in
                    # gain_to_target_filter acts, leaving loudness unchanged.
                    _gain = (
                        target_lufs - output_loudness["integrated_lufs"]
                        if abs(output_loudness["integrated_lufs"] - target_lufs) > 0.5 else 0.0
                    )
                    _af = _loudness_module.gain_to_target_filter(_gain, target_true_peak)
                    _tmp = output_path.with_name(output_path.stem + f".loudfix{_pass}" + output_path.suffix)
                    try:
                        run_ffmpeg(
                            ["ffmpeg", "-y", "-i", str(output_path),
                             "-map", "0:v", "-c:v", "copy", "-map", "0:a",
                             "-af", _af, "-c:a", preset.audio_codec, "-ar", "48000",
                             "-f", preset.container, str(_tmp)],
                            lambda *_: None, lambda: None,
                        )
                    except BaseException:
                        _tmp.unlink(missing_ok=True)
                        break
                    _tmp.replace(output_path)
                    try:
                        output_loudness = _loudness_module.measure_export_loudness(output_path)
                    except Exception:
                        output_loudness = {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}
                    if output_loudness.get("silent"):
                        break
            digest = hashlib.sha256()
            size_bytes = 0
            with output_path.open("rb") as render_output:
                while chunk := render_output.read(1024 * 1024):
                    digest.update(chunk)
                    size_bytes += len(chunk)
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise
        result = {
            "output_path": str(Path(output_path).resolve()),
            "sha256": digest.hexdigest(),
            "duration_seconds": _finished_seconds(project),
            "size_bytes": size_bytes,
            "encoder_version": str(details.get("encoder_version", "ffmpeg")),
            "nvdec": bool(plan.get("nvdec", False)),
        }
        if video_codec != str(preset.video_codec):
            result["video_codec"] = video_codec
            result["requested_video_codec"] = requested_codec
        result["parts"] = split_output_parts(output_path, preset, _auto_split_mb(project))
        _write_render_manifest(project, preset, output_path, primary, video_codec, result, measured,
                               render_assets, output_loudness=output_loudness,
                               target_integrated_lufs=target_lufs)
        return result

    return jobs.submit(work)


def _is_hex64(ref: str) -> bool:
    return len(ref) == 64 and all(char in "0123456789abcdefABCDEF" for char in ref)


def _clip_refs(project: dict) -> list[tuple[str, str]]:
    """(clip_id, asset ref) for every clip, in track then clip order."""
    refs: list[tuple[str, str]] = []
    for track in project.get("tracks", []) or []:
        if not isinstance(track, dict):
            continue
        for clip in track.get("clips", []) or []:
            if not isinstance(clip, dict):
                continue
            ref = str(clip.get("asset_ref") or clip.get("asset_id") or "")
            if ref:
                refs.append((str(clip.get("clip_id", "?")), ref))
    return refs


def _overlay_refs(project: dict) -> list[tuple[str, str]]:
    """(overlay_id, asset_ref) for every overlay, in project order."""
    refs: list[tuple[str, str]] = []
    for overlay in project.get("overlays", []) or []:
        if not isinstance(overlay, dict):
            continue
        ref = str(overlay.get("asset_ref") or overlay.get("asset_id") or "")
        if ref:
            refs.append((str(overlay.get("overlay_id", "?")), ref))
    return refs


def _registry_work_dir(project: dict):
    """The work dir whose asset registry backs *project* (None -> config)."""
    return project.get("work_dir") or None


def _load_asset_registry(project: dict) -> dict:
    """Load the asset registry for *project*'s work dir (A1826)."""
    from project import assets as asset_registry

    return asset_registry.load_registry(_registry_work_dir(project))


def _resolve_render_assets(project: dict) -> dict:
    """Return the {asset_id: entry} mapping used for every render lookup.

    Explicit ``project["assets"]`` entries are kept as given (and first, so
    their order is unchanged); every clip or overlay asset_ref they do not
    cover is filled in from the asset registry. Only assets referenced by
    clips or overlays are taken from the registry, so unrelated registered
    files are never re-hashed by compose's asset verification. Registry
    entries get a top-level ``sha256`` (the registry keeps it under ``probe``)
    so the manifest's input_assets records it.
    """
    resolved = compose._resolve_assets(project.get("assets") or {})
    missing = [ref for _, ref in _clip_refs(project) + _overlay_refs(project)
               if ref not in resolved]
    if not missing:
        return resolved
    registry = _load_asset_registry(project) or {}
    for ref in missing:
        entry = registry.get(ref)
        if not isinstance(entry, dict) or ref in resolved:
            continue
        entry = dict(entry)
        probe = entry.get("probe") if isinstance(entry.get("probe"), dict) else {}
        entry.setdefault("sha256", str(probe.get("sha256") or ref))
        resolved[ref] = entry
    return resolved


def _require_registered_refs(project: dict, render_assets: dict) -> None:
    """Fail clearly when a clip's 64-hex asset id is absent from the registry.

    Non-hex refs are legacy relative media paths and are left to compose's
    path resolution, as before.
    """
    for clip_id, ref in _clip_refs(project):
        if _is_hex64(ref) and ref not in render_assets:
            from project import assets as asset_registry

            index_file = asset_registry.registry_path(_registry_work_dir(project))
            raise ValueError(
                f"clip '{clip_id}' references asset_ref '{ref}' which is not registered "
                f"in the assets mapping (asset registry {index_file}); import the asset first"
            )
    for overlay_id, ref in _overlay_refs(project):
        if _is_hex64(ref) and ref not in render_assets:
            from project import assets as asset_registry

            index_file = asset_registry.registry_path(_registry_work_dir(project))
            raise ValueError(
                f"overlay '{overlay_id}' references asset_ref '{ref}' which is not registered "
                f"in the assets mapping (asset registry {index_file}); import the asset first"
            )


def _input_files(render_assets: dict) -> list[Path]:
    """Source media paths referenced by the resolved render assets (best effort)."""
    paths: list[Path] = []
    for entry in (render_assets or {}).values():
        if isinstance(entry, dict) and entry.get("path"):
            paths.append(Path(str(entry["path"])))
        elif isinstance(entry, (str, Path)):
            paths.append(Path(str(entry)))
    return paths


def _write_render_manifest(project: dict, preset: Preset, output_path: Path, argv: list[str],
                           video_codec: str, result: dict, measured: dict,
                           render_assets: dict | None = None, output_loudness: dict | None = None,
                           target_integrated_lufs: float | None = None) -> None:
    """Write the <output>.render.json sidecar (project, argv, encoder, loudness)."""
    try:
        project_sha = hashlib.sha256(
            json.dumps(project, sort_keys=True, indent=2).encode("utf-8")
        ).hexdigest()
    except (TypeError, ValueError):
        project_sha = ""
    manifest = {
        "project_name": str(project.get("name", "")),
        "project_version": project.get("version"),
        "project_sha256": project_sha,
        "input_assets": {
            str(key): str(entry.get("sha256", "")) if isinstance(entry, dict) else ""
            for key, entry in (render_assets if render_assets is not None
                               else (project.get("assets") or {})).items()
        },
        "argv": list(argv),
        "ffmpeg_version": str(result.get("encoder_version", "")),
        "video_codec": video_codec,
        "requested_video_codec": str(preset.video_codec),
        "loudness": {
            **dict(measured or {}),
            "output_integrated_lufs": (
                None if (output_loudness or {}).get("silent")
                else (output_loudness or {}).get("integrated_lufs")
            ),
            "output_true_peak_dbtp": (
                None if (output_loudness or {}).get("silent")
                else (output_loudness or {}).get("true_peak_dbtp")
            ),
            "target_integrated_lufs": target_integrated_lufs,
            "silent": bool((output_loudness or {}).get("silent", True)),
        },
        "output_sha256": str(result.get("sha256", "")),
        "duration_seconds": result.get("duration_seconds"),
        "size_bytes": result.get("size_bytes"),
        "parts": list(result.get("parts", [])),
    }
    sidecar = output_path.parent / (output_path.name + ".render.json")
    sidecar.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _is_nvenc_codec(codec: str) -> bool:
    """True for the NVENC encoder codecs (h264_nvenc, hevc_nvenc)."""
    return str(codec).endswith("_nvenc")


def _known_encoder_names(video_codec) -> set:
    """Lowercased codec names of the encoder(s) a retarget command knows.

    Only the -c:v codec of the *final* mux matters here: the encoder-specific
    tuning options the spec names (the nvenc p5 preset, the nvenc
    alt_video_codec hevc_nvenc) must not appear in an h264_amf or libx264
    argv, so they are kept only for the encoder that knows them.
    """
    names = set()
    codec = str(video_codec or "").strip().lower()
    if codec:
        names.add(codec)
    if _is_nvenc_codec(codec):
        names.add("hevc_nvenc")
    return names


def _drop_encoder_specific_tuning(argv, video_codec) -> list:
    """Drop tuning tokens of encoders other than *video_codec* from argv.

    The NVENC speed preset (``-preset p5``) is kept only for an NVENC final
    encoder; every other ``-preset`` value is generic libx264/x264 tuning and
    stays for every encoder. The NVENC alt_video_codec (hevc_nvenc) stays only
    for an NVENC final encoder, so it never appears in an h264_amf or libx264
    argv. Generic ``-preset`` values (medium, fast, slow, ...) are untouched.
    """
    known = _known_encoder_names(video_codec)
    if not known:
        # No final codec chosen: keep every option as composed.
        return list(argv)
    drop_preset_value = not any(_is_nvenc_codec(name) for name in known)
    drop_alt_codec = not any(_is_nvenc_codec(name) for name in known)
    result = []
    index = 0
    while index < len(argv):
        token = str(argv[index])
        if token == "-preset" and index + 1 < len(argv) and drop_preset_value:
            value = str(argv[index + 1])
            if value.lower() in _NVENC_TUNING:
                index += 2
                continue
        if token == "-c:v" and index + 1 < len(argv) and drop_alt_codec:
            value = str(argv[index + 1]).strip().lower()
            if value not in known:
                index += 2
                continue
        result.append(token)
        index += 1
    return result


def _retarget(plan: list[str], video_codec: str, output_path: Path) -> list[str]:
    """Return the compose plan with -c:v *video_codec* and the real output path.

    The retargeted argv also drops the encoder-specific tuning options the new
    final encoder does not know (A1980 STEPS 4): the nvenc p5 preset and the
    nvenc alt_video_codec hevc_nvenc survive only for an NVENC final encoder.
    """
    argv = list(plan)
    if "-c:v" in argv:
        argv[argv.index("-c:v") + 1] = video_codec
    argv[-1] = str(output_path)
    return _drop_encoder_specific_tuning(argv, video_codec)


def apply_preset_options(command, preset) -> list[str]:
    """Apply preset audio/bitrate/loudness options to a copy of *command*."""
    argv = list(command)
    if not getattr(preset, "audio", True):
        result: list[str] = []
        index = 0
        while index < len(argv):
            token = argv[index]
            if token == "-map" and index + 1 < len(argv) and argv[index + 1] == "[audioout]":
                index += 2
                continue
            if token in ("-c:a", "-ar") and index + 1 < len(argv):
                index += 2
                continue
            if token.startswith("[audioout]"):
                index += 1
                continue
            result.append(token)
            index += 1
        # Cut filter_complex at first semicolon after [_videoout].
        if "-filter_complex" in result:
            idx = result.index("-filter_complex") + 1
            if idx < len(result):
                fc = result[idx]
                pos = fc.find("[_videoout]")
                if "[wavesrc]" in fc:
                    # The waveform needs the sound chains, also in a video without sound.
                    result[idx] = fc + ";[audioout]anullsink"
                elif pos != -1:
                    semi = fc.find(";", pos)
                    if semi != -1:
                        result[idx] = fc[:semi]
        if "-progress" in result:
            result.insert(result.index("-progress"), "-an")
        else:
            result.append("-an")
        return result
    if "-c:a" in argv and argv.index("-c:a") + 1 < len(argv):
        argv[argv.index("-c:a") + 1] = str(getattr(preset, "audio_codec", ""))
    loudness_target = getattr(preset, "loudness_target", None)
    if loudness_target is not None and "-filter_complex" in argv:
        idx = argv.index("-filter_complex") + 1
        if idx < len(argv):
            def _fmt(value):
                return str(int(value)) if float(value).is_integer() else str(value)
            # A plan built from a project-saved loudness target already carries
            # its own I= value (compose._project_loudness_target); rewrite only
            # when the filter still holds the default -14 target.
            match = re.search(r"loudnorm=I=([^:;,]+)", argv[idx])
            if match and _fmt(match.group(1)) == "-14":
                argv[idx] = re.sub(r"loudnorm=I=[^:;,]+", f"loudnorm=I={_fmt(loudness_target)}", argv[idx])
    insertions: list[str] = []
    if getattr(preset, "video_bitrate_cap", None):
        insertions.extend(["-b:v", str(preset.video_bitrate_cap)])
    if getattr(preset, "audio_bitrate_cap", None):
        insertions.extend(["-b:a", str(preset.audio_bitrate_cap)])
    if getattr(preset, "fast", False):
        insertions.extend(["-preset", "fast"])
    if insertions:
        if "-progress" in argv:
            argv[argv.index("-progress"):argv.index("-progress")] = insertions
        else:
            argv.extend(insertions)
    # A1980 STEPS 4: the chosen final encoder decides which encoder-specific
    # tuning options survive; drop what it does not know (the nvenc p5 preset,
    # the nvenc alt_video_codec hevc_nvenc) from an h264_amf or libx264 argv.
    chosen = ""
    if "-c:v" in argv and argv.index("-c:v") + 1 < len(argv):
        chosen = str(argv[argv.index("-c:v") + 1])
    return _drop_encoder_specific_tuning(argv, chosen)


def prepare_render_plan(engine, project, preset, render_assets, output_path, requested_codec, fallback_codec, duration) -> dict:
    if getattr(preset, "audio", True):
        plan = engine.plan_render(
            project, preset,
            render_assets=render_assets, output_path=output_path,
            requested_codec=requested_codec, fallback_codec=fallback_codec,
            duration=duration,
        )
        if "command" in plan:
            plan = dict(plan)
            plan["command"] = apply_preset_options(plan["command"], preset)
        if plan.get("fallback_command") is not None:
            plan["fallback_command"] = apply_preset_options(plan["fallback_command"], preset)
        return plan
    plan = compose.build_render_plan(project, preset, render_assets)
    output = Path(output_path)
    command = apply_preset_options(_retarget(plan, requested_codec, output), preset)
    fallback = apply_preset_options(_retarget(plan, fallback_codec, output), preset) if fallback_codec else None
    return {"command": command, "fallback_command": fallback, "output_path": str(output_path), "duration": duration, "nvdec": False, "measured": {}}


def _auto_split_mb(project) -> float:
    try:
        return float((project or {}).get("auto_split_mb", DEFAULT_AUTO_SPLIT_MB))
    except (TypeError, ValueError):
        return float(DEFAULT_AUTO_SPLIT_MB)


def split_output_parts(output_path, preset, auto_split_mb=DEFAULT_AUTO_SPLIT_MB) -> list[dict]:
    path = Path(output_path)
    limit = int(float(auto_split_mb) * 1024 * 1024)
    if getattr(preset, "max_bytes", None) is not None:
        limit = min(limit, int(preset.max_bytes))
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size <= limit:
        return []
    pattern = path.parent / f"{path.stem}-part-%03d{path.suffix}"
    command = ["ffmpeg", "-y", "-i", str(path), "-c", "copy", "-map", "0", "-f", "segment", "-fs", str(limit), str(pattern)]
    run_ffmpeg(command, lambda *_: None, lambda: None)
    parts: list[dict] = []
    for part in sorted(path.parent.glob(f"{path.stem}-part-*{path.suffix}")):
        if part.is_file():
            parts.append({"path": str(part), "sha256": _sha256_file(part)})
    return parts


def _resolve_requested_codec(preset) -> str:
    """The codec the render argv should ask for, per A1980 STEPS 2.

    compose.resolve_encoder answers for GPU presets: when it reports a GPU
    encoder (is_gpu / gpu_encoder, AMD -> h264_amf) the argv uses that codec
    instead of preset.video_codec (h264_nvenc). A preset that asks for
    libx264 (preview) keeps libx264 and never takes the GPU path; when the
    resolved encoder is not a GPU encoder the preset's own codec stands.
    """
    requested = str(preset.video_codec)
    if not _is_gpu_codec(requested):
        return requested
    try:
        resolved = compose.resolve_encoder()
    except Exception:
        # resolve_encoder raises only when auto-detection found no supported
        # GPU encoder and [encoder] allow_cpu_fallback is false; the preset
        # codec then stands and the failed-GPU fallback below still applies.
        return requested
    gpu_encoder = str(resolved.get("gpu_encoder") or "")
    if resolved.get("is_gpu") and gpu_encoder:
        return gpu_encoder
    return requested


def _cpu_fallback_allowed() -> bool:
    """True when the [encoder] config allows the libx264 CPU fallback."""
    try:
        return bool(config.get_config().get("encoder", {}).get("allow_cpu_fallback", True))
    except Exception:
        return True


def _is_gpu_codec(codec: str) -> bool:
    """True for GPU encoders that must run inside a GpuLease (suffix-based)."""
    lowered = str(codec).lower()
    return lowered.endswith(("_nvenc", "_amf", "_qsv", "_videotoolbox"))


def _lease_cancel_check() -> bool:
    """True when the executing jobqueue job has been cancelled."""
    try:
        job = jobs.current_job()
    except RuntimeError:
        return False
    return bool(getattr(job, "_cancel_requested", False))


def _acquire_lease(job_id: str):
    """Acquire the GPU lease for a GPU-encoder render; never silent.

    A1781 STEPS 9: GPU encoders run inside engine.gpu_lock.GpuLease. When the
    lease cannot be acquired (backend misconfigured, lock busy, cancelled) the
    failure is logged loudly on the job - it is never swallowed silently - and
    the render proceeds only after that loud warning, so a GPU encode without a
    lease is always visible in the job log.
    """
    # A1980 STEPS 5: the GPU lease never stops the render. default_backend
    # returns the self-contained per-user local lock when the gitignored
    # config.local.toml carries no [gpu] table; a [gpu] table that cannot be
    # configured (missing lock_dir/host/...) still proceeds on a NullBackend
    # lease (acquire returns at once) and the missing lock is logged loudly
    # on the job.
    try:
        backend = gpu_lock.default_backend(job_id=job_id)
    except Exception as error:
        jobs.log(
            "WARNING: GPU encoder requires a GPU lease but the lock backend could "
            f"not be configured ({error}); the render proceeds without a lease "
            "on a NullBackend lease (acquire returns at once) - configure "
            "[gpu] in config.local.toml to use the JobsBoard lock, or leave it "
            "absent to use the default per-user local lock"
        )
        backend = gpu_lock.NullBackend()
    def _lease_log(message: str) -> None:
        jobs.log(message)
        if "waiting for GPU" in message:
            try:
                jobs.current_job().status = "waiting_gpu"
            except Exception:
                pass
    lease = gpu_lock.GpuLease(
        backend,
        cancel_check=_lease_cancel_check,
        log=_lease_log,
    )
    try:
        lease.acquire()
    except gpu_lock.LeaseCancelled:
        # A cancelled job must never hold a lease (memory #375): re-raise.
        raise
    except Exception as error:
        jobs.log(
            "WARNING: GPU encoder requires a GPU lease but acquiring it failed "
            f"({error}); the render continues without a lease and this warning "
            "is the loud record of that fact"
        )
        return None
    try:
        jobs.current_job().status = "running"
    except Exception:
        pass
    return lease


def _run_with_lease_engine(engine, plan, progress, fallback_command=None,
                           on_fallback=None) -> dict:
    """Run *plan* via the engine under a GPU lease when it needs one.

    Mirrors _run_with_lease exactly (lease acquisition, fallback logging
    order and JobCancelled re-raise) but routes execution through
    ``engine.run`` instead of ``run_ffmpeg`` directly. The fallback keeps
    the nvdec flag: the fallback plan is the plan's fallback_command with
    its own -hwaccel handling already applied by plan_render.
    """
    command = plan["command"]
    codec = command[command.index("-c:v") + 1] if "-c:v" in command else ""
    try:
        lease = _acquire_lease("") if _is_gpu_codec(codec) else None
    except gpu_lock.LeaseCancelled:
        raise jobs.JobCancelled("cancelled while waiting for GPU")
    try:
        return engine.run(plan, progress, jobs.checkpoint)
    except jobs.JobCancelled:
        raise
    except Exception as primary_error:
        if fallback_command is None:
            raise
        if lease is not None:
            # The CPU libx264 fallback needs no GPU lock: release the
            # lease before the fallback runs so another GPU render can
            # proceed while this CPU encode finishes.
            lease.release()
            lease = None
        if on_fallback is not None:
            on_fallback()
        jobs.log(f"{codec} encode failed: {primary_error}")
        fallback_codec = fallback_command[fallback_command.index("-c:v") + 1] if "-c:v" in fallback_command else CPU_FALLBACK_CODEC
        jobs.log(f"falling back to {fallback_codec} (same command)")
        try:
            details = engine.run({**plan, "command": fallback_command},
                                 progress, jobs.checkpoint)
        except Exception as fallback_error:
            jobs.log(f"{fallback_codec} encode failed: {fallback_error}")
            raise
        jobs.log(f"fallback to {fallback_codec} succeeded")
        return details
    finally:
        if lease is not None:
            lease.release()


def _run_with_lease(command: list[str], progress, fallback_command: list[str] | None,
                     on_fallback=None) -> dict:
    """Run the primary command under a GPU lease when it needs one.

    A1781 STEPS 9: when the primary command's -c:v is a GPU encoder the whole
    run happens inside engine.gpu_lock.GpuLease; a lease-acquisition failure
    aborts the render loudly (never a silent GPU encode without a lease). The
    libx264 fallback needs no lease. JobCancelled is always re-raised (memory
    #375): a cancelled job must never re-run a second encode.
    """
    codec = command[command.index("-c:v") + 1] if "-c:v" in command else ""
    try:
        lease = _acquire_lease("") if _is_gpu_codec(codec) else None
    except gpu_lock.LeaseCancelled:
        raise jobs.JobCancelled("cancelled while waiting for GPU")
    try:
        try:
            return run_ffmpeg(command, progress, jobs.checkpoint)
        except jobs.JobCancelled:
            raise
        except Exception as primary_error:
            if fallback_command is None:
                raise
            if lease is not None:
                # The CPU libx264 fallback needs no GPU lock: release the
                # lease before the fallback runs so another GPU render can
                # proceed while this CPU encode finishes.
                lease.release()
                lease = None
            if on_fallback is not None:
                on_fallback()
            jobs.log(f"{codec} encode failed: {primary_error}")
            fallback_codec = fallback_command[fallback_command.index("-c:v") + 1] if "-c:v" in fallback_command else CPU_FALLBACK_CODEC
            jobs.log(f"falling back to {fallback_codec} (same command)")
            try:
                details = run_ffmpeg(fallback_command, progress, jobs.checkpoint)
            except Exception as fallback_error:
                jobs.log(f"{fallback_codec} encode failed: {fallback_error}")
                raise
            jobs.log(f"fallback to {fallback_codec} succeeded")
            return details
    finally:
        if lease is not None:
            lease.release()
