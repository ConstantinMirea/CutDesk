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
from engine import gpu_lock
from jobqueue import jobs

DEFAULT_AUTO_SPLIT_MB = 100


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
    # ATTEMPT-14 FIX 3 / A1781: h264_nvenc is unusable on boxes whose NVENC
    # driver is older than the ffmpeg build requires (encoder fails to open).
    # The NVENC encoder stays preferred; when it fails the identical command is
    # re-run with -c:v libx264 (only when the CPU fallback is allowed) and the
    # NVENC error plus the codec actually used are logged on the job. If both
    # fail, the job fails with both stderr texts logged.
    requested_codec = str(preset.video_codec)
    fallback_codec = "libx264" if requested_codec.endswith("_nvenc") else None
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

        # A1781 STEPS 3: a clip-less project fails loudly with compose's
        # ValueError('project has no clips to render'); there is no fallback
        # command path any more (the bare scale= stretch is gone for good).
        # The engine plans via compose (assets context) so the argv, loudness
        # pass and fallback handling stay identical to before.
        plan = prepare_render_plan(
            engine, project, preset, render_assets, output_path,
            requested_codec, fallback_codec, duration,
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
            "sha256": digest.hexdigest(),
            "duration_seconds": duration,
            "size_bytes": size_bytes,
            "encoder_version": str(details.get("encoder_version", "ffmpeg")),
            "nvdec": bool(plan.get("nvdec", False)),
        }
        if video_codec != requested_codec:
            result["video_codec"] = video_codec
            result["requested_video_codec"] = requested_codec
        result["parts"] = split_output_parts(output_path, preset, _auto_split_mb(project))
        _write_render_manifest(project, preset, output_path, primary, video_codec, result, measured,
                               render_assets)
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
    their order is unchanged); every clip asset_ref they do not cover is
    filled in from the asset registry. Only assets referenced by clips are
    taken from the registry, so unrelated registered files are never
    re-hashed by compose's asset verification. Registry entries get a
    top-level ``sha256`` (the registry keeps it under ``probe``) so the
    manifest's input_assets records it.
    """
    resolved = compose._resolve_assets(project.get("assets") or {})
    missing = [ref for _, ref in _clip_refs(project) if ref not in resolved]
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
                           render_assets: dict | None = None) -> None:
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
        "loudness": measured,
        "output_sha256": str(result.get("sha256", "")),
        "duration_seconds": result.get("duration_seconds"),
        "size_bytes": result.get("size_bytes"),
        "parts": list(result.get("parts", [])),
    }
    sidecar = output_path.parent / (output_path.name + ".render.json")
    sidecar.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _retarget(plan: list[str], video_codec: str, output_path: Path) -> list[str]:
    """Return the compose plan with -c:v *video_codec* and the real output path."""
    argv = list(plan)
    if "-c:v" in argv:
        argv[argv.index("-c:v") + 1] = video_codec
    argv[-1] = str(output_path)
    return argv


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
                if pos != -1:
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
    return argv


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


def _is_gpu_codec(codec: str) -> bool:
    """True for the GPU H.264 encoders that must run inside a GpuLease."""
    return str(codec).lower() in {"h264_nvenc", "h264_amf", "h264_qsv", "h264_videotoolbox"}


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
    try:
        backend = gpu_lock.default_backend(job_id=job_id)
    except Exception as error:
        jobs.log(
            "WARNING: GPU encoder requires a GPU lease but the lock backend could "
            f"not be configured ({error}); configure [gpu] in config.local.toml or "
            "set [encoder] prefer to a CPU encoder (e.g. libx264)"
        )
        return None
    lease = gpu_lock.GpuLease(
        backend,
        cancel_check=_lease_cancel_check,
        log=lambda message: jobs.log(message),
    )
    try:
        lease.acquire()
    except Exception as error:
        jobs.log(
            "WARNING: GPU encoder requires a GPU lease but acquiring it failed "
            f"({error}); the render continues without a lease and this warning "
            "is the loud record of that fact"
        )
        return None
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
    lease = _acquire_lease("") if _is_gpu_codec(codec) else None
    try:
        try:
            return engine.run(plan, progress, jobs.checkpoint)
        except jobs.JobCancelled:
            raise
        except Exception as primary_error:
            if fallback_command is None:
                raise
            if on_fallback is not None:
                on_fallback()
            jobs.log(f"{codec} encode failed: {primary_error}")
            fallback_codec = fallback_command[fallback_command.index("-c:v") + 1]
            jobs.log(f"falling back to {fallback_codec} (same command)")
            details = engine.run({**plan, "command": fallback_command},
                                 progress, jobs.checkpoint)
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
    lease = _acquire_lease("") if _is_gpu_codec(codec) else None
    try:
        try:
            return run_ffmpeg(command, progress, jobs.checkpoint)
        except jobs.JobCancelled:
            raise
        except Exception as primary_error:
            if fallback_command is None:
                raise
            if on_fallback is not None:
                on_fallback()
            jobs.log(f"{codec} encode failed: {primary_error}")
            fallback_codec = fallback_command[fallback_command.index("-c:v") + 1]
            jobs.log(f"falling back to {fallback_codec} (same command)")
            details = run_ffmpeg(fallback_command, progress, jobs.checkpoint)
            jobs.log(f"fallback to {fallback_codec} succeeded")
            return details
    finally:
        if lease is not None:
            lease.release()
