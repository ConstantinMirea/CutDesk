"""A1909: stem separation (vocals / music) behind the GPU lease and demucs switch.

Python stdlib only at import time: no ffmpeg, no demucs and no GPU call
happens when this module is imported. The asset registry, the engine
config, the GPU lock and the job dataclass are imported lazily inside
``separate_stems``; the demucs runner is injected by tests, and the real
runner is a lazy ``import demucs`` that fails closed with
:class:`DemucsNotConfigured` when demucs is not installed.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class DemucsNotConfigured(RuntimeError):
    """Raised when demucs is not installed / not configured for separation."""


class GpuUnavailable(RuntimeError):
    """Raised when the GPU host is unavailable (waiting_gpu)."""


class StemError(ValueError):
    """Raised for a bad stem request or an asset that cannot be separated."""


_VALID_STEMS = ("vocals", "music", "both")


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _has_audio(probe) -> bool:
    if not isinstance(probe, dict):
        return False
    codec = probe.get("audio_codec")
    if isinstance(codec, str) and codec:
        return True
    channels = probe.get("audio_channels")
    return isinstance(channels, int) and not isinstance(channels, bool) and channels > 0


def _default_demucs_runner(source_path, stems_dir, stems):
    """Real demucs runner: lazy import, fail closed when demucs is absent."""
    try:
        import demucs  # noqa: F401
    except ImportError as err:
        raise DemucsNotConfigured(
            "demucs not configured: demucs is not installed; tests inject demucs_runner"
        ) from err
    # demucs is installed but no model/backend is wired into this job; fail
    # closed rather than downloading a model or calling a GPU at runtime.
    raise DemucsNotConfigured(
        "demucs not configured: demucs is installed but no demucs model/backend "
        "is configured; tests inject demucs_runner"
    )


def _save_registry(index, index_file: Path) -> None:
    """Atomic write: index.json.tmp in the same folder, then os.replace."""
    index_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = index_file.with_name(index_file.name + ".tmp")
    temporary.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, index_file)


def separate_stems(asset_id, stems="both", work_dir=None, backend=None, demucs_runner=None) -> dict:
    if stems not in _VALID_STEMS:
        raise StemError(
            "unknown stems {!r}; use 'vocals', 'music' or 'both'".format(stems)
        )

    from engine import config as engine_config

    if work_dir is None:
        work_dir = engine_config.work_dir()
    work_dir = Path(work_dir)

    from project import assets as assets_module

    try:
        entry, registry_work_dir = assets_module.resolve_asset_entry(asset_id, work_dir)
    except ValueError as err:
        raise StemError(str(err)) from err
    probe = entry.get("probe") if isinstance(entry, dict) else None
    if not _has_audio(probe):
        raise StemError(
            "asset {!r} has no audio stream in its probe; "
            "separate_stems needs an audio asset".format(asset_id)
        )
    source_path = Path(str(entry.get("path", "")))
    if not source_path.is_file():
        raise StemError(
            "asset {!r} file {!r} is missing; re-import the asset".format(asset_id, str(source_path))
        )

    from engine.gpu_lock import GpuLease

    if backend is None:
        from engine.gpu_lock import default_backend

        try:
            backend = default_backend()
        except DemucsNotConfigured:
            raise
        except RuntimeError as err:
            raise GpuUnavailable(
                "waiting_gpu: GPU lock not configured: {}".format(err)
            ) from err
    if backend.is_unavailable():
        raise GpuUnavailable("waiting_gpu: GPU host unavailable")

    runner = demucs_runner if demucs_runner is not None else _default_demucs_runner

    wanted = ["vocals", "music"] if stems == "both" else [stems]
    asset_sha256 = _sha256_of(source_path)
    stems_dir = work_dir / "stems" / asset_sha256
    stems_dir.mkdir(parents=True, exist_ok=True)

    with GpuLease(backend) as lease:
        runner(str(source_path), stems_dir, stems)

    produced = {}
    for name in wanted:
        produced_path = stems_dir / "{}.wav".format(name)
        if not produced_path.is_file():
            raise StemError(
                "demucs_runner did not produce {} for asset {!r}; "
                "check the demucs_runner / demucs configuration".format(name, asset_id)
            )
        produced[name] = produced_path

    from jobqueue.jobs import Job

    index_file = assets_module.registry_path(registry_work_dir)
    index = assets_module.load_registry(registry_work_dir)
    stem_ids = {}
    for name in wanted:
        produced_path = produced[name]
        stem_id = _sha256_of(produced_path)
        index[stem_id] = {
            "path": str(produced_path.resolve()),
            "probe": {
                "sha256": stem_id,
                "audio_codec": "pcm_s16le",
                "audio_channels": 2,
                "stem": name,
                "source_asset_id": asset_id,
            },
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "imported_by": "separate_stems",
        }
        stem_ids[name] = stem_id
    _save_registry(index, index_file)

    result = {
        "status": "done",
        "stems": {
            "vocals": stem_ids.get("vocals"),
            "music": stem_ids.get("music"),
        },
        "dir": str(stems_dir),
    }
    job = Job(job_id=uuid4().hex, status="done", kind="separate_stems", output=dict(result))
    result = dict(result)
    result["job_id"] = job.job_id
    return result
