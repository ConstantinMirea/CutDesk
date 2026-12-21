"""Model registry: per-role backend/name/device resolution, cache and GPU leases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from engine import gpu_lock

ROLES = ("whisper", "vision", "diarise", "translate", "upscale", "depth", "matting")
STUB_ROLES = ("video_gen", "inpaint")
BACKENDS = ("faster-whisper", "ollama", "onnx", "torch")
LOCKS = ("worker", "ollama")

# Import name -> pip package name for backend loaders.
_PACKAGES = {
    "faster-whisper": ("faster_whisper", "faster-whisper"),
    "ollama": ("ollama", "ollama"),
    "onnx": ("onnxruntime", "onnxruntime"),
    "torch": ("torch", "torch"),
}


class ModelConfigError(ValueError):
    """Raised for a missing, unknown or malformed [models.<role>] entry."""


class ModelBackendError(RuntimeError):
    """Raised when a backend package needed to load a model is missing."""


@dataclass
class LoadedModel:
    role: str
    backend: str
    name: str
    device: str
    compute_type: str
    needs_gpu: bool
    lock: str
    instance: Any

    def lease(self):
        """Return a GpuLease context manager, acquiring the GPU lock only when needed."""
        if self.needs_gpu and self.lock in ("worker", "ollama"):
            return gpu_lock.GpuLease(
                gpu_lock.default_backend(job_id=self.role, launch_host=self.lock)
            )
        return gpu_lock.GpuLease(gpu_lock.NullBackend())


_CACHE: dict[tuple[str, str], LoadedModel] = {}


def _load_instance(backend: str, name: str, device: str, compute_type: str) -> Any:
    import_name, package = _PACKAGES[backend]
    try:
        if backend == "faster-whisper":
            from faster_whisper import WhisperModel

            if compute_type == "default":
                return WhisperModel(name, device=device)
            return WhisperModel(name, device=device, compute_type=compute_type)
        if backend == "ollama":
            import ollama

            return ollama.Client()
        if backend == "onnx":
            import onnxruntime

            return onnxruntime.InferenceSession(name)
        if backend == "torch":
            import torch

            return torch
    except ImportError as err:
        raise ModelBackendError(
            f"Backend package {import_name} is required for backend {backend!r}: "
            f"pip install {package}"
        ) from err
    raise ModelConfigError(f"Unknown backend {backend!r}")  # pragma: no cover


def get_model(role: str, settings: dict | None = None) -> LoadedModel:
    """Resolve and load the model configured for *role*."""
    if role in STUB_ROLES:
        raise ModelConfigError(f"[models.{role}] is not configured: {role} is a stub role")
    if role not in ROLES:
        raise ModelConfigError(
            f"Unknown model role {role!r} for [models.{role}]: "
            f"accepted roles are {list(ROLES)}"
        )
    if settings is None:
        from engine.config import get_config

        entry = get_config().get("models", {}).get(role)
    elif isinstance(settings, dict) and isinstance(settings.get("models"), dict):
        entry = settings.get("models", {}).get(role)
    else:
        entry = settings
    if not entry:
        raise ModelConfigError(f"[models.{role}] is not configured")
    if not isinstance(entry, dict):
        raise ModelConfigError(f"[models.{role}] is not configured: entry must be a table")
    backend = entry.get("backend")
    if backend not in BACKENDS:
        raise ModelConfigError(
            f"[models.{role}] has unknown backend {backend!r}: accepted backends are {list(BACKENDS)}"
        )
    name = entry.get("name")
    if not name:
        raise ModelConfigError(f"[models.{role}] is not configured: name is empty")
    lock = entry.get("lock", "worker")
    if lock not in LOCKS:
        raise ModelConfigError(
            f"[models.{role}] has unknown lock {lock!r}: accepted locks are {list(LOCKS)}"
        )
    device = str(entry.get("device", "cpu"))
    needs_gpu = bool(entry.get("needs_gpu", False))
    compute_type = str(entry.get("compute_type", "default"))
    key = (backend, name)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    instance = _load_instance(backend, name, device, compute_type)
    loaded = LoadedModel(
        role=role,
        backend=backend,
        name=str(name),
        device=device,
        compute_type=compute_type,
        needs_gpu=needs_gpu,
        lock=lock,
        instance=instance,
    )
    _CACHE[key] = loaded
    return loaded
