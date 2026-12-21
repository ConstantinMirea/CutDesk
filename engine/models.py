"""Model registry: per-role backend/name/device resolution, cache and GPU leases."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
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
        import engine.gpu_lock as gpu_lock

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


def _load_plugin(plugin: str, role: str, name: str, device: str) -> Any:
    """Load a plugin factory ``module:callable`` and call it with name/device."""
    if ":" not in plugin:
        raise ModelConfigError(
            f"[models.{role}] plugin {plugin!r} is not configured: "
            f"expected 'module:callable'; pip install the plugin package for {plugin!r}"
        )
    module_name, attr_name = plugin.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as err:
        raise ModelConfigError(
            f"[models.{role}] plugin {plugin!r} is not configured: "
            f"pip install {module_name.split('.')[0]}"
        ) from err
    try:
        factory = getattr(module, attr_name)
    except AttributeError as err:
        raise ModelConfigError(
            f"[models.{role}] plugin {plugin!r} is not configured: "
            f"pip install {module_name.split('.')[0]}"
        ) from err
    try:
        return factory(name=name, device=device)
    except Exception as err:
        raise ModelBackendError(f"Plugin {plugin!r} for [models.{role}] failed: {err}") from err


# Built-in defaults for the pre-A1769 roles, used only when settings is
# None and config.toml has no [models.<role>] entry. Other roles raise
# ModelConfigError when unconfigured.
_DEFAULT_ENTRIES = {
    "whisper": {
        "backend": "faster-whisper",
        "name": "base",
        "device": "cpu",
        "needs_gpu": False,
        "lock": "worker",
        "compute_type": "int8",
    },
    "vision": {
        "backend": "onnx",
        "name": "qwen-vl",
        "device": "cpu",
        "needs_gpu": False,
        "lock": "worker",
        "compute_type": "default",
    },
}


def get_model(role: str, settings: dict | None = None) -> LoadedModel:
    """Resolve and load the model configured for *role*."""
    if role in STUB_ROLES:
        raise ModelConfigError(
            f"[models.{role}] is not configured: {role} is a stub role; "
            f"add a plugin backend through [models.{role}] to enable it"
        )
    if role not in ROLES:
        raise ModelConfigError(
            f"Unknown model role {role!r} for [models.{role}]: "
            f"accepted roles are {list(ROLES + STUB_ROLES)}"
        )
    if settings is None:
        from engine.config import get_config

        entry = get_config().get("models", {}).get(role)
        if not entry:
            entry = _DEFAULT_ENTRIES.get(role)
    elif isinstance(settings, dict) and isinstance(settings.get("models"), dict):
        entry = settings.get("models", {}).get(role)
    elif isinstance(settings, dict) and any(
        key in settings for key in ("backend", "name", "plugin")
    ):
        entry = settings
    elif isinstance(settings, dict):
        entry = settings.get(role)
    else:
        entry = settings
    if not entry:
        raise ModelConfigError(
            f"[models.{role}] is not configured: "
            f"add [models.{role}] to config.toml with keys backend, name, device, needs_gpu, lock"
        )
    if not isinstance(entry, dict):
        raise ModelConfigError(
            f"[models.{role}] is not configured: entry must be a table; "
            f"add [models.{role}] to config.toml with keys backend, name, device, needs_gpu, lock"
        )
    backend = entry.get("backend")
    if backend not in BACKENDS:
        raise ModelConfigError(
            f"[models.{role}] has unknown backend {backend!r}: accepted backends are {list(BACKENDS)}"
        )
    name = entry.get("name")
    if not name:
        raise ModelConfigError(f"[models.{role}] is not configured: key 'name' must be a non-empty string")
    lock = entry.get("lock", "worker")
    if lock not in LOCKS:
        raise ModelConfigError(
            f"[models.{role}] has unknown lock {lock!r}: accepted locks are {list(LOCKS)}"
        )
    device = str(entry.get("device", "cpu"))
    needs_gpu = bool(entry.get("needs_gpu", False))
    compute_type = str(entry.get("compute_type", "default"))
    plugin = entry.get("plugin")
    key = (backend, name)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    if plugin:
        instance = _load_plugin(str(plugin), role, str(name), device)
    else:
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


def run_upscale(inputs, output_dir, settings=None):
    """Upscale each input clip/still under one GPU lease; return output paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [Path(src) for src in inputs]
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Upscale input not found: {src}")
    loaded = get_model("upscale", settings=settings)
    upscale = getattr(loaded.instance, "upscale", None)
    if not callable(upscale):
        raise ModelBackendError(
            "[models.upscale] instance has no callable 'upscale' attribute; "
            "expected upscale(src, dst)"
        )
    outputs = []
    with loaded.lease():
        for src in sources:
            dst = out_dir / f"{src.stem}_upscaled{src.suffix}"
            loaded.instance.upscale(str(src), str(dst))
            outputs.append(dst)
    return outputs
