"""Engine abstraction (A1755, plan 3/2a).

``Engine`` is the protocol every render engine implements; ``FfmpegEngine``
is the ffmpeg implementation. It keeps the existing compose-based argv
building (``engine.compose.build_render_plan``) behind ``plan_render`` and
the late-bound ``run_ffmpeg`` runner behind ``run``, so the render job in
``engine.render`` only talks to the protocol.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Protocol

from engine import config
from engine import ffmpeg as engine_ffmpeg
from engine import probe as engine_probe


def _render_module():
    """Return the render module instance that is actually executing.

    Test suites reload ``engine.render`` fresh and restore ``sys.modules``
    afterwards, so a bare ``from engine import render`` could re-execute a
    second copy that never saw the caller's monkeypatches or config bindings.
    ``render()`` therefore stashes its live module globals on the imported
    ``get_engine`` function; prefer that (a shim sharing the live dict, so
    monkeypatches applied before submission are visible), then
    ``sys.modules``, then a fresh import.
    """
    stored = globals().get("_executing_render_module_globals")
    if isinstance(stored, dict) and "run_ffmpeg" in stored:
        shim = types.ModuleType("engine.render")
        shim.__dict__ = stored
        return shim
    module = sys.modules.get("engine.render")
    if module is not None and hasattr(module, "run_ffmpeg"):
        return module
    from engine import render as render_module

    return render_module


class NotSupported(RuntimeError):
    """Raised when an engine lacks a capability; names the missing tool."""


class Engine(Protocol):
    def probe(self, path) -> dict: ...
    def plan_render(self, project: dict, preset) -> dict: ...
    def run(self, plan: dict, progress, cancel) -> dict: ...
    def version_info(self) -> dict: ...
    def capabilities(self) -> set[str]: ...
    def require(self, tool: str) -> None: ...


class FfmpegEngine:
    name = "ffmpeg"

    def capabilities(self) -> set[str]:
        caps = {"probe", "plan_render", "run", "version_info", "nvenc", "nvdec"}
        try:
            import engine.compose  # noqa: F401
        except ImportError:
            return caps
        return caps | {"compose"}

    def require(self, tool: str) -> None:
        if tool not in self.capabilities():
            raise NotSupported(f"{self.name} does not support {tool}")

    def probe(self, path) -> dict:
        return engine_probe.probe_asset(path)

    def version_info(self) -> dict:
        try:
            return {
                "ffmpeg_version": engine_ffmpeg.get_ffmpeg_version(),
                **engine_ffmpeg.detect_nvenc_nvdec(),
            }
        except Exception:
            return {"ffmpeg_version": "ffmpeg", "nvenc": False, "nvdec": False}

    def plan_render(self, project: dict, preset) -> dict:
        # Late-bound helpers from engine.render (render imports this module,
        # so a top-level import would be circular). They resolve the output
        # path, duration and asset registry exactly as render() did before.
        render_module = _render_module()

        output_path = render_module._output_path(project, preset)
        try:
            duration = float(render_module._duration_seconds(project))
        except Exception:
            duration = 0.0
        # The preset codec is primary (as render() always used); the
        # [encoder] table is not consulted here so a preset's h264_nvenc
        # stays primary even when config.encoder() resolves to libx264.
        codec = str(preset.video_codec)
        base_plan: dict = {
            "command": [],
            "fallback_command": None,
            "output_path": str(output_path),
            "duration": duration,
            "nvdec": False,
            "video_codec": codec,
            "requested_video_codec": str(preset.video_codec),
            "measured": {},
        }
        try:
            render_assets = render_module._resolve_render_assets(project)
        except ValueError as error:
            return {**base_plan, "error": str(error), "render_assets": {}}
        base_plan["render_assets"] = render_assets
        try:
            raw_plan = render_module.compose.build_render_plan(project, preset, render_assets)
        except ValueError as error:
            return {**base_plan, "error": str(error)}
        primary = render_module._retarget(raw_plan, codec, output_path)
        fallback = (
            render_module._retarget(raw_plan, "libx264", output_path)
            if codec.endswith("_nvenc")
            else None
        )
        measured: dict = {}
        if primary:
            media = next(
                (str(Path(str(entry.get("path")))) for entry in render_assets.values()
                 if isinstance(entry, dict) and entry.get("path")),
                None,
            )
            if media:
                measured = render_module.compose.measure_loudness_pass(primary, media)
        if measured:
            primary = render_module.compose.substitute_loudnorm(primary, measured)
        nvdec = False
        # Late-bound through render_module so the config instance the
        # render job actually reads (fixture-bound in tests) is the one used.
        engine_cfg = render_module.config.get_config().get("engine", {}) or {}
        if not isinstance(engine_cfg, dict):
            engine_cfg = {}
        if bool(engine_cfg.get("nvdec", True)):
            try:
                if self.version_info().get("nvdec"):
                    nvdec = True
            except Exception:
                nvdec = False
        if nvdec:
            def _insert(argv):
                argv = list(argv)
                if "-y" in argv:
                    index = argv.index("-y") + 1
                    argv[index:index] = ["-hwaccel", "cuda"]
                return argv

            primary = _insert(primary)
            if fallback is not None:
                fallback = _insert(fallback)
        return {
            **base_plan,
            "command": primary,
            "fallback_command": fallback,
            "measured": measured,
            "nvdec": bool(nvdec and "-hwaccel" in primary),
        }

    def run(self, plan: dict, progress, cancel) -> dict:
        return _render_module().run_ffmpeg(plan["command"], progress, cancel)


def get_engine(cfg: dict) -> Engine:
    registry = {"ffmpeg": FfmpegEngine}
    engine_cfg = cfg.get("engine", {}) if isinstance(cfg, dict) else {}
    if not isinstance(engine_cfg, dict):
        engine_cfg = {}
    name = engine_cfg.get("name", "ffmpeg")
    if name not in registry:
        raise ValueError(f"Unknown engine {name!r}; valid names: ffmpeg")
    return registry[name]()
