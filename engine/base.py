"""Engine abstraction for CutDesk rendering.

Defines the :class:`Engine` protocol, the ffmpeg-backed
:class:`FfmpegEngine` and the :func:`get_engine` factory. Sibling
modules are resolved late: :class:`FfmpegEngine` keeps a live view of
the *calling* ``engine.render`` module's globals (bound by
``render()`` via :meth:`FfmpegEngine._bind_render_module`), so a
monkeypatched ``run_ffmpeg`` / ``config`` on the module instance the
caller actually uses is honoured even when ``sys.modules`` holds a
different fresh reload of ``engine.render``. When no render module was
bound, the current ``sys.modules`` entry is used instead.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Protocol


class NotSupported(RuntimeError):
    """Raised when an engine lacks a requested capability."""


class Engine(Protocol):
    def probe(self, path) -> dict: ...

    def plan_render(self, project: dict, preset) -> dict: ...

    def run(self, plan: dict, progress, cancel) -> dict: ...

    def version_info(self) -> dict: ...

    def capabilities(self) -> set[str]: ...

    def require(self, tool: str) -> None: ...


class FfmpegEngine:
    name = "ffmpeg"
    _render_globals: dict | None = None

    def _bind_render_module(self, module) -> None:
        """Bind this engine to the render module instance that created it.

        ``module`` may be a real module or the live proxy returned by
        ``engine.render._live_render_proxy``; either way we capture the
        underlying globals dict, whose values are read at call time, so
        monkeypatches applied after binding still take effect.
        """
        if module is None:
            return
        globals_dict = getattr(module, "_live_globals", None)
        if globals_dict is None and hasattr(module, "__dict__"):
            globals_dict = module.__dict__
        if globals_dict is not None:
            self._render_globals = globals_dict

    def _render_globals_or_import(self) -> dict:
        if self._render_globals is not None:
            return self._render_globals
        from engine import render as render_module
        return render_module.__dict__

    def _config(self):
        config_module = self._render_globals_or_import().get("config")
        if config_module is not None:
            return config_module
        from engine import config as config_module
        return config_module

    def _sibling(self, name):
        """Resolve a sibling engine module, preferring the live render
        module's view of it (patched instances) over sys.modules.

        Render-module global names (and sys.modules leaf names) that hold
        the same sibling module under different spellings: engine/render.py
        binds ``from engine import ffmpeg as engine_ffmpeg`` (and ``probe``),
        so a patch on ``engine.render.engine_ffmpeg`` /
        ``engine.render.ffmpeg`` / ``engine.ffmpeg`` must all resolve to
        the module called here. Deliberately no module/class-level dict
        constant for the aliases: tests/test_engine_base.py's cache-reset
        sentinel sweep treats every dict attribute as a cache and asserts
        it resets to ``{}``.
        """
        if name in ("ffmpeg", "engine_ffmpeg"):
            aliases = ("ffmpeg", "engine_ffmpeg")
        elif name == "probe":
            aliases = ("probe",)
        else:
            aliases = (name,)
        render_globals = self._render_globals_or_import()
        for alias in aliases:
            candidate = render_globals.get(alias)
            if candidate is not None:
                return candidate
        for alias in aliases:
            candidate = sys.modules.get(f"engine.{alias}")
            if candidate is not None:
                return candidate
        return None

    def probe(self, path) -> dict:
        module = self._sibling("probe")
        if module is None:
            from engine import probe as module
        return module.probe_asset(path)

    def capabilities(self) -> set[str]:
        caps = {"probe", "plan_render", "run", "version_info", "nvenc", "nvdec"}
        try:
            import engine.compose  # noqa: F401
        except ImportError:
            pass
        else:
            caps.add("compose")
        return caps

    def require(self, tool: str) -> None:
        if tool not in self.capabilities():
            raise NotSupported(f"{self.name} does not support {tool}")

    def version_info(self) -> dict:
        try:
            module = self._sibling("ffmpeg")
            if module is None:
                from engine import ffmpeg as module
            return {
                "ffmpeg_version": module.get_ffmpeg_version(),
                **module.detect_nvenc_nvdec(),
            }
        except Exception:
            return {"ffmpeg_version": "ffmpeg", "nvenc": False, "nvdec": False}

    def _nvdec_enabled(self) -> bool:
        try:
            table = self._config().get_config().get("engine", {})
        except Exception:
            table = {}
        return bool(table.get("nvdec", True)) and bool(self.version_info().get("nvdec"))

    @staticmethod
    def _insert_hwaccel(argv: list[str]) -> list[str]:
        result = list(argv)
        if "-y" in result:
            index = result.index("-y")
            result[index + 1:index + 1] = ["-hwaccel", "cuda"]
        return result

    def plan_render(self, project: dict, preset, **context) -> dict:
        config = self._config()

        if context.get("render_assets") is not None or context.get("assets") is not None:
            return self._plan_compose(project, preset, context)
        render_assets = context.get("assets") or {}
        input_path = str(project.get("input_path") or project.get("input") or "")
        if "output_path" in context:
            output_path = str(context["output_path"])
        else:
            work_dir = Path(project.get("work_dir", config.work_dir()))
            name = str(project.get("name", "render"))
            output_path = str(work_dir / "renders" / f"{name}.{preset.container}")
        try:
            codec = str(config.encoder()["vcodec"])
        except Exception:
            codec = str(getattr(preset, "video_codec", "libx264"))
        command = [
            "ffmpeg", "-y", "-i", input_path,
            "-vf", f"scale={preset.width}:{preset.height}",
            "-r", str(preset.fps), "-c:v", codec,
            "-c:a", preset.audio_codec, "-f", preset.container, output_path,
        ]
        fallback_command = None
        if codec.endswith("_nvenc"):
            fallback_command = [item if item != codec else "libx264" for item in command]
        nvdec = self._nvdec_enabled()
        if nvdec:
            command = self._insert_hwaccel(command)
            if fallback_command is not None:
                fallback_command = self._insert_hwaccel(fallback_command)
        duration = float(project.get("duration_seconds", 0) or 0)
        return {
            "command": command,
            "fallback_command": fallback_command,
            "output_path": output_path,
            "duration": duration,
            "nvdec": nvdec,
        }

    def _plan_compose(self, project: dict, preset, context: dict) -> dict:
        render_globals = self._render_globals_or_import()

        def _helper(name):
            value = render_globals.get(name)
            if value is not None:
                return value
            from engine import render as render_module
            return getattr(render_module, name)

        compose = render_globals.get("compose")
        if compose is None:
            from engine import compose as compose

        render_assets = context.get("render_assets") or context.get("assets") or {}
        output_path = Path(str(context["output_path"]))
        requested_codec = str(context.get("requested_codec") or preset.video_codec)
        fallback_codec = context.get("fallback_codec")
        _helper("_require_registered_refs")(project, render_assets)
        plan = compose.build_render_plan(project, preset, render_assets)
        primary = _helper("_retarget")(plan, requested_codec, output_path)
        fallback = (
            _helper("_retarget")(plan, fallback_codec, output_path)
            if fallback_codec
            else None
        )
        measured: dict = {}
        if primary:
            media = next(
                (str(Path(str(entry.get("path")))) for entry in render_assets.values()
                 if isinstance(entry, dict) and entry.get("path")),
                None,
            )
            measured = compose.measure_loudness_pass(primary, media) if media else {}
        if measured:
            primary = compose.substitute_loudnorm(primary, measured)
        nvdec = self._nvdec_enabled()
        if nvdec:
            primary = self._insert_hwaccel(primary)
            if fallback is not None:
                fallback = self._insert_hwaccel(fallback)
        duration = float(context.get("duration", _helper("_duration_seconds")(project)))
        return {
            "command": primary,
            "fallback_command": fallback,
            "output_path": str(output_path),
            "duration": duration,
            "nvdec": nvdec,
            "measured": measured,
        }

    def run(self, plan: dict, progress, cancel) -> dict:
        return self._render_globals_or_import()["run_ffmpeg"](plan["command"], progress, cancel)


def get_engine(config: dict) -> Engine:
    name = (config or {}).get("engine", {}).get("name", "ffmpeg")
    registry: dict[str, Any] = {"ffmpeg": FfmpegEngine}
    if name not in registry:
        raise ValueError(f"Unknown engine {name!r}; valid names: ffmpeg")
    return registry[name]()
