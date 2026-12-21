"""Engine abstraction for CutDesk rendering.

Defines the :class:`Engine` protocol, the ffmpeg-backed
:class:`FfmpegEngine` and the :func:`get_engine` factory. All sibling
modules (config, ffmpeg, probe, render, compose) are imported late,
inside the methods that use them, so tests that monkeypatch those
modules -- or that reload them under a fresh module instance -- always
see the instance currently bound in ``sys.modules``.
"""

from __future__ import annotations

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
    _render_module = None
    _config_module = None

    def _bind_render_module(self, module) -> None:
        if module is not None:
            self._render_module = module
        config_module = getattr(module, "config", None)
        if config_module is not None:
            self._config_module = config_module

    def _render(self):
        if self._render_module is not None:
            return self._render_module
        from engine import render as render_module
        return render_module

    def _config(self):
        if self._config_module is not None:
            return self._config_module
        from engine import config as config_module
        return config_module

    def probe(self, path) -> dict:
        from engine import probe

        return probe.probe_asset(path)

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
            from engine import ffmpeg as engine_ffmpeg

            return {
                "ffmpeg_version": engine_ffmpeg.get_ffmpeg_version(),
                **engine_ffmpeg.detect_nvenc_nvdec(),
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
        render_module = self._render()

        render_assets = context.get("render_assets") or context.get("assets") or {}
        output_path = Path(str(context["output_path"]))
        requested_codec = str(context.get("requested_codec") or preset.video_codec)
        fallback_codec = context.get("fallback_codec")
        render_module._require_registered_refs(project, render_assets)
        plan = render_module.compose.build_render_plan(project, preset, render_assets)
        primary = render_module._retarget(plan, requested_codec, output_path)
        fallback = (
            render_module._retarget(plan, fallback_codec, output_path)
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
            measured = render_module.compose.measure_loudness_pass(primary, media) if media else {}
        if measured:
            primary = render_module.compose.substitute_loudnorm(primary, measured)
        nvdec = self._nvdec_enabled()
        if nvdec:
            primary = self._insert_hwaccel(primary)
            if fallback is not None:
                fallback = self._insert_hwaccel(fallback)
        duration = float(context.get("duration", render_module._duration_seconds(project)))
        return {
            "command": primary,
            "fallback_command": fallback,
            "output_path": str(output_path),
            "duration": duration,
            "nvdec": nvdec,
            "measured": measured,
        }

    def run(self, plan: dict, progress, cancel) -> dict:
        return self._render().run_ffmpeg(plan["command"], progress, cancel)


def get_engine(config: dict) -> Engine:
    name = (config or {}).get("engine", {}).get("name", "ffmpeg")
    registry: dict[str, Any] = {"ffmpeg": FfmpegEngine}
    if name not in registry:
        raise ValueError(f"Unknown engine {name!r}; valid names: ffmpeg")
    return registry[name]()
