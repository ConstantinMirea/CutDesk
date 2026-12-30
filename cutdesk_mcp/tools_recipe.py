"""C552: build a template reel from a MediaBot clips_only manifest."""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _build_recipe_from_manifest(args: Job) -> Job:
    manifest_path = str(_require(args, "manifest_path", "build_recipe_from_manifest"))
    template = args.get("template")
    music_path = args.get("music_path")
    project_name = args.get("project_name")
    render = bool(args.get("render", False))
    if _dry(args):
        return _dry_run_result(
            "build_recipe_from_manifest",
            {"manifest_path": manifest_path, "template": template, "music_path": music_path,
             "project_name": project_name, "render": render},
            "recipe would be built from manifest '{}'".format(manifest_path),
        )
    from engine.recipe_manifest import build_from_manifest

    result = build_from_manifest(
        manifest_path,
        template=str(template) if template else None,
        music_path=str(music_path) if music_path else None,
        project_name=str(project_name) if project_name else None,
        body_clips=args.get("body_clips"),
        slots=args.get("slots") if isinstance(args.get("slots"), dict) else None,
    )
    if render:
        from engine import render as engine_render
        from presets import platforms
        from project import store

        project = store.open_project(result["project_id"])
        job_id = engine_render.render(project, platforms.get_preset("reels"))
        result = dict(result)
        result["job_id"] = str(job_id)
    return {
        "result": result,
        "note": "Built recipe '{}' from '{}' ({} shot(s), {} caption(s), outro={}).".format(
            result.get("template"), manifest_path, len(result.get("shots") or []),
            len(result.get("captions") or []), result.get("outro")),
    }


def register(registry) -> None:
    """Register the recipe tools on *registry*."""
    registry.add(
        "build_recipe_from_manifest",
        "Build a 9:16 template reel from a MediaBot clips_only manifest (schema mediabot.recipe.clips_only.v1, output_mode clips_only). Manifest fields: schema, output_mode, assets (path/kind), shots (frame index into assets with t0/t1), captions (t/l1/l2) and optional music (music path, music asset entry, or assets entry of kind music/audio). The three manifest clips are mapped in source order to slots.body_clips automatically -- no manual body_clips is needed. Template tips-series-9x16 receives the ordered clips as slots.body_clips and accepts music by explicit music_path or the manifest music asset; music is optional and is not required when neither supplies it.",
        _schema(
            {
                "manifest_path": {"type": "string", "description": "Path to a mediabot.recipe.clips_only.v1 manifest.json (output_mode clips_only, with schema, assets, shots, captions and optional music)."},
                "template": {"type": "string", "description": "Template name; defaults to '<recipe>-9x16' from the manifest (e.g. tips-series-9x16 receives the ordered manifest clips as slots.body_clips)."},
                "music_path": {"type": "string", "description": "Optional explicit music file; takes precedence over the manifest music asset. Music is not required when absent."},
                "body_clips": {"type": "array", "description": "Optional explicit slots.body_clips; when omitted, the manifest shots are mapped in order."},
                "slots": {"type": "object", "description": "Optional extra template slots; caller-supplied body_clips/music win over generated values."},
                "project_name": {"type": "string", "description": "Project name; defaults to the manifest name."},
                "render": {"type": "boolean", "default": False, "description": "Queue a render job after building the project, using the reels preset."},
            },
            ["manifest_path"],
        ),
        _build_recipe_from_manifest,
        write=True,
    )
