"""A1757: the audio tool domain for the CutDesk MCP server (voice chain).

The voice-chain handler is modelled on cutdesk_mcp.tools_media: the shared
helpers (_require, _dry, _dry_run_result, _schema) come from
cutdesk_mcp.tools_core and the handler lazily imports the CutDesk core module
inside its body (audio.voice), so nothing below the MCP layer - and no ffmpeg,
mcp-video, GPU or network code - is imported at module import time. The
handler returns ``{"result": <structured object>, "note": <short sentence>}``;
on failure the error message names what to fix.

The aggregator wiring (cutdesk_mcp/tools.py) is a later job: tests/
test_mcp_server.py pins the TOOLS and WRITE_TOOLS name lists, so this module
only exposes register(registry).
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _voice_chain(args: Job) -> Job:
    """Build the voice chain filter for a project's voice track."""
    project_id = str(_require(args, "project_id", "voice_chain"))
    track = str(args.get("track", "voice"))
    preset = str(args.get("preset", "podcast"))
    arnndn_model = args.get("arnndn_model")

    if _dry(args):
        return _dry_run_result("voice_chain", {"project_id": project_id, "track": track,
                                               "preset": preset},
                               "voice chain '{}' would be applied to the '{}' track".format(preset, track))

    # Lazily import the core module inside the handler so this MCP module never
    # imports ffmpeg or the audio stack at import time. An unknown preset gives
    # the fix-it error from audio.voice ("unknown voice preset '<preset>'; use
    # podcast, reel or light").
    from audio import voice as voice_module

    built = voice_module.voice_chain(track, preset, arnndn_model=arnndn_model)
    return {"result": {"project_id": project_id, "track": built["track"],
                       "preset": built["preset"], "chain": built["chain"],
                       "filter": built["filter"],
                       "render_settings": built["render_settings"],
                       "warnings": built["warnings"]},
            "note": built["note"]}


def register(registry) -> None:
    """Register the voice_chain tool on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("voice_chain",
                 "Build the voice chain filter (highpass, denoise, presence EQ, compression, optional de-ess) for a project.",
                 _schema({"project_id": {"type": "string"},
                         "track": {"type": "string", "default": "voice"},
                         "preset": {"type": "string", "default": "podcast"},
                         "arnndn_model": {"type": "string"}},
                        ["project_id"]), _voice_chain, write=True)
