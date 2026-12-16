# CutDesk

A local, agentic video editor driven over MCP. AI agents edit videos through a timeline-as-JSON core (every edit is a versioned, diffable, re-renderable project file); renders run as async jobs with IDs, progress and cancel; humans approve via a small web UI.

- Engine: ffmpeg with NVENC/NVDEC, behind a swappable abstraction.
- Captions: local faster-whisper (word-level timestamps), burned-in and SRT/VTT.
- Output presets: 9:16 (Shorts/Reels/TikTok), 16:9, 4:5, and more.
- Licence: Apache-2.0 (see LICENSE). Borrowed tools are attributed in THIRD-PARTY.md.

## Status

Under active development. Phase 1 (a thin end-to-end slice plus a smoke test that builds a 30 s 9:16 reel with captions, logo, music ducking and -14 LUFS loudness) is in progress.

## Installs

Needed tools are installed and recorded here as they are added (Phase 1 adds the ffmpeg/NVENC build, faster-whisper and the Python packages; each install is listed here when it lands).

- 2026-12-16 (MATISSE): `faster-whisper` 1.2.1 installed into the repo `.venv` for captions/transcription (job 1f). Constantin-approved tool install.
- 2026-12-16 (MATISSE): `fastapi` and `httpx2` installed into the repo `.venv` for the MCP server tests (job 1g). Constantin-approved tool install. These are being declared in `pyproject.toml` via a follow-up board job so clean checkouts and gate-3 reviews install them automatically.

## Run

Phase 1 documents start/stop, the port and the bind options (localhost by default, with a LAN switch) here.
