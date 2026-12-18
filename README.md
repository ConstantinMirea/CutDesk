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

- 2026-12-16: `faster-whisper` 1.2.1 installed into the repo `.venv` for captions/transcription (job 1f). Constantin-approved tool install.
- 2026-12-16: `fastapi` and `httpx2` installed into the repo `.venv` for the MCP server tests (job 1g). Constantin-approved tool install. These are being declared in `pyproject.toml` via a follow-up board job so clean checkouts and gate-3 reviews install them automatically.

## Run

The MCP server is bearer-token protected. The token is supplied one of two ways (never from `config.toml`, never printed, never committed):

- the environment variable `CUTDESK_MCP_TOKEN`, or
- the `[auth] token` value in the gitignored `config.local.toml`.

Start the MCP server on port 8003 (per `config.toml` `[server]`; localhost bind by default, `lan = true` switches the bind to the LAN). First make sure the token source above is set (the `CUTDESK_MCP_TOKEN` env var or the `config.local.toml` `[auth]` token), then:

```powershell
python mcp/server.py   # listens on http://127.0.0.1:8003
```

Run the Phase 1 smoke (generates all assets offline, drives the MCP tools end to end, and asserts the rendered output):

```powershell
pwsh -NoProfile -File scripts/smoke.ps1
```

Run the smoke as a Pester test (gate-3 command):

```powershell
Invoke-Pester -Path 'tests/smoke.Tests.ps1' -Output Detailed
```

Outputs land in `<work_dir>\a1689-smoke\`: `output.mp4` (1080x1920, H.264 + AAC, 29-31 s), `ffprobe-report.json` and `loudness-report.json` (integrated -14 LUFS +/- 1 LU, true peak <= -1 dBTP).

The work dir `<work_dir>` is resolved in this order: the `CUTDESK_WORK_DIR` environment variable (when set and non-empty), then `[paths] work_dir` in the gitignored `config.local.toml`, then `[paths] work_dir` in `config.toml`. If none of those three sources supplies a value, the smoke fails with a message naming them. Real paths live only in the gitignored `config.local.toml` - the repo itself carries no machine-specific work dir.

> Status note: the current smoke (v1, A1689) proves the MCP chain and the NVENC render only. Branding, captions and product loudness are verified by smoke v2 (P1-14); its loudness check re-normalises the output (loudnorm to -14 LUFS / -1 dBTP, then ebur128 verification) rather than asserting on the server's own loudness handler.

## Revert / uninstall

Stub until Phase 8: the uninstall path (removing the server, the work dir `<work_dir>` and the generated assets) is documented when Phase 8 lands. This job (A1689) commits nothing outside the five allowed files: `scripts/smoke.ps1`, `tests/smoke.Tests.ps1`, `README.md`, `engine/render.py`, `tests/test_render.py`.
