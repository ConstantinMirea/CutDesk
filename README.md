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

### Bearer token

The MCP server requires a bearer token. Supply it via either of these sources (the token is **never** read from `config.toml` and **never** committed):

- **Environment variable**: `CUTDESK_MCP_TOKEN=***
- **Gitignored file**: create `config.local.toml` in the repo root with an `[auth]` table whose `token` key holds your secret, e.g. a line reading `token` followed by your value. `config.local.toml` is in `.gitignore` and must never be committed.

### Start the MCP server

```powershell
# Activate the virtual environment (or use the repo venv Python directly)
.venv\Scripts\Activate.ps1

# Start the server (port 8003, bind localhost by default)
python mcp/server.py
```

The server reads `[server]` from `config.toml`:
- `port = 8003` (ports 8000-8002 are **forbidden**)
- `bind = "localhost"` → listens on `127.0.0.1:8003`
- Set `bind = "lan"` in `config.toml` to listen on `0.0.0.0:8003` (for LAN access)

Verify health:
```powershell
curl http://127.0.0.1:8003/health
# → {"status":"ok"}
```

### Run the smoke test

The smoke test is self-contained on assets: it generates all test assets at runtime (no downloads, no network) and drives the full MCP tool chain, writing outputs to `D:\Dev\cutdesk-work\a1689-smoke\`.

It connects to the MCP server already listening on `http://127.0.0.1:8003` using the bearer token from `CUTDESK_MCP_TOKEN***` or `config.local.toml` — it never generates a token itself and never starts a server without one, so with no token set and the server stopped it fails the `config-auth` step and exits 1. Start the server first (see above).

```powershell
# From the repo root
pwsh -NoProfile -File scripts/smoke.ps1
```

Expected: prints `PASS` and exits 0. On failure it prints the failing step name and exits 1.

### Run the Pester gate (CI / gate-3)

```powershell
Invoke-Pester -Path 'tests/smoke.Tests.ps1' -Output Detailed
```

The Pester test runs `scripts/smoke.ps1` as a child process and asserts on the exit code, output file, ffprobe report, and loudness report.

### Where outputs land

All artifacts are written under `D:\Dev\cutdesk-work\a1689-smoke\`:

| File | Description |
|------|-------------|
| `output.mp4` | Final 1080×1920 H.264/AAC 30 s reel |
| `ffprobe-report.json` | ffprobe summary: width, height, codec, duration |
| `loudness-report.json` | EBU R128 integrated loudness and true peak |

## Revert / uninstall

Placeholder — full uninstall instructions land in Phase 8.

This job (1h) commits only the three allowed files (`scripts/smoke.ps1`, `tests/smoke.Tests.ps1`, `README.md`) and creates no new dependencies, config switches, or folders. To revert: remove these three files from the working tree. The smoke outputs under `D:\Dev\cutdesk-work\a1689-smoke\` are scratch and safe to delete.
