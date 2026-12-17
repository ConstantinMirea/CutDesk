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

The MCP server runs on **port 8003** (`[server]` in `config.toml`; ports 8000-8002 are forbidden). By default it binds `localhost`; switch to LAN by setting `bind = "lan"` (and/or `lan = true`) in `config.toml` `[server]`.

### Bearer token

The server requires a bearer token. Supply it one of two ways (it is **never** read from `config.toml`, never printed, and never committed):

- environment variable `CUTDESK_MCP_TOKEN`, or
- the gitignored `config.local.toml` under `[auth]` → `token`.

```toml
# config.local.toml (gitignored) — provide a `token` key under [auth] holding your bearer token
[auth]
```

### Start the MCP server

From the repo root, with the token in the environment:

```powershell
# export the bearer token first (see "Bearer token" above), e.g. set CUTDESK_MCP_TOKEN in the environment
python -m uvicorn mcp.server:app --host 127.0.0.1 --port 8003
```

(Stop it with `Ctrl-C`. `GET http://127.0.0.1:8003/health` returns `{"status": "ok"}` when it is up.)

### Run the smoke test

```powershell
pwsh -NoProfile -File scripts/smoke.ps1
```

The smoke generates every asset at runtime (no downloads) under `D:\Dev\cutdesk-work\a1689-smoke\`, drives the MCP tools end-to-end, renders the reel, and writes the outputs there:

- `D:\Dev\cutdesk-work\a1689-smoke\output.mp4` — the 30 s 9:16 (1080x1920) H.264 + AAC reel,
- `D:\Dev\cutdesk-work\a1689-smoke\loudness-report.json` — integrated loudness (`-14 LUFS` +/- `1 LU`) and true peak (`<= -1 dBTP`).

It prints `PASS` and exits `0` only when every check passes; otherwise it prints the failing step name and exits `1`.

### Run the test suite

```powershell
Invoke-Pester -Path 'tests/smoke.Tests.ps1' -Output Detailed
```

## Revert / uninstall

Placeholder until Phase 8. This job (A1689, job 1h) ships only the smoke test and run docs; it commits nothing outside the three allowed files (`scripts/smoke.ps1`, `tests/smoke.Tests.ps1`, `README.md`) and adds no new dependencies, config switches, or generated artefacts to the repo.
