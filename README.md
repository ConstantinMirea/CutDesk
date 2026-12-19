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

## Configuration

All runtime settings live in the TOML files at the repo root. `config.toml` is tracked and carries no secrets and no machine-specific paths; machine-specific or secret values go into the gitignored `config.local.toml`, which overrides the tracked file.

| Section | Key | Default (`config.toml`) | Meaning |
| --- | --- | --- | --- |
| `[server]` | `port` | `8003` | TCP port the MCP server listens on; 8000-8002 are refused by the installer. |
| `[server]` | `bind` | `localhost` | `localhost` binds 127.0.0.1; `lan` binds 0.0.0.0 and switches to the LAN-only tool surface. |
| `[server]` | `lan` | `false` | `true` exposes the server to the local network; keep it `false` unless a LAN client needs it. |
| `[paths]` | `work_dir` | unset (see Run) | Root for project state, rendered output and generated assets. Set it in the gitignored `config.local.toml` or via `CUTDESK_WORK_DIR`; no machine-specific path is tracked. |
| `[whisper]` | `model` | `base` | faster-whisper model used by the caption tools. |
| `[whisper]` | `size` | `base` | faster-whisper download size for the caption/transcription tool. |
| `[encoder]` | `vcodec` | `h264_nvenc` | ffmpeg video encoder; switch behind the engine abstraction for a CPU build. |
| `[encoder]` | `crf` | `23` | quality constant handed to the encoder. |
| `[encoder]` | `preset` | `p5` | encoder speed/quality preset; lower numbers are faster, higher numbers are smaller and slower. |
| `[auth]` | `token` | not present | Bearer token, only ever in the gitignored `config.local.toml`; the tracked `config.toml` has no `[auth]` section and never carries a token. |

## Install, upgrade and uninstall

Install - the Python environment is the repo `.venv`, created from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test]"
```

Runtime and test dependencies are declared in `pyproject.toml` (`[project] dependencies` and `[project.optional-dependencies] test`), so a clean checkout installs them from the manifest rather than by hand; nothing is installed into a global environment.

Upgrade - pull the new commit, then refresh the editable install so the declarations in `pyproject.toml` are re-read:

```powershell
git pull
.venv\Scripts\python.exe -m pip install -e ".[test]"
```

The MCP server runs as a Windows Scheduled Task named `CutDesk`, installed, started, stopped, queried and removed through one script:

```powershell
pwsh -NoProfile -File scripts/install-service.ps1 -Action install
pwsh -NoProfile -File scripts/install-service.ps1 -Action status
pwsh -NoProfile -File scripts/install-service.ps1 -Action start
pwsh -NoProfile -File scripts/install-service.ps1 -Action stop
pwsh -NoProfile -File scripts/install-service.ps1 -Action uninstall
```

`scripts/install-service.ps1` refuses ports 8000-8002, refuses to run the task as LocalSystem, and reads the port, work dir and the "is a token configured" boolean only through the repo config module - the bearer token itself is never printed, logged or embedded. `-Action uninstall` removes the service (the scheduled task) and leaves the `<work_dir>` outputs on disk; deleting `<work_dir>` is a separate, deliberate step, since that is the only copy of the rendered projects.

## Revert

Reverting is two steps: roll back the code, then roll back the state.

1. Code: check out the previous commit (or `git revert` the commit to undo) and refresh the editable install with `.venv\Scripts\python.exe -m pip install -e ".[test]"`. If the MCP server runs as a service, uninstall it with `scripts/install-service.ps1 -Action uninstall` before the rollback and reinstall it after.
2. State: the `<work_dir>` tree holds project state, timelines, queue entries and rendered output. Restore it from the backup taken before the change, or delete the affected project folder under `<work_dir>` and re-render; nothing outside `<work_dir>` and the repo working tree is touched.
3. Re-run the smoke (`pwsh -NoProfile -File scripts/smoke.ps1`) and confirm the output paths and reports named under Run before declaring the revert complete.

## Tunnel

A generic reverse tunnel in front of the local port 8003 is all that is needed to reach the server from another network; no CutDesk-specific listener is involved. Forward the local port through an SSH reverse tunnel (`ssh -R <remote-port>:localhost:8003 <tunnel-host>`) or any other tunneling tool of your choice, keeping `[server] port` at 8003 so the tunnel and the server agree.

- The bearer token stays secret: send it as `Authorization: Bearer <token>` from the client, take it from `CUTDESK_MCP_TOKEN` or the gitignored `config.local.toml`, and never put it in the tunnel URL, the tunnel command line, logs or a tracked file.
- The tool endpoint `POST /tools/{name}` is LAN-only: keep `[server] bind = "localhost"` and `[server] lan = false` and expose it only to the tunnel host, so it is never reachable from the open network. `[server] lan = true` binds 0.0.0.0 and must be paired with a token and a firewall rule, not left open.

## Security model

- Authentication is a single bearer token on every `POST /tools/{name}` request; a missing or wrong token is rejected with 401 before the tool runs.
- The token comes from the environment variable `CUTDESK_MCP_TOKEN` or from `[auth] token` in the gitignored `config.local.toml`; there is no default token, and the server refuses to start when neither source supplies one.
- The token is never written to `config.toml` or any other tracked file, never logged and never embedded in a script, a tunnel command or a committed config sample.
- The server binds to localhost by default (`[server] bind = "localhost"`); `[server] lan = true` (or `bind = "lan"`) switches it to the LAN, which is an explicit opt-in that should be paired with the bearer token and a firewall rule.
- Write tools expose a `dry_run` flag so a caller can validate arguments and see the structured result without mutating any state.

## MCP tool reference

The agent-facing surface - every tool name, its description, its JSON input schema and whether it is a write tool, an async job tool or GPU-bound - is generated from the live tool registry into [mcp/REFERENCE.md](mcp/REFERENCE.md). That file is generated output: regenerate it with `python scripts/gen_mcp_reference.py` (check it with `python scripts/gen_mcp_reference.py --check`) instead of editing it by hand.

