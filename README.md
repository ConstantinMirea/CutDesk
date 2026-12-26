# CutDesk

Built by Mirea Software Labs Ltd.

A local, agentic video editor driven over MCP. AI agents edit videos through a timeline-as-JSON core (every edit is a versioned, diffable, re-renderable project file); renders run as async jobs with IDs, progress and cancel; human approval uses the web page at `/ui`.

- Engine: ffmpeg, behind a swappable abstraction. `resolve_encoder` in `engine/compose.py` auto-detects the GPU vendor: AMD uses `h264_amf`, Nvidia uses `h264_nvenc`, and otherwise encoding falls back to the CPU `libx264` encoder.
- Captions: local faster-whisper (word-level timestamps), burned-in and SRT/VTT.
- Translation: `translate_captions` sends captions to the provider as one numbered list per request (at most 40 captions), reads `[translate] timeout_seconds` from config with default 120, retries a failed batch at most 3 times, and when the provider is unavailable the answer says the captions are not translated yet and a retry was queued.
- Output presets: 9:16 presets are shorts, reels, tiktok, shorts-silent and preview. 16:9 presets are youtube-1080, youtube-4k and x. The 4:5 preset is instagram-4x5.
- Licence: MIT (see LICENSE). Borrowed tools are attributed in THIRD-PARTY.md.

## Status

Under active development. The current state is beyond Phase 1. Presets cover 9:16, 16:9 and 4:5. Encoding auto-detects AMD `h264_amf` or Nvidia `h264_nvenc`, with a `libx264` CPU fallback. Approvals are handled on the web page at `/ui`. Audio export, caption translation, transitions and stem separation are available. The smoke (v2) verifies the real product over the JSON-RPC `/mcp` transport.

## Installs

Needed tools are installed and recorded here as they are added (Phase 1 adds the ffmpeg/NVENC build, faster-whisper and the Python packages; each install is listed here when it lands).

- 2026-12-16: `faster-whisper` 1.2.1 installed into the repo `.venv` for captions/transcription (job 1f). Constantin-approved tool install.
- 2026-12-16: `fastapi` and `httpx` installed into the repo `.venv` for the MCP server tests (job 1g). Constantin-approved tool install. These are being declared in `pyproject.toml` via a follow-up board job so clean checkouts and gate-3 reviews install them automatically.

## Run

The MCP server is bearer-token protected. The token is supplied one of two ways (never from `config.toml`, never printed, never committed):

- the environment variable `CUTDESK_MCP_TOKEN`, or
- the `[auth] token` value in the gitignored `config.local.toml`.

Start the MCP server on port 8003 (per `config.toml` `[server]`; localhost bind by default, `lan = true` switches the bind to the LAN). First make sure the token source above is set (the `CUTDESK_MCP_TOKEN` env var or the `config.local.toml` `[auth]` token), then:

```powershell
python cutdesk_mcp/server.py   # listens on http://127.0.0.1:8003
```

The MCP surface is JSON-RPC 2.0 over `POST /mcp` (protocol version 2025-06-18): an `initialize` request negotiates the session (the server answers with an `Mcp-Session-Id` header), `notifications/initialized` completes the handshake, and `tools/list` / `tools/call` reach the tool registry. The legacy `POST /tools/{name}` route still works with the same bearer token for compatibility. Stop a foreground server with Ctrl+C, or use the scheduled-task `stop` action above.

Run the Phase 1 smoke (generates all assets offline, drives the MCP tools end to end, and asserts the rendered output):

```powershell
pwsh -NoProfile -File scripts/smoke.ps1
```

Run the smoke as a Pester test (gate-3 command):

```powershell
Invoke-Pester -Path 'tests/smoke.Tests.ps1' -Output Detailed
```

Outputs land in `<work_dir>\a1748-smoke\`: `output.mp4` (1080x1920, H.264 + AAC, 29-31 s), `output.mp4.render.json` (the render manifest sidecar the product writes: ffmpeg version plus a sha256 for every input asset), `ffprobe-report.json` and `loudness-report.json` (the product's own loudness measured directly on the rendered output with ffmpeg ebur128 - integrated -14 LUFS +/- 1 LU, true peak <= -1 dBTP, no re-normalising). The smoke also renders a no-logo, no-caption baseline project and compares frames against it, so the branding, caption and ducking paths are asserted on real product output. Nothing is staged in the repo root; every generated asset lives under the resolved work dir.

The work dir `<work_dir>` is resolved in this order: the `CUTDESK_WORK_DIR` environment variable (when set and non-empty), then `[paths] work_dir` in the gitignored `config.local.toml`, then `[paths] work_dir` in `config.toml`. If none of those three sources supplies a value, the smoke fails with a message naming them. Real paths live only in the gitignored `config.local.toml` - the repo itself carries no machine-specific work dir.

> Status note: the current smoke (v2, A1748) drives the real product over the JSON-RPC `/mcp` transport and asserts on real product output: the branding (logo) and caption burn-ins are proven by frame-region diffs against a no-logo/no-caption baseline render, music ducking by the duck stage's filter graph, and loudness by measuring the rendered file directly with ffmpeg ebur128 - the smoke never re-normalises the output.

## Approvals

The approvals web page is at `/ui`. It uses token login. It lists approvals. It shows one approval. It approves an approval. It rejects an approval.

## Audio export

`export_audio` exports audio from a project. Use it for audio-only output. Formats are wav, mp3 (320k), m4a and flac; video-only stages are dropped from the render graph, and rendered audio is stereo spanning the full finished timeline duration. See [docs/CAPABILITIES.md](docs/CAPABILITIES.md) for the full capability list and [docs/CHANGELOG.md](docs/CHANGELOG.md) for recent fixes.

## Caption translation

`translate_captions` translates captions. It sends captions as one numbered list per request. It reads `[translate] timeout_seconds` from config, with default 120. It retries a failed batch at most 3 times.

## Transitions

`add_transition` adds a transition between clips. Types are cut, crossfade, dip, whip and custom. `set_fade` sets fade in and fade out for a clip.

## Captions

`transcribe_caption` transcribes audio with local faster-whisper. Captions are burned in. Captions can also be exported as SRT or VTT.

## [stems]

`separate_stems` in `audio/stems.py` separates vocals and music. It needs demucs installed. It needs a model and backend configured. It fails closed with `DemucsNotConfigured` when demucs is not configured. It uses the GPU lease.


## GPU lock

When `config.local.toml` has no `[gpu]` table, GPU-encoder renders share a per-user local lock — `cutdesk-gpu.lock` in `LOCALAPPDATA\CutDesk\locks` on Windows, or `$XDG_CACHE_HOME/CutDesk/locks` (else `~/.cache/CutDesk/locks`) elsewhere — so one GPU render runs at a time across all CutDesk processes on the computer, and renders waiting on it show `waiting_gpu` naming the holder and can be cancelled while waiting. CPU renders (e.g. `libx264`) skip the lock entirely. A `[gpu]` table in `config.local.toml` keeps the existing JobsBoard lock behaviour.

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
| `[stems]` | `model` | `htdemucs` | Stem-separation model used by the `separate_stems` tool. |
| `[stems]` | `device` | `cpu` | Device the stem-separation model runs on, e.g. `cpu` or `cuda`. |
| `[auth]` | `token` | not present | Bearer token, only ever in the gitignored `config.local.toml`; the tracked `config.toml` has no `[auth]` section and never carries a token. |
| `[gpu]` | `lock_required` | `true` | Whether GPU-bound jobs must acquire the GPU lock before running. |
| `[gpu]` | `wait` | `true` | Whether a GPU-bound job waits (status `waiting_gpu`) or fails fast when the lock is unavailable. |
| `[gpu]` | `timeout_seconds` | `3600` | How long a job waits for the GPU lock before giving up. |
| `[gpu]` | `lock_dir` | unset | Where the file-lock backend keeps its lock; set in the gitignored `config.local.toml` together with `host`, `coder`, `endpoint` and `port` when the board lock is used. |
| `[resources]` | `lut_dirs` | `[]` | Folders holding `.cube` LUT files for the colour tools; set real folders in the gitignored `config.local.toml` under the same `[resources] lut_dirs` key. |
| `[translate]` | `model` | not present | Ollama model name to use, e.g. `qwen4:latest`. Required when the `ollama` provider is used; a missing or empty value raises `ValueError("not configured: translate.model")`. |
| `[translate]` | `url` | not present | Ollama base URL, e.g. `http://localhost:11434`. The request URL is this base plus `/api/generate` (or the value itself when it already ends in `/api/generate`). |

Still needs setup:

- Token: set `CUTDESK_MCP_TOKEN` or `[auth] token` in `config.local.toml`.
- Work dir: set `work_dir` via `config.local.toml` or `CUTDESK_WORK_DIR`.
- Translation: set `[translate] model` and `[translate] url` for translation.
- Stems: install demucs for stem separation.
- LUTs: set `[resources] lut_dirs` for LUT folders.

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
- The tool surface (`POST /mcp` JSON-RPC, and the legacy `POST /tools/{name}` route) is LAN-only: keep `[server] bind = "localhost"` and `[server] lan = false` and expose it only to the tunnel host, so it is never reachable from the open network. `[server] lan = true` binds 0.0.0.0 and must be paired with a token and a firewall rule, not left open.

## Security model

- Authentication is a single bearer token on every MCP request (`POST /mcp` JSON-RPC calls and the legacy `POST /tools/{name}` route); a missing or wrong token is rejected with 401 before the tool runs.
- The token comes from the environment variable `CUTDESK_MCP_TOKEN` or from `[auth] token` in the gitignored `config.local.toml`; there is no default token, and the server refuses to start when neither source supplies one.
- The token is never written to `config.toml` or any other tracked file, never logged and never embedded in a script, a tunnel command or a committed config sample.
- The server binds to localhost by default (`[server] bind = "localhost"`); `[server] lan = true` (or `bind = "lan"`) switches it to the LAN, which is an explicit opt-in that should be paired with the bearer token and a firewall rule.
- Write tools expose a `dry_run` flag so a caller can validate arguments and see the structured result without mutating any state.

## MCP tool reference

The agent-facing surface - every tool name, its description, its JSON input schema and whether it is a write tool, an async job tool or GPU-bound - is generated from the live tool registry into [cutdesk_mcp/REFERENCE.md](cutdesk_mcp/REFERENCE.md). That file is generated output: regenerate it with `python scripts/gen_mcp_reference.py` (check it with `python scripts/gen_mcp_reference.py --check`) instead of editing it by hand.

## License

Built by Mirea Software Labs Ltd. Licensed under the [MIT License](LICENSE).

