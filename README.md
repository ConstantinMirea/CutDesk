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

All settings live in `config.toml` (committed, defaults) and `config.local.toml` (gitignored, machine-specific overrides). The `[auth]` token lives only in `config.local.toml`; it is never committed.

| Key              | Default         | Description                                                            |
|------------------|-----------------|------------------------------------------------------------------------|
| `server.port`    | `8003`          | TCP port the MCP server listens on.                                    |
| `server.bind`    | `"localhost"`   | Bind address; use `"0.0.0.0"` or a LAN IP with `lan = true`.           |
| `server.lan`     | `false`         | When `true`, bind to the LAN interface instead of localhost.           |
| `paths.work_dir` | *(machine)*     | Root directory for project files, renders, and generated assets.       |
| `whisper.model`  | `"base"`        | faster-whisper model identifier used for transcription.                |
| `whisper.size`   | `"base"`        | Model size alias (e.g. `tiny`, `base`, `small`, `medium`).             |
| `encoder.vcodec` | `"h264_nvenc"`  | ffmpeg video codec for renders.                                        |
| `encoder.crf`    | `23`            | Constant Rate Factor; lower = better quality, larger file.             |
| `encoder.preset` | `"p5"`          | NVENC encoding preset (`p1` fastest … `p7` slowest).                  |
| `auth.token`     | *(local only)*  | Bearer token for the MCP server; stored in `config.local.toml` only.   |

## Install / upgrade / uninstall

### Install

```powershell
# from the repo root
python -m venv .venv
.venv\Scripts\Activate
pip install -e ".[test]"
```

Python dependencies are declared in `pyproject.toml`; see the Installs section above for the running log of approved additional tools (e.g. faster-whisper, ffmpeg/NVENC).

To install the CutDesk MCP server as a Windows service (runs in the background and auto-starts on boot):

```powershell
pwsh -NoProfile -File scripts/install-service.ps1
```

To remove the service:

```powershell
pwsh -NoProfile -File scripts/install-service.ps1 -Uninstall
```

### Upgrade

```powershell
git pull
.venv\Scripts\Activate
pip install -e ".[test]"
```

Run the smoke test after an upgrade to confirm the render chain still works:

```powershell
pwsh -NoProfile -File scripts/smoke.ps1
```

### Uninstall

```powershell
# remove the Windows service (if installed)
pwsh -NoProfile -File scripts/install-service.ps1 -Uninstall

# remove the Python environment
Remove-Item -Recurse -Force .venv

# remove generated work artifacts (adjust to match your config.local.toml)
Remove-Item -Recurse -Force <work_dir>
```

`config.local.toml` is already gitignored; delete it manually if you want to remove machine-specific values.

## Revert

To roll back to a known-good commit:

```powershell
git log --oneline -10          # find the commit hash
git checkout <commit-hash>     # detach HEAD at that commit
# or, to move the branch pointer:
git reset --hard <commit-hash>
```

After a revert, run the smoke test to confirm the render chain works at that revision:

```powershell
pwsh -NoProfile -File scripts/smoke.ps1
```

Generated assets in `<work_dir>` are not version-controlled and survive a revert; delete them manually if they are not needed.

## Tunnel

The MCP server binds to `127.0.0.1` by default. To reach it from another machine on the LAN:

1. Set `server.lan = true` and `server.bind = "0.0.0.0"` in `config.local.toml`.
2. Restart the server.
3. Connect from the client machine using the server's LAN IP and port 8003, with a valid bearer token.

The `/tools` endpoints stay LAN-only: they are only reachable from the local network (localhost or the LAN interface), never over a public or untrusted network.

> **Do not expose the server on a public or untrusted network without additional network-level access control (firewall, VPN, or reverse proxy with authentication).** The bearer token is a single shared credential; anyone with the token and network access has full tool access.

For ad-hoc remote access over an untrusted network, use a tunnel with TLS and its own authentication (e.g. `ngrok` with a domain, `ssh -L`, or `tailscale`); the tunnel provides the encryption and access control the MCP server does not.

## Security model

- **Auth:** The MCP server requires a bearer token on every request. The token is sourced from the `CUTDESK_MCP_TOKEN` environment variable or `[auth] token` in the gitignored `config.local.toml`; it is never stored in `config.toml`, never printed, and never committed.
- **Transport:** The server does not perform TLS. When accessed over any untrusted network, TLS must be provided by the transport layer (see Tunnel above).
- **File system:** All file paths are resolved relative to `paths.work_dir`. The server does not enforce a sandbox; it trusts the process user's file-system permissions. Run the server under a least-privilege OS account.
- **Write tools:** Every mutating tool (`create_project`, `add_clip`, `trim`, `split`, `move`, `render`, `cancel_job`, `overlay_logo`, `duck_music`, `loudness`, `transcribe_caption`) supports `dry_run: true` to validate arguments without mutating state.
- **GPU lock:** Render jobs acquire the GPU lease before starting and release it on completion; concurrent GPU access is serialised by the lease interface.
- **Token rotation:** Changing the token requires a server restart; all in-flight connections must be re-authenticated.

## MCP tool reference

The complete tool reference, generated from the live `mcp.tools.TOOLS` registry, is in [`mcp/REFERENCE.md`](mcp/REFERENCE.md). To regenerate it after adding or changing a tool:

```powershell
python scripts/gen_mcp_reference.py
```

To check that the checked-in reference is current (CI gate):

```powershell
python scripts/gen_mcp_reference.py --check   # exits 1 when stale
```
