# CutDesk Capabilities

CutDesk is a local, agentic video editor driven over MCP. AI agents edit videos through a timeline-as-JSON core: every edit is a versioned, diffable, re-renderable project file. Renders run as async jobs with IDs, progress and cancel.

## Engine

- Engine: ffmpeg, behind a swappable abstraction.
- `resolve_encoder` in `engine/compose.py` auto-detects the GPU vendor: AMD uses `h264_amf`, Nvidia uses `h264_nvenc`, and otherwise encoding falls back to the CPU `libx264` encoder.
- Output presets: 9:16 presets are shorts, reels, tiktok, shorts-silent and preview (1080x1920). 16:9 presets are youtube-1080 (1920x1080), youtube-4k (3840x2160) and x. The 4:5 preset is instagram-4x5 (1080x1350). Trimming or splitting a clip re-times only that clip's own track.
- Approvals: the approvals web page is at `/ui`. It uses token login. It lists approvals. It shows one approval. It approves an approval. It rejects an approval.
- Audio export: `export_audio` exports audio from a project (wav, mp3 at 320k, m4a or flac), dropping video-only stages from the render graph so audio-only export works on projects with video stages; rendered audio is stereo and spans the full finished timeline duration.
- Captions: `transcribe_caption` transcribes audio with local faster-whisper (word-level timestamps). Captions are burned in. Captions can also be exported as SRT or VTT.
- Caption translation: `translate_captions` translates captions.
- Transitions: `add_transition` adds a transition between clips. Types are cut, crossfade, dip, whip and custom. `set_fade` sets fade in and fade out for a clip.
- Stems: `separate_stems` in `audio/stems.py` separates vocals and music. It needs demucs installed and a model and backend configured. It fails closed with `DemucsNotConfigured` otherwise. It uses the GPU lease.
- Tool reference: `cutdesk_mcp/REFERENCE.md` lists every tool, its description, input schema and flags.

## Still needs setup

- Token: set `CUTDESK_MCP_TOKEN` or `[auth] token` in `config.local.toml`.
- Work dir: set `work_dir` via `config.local.toml` or `CUTDESK_WORK_DIR`.
- Translation: set `[translate] model` and `[translate] url` for translation.
- Stems: install demucs for stem separation.
- LUTs: set `[resources] lut_dirs` for LUT folders.
