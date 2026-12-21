# CutDesk Capabilities

CutDesk is a local, agentic video editor driven over MCP. AI agents edit videos through a timeline-as-JSON core: every edit is a versioned, diffable, re-renderable project file. Renders run as async jobs with IDs, progress and cancel.

## Engine

- Engine: ffmpeg, behind a swappable abstraction.
- Captions: local faster-whisper (word-level timestamps), burned-in and SRT/VTT.
- Output presets: live presets are shorts, reels and tiktok, all 1080x1920 (9:16); 16:9 and 4:5 are planned.
- Human approval via a small web UI is planned for a later phase.

## Current limits / Phase 2 next

- Renders currently fall back to the CPU encoder: NVENC fails to open on Matisse, so encoding uses CPU libx264. Output is valid, just slower.
- 16:9 and 4:5 output presets are planned.
- The approval web UI is planned for a later phase.
