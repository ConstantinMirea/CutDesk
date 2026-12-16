# Third-party notices

CutDesk borrows from the open-source projects below. Licences are verified in each
project's actual repository before any code is used or vendored (a constraint on the
Phase 1 jobs). No AGPL code is copied.

| Project | Use | Licence (verify in-repo) |
|---|---|---|
| mcp-video (KyaniteLabs/mcp-video) | FFmpeg tool layer wrapped under our timeline-as-JSON core | Apache-2.0 |
| faster-whisper | local speech-to-text with word-level timestamps | MIT |
| auto-editor (WyattBlue) | silence detection / cut-by-word reference; JSON v3 timeline study | check |
| PySceneDetect | scene / shot detection | BSD-3-Clause |
| OpenTimelineIO (OTIO) | timeline interchange export (Resolve/Premiere) | Apache-2.0 |
| Silero VAD | voice activity detection | MIT |

Design references only (no code copied): MakeMyClip editor (MIT) for plan/apply;
OpenChatCut (AGPL) — ideas only.

## A1684 FFmpeg layer

mcp-video licence did not check out (unverified: this job prohibits network access);
this job uses a thin direct ffmpeg/ffprobe subprocess wrapper instead. No mcp-video
code is imported or copied.
