# CutDesk changelog

Fixes and features of CutDesk, newest first. This is the only release-notes file of this app. Kept by the Chief of Staff. Last updated: 2026-12-25.

The entries up to 2026-12-25 were written afterwards from the git history. New releases use four-part version numbers (`0.0.0.0`); older numbers stay as they were.

## 25 Dec 2026

### Added

- A live audio waveform on the video (`waveform_overlay`): the whole mix or one track, with place, size, colours and start and end time.

### Fixed

- Single-frame previews show the finished picture of the timeline.
- Range previews show captions and lower thirds at the right moment and work without an Nvidia card.
- A render no longer stops when the measured loudness offset is exactly zero.

## 21 Dec 2026 to 24 Dec 2026

_No version number. Reconstructed from git history._

### Added

- Export finished video to local disk, UNC share, Google Drive, or publish via Reelzy Portal.
- Edit video by transcript text, remove filler words, and generate karaoke-style word-highlight captions that stay in sync.
- Undo/redo, snapshots, version diffs, changelog, recipes, batch mode, and project lease locks.
- Plugin system with model registry, scene/shot detection, and extensible future model slots.
- Web UI shell with authentication, project list, job queue, timeline viewer, and scrubbing player.
- Colour grading with LUTs, exposure, saturation, Ken Burns, stabilise, denoise, and sharpen.
- Speaker diarisation, audio stem separation, voice denoise/EQ/compression, and caption translation.
- Timeline operations including ripple delete, clip replacement, layer ordering, transitions, and speed changes.
- Preview of a range lets you check a section before committing to a full render.
- Finished videos now have the right colours, shape, caption font, format, length and music level.

### Fixed

- Crossfade timebase errors no longer cause sound to drift or clips to double in loudness.

## 16 Dec 2026 to 20 Dec 2026

_No version number. Reconstructed from git history._

### Added

- Captions are generated locally via Whisper, with timed branded captions and async transcription for faster turnaround.
- An MCP server exposes editing tools over streamable HTTP so AI agents can drive the editor remotely.
- An asset registry with path allow-listing validates imported media and resolves assets at render time.
- A GPU lock with a lease interface prevents concurrent jobs from contending for the same device.
- A service launcher, packaging script, and revert/uninstall path make deployment and rollback straightforward.
- A timeline persistence bridge saves and restores project state with a human-readable summary.

### Changed

- A unified configuration source replaces all hardcoded internal paths across every module.

### Fixed

- Caption and logo paths containing spaces, quotes, or UNC segments now survive FFmpeg's filtergraph parser.
