# CutDesk changelog

Fixes and features of CutDesk, newest first. This is the only release-notes file of this app. Kept by the Chief of Staff. Last updated: 2026-12-26.

The entries up to 2026-12-25 were written afterwards from the git history. New releases use four-part version numbers (`0.0.0.0`); older numbers stay as they were.

## 25 Dec 2026

### Fixed

- A2245: the legacy `POST /tools/{name}` route now also resolves tools registered on the app's MCP registry (for example plugin and mirror tools), not only the built-in tool table. `qc_basic` now reads ffmpeg's stderr for its checks, takes the resolution from the `Video:` stream line, and reads integrated loudness from the ebur128 Summary, so its resolution and loudness checks report the rendered file rather than an unrelated log line.
- A2236: 16:9 and 4:5 projects now use their preset dimensions — `youtube-1080` is 1920x1080 and `youtube-4k` is 3840x2160 (the 4:5 preset is 1080x1350) — instead of always being treated as 1080x1920; the `set_fit` preview and logo placement follow the project's dimensions. Trimming or splitting a clip now only re-times clips on that clip's own track.
- A2238: `add_clip` rejects a bare asset id that is neither a registered asset nor a media path, telling the caller to run `import_asset` first. `delete_project` on a missing project returns 404 with `deleted: false`. A malformed JSON body on `POST /tools/{name}` returns 400 instead of being treated as an empty argument set, and leased tools report a missing project instead of failing on its lock.
- A2234: rendered audio is now padded or trimmed to the full finished timeline duration (after transitions) and exported as stereo, instead of stopping at the last audio clip. A loudness target saved in the project is honoured instead of being overwritten with the -14 LUFS default. `qc_basic` now fails, rather than passing, when no integrated loudness is reported.
- A2239: audio-only export now drops video-only filtergraph chains, so `export_audio` succeeds on projects whose render graph contains video stages. `export_audio` also gains FLAC output and MP3 is now exported at 320k instead of 192k.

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
