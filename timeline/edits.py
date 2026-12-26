"""Small, in-memory edit decision list for a portrait timeline."""

from __future__ import annotations

import copy
import re
from pathlib import Path

_CLIP_ID_SUFFIX = re.compile(r"^clip-(\d+)$")
# A1974 (COS-445): still-image asset extensions, matched case-insensitively.
_STILL_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})


def _is_still_asset(asset_id):
    """True when ``asset_id`` names an image by its extension (A1974).

    A1975: a 64-hex asset id has no extension, so resolve it through the
    asset registry (``project.assets.get_asset_info``) and check the
    recorded path extension, or a still-looking probe (no positive duration
    but a positive width or height). Any lookup failure falls through to
    the id-extension check below.
    """
    if not isinstance(asset_id, str):
        return False
    if len(asset_id) == 64 and all(char in "0123456789abcdefABCDEF" for char in asset_id):
        try:
            from project import assets

            entry = assets.get_asset_info(asset_id)
            if isinstance(entry, dict):
                path = entry.get("path")
                if isinstance(path, str) and Path(path).suffix.lower() in _STILL_EXTENSIONS:
                    return True
                probe = entry.get("probe")
                if isinstance(probe, dict):
                    duration = probe.get("duration")
                    no_duration = duration is None or (
                        isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration <= 0
                    )
                    has_dimensions = any(
                        isinstance(probe.get(key), (int, float))
                        and not isinstance(probe.get(key), bool)
                        and probe.get(key) > 0
                        for key in ("width", "height")
                    )
                    if no_duration and has_dimensions:
                        return True
        except Exception:
            pass
    suffix = Path(asset_id).suffix.lower()
    return suffix in _STILL_EXTENSIONS


def _clip_id_number(clip_id):
    """Return the numeric suffix of a ``clip-N`` id, else None (A1823)."""
    if not isinstance(clip_id, str):
        return None
    match = _CLIP_ID_SUFFIX.match(clip_id)
    return int(match.group(1)) if match else None


def _preset_dimensions(preset):
    """Return (width, height) for *preset*; unknown presets stay 1080x1920."""
    name = str(preset or "")
    name = {"youtube": "youtube-1080"}.get(name, name)
    try:
        from presets import platforms

        preset_obj = platforms.get_preset(name)
    except Exception:
        return 1080, 1920
    return int(preset_obj.width), int(preset_obj.height)


def split_clip_fades(first, second):
    """Keep fades only on the outer edges of a split (A2002).

    ``first`` keeps ``fade_in_s`` only; ``second`` gets ``fade_out_s`` (moved
    from ``first``) and no ``fade_in_s``. If ``first`` has no ``fade_out_s``,
    ``second`` gets none either.
    """
    second.pop("fade_in_s", None)
    if "fade_out_s" in first:
        second["fade_out_s"] = first.pop("fade_out_s")
    else:
        second.pop("fade_out_s", None)


class TimelineProject:
    """A minimal editable timeline with video, audio, and overlay tracks."""

    def __init__(self, width=1080, height=1920, engine=None):
        self.width = width
        self.height = height
        self.engine = engine
        self.edl_version = 0
        self._total_duration = 0.0
        self._next_clip_number = 1
        self._existing_clip_ids = set()
        self._persisted = False
        self.tracks = [
            {"id": kind, "kind": kind, "clips": []}
            for kind in ("video", "audio", "overlay")
        ]

    def add_track(self, track_id, kind):
        for existing in self.tracks:
            if existing["id"] == track_id:
                raise ValueError("track id already exists: {!r}".format(track_id))
        self.tracks.append({"id": track_id, "kind": kind, "clips": []})

    @classmethod
    def from_project(cls, project, engine=None):
        width, height = _preset_dimensions(project.get("preset"))
        instance = cls(width=width, height=height, engine=engine)
        instance.edl_version = project["version"]
        instance.tracks = []
        highest_number = 0
        existing_ids = set()
        for track_data in project["tracks"]:
            track = {"id": track_data["track_id"], "kind": track_data["kind"], "clips": []}
            for clip_data in track_data["clips"]:
                clip_id = clip_data["clip_id"]
                existing_ids.add(clip_id)
                number = _clip_id_number(clip_id)
                if number is not None:
                    highest_number = max(highest_number, number)
                clip = {
                    "id": clip_id,
                    "asset_id": clip_data["asset_ref"],
                    "in_point": clip_data["src_in"],
                    "out_point": clip_data["src_out"],
                    "at": clip_data["tl_in"],
                    "source_duration": None,
                }
                for key, value in clip_data.items():
                    if key in ("clip_id", "asset_ref", "src_in", "src_out", "tl_in", "tl_out"):
                        continue
                    clip[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
                track["clips"].append(clip)
            instance.tracks.append(track)
        # A1823: never reset the counter to 1 after a reload. A persisted
        # counter names the next id to mint (clip-N -> id clip-N), and the
        # counter is otherwise placed one past the highest numeric clip-N
        # suffix found on any track, so new ids never collide with existing
        # ones (duplicate ids in the saved project do not raise).
        persisted_counter = project.get("next_clip_number")
        if isinstance(persisted_counter, str):
            match = _CLIP_ID_SUFFIX.match(persisted_counter.strip())
            persisted_counter = int(match.group(1)) if match else None
        if isinstance(persisted_counter, bool) or not isinstance(persisted_counter, (int, float)):
            persisted_counter = 0
        instance._next_clip_number = max(highest_number + 1, int(persisted_counter), 1)
        instance._existing_clip_ids = existing_ids
        instance._persisted = True
        return instance

    def to_project(self, project):
        new_tracks = []
        for track in self.tracks:
            new_clips = []
            for clip in track["clips"]:
                tl_out = clip["at"] + self._clip_timeline_duration(clip)
                saved_clip = {
                    "clip_id": clip["id"],
                    "asset_ref": clip["asset_id"],
                    "src_in": clip["in_point"],
                    "src_out": clip["out_point"],
                    "tl_in": clip["at"],
                    "tl_out": tl_out,
                }
                for key, value in clip.items():
                    if key in ("id", "asset_id", "in_point", "out_point", "at", "source_duration", "tl_out"):
                        continue
                    saved_clip[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
                new_clips.append(saved_clip)
                if clip["asset_id"] not in project["asset_refs"]:
                    project["asset_refs"].append(clip["asset_id"])
            new_tracks.append({"track_id": track["id"], "kind": track["kind"], "clips": new_clips})
        project["tracks"] = new_tracks
        return project

    def add_clip(self, track, asset_id, in_point, out_point, at):
        self._validate_range(in_point, out_point)
        if at < 0:
            raise ValueError("at must not be negative")
        target_track = self._find_track(track)
        if target_track is None:
            raise ValueError("unknown track id: {!r}".format(track))
        clip = {
            "id": self._unique_clip_id(),
            "asset_id": asset_id,
            "in_point": float(in_point),
            "out_point": float(out_point),
            "at": float(at),
            "source_duration": self.engine.probe(asset_id) if self.engine is not None else None,
        }
        # A1974 (COS-445): mark clips whose asset is an image as still clips
        # by a case-insensitive extension check; the in/out range stays the
        # display time (timeline duration = out_point - in_point).
        if _is_still_asset(asset_id):
            clip["still"] = True
        target_track["clips"].append(clip)
        self.edl_version += 1
        return clip["id"]

    def add_transition(self, clip_a, clip_b, type="cut", duration=0.0):
        """A1928: record a transition between two adjacent video-track clips.

        ``clip_a`` and ``clip_b`` are clip ids on the video track, in timeline
        order. The transition is recorded on ``clip_b`` as a dict with the keys
        ``type`` and ``duration``. A non-cut transition with duration ``D``
        overlaps the two clips: the timeline total subtracts ``D`` exactly once
        (see ``_recompute_total_duration``, called from ``get_timeline``).
        """
        if type not in ("cut", "crossfade", "dip", "whip", "custom"):
            raise ValueError(
                "unknown transition type: {!r} (use one of cut, crossfade, dip, whip, custom)".format(type)
            )
        _, clip_a = self._find_clip(clip_a)
        _, clip_b = self._find_clip(clip_b)
        if clip_a is None:
            raise KeyError(clip_a)
        if clip_b is None:
            raise KeyError(clip_b)
        duration_a = clip_a["out_point"] - clip_a["in_point"]
        duration_b = clip_b["out_point"] - clip_b["in_point"]
        duration = float(duration)
        if type != "cut" and duration <= 0:
            raise ValueError("transition duration must be positive for type {!r}".format(type))
        if duration > duration_a or duration > duration_b:
            raise ValueError(
                "transition duration {} exceeds a clip's timeline duration".format(duration)
            )
        if abs(clip_b["at"] - (clip_a["at"] + duration_a)) > 0.001 + 1e-9:
            raise ValueError(
                "clip_b does not start exactly where clip_a ends; the clips must be adjacent"
            )
        clip_b["transition"] = {"type": type, "duration": duration}
        self.edl_version += 1
        self._deoverlap_all()

    def set_fade(self, clip_id, fade_in_s=None, fade_out_s=None):
        _, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        if fade_in_s is not None:
            clip["fade_in_s"] = float(fade_in_s)
        if fade_out_s is not None:
            clip["fade_out_s"] = float(fade_out_s)
        self.edl_version += 1

    def set_volume_keyframes(self, clip_id, keyframes):
        _, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        clip["volume_keyframes"] = copy.deepcopy(list(keyframes))
        self.edl_version += 1

    def trim(self, clip_id, new_in=None, new_out=None):
        track, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        in_point = clip["in_point"] if new_in is None else new_in
        out_point = clip["out_point"] if new_out is None else new_out
        self._validate_range(in_point, out_point)
        clip["in_point"] = float(in_point)
        clip["out_point"] = float(out_point)
        self.edl_version += 1
        self._deoverlap_all(track)

    def split(self, clip_id, at):
        track, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        clip_at = clip["at"]
        duration = clip["out_point"] - clip["in_point"]
        if not clip_at < at < clip_at + duration:
            raise ValueError("split point must be inside the clip")
        offset = at - clip_at
        original_out = clip["out_point"]
        clip["out_point"] = clip["in_point"] + offset
        second_clip = {
            "id": self._unique_clip_id(),
            "asset_id": clip["asset_id"],
            "in_point": clip["in_point"] + offset,
            "out_point": original_out,
            "at": float(at),
            "source_duration": clip["source_duration"],
        }
        for key, value in list(clip.items()):
            if key in ("id", "asset_id", "in_point", "out_point", "at", "source_duration"):
                continue
            if key in ("fade_in_s", "fade_out_s"):
                continue
            second_clip[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
        split_clip_fades(clip, second_clip)
        clips = track["clips"]
        clips.insert(clips.index(clip) + 1, second_clip)
        self.edl_version += 1
        self._deoverlap_all(track)
        return second_clip["id"]

    # Alias named in A1983 spec.
    split_clip = split

    def move(self, clip_id, to_track, to_at):
        source_track, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        destination_track = self._find_track(to_track)
        if destination_track is None:
            raise ValueError("unknown track id: {!r}".format(to_track))
        if to_at < 0:
            raise ValueError("to_at must not be negative")
        source_track["clips"].remove(clip)
        clip["at"] = float(to_at)
        destination_track["clips"].append(clip)
        self.edl_version += 1
        self._deoverlap_all()

    def ripple_delete(self, clip_id=None, start=None, end=None, track=None, ripple_all=False):
        target_clip = None
        if clip_id is not None:
            target_track, target_clip = self._find_clip(clip_id)
            if target_clip is None:
                raise KeyError(clip_id)
            start = target_clip["at"]
            end = start + (target_clip["out_point"] - target_clip["in_point"])
        elif start is not None and end is not None:
            if track is None:
                raise ValueError("ripple_delete range requires track")
            target_track = self._find_track(track)
            if target_track is None:
                raise ValueError("unknown track id: {!r}".format(track))
            if end <= start:
                raise ValueError("range end must be after range start")
        else:
            raise ValueError("ripple_delete requires clip_id or start and end")
        delta = end - start
        new_clips = []
        for clip in target_track["clips"]:
            if clip is target_clip:
                continue
            clip_at = clip["at"]
            clip_end = clip_at + (clip["out_point"] - clip["in_point"])
            if clip_end <= start or clip_at >= end:
                new_clips.append(clip)
            elif clip_at < start and clip_end > end:
                original_in = clip["in_point"]
                original_out = clip["out_point"]
                clip["out_point"] = original_in + (start - clip_at)
                right_clip = {
                    "id": self._unique_clip_id(),
                    "asset_id": clip["asset_id"],
                    "in_point": original_in + (end - clip_at),
                    "out_point": original_out,
                    "at": float(start),
                    "source_duration": clip["source_duration"],
                }
                new_clips.append(clip)
                new_clips.append(right_clip)
            elif clip_at < start:
                clip["out_point"] = clip["in_point"] + (start - clip_at)
                new_clips.append(clip)
            elif clip_end <= end:
                continue
            else:
                clip["in_point"] = clip["in_point"] + (end - clip_at)
                clip["at"] = float(start)
                new_clips.append(clip)
        target_track["clips"] = new_clips
        for clip in target_track["clips"]:
            if clip["at"] >= end:
                clip["at"] -= delta
        if ripple_all:
            for other_track in self.tracks:
                if other_track is target_track:
                    continue
                for clip in other_track["clips"]:
                    if clip["at"] >= end:
                        clip["at"] -= delta
        self.edl_version += 1
        self._deoverlap_all()

    def replace_audio(self, track_or_clip, asset_id, align="start"):
        if align not in ("start", "sync"):
            raise ValueError("unknown align: {!r} (use 'start' or 'sync')".format(align))
        if _clip_id_number(track_or_clip) is not None:
            _, clip = self._find_clip(track_or_clip)
            if clip is None:
                raise KeyError(track_or_clip)
            targets = [clip]
        else:
            track = self._find_track(track_or_clip)
            if track is None:
                raise KeyError(track_or_clip)
            targets = list(track["clips"]) if track.get("kind") == "audio" else []
        if not targets:
            return
        video_starts = sorted(
            c["at"] for t in self.tracks if t.get("kind") == "video" for c in t["clips"]
        )
        for clip in targets:
            if align == "sync":
                preceding = [s for s in video_starts if s <= clip["at"]]
                clip["at"] = float(max(preceding)) if preceding else 0.0
            clip["asset_id"] = asset_id
        self.edl_version += 1

    def replace_clip(self, clip_id, asset_id, new_duration, keep_duration=True, fit=None):
        _, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        if new_duration <= 0:
            raise ValueError("new asset duration must be positive")
        if fit not in (None, "freeze"):
            raise ValueError("unknown fit: {!r} (use 'freeze')".format(fit))
        d = clip["out_point"] - clip["in_point"]
        if keep_duration:
            if new_duration < d:
                if fit != "freeze":
                    raise ValueError("new asset duration {} is shorter than clip duration {}; pass fit='freeze'".format(new_duration, d))
                clip["asset_id"] = asset_id
                clip["in_point"] = 0.0
                clip["out_point"] = d
                clip["source_duration"] = new_duration
            else:
                clip["asset_id"] = asset_id
                clip["source_duration"] = new_duration
        else:
            clip["asset_id"] = asset_id
            clip["in_point"] = 0.0
            clip["out_point"] = new_duration
            clip["source_duration"] = new_duration
        self.edl_version += 1

    def set_layer_order(self, track_ids):
        for tid in track_ids:
            if self._find_track(tid) is None:
                raise ValueError("unknown track id: {!r}".format(tid))
        seen = set()
        for tid in track_ids:
            if tid in seen:
                raise ValueError("duplicate track id: {!r}".format(tid))
            seen.add(tid)
        for track in self.tracks:
            if track["id"] not in seen:
                raise ValueError("missing track id: {!r}".format(track["id"]))
        self.tracks = [self._find_track(tid) for tid in track_ids]
        self.edl_version += 1

    def _deoverlap_track(self, track):
        ordered = sorted(track["clips"], key=lambda c: c["at"])
        prev_end = None
        for clip in ordered:
            if prev_end is not None and clip["at"] < prev_end:
                clip["at"] = float(prev_end)
            prev_end = clip["at"] + self._clip_timeline_duration(clip)

    def _deoverlap_all(self, track=None):
        if track is not None:
            self._deoverlap_track(track)
            return
        for track in self.tracks:
            self._deoverlap_track(track)

    def _clip_timeline_duration(self, clip):
        speed = float(clip.get("speed", 1.0) or 1.0)
        duration = (clip["out_point"] - clip["in_point"]) / speed
        freeze = clip.get("freeze")
        if isinstance(freeze, dict):
            duration += float(freeze.get("duration", 0.0) or 0.0)
        return duration

    def set_speed(self, clip_id, speed):
        _, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.25 <= float(speed) <= 4.0:
            raise ValueError("speed must be between 0.25 and 4.0; got {!r}".format(speed))
        clip["speed"] = float(speed)
        self.edl_version += 1

    def set_speed_ramp(self, clip_id, keyframes):
        track, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        if not keyframes:
            raise ValueError("speed_ramp requires at least one keyframe")
        parsed = []
        for pair in keyframes:
            try:
                time, ramp_speed = pair
            except (TypeError, ValueError):
                raise ValueError("speed_ramp keyframes must be (time, speed) pairs") from None
            if isinstance(time, bool) or not isinstance(time, (int, float)) or isinstance(ramp_speed, bool) or not isinstance(ramp_speed, (int, float)):
                raise ValueError("speed_ramp keyframes must be (time, speed) pairs") from None
            parsed.append((float(time), float(ramp_speed)))
        for index, (time, _ramp_speed) in enumerate(parsed):
            if time < 0 or (index and time <= parsed[index - 1][0]):
                raise ValueError("ramp keyframes must be sorted by time with strictly increasing times")
        if parsed[0][0] != 0.0:
            raise ValueError("speed_ramp first keyframe must be at time 0.0")
        for _time, ramp_speed in parsed:
            if not 0.25 <= ramp_speed <= 4.0:
                raise ValueError("speed must be between 0.25 and 4.0; got {!r}".format(ramp_speed))
        original_in = clip["in_point"]
        original_out = clip["out_point"]
        sub_clips = []
        at = float(clip["at"])
        for index, (time, ramp_speed) in enumerate(parsed):
            segment_out = original_out if index == len(parsed) - 1 else original_in + parsed[index + 1][0]
            sub_clip = {
                "id": clip["id"] if index == 0 else self._unique_clip_id(),
                "asset_id": clip["asset_id"],
                "in_point": float(original_in + time),
                "out_point": float(segment_out),
                "at": float(at),
                "source_duration": clip["source_duration"],
                "speed": float(ramp_speed),
            }
            sub_clips.append(sub_clip)
            at += self._clip_timeline_duration(sub_clip)
        clips = track["clips"]
        clips[clips.index(clip):clips.index(clip) + 1] = sub_clips
        self.edl_version += 1

    def freeze_frame(self, clip_id, at, duration):
        track, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
            raise ValueError("freeze duration must be positive")
        if isinstance(at, bool) or not isinstance(at, (int, float)):
            raise ValueError("freeze_frame at must be inside the clip (including its end)")
        duration = float(duration)
        at = float(at)
        clip_end = clip["at"] + self._clip_timeline_duration(clip)
        if not clip["at"] <= at <= clip_end:
            raise ValueError("freeze_frame at must be inside the clip (including its end)")
        if clip["at"] < at < clip_end:
            self.split(clip_id, at)
            track, clip = self._find_clip(clip_id)
        clip["freeze"] = {"at": float(at), "duration": float(duration)}
        for other in track["clips"]:
            if other is not clip and other["at"] >= at:
                other["at"] = float(other["at"] + duration)
        self.edl_version += 1

    def reverse(self, clip_id):
        _, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        duration = clip["out_point"] - clip["in_point"]
        if duration > 60.0:
            raise ValueError("reverse is limited to clips of 60 seconds or less; clip is {:.3f} s".format(duration))
        clip["reverse"] = True
        self.edl_version += 1

    def _recompute_total_duration(self):
        total = 0.0
        for track in self.tracks:
            for clip in track["clips"]:
                total += self._clip_timeline_duration(clip)
                transition = clip.get("transition")
                if isinstance(transition, dict):
                    total -= float(transition.get("duration", 0.0) or 0.0)
        self._total_duration = total
        return self._total_duration

    def get_timeline(self):
        self._recompute_total_duration()
        edl = {
            "width": self.width,
            "height": self.height,
            "edl_version": self.edl_version,
            "total_duration": self._total_duration,
            "tracks": self.tracks,
        }
        if self._persisted:
            summary = self._readable_summary()
        else:
            lines = ["{}x{} edl v{}".format(self.width, self.height, self.edl_version)]
            lines.extend("{}: {} clips".format(track["id"], len(track["clips"])) for track in self.tracks)
            summary = "\n".join(lines)
        return {"edl": edl, "summary": summary}

    def _readable_summary(self):
        def fmt(seconds):
            total_ms = int(round(seconds * 1000))
            minutes, ms = divmod(total_ms, 60_000)
            secs, ms = divmod(ms, 1000)
            return "{:02d}:{:02d}.{:03d}".format(minutes, secs, ms)

        def asset_label(asset_ref):
            if len(asset_ref) >= 8 and all(c in '0123456789abcdefABCDEF' for c in asset_ref[:8]):
                return asset_ref[:8]
            return Path(asset_ref).name

        lines = ["{}x{} edl v{}".format(self.width, self.height, self.edl_version)]
        all_clips = []
        for track in self.tracks:
            for clip in track["clips"]:
                tl_out = clip["at"] + self._clip_timeline_duration(clip)
                all_clips.append((track["id"], clip, tl_out))

        for track_id, clip, tl_out in all_clips:
            line = "{} | {} | src {}-{} | tl {}-{}".format(
                track_id, asset_label(clip["asset_id"]),
                fmt(clip["in_point"]), fmt(clip["out_point"]),
                fmt(clip["at"]), fmt(tl_out),
            )
            for other_track_id, other_clip, other_tl_out in all_clips:
                if other_track_id == track_id and other_clip is not clip:
                    if clip["at"] < other_tl_out and other_clip["at"] < tl_out:
                        line += " | OVERLAP"
                        break
            lines.append(line)

        max_tl_out = max((tl_out for _, _, tl_out in all_clips), default=0.0)
        lines.append("total {}".format(fmt(max_tl_out)))
        return "\n".join(lines)

    def _unique_clip_id(self):
        """A clip id that collides with no existing id on any track (A1823).

        The counter normally advances by one per clip; when the saved project
        already carries duplicate ids or a counter that is behind the loaded
        clips, the number is bumped past every id already in use.
        """
        while True:
            candidate = "clip-{}".format(self._next_clip_number)
            self._next_clip_number += 1
            if candidate not in self._existing_clip_ids:
                self._existing_clip_ids.add(candidate)
                return candidate

    def _find_track(self, track_id):
        for track in self.tracks:
            if track["id"] == track_id:
                return track
        return None

    def _find_clip(self, clip_id):
        for track in self.tracks:
            for clip in track["clips"]:
                if clip["id"] == clip_id:
                    return track, clip
        return None, None

    @staticmethod
    def _validate_range(in_point, out_point):
        if in_point < 0 or out_point < 0:
            raise ValueError("clip points must not be negative")
        if in_point >= out_point:
            raise ValueError("in_point must be less than out_point")
