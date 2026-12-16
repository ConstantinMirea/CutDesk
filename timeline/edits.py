"""Small, in-memory edit decision list for a portrait timeline."""

from __future__ import annotations


class TimelineProject:
    """A minimal editable timeline with video, audio, and overlay tracks."""

    def __init__(self, width=1080, height=1920, engine=None):
        self.width = width
        self.height = height
        self.engine = engine
        self.edl_version = 0
        self._next_clip_number = 1
        self.tracks = [
            {"id": kind, "kind": kind, "clips": []}
            for kind in ("video", "audio", "overlay")
        ]

    def add_clip(self, track, asset_id, in_point, out_point, at):
        self._validate_range(in_point, out_point)
        if at < 0:
            raise ValueError("at must not be negative")
        target_track = self._find_track(track)
        if target_track is None:
            raise ValueError("unknown track id: {!r}".format(track))
        clip = {
            "id": "clip-{}".format(self._next_clip_number),
            "asset_id": asset_id,
            "in_point": float(in_point),
            "out_point": float(out_point),
            "at": float(at),
            "source_duration": self.engine.probe(asset_id) if self.engine is not None else None,
        }
        target_track["clips"].append(clip)
        self._next_clip_number += 1
        self.edl_version += 1
        return clip["id"]

    def trim(self, clip_id, new_in=None, new_out=None):
        _, clip = self._find_clip(clip_id)
        if clip is None:
            raise KeyError(clip_id)
        in_point = clip["in_point"] if new_in is None else new_in
        out_point = clip["out_point"] if new_out is None else new_out
        self._validate_range(in_point, out_point)
        clip["in_point"] = float(in_point)
        clip["out_point"] = float(out_point)
        self.edl_version += 1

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
            "id": "clip-{}".format(self._next_clip_number),
            "asset_id": clip["asset_id"],
            "in_point": clip["in_point"] + offset,
            "out_point": original_out,
            "at": float(at),
            "source_duration": clip["source_duration"],
        }
        clips = track["clips"]
        clips.insert(clips.index(clip) + 1, second_clip)
        self._next_clip_number += 1
        self.edl_version += 1
        return second_clip["id"]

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

    def get_timeline(self):
        edl = {
            "width": self.width,
            "height": self.height,
            "edl_version": self.edl_version,
            "tracks": self.tracks,
        }
        lines = ["{}x{} edl v{}".format(self.width, self.height, self.edl_version)]
        lines.extend("{}: {} clips".format(track["id"], len(track["clips"])) for track in self.tracks)
        return {"edl": edl, "summary": "\n".join(lines)}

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
