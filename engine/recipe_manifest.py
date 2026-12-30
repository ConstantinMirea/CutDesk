"""C552: build a CutDesk 9:16 reel project from a MediaBot clips_only manifest.

The manifest contract is ``mediabot.recipe.clips_only.v1`` with
``output_mode`` ``clips_only``. Expected fields: ``schema``,
``output_mode``, ``assets`` (entries with ``path``/``kind``), ``shots``
(indexing ``assets`` by ``frame`` with ``t0``/``t1``), ``captions``
(``t``/``l1``/``l2``) and optional ``music`` (a path or ``{path}`` entry)
-- music may instead be an ``assets`` entry of kind ``music``/``audio`` or
an explicit ``music_path`` argument. Shots are converted in manifest order
to the template ``slots.body_clips`` (no manual ``body_clips`` needed);
the music slot comes from ``music_path`` first, otherwise the manifest
music asset. Music is optional: a manifest without music is still built.
The source manifest and its assets are only ever read; the built project
is written through ``project.store`` under the configured work dir.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = "mediabot.recipe.clips_only.v1"
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _entry_path(entry: Any) -> Optional[str]:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        for key in ("path", "file", "filename", "source", "local_path"):
            if entry.get(key):
                return str(entry[key])
    return None


def _resolve_manifest_path(raw: str, manifest_path: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    return manifest_path.parent / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_ref(entry: Any, manifest_path: Path) -> str:
    if isinstance(entry, dict):
        for key in ("asset_id", "sha256", "id"):
            if entry.get(key) and isinstance(entry[key], str) and len(str(entry[key])) >= 8:
                # Prefer a real 64-hex id; short ids fall through to hashing.
                if len(str(entry[key])) == 64:
                    return str(entry[key])
        raw = _entry_path(entry)
        if raw:
            resolved = _resolve_manifest_path(raw, manifest_path)
            if resolved.is_file():
                return _sha256(resolved)
        name = entry.get("name")
        if name:
            return str(name)
    return str(entry)


def _is_frame(entry: Any) -> bool:
    if isinstance(entry, dict):
        kind = str(entry.get("kind") or entry.get("type") or "").lower()
        if kind in ("frame", "still", "image", "photo", "frame_asset"):
            return True
        if kind in ("clip", "video", "audio", "music", "hero_cutout", "outro"):
            return False
        raw = _entry_path(entry)
        if raw and Path(raw).suffix.lower() in _IMAGE_EXTS:
            return True
    if isinstance(entry, str) and Path(entry).suffix.lower() in _IMAGE_EXTS:
        return True
    return False


def _is_hero(entry: Any) -> bool:
    if isinstance(entry, dict):
        kind = str(entry.get("kind") or entry.get("type") or "").lower()
        if kind in ("hero_cutout", "hero", "cutout"):
            return True
        raw = _entry_path(entry)
        if raw and Path(raw).name.lower() in ("hero_cutout.png", "hero.png", "hero_cutout.webp"):
            return True
    return isinstance(entry, str) and Path(entry).name.lower() == "hero_cutout.png"


def _import_asset(entry: Any, manifest_path: Path, work_dir=None) -> str:
    """Register one manifest asset in the CutDesk registry (read-only on the file).

    No ffprobe call: the probe is derived from the manifest entry so fake or
    already-probed files in tests still import, while the registry id stays
    the file's real SHA-256.
    """
    raw = _entry_path(entry)
    if not raw:
        return _asset_ref(entry, manifest_path)
    resolved = _resolve_manifest_path(raw, manifest_path)
    if not resolved.is_file():
        raise ValueError("manifest asset '{}' not found".format(raw))
    asset_id = _sha256(resolved)
    from project import assets

    index_file = assets._index_path(work_dir)
    index = assets._load_index(index_file)
    if asset_id not in index:
        probe: Dict[str, Any] = {
            "duration": _num(entry.get("duration") if isinstance(entry, dict) else None, 0.0),
            "fps": _num(entry.get("fps") if isinstance(entry, dict) else None, 30.0),
            "width": int(_num(entry.get("width") if isinstance(entry, dict) else None, 0)),
            "height": int(_num(entry.get("height") if isinstance(entry, dict) else None, 0)),
            "video_codec": "",
            "audio_codec": None,
            "audio_channels": None,
            "sha256": asset_id,
        }
        index[asset_id] = {
            "path": str(resolved.resolve()),
            "probe": probe,
            "imported_at": "",
            "imported_by": "recipe_manifest",
        }
        assets._save_index(index, index_file)
    return asset_id


def _crop_rect(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return {"x": _num(value.get("x", 0)), "y": _num(value.get("y", 0)),
                "w": _num(value.get("w", 1)), "h": _num(value.get("h", 1))}
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        return {"x": _num(value[0]), "y": _num(value[1]), "w": _num(value[2]), "h": _num(value[3])}
    return {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


def _fit_crop_for(source_width: int, source_height: int) -> Dict[str, Any]:
    """Centre crop that fills 1080x1920 from a landscape source."""
    target_w, target_h = 1080, 1920
    if source_width > 0 and source_height > 0 and source_width / source_height > target_w / target_h:
        scale = target_h / source_height
        scaled_w = source_width * scale
        return {"mode": "crop", "width": target_w, "height": target_h,
                "source_width": source_width, "source_height": source_height,
                "scale": scale, "crop_x": (scaled_w - target_w) / 2.0, "crop_y": 0.0}
    return {"mode": "crop", "width": target_w, "height": target_h,
            "source_width": source_width, "source_height": source_height,
            "scale": 1.0, "crop_x": 0.0, "crop_y": 0.0}


def add_shot_clip(project: Dict[str, Any], shot: Dict[str, Any], asset_entry: Any, manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """Append one shot to the video track and return the stored clip dict.

    Stills (frame/image assets) become still clips of ``t1 - t0``; landscape
    sources get a centre fill crop for the 1080x1920 canvas.
    """
    from project import model

    start = _num(shot.get("t0", 0.0))
    end = _num(shot.get("t1", start))
    duration = max(0.0, end - start)
    src_in = _num(shot.get("src_in", shot.get("in", 0.0)))
    entry = asset_entry if isinstance(asset_entry, dict) else {}
    is_still = _is_frame(asset_entry) or str(shot.get("kind") or shot.get("type") or "").lower() in ("still", "frame", "image")
    asset_ref = _asset_ref(asset_entry, manifest_path) if manifest_path else str(entry.get("asset_id") or entry.get("sha256") or _entry_path(entry) or "")
    if manifest_path is not None and asset_ref and len(asset_ref) != 64 and _entry_path(asset_entry):
        asset_ref = _asset_ref(asset_entry, manifest_path)
    clip_id = str(shot.get("clip_id") or "clip-{}".format(len(project.get("tracks", [{}])[0].get("clips", [])) + 1 if project.get("tracks") else 1))
    # Determine the next clip number from the video track itself.
    video_track = next((t for t in project.get("tracks", []) if t.get("kind") == "video"), None)
    if video_track is not None:
        clip_id = str(shot.get("clip_id") or "clip-{}".format(len(video_track.get("clips", [])) + 1))
    clip = {
        "clip_id": clip_id,
        "asset_ref": asset_ref,
        "src_in": 0.0 if is_still else src_in,
        "src_out": duration if is_still else src_in + duration,
        "tl_in": start,
        "tl_out": end,
    }
    if video_track is None:
        model.add_track(project, "video", "video")
    model.add_clip(project, "video", clip)
    stored = video_track["clips"][-1] if video_track is not None else project["tracks"][0]["clips"][-1]
    stored["kind"] = "still" if is_still else "clip"
    width = int(_num(entry.get("width", 0), 0)) if isinstance(entry, dict) else 0
    height = int(_num(entry.get("height", 0), 0)) if isinstance(entry, dict) else 0
    if width and height and width / height > 1080 / 1920:
        stored["fit"] = _fit_crop_for(width, height)
    crop_start = shot.get("crop_start")
    crop_end = shot.get("crop_end")
    if crop_start is not None and crop_end is not None:
        stored["crop_start"] = crop_start
        stored["crop_end"] = crop_end
        stored["ken_burns"] = {
            "clip_id": clip_id, "asset_ref": asset_ref,
            "start_rect": _crop_rect(crop_start), "end_rect": _crop_rect(crop_end),
            "ease": str(shot.get("ease", "linear")),
        }
    return stored


def _ending_duration(manifest: Dict[str, Any]) -> float:
    ending = manifest.get("ending")
    if isinstance(ending, dict):
        return _num(ending.get("duration_s", ending.get("duration", 0.0)), 0.0)
    if isinstance(ending, (int, float)):
        return float(ending)
    return 0.0


def _is_music(entry: Any) -> bool:
    if isinstance(entry, dict):
        kind = str(entry.get("kind") or entry.get("type") or "").lower()
        return kind in ("music", "audio", "music_bed")
    return isinstance(entry, str) and Path(entry).suffix.lower() in (".mp3", ".wav", ".m4a", ".aac", ".flac")


def _manifest_music_path(manifest: Dict[str, Any], manifest_path: Path) -> Optional[str]:
    """Return the manifest music path (absolute), or None when absent."""
    for key in ("music", "music_path", "music_asset"):
        raw = _entry_path(manifest.get(key)) if isinstance(manifest.get(key), (str, dict)) else None
        if raw:
            return str(_resolve_manifest_path(raw, manifest_path))
    for entry in manifest.get("assets") or []:
        if isinstance(entry, dict) and _is_music(entry):
            raw = _entry_path(entry)
            if raw:
                return str(_resolve_manifest_path(raw, manifest_path))
    return None


def build_from_manifest(manifest_path, template=None, music_path=None, project_name=None, work_dir=None, body_clips=None, slots=None) -> Dict[str, Any]:
    from project import model, store
    from visual import templates

    path = Path(manifest_path)
    if not path.is_file():
        raise ValueError("manifest '{}' not found".format(manifest_path))
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest '{}' must contain a JSON object".format(manifest_path))
    schema = manifest.get("schema")
    if schema != SCHEMA:
        raise ValueError("manifest schema '{}' is not supported; expected '{}'".format(schema, SCHEMA))

    recipe = str(manifest.get("recipe") or "howto")
    template_name = str(template or "{}-9x16".format(recipe))
    name = str(project_name or manifest.get("name") or "recipe")
    # Project names are single path components; slugify gently but keep readable names.
    project_id = name.replace("\\", "-").replace("/", "-").strip() or "recipe"
    if project_id in (".", ".."):
        project_id = "recipe"
    effective_work_dir = str(store._work_dir(work_dir))
    project = store.create_project(project_id, "reels", work_dir=work_dir)
    model.add_track(project, "video", "video")
    dirs = templates.template_dirs()
    template_manifest: Dict[str, Any] = {}
    try:
        template_manifest = templates.load_template(template_name, dirs)
    except ValueError:
        template_manifest = {}
    template_path = Path(template_manifest and templates._find_template_path(template_name, dirs)) if template_manifest else Path("")

    assets_list = manifest.get("assets") or []
    if not isinstance(assets_list, list):
        raise ValueError("manifest 'assets' must be a list")
    # Import every asset; keep imported ids aligned with the manifest order.
    imported: List[Dict[str, Any]] = []
    for entry in assets_list:
        ref = _import_asset(entry, path, work_dir=effective_work_dir)
        copied = dict(entry) if isinstance(entry, dict) else {"path": entry}
        copied["asset_id"] = ref
        imported.append(copied)

    # Shots index into the manifest assets list (frames and clips alike);
    # only hero cutouts and music assets are not body shots.
    frame_assets = [entry for entry in imported if not _is_hero(entry) and not _is_music(entry)]
    # Shots may also be listed under body_shots for overclockers manifests.
    shots = manifest.get("shots") or manifest.get("body_shots") or []
    if not isinstance(shots, list):
        shots = []
    # Map manifest clips to the template body_clips slot in manifest order.
    # body_clips / slots supplied by the caller win over the generated value.
    generated_body_clips: List[Dict[str, Any]] = []
    for shot in shots:
        if not isinstance(shot, dict) or "frame" not in shot:
            continue
        generated_body_clips.append(add_shot_clip(project, shot, frame_assets[int(shot["frame"])]))
    explicit_slots: Dict[str, Any] = dict(slots) if isinstance(slots, dict) else {}
    effective_body_clips = body_clips if body_clips is not None else generated_body_clips
    if "body_clips" in explicit_slots:
        effective_body_clips = explicit_slots["body_clips"]
    resolved_music = explicit_slots.get("music") or music_path or _manifest_music_path(manifest, path)
    if not resolved_music:
        resolved_music = template_manifest.get("music_bed") or template_manifest.get("default_music") or template_manifest.get("music") or template_manifest.get("music_path")
    effective_slots: Dict[str, Any] = {"name": project_id, "recipe": recipe, "project_id": project_id}
    effective_slots.update(explicit_slots)
    effective_slots["body_clips"] = effective_body_clips
    if resolved_music:
        effective_slots["music"] = resolved_music
    plan = templates.apply_template(project, template_name, effective_slots, dirs)
    template_path = Path(plan.get("template_path") or "") or template_path
    body_clips_out = generated_body_clips
    content_end = _num(manifest.get("content_s"), 0.0)
    if not content_end and body_clips_out:
        content_end = max(float(clip["tl_out"]) for clip in body_clips_out)

    # Outro: outro-9x16.mp4 next to the template file.
    outro_count = 0
    outro_clip = None
    outro_duration = _ending_duration(manifest)
    outro_file = template_path.parent / "outro-9x16.mp4" if template_path else Path("outro-9x16.mp4")
    if outro_file.is_file():
        if outro_duration <= 0:
            outro_duration = 0.5
        ref = _import_asset(str(outro_file), path, work_dir=effective_work_dir)
        clip = {
            "clip_id": "outro-1", "asset_ref": ref, "src_in": 0.0,
            "src_out": outro_duration, "tl_in": content_end, "tl_out": content_end + outro_duration,
        }
        model.add_clip(project, "video", clip)
        outro_clip = project["tracks"][0]["clips"][-1]
        outro_clip["kind"] = "outro"
        outro_count = 1
    duration_s = content_end + (outro_duration if outro_count else 0.0)

    # Music: explicit arg, else the manifest music asset, else the template's
    # default bed, else none (music is optional).
    music_file = resolved_music
    if music_file:
        music_path_obj = Path(str(music_file))
        if not music_path_obj.is_absolute():
            music_path_obj = (template_path.parent / music_path_obj) if template_path else path.parent / music_path_obj
        if music_path_obj.is_file():
            ref = _import_asset(str(music_path_obj), path, work_dir=effective_work_dir)
            offset = _num(template_manifest.get("music_offset_default_s", 2.3), 2.3)
            fade = _num(template_manifest.get("music_fade_out_s", 1.0), 1.0)
            model.add_track(project, "music", "music")
            clip = {"clip_id": "music-1", "asset_ref": ref, "src_in": 0.0,
                    "src_out": max(0.0, duration_s - offset), "tl_in": offset, "tl_out": max(offset, duration_s - fade if fade else duration_s)}
            model.add_clip(project, "music", clip)
            stored = project["tracks"][-1]["clips"][-1]
            stored["music_offset_s"] = offset
            stored["fade_out_s"] = fade
            stored["kind"] = "music"

    loudness_target = _num(template_manifest.get("loudness_lufs", manifest.get("loudness_lufs", -14.0)), -14.0)
    project.setdefault("render_settings", {})["loudness"] = {
        "target_integrated_lufs": float(loudness_target), "target_true_peak_dbtp": -1.0,
    }
    project["render_settings"]["fit"] = "crop"

    # Captions: each runs until the next caption's t, last until content_s.
    captions_in = manifest.get("captions") or []
    stored_captions: List[Dict[str, Any]] = []
    text_items: List[Dict[str, Any]] = []
    for idx, caption in enumerate(captions_in):
        if not isinstance(caption, dict):
            continue
        start = _num(caption.get("t", caption.get("start", 0.0)))
        end = _num(captions_in[idx + 1].get("t", content_end)) if idx + 1 < len(captions_in) and isinstance(captions_in[idx + 1], dict) else content_end
        entry = {"t": start, "in": start, "out": end, "l1": caption.get("l1", ""), "l2": caption.get("l2", ""), "text": caption.get("text", "")}
        png_raw = caption.get("png") or caption.get("image") or caption.get("path")
        png_path = _resolve_manifest_path(str(png_raw), path) if png_raw and str(png_raw).lower().endswith(".png") else None
        if png_path is not None and png_path.is_file():
            ref = _import_asset(str(png_path), path, work_dir=effective_work_dir)
            entry["png"] = str(png_path)
            entry["asset_ref"] = ref
            model.add_overlay(project, {"overlay_id": "caption-{}".format(idx + 1), "asset_ref": ref,
                                        "in": start, "out": end, "transform": {}})
        else:
            entry["kind"] = "caption"
            text_items.append({"kind": "caption", "l1": entry["l1"], "l2": entry["l2"],
                               "in": start, "out": end})
        stored_captions.append(entry)
    if stored_captions:
        project["render_settings"]["captions"] = {"enabled": True, "entries": stored_captions}
    if text_items:
        project["render_settings"].setdefault("text", []).extend(text_items)

    # Overclockers hero cutout over hero.t0..hero.t1.
    hero = manifest.get("hero")
    if isinstance(hero, dict) and hero:
        hero_assets = [entry for entry in imported if _is_hero(entry)]
        if hero_assets:
            entry = hero_assets[0]
            start = _num(hero.get("t0", hero.get("start", 0.0)))
            end = _num(hero.get("t1", hero.get("end", start)))
            model.add_overlay(project, {"overlay_id": "hero-cutout", "asset_ref": entry["asset_id"],
                                        "in": start, "out": end, "transform": {}})

    store.save_project(project, work_dir=effective_work_dir)
    return {
        "project_id": project_id,
        "template": template_name,
        "manifest_path": str(manifest_path),
        "duration_s": float(duration_s),
        "shots": body_clips_out,
        "body_clips": effective_body_clips,
        "slots": plan.get("slots"),
        "music": str(music_file) if music_file else None,
        "captions": stored_captions,
        "outro": {"count": outro_count, "clip_id": outro_clip.get("clip_id") if outro_clip else None},
        "specs": manifest.get("specs"),
    }
