"""A1942: frame / range description through the configured vision model.

``describe_frame(source, t)`` samples one frame at *t* seconds and
``describe_range(source, start, end, n_frames)`` samples *n_frames* frames
evenly across ``[start, end]``.  The vision model is resolved only through
``engine.models.get_model("vision")`` (the ``[models.vision]`` role) and
every Ollama call runs inside ``loaded.lease()`` so a busy Ollama waits
under the lease instead of running in parallel.  Results are cached in a
module-level dict keyed by source, time (or range + frame count) and the
resolved model name.
"""

from __future__ import annotations

import base64
import json

from engine import config, models

_PROMPT = (
    "Describe this video frame. Reply with only a JSON object with keys "
    '"objects" (list of visible objects), "text" (visible text, or ""), '
    '"people" (list of people descriptions) and "framing" (shot framing, '
    "e.g. wide shot / close-up)."
)

_CACHE: dict = {}


def _source_key(source):
    """Normalise a source (asset id, or a mapping) to a cache key string."""
    if isinstance(source, dict):
        for key in ("asset_id", "source", "id"):
            if source.get(key):
                return str(source[key])
        if source.get("project_id") and source.get("clip_id"):
            return "{}:{}".format(source["project_id"], source["clip_id"])
    return str(source)


def _resolve_vision_model():
    """Resolve the ``[models.vision]`` model, raising a fix-it error if absent."""
    entry = config.get_config().get("models", {}).get("vision")
    if not entry:
        raise models.ModelConfigError(
            "[models.vision] is not configured: add [models.vision] to "
            "config.toml with keys backend, name, device, needs_gpu, lock"
        )
    return models.get_model("vision")


def _sample_frame(source, t):
    """Sample the frame at *t* seconds as bytes; ``b""`` when unavailable.

    Uses the same ffmpeg ``image2pipe`` path as ``visual.thumbnail``; any
    resolution/ffmpeg failure yields an empty frame so the vision model
    still gets a (degraded) call rather than a crash in the sampling step.
    """
    try:
        from visual import scenes, thumbnail

        path = scenes.resolve_asset_path(_source_key(source))
        data, _frame_path = thumbnail._sample_frame(path, float(t))
        return data or b""
    except Exception:
        return b""


def _response_text(response):
    """Extract the text payload from an Ollama chat/generate response."""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        message = response.get("message")
        if isinstance(message, dict) and message.get("content"):
            return str(message["content"])
        for key in ("response", "content", "text"):
            if response.get(key):
                return str(response[key])
        if response.get("error"):
            raise RuntimeError(str(response["error"]))
        return ""
    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    if content:
        return str(content)
    for attr in ("response", "content", "text"):
        value = getattr(response, attr, None)
        if value:
            return str(value)
    return ""


def _parse_description(raw_text, source, t, model_name):
    """Normalise raw model text into objects/text/people/framing/note."""
    parsed = None
    text = raw_text.strip()
    try:
        candidate = json.loads(text)
    except (ValueError, TypeError):
        candidate = None
    if isinstance(candidate, dict):
        parsed = candidate
    if parsed is not None:
        result = {
            "objects": list(parsed.get("objects") or []),
            "text": str(parsed.get("text") or ""),
            "people": list(parsed.get("people") or []),
            "framing": str(parsed.get("framing") or ""),
        }
    else:
        result = {"objects": [], "text": text, "people": [], "framing": ""}
    result["source"] = _source_key(source)
    result["t"] = float(t)
    result["model"] = model_name
    result["note"] = "Described frame at {}s of '{}' with vision model '{}'.".format(
        float(t), _source_key(source), model_name)
    return result


def _is_not_pulled(error):
    message = str(error).lower()
    return ("not found" in message or "not pulled" in message
            or "try pulling" in message or "pull the model" in message
            or "does not exist" in message)


def _call_ollama(loaded, frame_bytes):
    """Send one frame to the Ollama vision model (caller holds the lease)."""
    images = []
    if frame_bytes:
        images.append(base64.b64encode(frame_bytes).decode("ascii"))
    client = loaded.instance
    try:
        if hasattr(client, "chat"):
            kwargs = {"model": loaded.name,
                      "messages": [{"role": "user", "content": _PROMPT}]}
            if images:
                kwargs["messages"][0]["images"] = images
            response = client.chat(**kwargs)
        elif hasattr(client, "generate"):
            kwargs = {"model": loaded.name, "prompt": _PROMPT}
            if images:
                kwargs["images"] = images
            response = client.generate(**kwargs)
        else:
            raise RuntimeError(
                "[models.vision] model '{}' client has no chat/generate method; "
                "configure [models.vision] with an Ollama backend".format(loaded.name))
    except Exception as err:
        if _is_not_pulled(err):
            raise RuntimeError(
                "[models.vision] model '{}' is not pulled: run "
                "'ollama pull {}' or change the name in [models.vision]".format(
                    loaded.name, loaded.name)) from err
        raise
    return _response_text(response)


def _describe_one(source, t):
    loaded = _resolve_vision_model()
    cache_key = ("frame", _source_key(source), float(t), loaded.name)
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    frame_bytes = _sample_frame(source, t)
    with loaded.lease():
        raw_text = _call_ollama(loaded, frame_bytes)
    result = _parse_description(raw_text, source, t, loaded.name)
    _CACHE[cache_key] = result
    return result


def describe_frame(source, t):
    """Describe the frame of *source* (asset id) at *t* seconds.

    Returns a dict with keys ``objects``, ``text``, ``people``, ``framing``
    and ``note``.  Repeat calls with the same source, *t* and resolved
    model are served from the module cache without another Ollama call.
    """
    return _describe_one(source, float(t))


def describe_range(source, start, end, n_frames=3):
    """Describe *n_frames* frames sampled evenly from *start* to *end*.

    Returns a dict with keys ``objects``, ``text``, ``people``, ``framing``
    and ``note`` (aggregated from the sampled frames), plus ``frames`` with
    each sampled frame's own description.  Repeat calls with the same
    source, range, *n_frames* and resolved model are cached.
    """
    start = float(start)
    end = float(end)
    n_frames = int(n_frames)
    if n_frames < 1:
        raise ValueError("describe_range requires n_frames >= 1")
    if end < start:
        raise ValueError("describe_range requires end >= start")
    loaded = _resolve_vision_model()
    cache_key = ("range", _source_key(source), start, end, n_frames, loaded.name)
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    if n_frames == 1:
        times = [start]
    else:
        times = [start + (end - start) * index / (n_frames - 1)
                 for index in range(n_frames)]
    frames = [describe_frame(source, t) for t in times]
    objects = []
    people = []
    for frame in frames:
        for value in frame.get("objects", []):
            if value not in objects:
                objects.append(value)
        for value in frame.get("people", []):
            if value not in people:
                people.append(value)
    result = {
        "objects": objects,
        "text": " ".join(frame.get("text", "") for frame in frames if frame.get("text")),
        "people": people,
        "framing": frames[0].get("framing", "") if frames else "",
        "source": _source_key(source),
        "start": start,
        "end": end,
        "n_frames": n_frames,
        "model": loaded.name,
        "frames": frames,
        "note": "Described {} frame(s) from {}s to {}s of '{}' with vision "
                "model '{}'.".format(n_frames, start, end,
                                     _source_key(source), loaded.name),
    }
    _CACHE[cache_key] = result
    return result
