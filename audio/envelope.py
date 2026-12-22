"""A1932: volume keyframes and fades for audio clips.

Plain filter-string helpers following the style of ``audio/duck.py``:
``interpolate_db`` / ``gain_at`` evaluate a sorted list of
``(time_seconds, db)`` keyframes in Python, while ``set_volume`` / ``fade``
return ffmpeg ``volume`` / ``afade`` filter fragments whose output is
labelled after the ``target`` argument.
"""

MUSIC_BED_DEFAULTS = {"fade_in_s": 0.5, "fade_out_s": 1.5}


def _label(value: str) -> str:
    """Return an FFmpeg label with exactly one pair of brackets."""
    return value if value.startswith("[") and value.endswith("]") else f"[{value}]"


def _fmt(value: float) -> str:
    return f"{float(value):g}"


def interpolate_db(keyframes, t):
    """Linearly interpolate the dB value at *t* between sorted keyframes.

    Times below the first keyframe clamp to its dB and times above the
    last keyframe clamp to its dB; a single keyframe is constant.
    """
    if not keyframes:
        raise ValueError("keyframes must contain at least one (time, db) pair")
    pairs = [(float(time), float(db)) for time, db in keyframes]
    if len(pairs) == 1:
        return pairs[0][1]
    if t <= pairs[0][0]:
        return pairs[0][1]
    if t >= pairs[-1][0]:
        return pairs[-1][1]
    for first, last in zip(pairs, pairs[1:]):
        first_t, first_db = first
        last_t, last_db = last
        if first_t <= t <= last_t:
            return first_db + (last_db - first_db) * ((t - first_t) / (last_t - first_t))
    return pairs[-1][1]


def gain_at(keyframes, t):
    """Return the linear gain corresponding to the dB at *t*."""
    return 10 ** (interpolate_db(keyframes, t) / 20)


def _volume_expression(keyframes) -> str:
    """FFmpeg ``t`` expression for the gain of *keyframes* at frame time."""
    if not keyframes:
        raise ValueError("keyframes must contain at least one (time, db) pair")
    pairs = [(float(time), float(db)) for time, db in keyframes]
    if len(pairs) == 1:
        return f"pow(10,{_fmt(pairs[0][1])}/20)"
    # Build the dB expression inside-out, clamping above the last keyframe.
    db_expr = _fmt(pairs[-1][1])
    for (first_t, first_db), (last_t, last_db) in reversed(list(zip(pairs, pairs[1:]))):
        db_expr = (
            f"if(lt(t,{_fmt(last_t)}),"
            f"{_fmt(first_db)}+({_fmt(last_db)}-({_fmt(first_db)}))*"
            f"((t-({_fmt(first_t)}))/({_fmt(last_t)}-({_fmt(first_t)}))),{db_expr})"
        )
    return f"pow(10,{db_expr}/20)"


def set_volume(target, keyframes):
    """Return a per-frame ``volume`` filter for *keyframes*.

    The filter is evaluated per frame (``eval=frame``) and its output is
    labelled after *target*.
    """
    return f"volume='{_volume_expression(keyframes)}':eval=frame{_label(str(target))}"


def fade(target, in_s=None, out_s=None, curve="tri", duration=None):
    """Return ``afade`` filters for the given fade-in / fade-out durations.

    When both durations are ``None`` the ``MUSIC_BED_DEFAULTS`` music-bed
    defaults apply; a single ``None`` means no fade on that side. Both
    durations of 0 return ``""``. The output of the last filter is labelled
    after *target*.

    A1968: *duration* is the clip's own audio length in seconds. When it is
    given the fade-out is anchored at ``max(0, duration - out_s)`` so a
    ``afade=t=out`` never silences a longer clip from its head; without it
    the fade-out keeps the historical "from the end of the stream" form.
    """
    if in_s is None and out_s is None:
        in_s = MUSIC_BED_DEFAULTS["fade_in_s"]
        out_s = MUSIC_BED_DEFAULTS["fade_out_s"]
    if in_s is None:
        in_s = 0
    if out_s is None:
        out_s = 0
    in_s = float(in_s or 0)
    out_s = float(out_s or 0)
    if in_s == 0 and out_s == 0:
        return ""
    parts = []
    if in_s > 0:
        parts.append(f"afade=t=in:st=0:d={_fmt(in_s)}:c={curve}")
    if out_s > 0:
        if duration is None:
            out_start = 0.0
        else:
            out_start = max(0.0, float(duration) - out_s)
        parts.append(f"afade=t=out:st={_fmt(out_start)}:d={_fmt(out_s)}:c={curve}")
    return ",".join(parts) + _label(str(target))
