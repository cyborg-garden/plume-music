"""Training traces: a take's logs turned into one row per bar that a model can learn from.

A take already writes everything a small model needs: ``decisions.ndjson`` is what the
band did each bar and what it read, ``cues.ndjson`` is what the player asked for,
``midi.ndjson`` is what she played on keys, and ``keep.json`` says whether she kept the
take.  This module reads those files and writes one trace per bar.  Nothing in the live
path changes, so every take a player records is already training data, and ``plume
traces`` turns a folder of them into a file.

Each trace has four parts:

- ``context``: what plume believed going into the bar (style, key, chord, section, tempo).
- ``band``: what the band chose (density, level, which roles played, the form's move).
- ``her``: what the player did, only where plume could really hear her.
- ``next`` and ``outcome``: what came after, which is what a model is asked to predict
  or what scores a choice (her next bar, a "too busy" cue soon after, a kept take).

THE RULE FROM :mod:`plume.record` HOLDS HERE TOO.  On a room mic with the band in, plume
cannot hear the player, so ``playing``, her density and her timing describe the band as
much as her.  ``her`` is None on those bars and ``her_stopped_ahead`` is None, so a model
never learns from a reading that was not about her.  Free text stays out: reasons, cue
words that are not exactly a cue plume knows, loop names and senders.  A field reaches a
trace only from the allowlist below.

Pure apart from the readers.  No audio, no device, no network.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from . import oscompat
from .realtime import CUE_SOURCES, REC_MIDI
from .record import (REC_CUES, REC_DECISIONS, REC_MANIFEST, _TooBig, _entry, _form,
                     _hears_player, _is_row, _key, _number, _read_json, _read_ndjson, _section,
                     _style, cue_name, input_route, is_take_dir, read_keep)

#: Bumped when a field changes meaning, so a dataset never mixes two.
SCHEMA = "plume.trace/1"
#: How far ahead ``outcome`` looks: one phrase of four bars.
LOOKAHEAD_BARS = 4
#: Far more takes than a shelf holds.  A folder with more is read up to this many.
MAX_TAKES = 5000
_MAX_NOTES_PER_BAR = 64
_MAX_ROLES = 16
_ROLE_CHARS = 16
#: A cue that is not exactly one plume knows.  Its words are never kept.
OTHER_CUE = "other"
#: Where a trace came from: a recorded take, or a ``plume simlead`` decision log.
SOURCE_TAKE = "take"
SOURCE_SIM = "sim"


def _round(value, places: int = 3) -> float | None:
    number = _number(value)
    return None if number is None else round(number, places)


def _bool(value) -> bool | None:
    return value if isinstance(value, bool) else None


def _roles(value) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    out = {}
    for name, level in list(value.items())[:_MAX_ROLES]:
        level = _round(level)
        if (isinstance(name, str) and 0 < len(name) <= _ROLE_CHARS
                and name.replace("_", "").isalpha() and name.islower() and level is not None):
            out[name] = level
    return out


def _chord(value) -> str | None:
    # Chords are a short fixed vocabulary.  Anything longer or odder is dropped.
    if isinstance(value, str) and 0 < len(value) <= 12 and value.replace("#", "").replace(
            "/", "").isalnum():
        return value
    return None


def _cue(value) -> str | None:
    """A cue the form applied or dropped, kept only if it is exactly a known cue."""
    return cue_name(value) if isinstance(value, str) else None


def _context(row: dict) -> dict:
    form = _form(row)
    section_idx = form.get("section_idx")
    return {
        "style": _style(row),
        "style_chosen": _bool(row.get("style_chosen")),
        "key": _key(row),
        "key_guess": _bool(row.get("key_guess")),
        "chord": _chord(row.get("chord")),
        "section": _section(row),
        "section_idx": (section_idx if isinstance(section_idx, int)
                        and not isinstance(section_idx, bool) and 0 <= section_idx < 1000
                        else None),
        "bpm": _round(row.get("bpm"), 2),
        "entry": _entry(row),
    }


def _band(row: dict) -> dict:
    form = _form(row)
    action = form.get("action")
    density = row.get("density", row.get("machine_density"))
    return {
        "density": _round(density),
        "gain_db": _round(row.get("gain_db"), 2),
        "roles": _roles(row.get("roles")),
        "action": action if isinstance(action, str) and action.isalpha() and len(action) <= 16
        else None,
        "applied_cue": _cue(form.get("applied_cue")),
        "dropped_cue": _cue(form.get("dropped_cue")),
    }


def _her_playing(row: dict) -> bool | None:
    playing = row.get("playing")
    if isinstance(playing, bool):
        return playing if row.get("playing_trusted") is not False else None
    silent = row.get("human_silent")       # a simlead row
    return (not silent) if isinstance(silent, bool) else None


def _her_density(row: dict) -> float | None:
    follow = row.get("follow")
    if isinstance(follow, dict) and "density" in follow:
        return _round(follow.get("density"), 4)
    return _round(row.get("human_density"), 4)


def _her(row: dict, notes: list[dict] | None) -> dict:
    follow = row.get("follow")
    follow = follow if isinstance(follow, dict) else {}
    pitches = None
    velocity = None
    if notes is not None:
        pitches = [n["note"] for n in notes]
        velocity = (round(sum(n["velocity"] for n in notes) / len(notes), 1) if notes else None)
    return {
        "playing": _her_playing(row),
        "density": _her_density(row),
        "follow_gain_db": _round(follow.get("gain_db"), 2),
        "offset_ms": _round(row.get("human_offset_ms"), 2),
        "notes": pitches,
        "velocity": velocity,
    }


def _clean_midi(events) -> list[dict] | None:
    """Note-ons from ``midi.ndjson``, in time order: the only MIDI a trace keeps."""
    if events is None:
        return None
    out = []
    for doc in events:
        if not isinstance(doc, dict) or doc.get("type") != "on":
            continue
        t_s, note, velocity = _number(doc.get("t_s")), doc.get("note"), doc.get("velocity")
        if (t_s is None or not isinstance(note, int) or isinstance(note, bool)
                or not 0 <= note <= 127 or not isinstance(velocity, int)
                or isinstance(velocity, bool) or not 1 <= velocity <= 127):
            continue
        out.append({"t_s": t_s, "note": note, "velocity": velocity})
    out.sort(key=lambda n: n["t_s"])
    return out


def _notes_by_bar(rows: list[dict], notes: list[dict] | None) -> dict[int, list[dict]] | None:
    """Each note-on goes to the bar whose start it follows.  Both logs use stream time."""
    if notes is None:
        return None
    out: dict[int, list[dict]] = {r["bar"]: [] for r in rows}
    k = 0
    for i, row in enumerate(rows):
        start = row["t_s"]
        end = rows[i + 1]["t_s"] if i + 1 < len(rows) else float("inf")
        while k < len(notes) and notes[k]["t_s"] < start:
            k += 1
        while k < len(notes) and notes[k]["t_s"] < end:
            if len(out[row["bar"]]) < _MAX_NOTES_PER_BAR:
                out[row["bar"]].append(notes[k])
            k += 1
    return out


def _cues_by_bar(cue_log) -> dict[int, list[dict]]:
    """Cues by the bar they arrived in.  Loop answers and senders never reach a trace."""
    out: dict[int, list[dict]] = {}
    for doc in cue_log or ():
        if not isinstance(doc, dict) or "loop" in doc or not isinstance(doc.get("text"), str):
            continue
        bar = doc.get("bar")
        if not isinstance(bar, int) or isinstance(bar, bool) or bar < 0:
            continue
        at = doc.get("at")
        source = doc.get("source")
        out.setdefault(bar, []).append({
            "cue": cue_name(doc["text"]) or OTHER_CUE,
            "at": at if at in ("now", "next-bar", "next-phrase", "next-section") else None,
            "source": source if source in CUE_SOURCES else None,
        })
    return out


def bar_traces(rows: list[dict], *, route: str, cue_log=None, midi=None,
               keep: dict | None = None, source: str = SOURCE_TAKE,
               take: str | None = None) -> list[dict]:
    """One trace per bar of ``rows``, in bar order.  Never raises on bad contents.

    ``route`` is how plume heard the player (:func:`plume.record.input_route`), or
    ``"sim"`` for a simlead log, whose player is an isolated file.
    """
    rows = sorted((r for r in rows if _is_row(r)), key=lambda r: r["bar"])
    # A bar logged twice keeps its last line, as a reader tailing the log would.
    by_bar = {r["bar"]: r for r in rows}
    rows = [by_bar[b] for b in sorted(by_bar)]
    hears = route == "sim" or _hears_player(route)
    if any(r.get("band_in_mic") for r in rows) and route == "headphones":
        hears = False                 # the band reached the mic after all
    notes = _notes_by_bar(rows, _clean_midi(midi)) if hears else None
    cues = _cues_by_bar(cue_log)
    keep = keep or {}
    kept = keep.get("kept") is True
    named = bool(keep.get("name"))
    out = []
    for i, row in enumerate(rows):
        bar = row["bar"]
        her = _her(row, None if notes is None else notes.get(bar, [])) if hears else None
        ahead = rows[i + 1:i + 1 + LOOKAHEAD_BARS]
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        cues_ahead = [c["cue"] for r in ahead for c in cues.get(r["bar"], ())]
        stopped = None
        if hears and her is not None and her["playing"] is True and ahead:
            stopped = any(_her_playing(r) is False for r in ahead)
        out.append({
            "schema": SCHEMA,
            "source": source,
            "take": take,
            "bar": bar,
            "t_s": _round(row["t_s"]),
            "input": route,
            "hears_her": hears,
            "context": _context(row),
            "band": _band(row),
            "her": her,
            "cues": cues.get(bar, []),
            "next": None if nxt is None else {
                "bar": nxt["bar"],
                "chord": _chord(nxt.get("chord")),
                "section": _section(nxt),
                "band_density": _round(nxt.get("density", nxt.get("machine_density"))),
                "her_playing": _her_playing(nxt) if hears else None,
                "her_density": _her_density(nxt) if hears else None,
            },
            "outcome": {
                "cues_ahead": cues_ahead,
                "her_stopped_ahead": stopped,
                "take_kept": kept,
                "take_named": named,
            },
        })
    return out


def _is_regular(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def take_traces(take_dir) -> tuple[list[dict], str | None]:
    """The traces of one take folder, and why there are none when there are none."""
    take_dir = Path(take_dir)
    try:
        rows = _read_ndjson(take_dir / REC_DECISIONS, keep=_is_row) or []
    except _TooBig:
        return [], "its decision log is too big to read"
    if not rows:
        return [], "no bars were logged"
    try:
        cue_log = _read_ndjson(take_dir / REC_CUES, keep=lambda d: isinstance(d, dict))
    except _TooBig:
        cue_log = None
    try:
        midi = _read_ndjson(take_dir / REC_MIDI, keep=lambda d: isinstance(d, dict))
    except _TooBig:
        midi = None
    route = input_route(_read_json(take_dir / REC_MANIFEST))
    return bar_traces(rows, route=route, cue_log=cue_log, midi=midi,
                      keep=read_keep(take_dir), take=take_dir.name), None


def sim_traces(log_path) -> tuple[list[dict], str | None]:
    """The traces of a ``plume simlead --decisions`` log."""
    log_path = Path(log_path)
    try:
        rows = _read_ndjson(log_path, keep=_is_row)
    except _TooBig:
        return [], "the log is too big to read"
    if not rows:
        return [], "no bars in the log"
    return bar_traces(rows, route="sim", source=SOURCE_SIM, take=log_path.stem), None


def find_takes(path) -> list[Path]:
    """``path`` itself if it is a take, else the take folders directly inside it."""
    path = Path(path)
    if is_take_dir(path):
        return [path]
    found = []
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name)
    except OSError:
        return []
    for entry in entries:
        if entry.is_dir(follow_symlinks=False) and is_take_dir(Path(entry.path)):
            found.append(Path(entry.path))
            if len(found) >= MAX_TAKES:
                break
    return found


def collect(paths) -> dict:
    """Every trace under ``paths``, with a line per source on what it gave."""
    traces: list[dict] = []
    sources: list[dict] = []
    for raw in paths:
        path = Path(raw)
        if _is_regular(path) and path.suffix == ".ndjson":
            got, why = sim_traces(path)
            sources.append({"path": str(path), "kind": SOURCE_SIM, "bars": len(got), "skipped": why})
            traces.extend(got)
            continue
        takes = find_takes(path)
        if not takes:
            sources.append({"path": str(path), "kind": None, "bars": 0,
                            "skipped": "not a take folder, a folder of takes or a simlead log"})
        for take in takes:
            got, why = take_traces(take)
            sources.append({"path": str(take), "kind": SOURCE_TAKE, "bars": len(got),
                            "heard_bars": sum(1 for t in got if t["hears_her"]),
                            "skipped": why})
            traces.extend(got)
    return {"traces": traces, "sources": sources}


def write_ndjson(traces: list[dict], out_path) -> None:
    """One trace per line, readable by its owner only: it is a record of her playing."""
    fd = oscompat.open_private(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    oscompat.fchmod_private(fd)          # a file that was there keeps no wider mode
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for trace in traces:
            fh.write(json.dumps(trace, sort_keys=True) + "\n")
