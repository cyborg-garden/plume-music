"""Two lines on the live take screen about her input: an overload, said plainly and
early with the one control to turn, and marked fixed once it is; and her instrument
sitting out of tune with standard pitch, said once.  The band is never retuned.

All input here is synthetic.  Nothing opens a device or makes a sound: the guard and
the watch are fed arrays, and the one take run below uses the fake device.
"""
from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from plume import guitake, inputguard, realtime, tuning
from plume.inputguard import (OVERLOAD_DIRECT_LINE, OVERLOAD_FIXED_LINE, OVERLOAD_MIC_LINE,
                              InputGuard)
from plume.tuning import TuningWatch, tuning_line
from test_input_guard import _hot, _lead, _live_rows, plucks, strums

SR = realtime.SR

# ------------------------------------------------------------------ what the page says


def _page(row, mode="direct", **take):
    t = SimpleNamespace(phase="playing", row={"bar": 9, **row}, stop_asked=False,
                        route=SimpleNamespace(mode=mode), **take)
    return guitake.TakeRunner._hint(t, 0.0)


def test_an_overload_names_the_gain_knob_on_an_interface_and_the_system_level_on_a_mic():
    assert _page({"input_fault": "overload"}, "direct") == OVERLOAD_DIRECT_LINE
    assert _page({"input_fault": "overload"}, "room") == OVERLOAD_MIC_LINE
    assert "gain knob on your interface down" in OVERLOAD_DIRECT_LINE
    assert "sound settings" in OVERLOAD_MIC_LINE and "interface" not in OVERLOAD_MIC_LINE


def test_a_fixed_overload_says_so_and_a_cleared_one_says_nothing():
    assert _page({"input_fault": "overload", "input_fixed": True}) == OVERLOAD_FIXED_LINE
    assert _page({"input_fault": None, "input_fixed": False}) is None


def test_a_clean_in_tune_input_says_nothing():
    assert _page({"input_fault": None, "input_fixed": False, "tuning_cents": None}) is None


def test_her_tuning_is_said_and_goes_when_the_row_drops_it():
    assert _page({"tuning_cents": 31}) == "You're about a third of a semitone sharp. Tune down a little."
    assert _page({"tuning_cents": -19}) == "You're about a fifth of a semitone flat. Tune up a little."
    assert _page({"tuning_cents": None}) is None


def test_a_broken_input_is_said_before_her_tuning():
    assert _page({"input_fault": "overload", "tuning_cents": 31}) == OVERLOAD_DIRECT_LINE
    assert _page({"input_fault": "buzz", "tuning_cents": 31}) == inputguard.BUZZ_LINE
    assert _page({"tuning_cents": 31, "fade_db": -6.0}) is None, "not while the band fades out"


def test_the_bridge_passes_the_new_row_fields_to_the_page():
    assert {"input_fixed", "tuning_cents"} <= set(guitake._ROW_FIELDS)


@pytest.mark.parametrize("cents,size,way,turn", [(18, "a fifth", "sharp", "down"),
                                                 (27, "a third", "sharp", "down"),
                                                 (-35, "a third", "flat", "up")])
def test_the_tuning_words(cents, size, way, turn):
    line = tuning_line(cents)
    assert size in line and way in line and f"Tune {turn}" in line
    assert len(line) <= 80


@pytest.mark.parametrize("cents", [40, -40, 46, -49])
def test_far_out_gives_no_direction(cents):
    """Near half a semitone a reading wraps (60 sharp reads as 40 flat), so no way to
    turn is said that could be the wrong one."""
    line = tuning_line(cents)
    assert "far out of tune" in line
    assert not any(w in line for w in ("sharp", "flat", "Tune up", "Tune down"))


# ------------------------------------------------------------------ the overload, early and fixed


def _seconds(guard, x, step=1024):
    """Feed ``x``; the seconds into it at which the fault first stands, or None."""
    for i in range(0, len(x), step):
        guard.feed(x[i:i + step])
        if guard.fault == "overload":
            return i / SR
    return None


def test_sustained_clipping_is_said_within_two_seconds():
    guard = InputGuard(SR)
    guard.feed(strums(4.0, peak_db=-12.0))                    # clean playing first
    at = _seconds(guard, _hot(strums(6.0, peak_db=-3.0)))
    assert at is not None and at <= 2.0
    assert not guard.overload_fixed


def test_the_overload_reads_as_fixed_soon_after_the_gain_comes_down_then_clears():
    guard = InputGuard(SR)
    guard.feed(_hot(strums(6.0, peak_db=-3.0)))
    assert guard.fault == "overload" and not guard.overload_fixed
    guard.feed(strums(inputguard.OVERLOAD_FIXED_S - 1.0, peak_db=-12.0))
    assert not guard.overload_fixed, "not in the gap between two hot strums"
    guard.feed(strums(2.0, peak_db=-12.0))
    assert guard.fault == "overload" and guard.overload_fixed
    guard.feed(strums(inputguard.OVERLOAD_CLEAR_S, peak_db=-12.0))
    assert guard.fault is None and not guard.overload_fixed


def test_clipping_again_after_it_read_as_fixed_is_said_again():
    guard = InputGuard(SR)
    guard.feed(_hot(strums(6.0, peak_db=-3.0)))
    guard.feed(strums(inputguard.OVERLOAD_FIXED_S + 2.0, peak_db=-12.0))
    assert guard.overload_fixed
    guard.feed(_hot(strums(2.0, peak_db=-3.0)))
    assert guard.fault == "overload" and not guard.overload_fixed


def _fixed_turns(guard, x, step=SR // 2):
    """How often the page's line turns to "fine now" while ``x`` is fed."""
    turns, was = 0, guard.overload_fixed
    for i in range(0, len(x), step):
        guard.feed(x[i:i + step])
        turns += guard.overload_fixed and not was
        was = guard.overload_fixed
    return turns


def test_clipping_on_and_off_stays_one_overload_and_never_flips_to_fine():
    # Two hot seconds, then ten clean, over and over: what a take that flapped did.
    guard = InputGuard(SR)
    spell = np.concatenate([_hot(strums(2.0, peak_db=-3.0)), strums(10.0, peak_db=-12.0)])
    assert _fixed_turns(guard, np.tile(spell, 6)) == 0
    assert guard.fault == "overload"


def test_fine_now_is_said_at_most_once_a_minute():
    guard = InputGuard(SR)
    hot, clean = _hot(strums(3.0, peak_db=-3.0)), strums(20.0, peak_db=-12.0)
    x = np.concatenate([hot, clean, hot[:SR], clean])      # fine, clips again, clean again
    assert _fixed_turns(guard, x) == 1
    assert guard.fault == "overload" and not guard.overload_fixed, \
        "the second clean stretch inside the minute stays an overload"


def test_a_clean_input_is_never_fixed_or_faulted():
    guard = InputGuard(SR)
    guard.feed(strums(20.0, peak_db=-6.0))
    assert guard.fault is None and not guard.overload_fixed


# ------------------------------------------------------------------ her tuning

#: D major, low to high: the notes of a tune, played one at a time.
D_MAJOR = [146.83, 164.81, 185.0, 196.0, 220.0, 246.94, 277.18, 293.66]


def _tune(seconds, cents, seed=0):
    ratio = 2.0 ** (cents / 1200.0)
    return plucks(seconds, [f * ratio for f in D_MAJOR], every_s=0.4, decay=1.5,
                  peak_db=-12.0, seed=seed)


def _watch(x, w=None, **kw):
    w = TuningWatch(SR) if w is None else w
    first = None
    for i in range(0, len(x), 2048):
        w.feed(x[i:i + 2048], **kw)
        if first is None and w.cents is not None:
            first = i / SR
    return w, first


@pytest.mark.parametrize("cents", [30.0, -30.0, 20.0])
def test_a_steadily_detuned_instrument_is_said_in_the_first_bars(cents):
    w, first = _watch(_tune(14.0, cents))
    assert w.cents is not None and abs(w.cents - cents) <= 4.0
    assert first is not None and first <= 10.0
    assert ("sharp" in tuning_line(w.cents)) == (cents > 0)


@pytest.mark.parametrize("cents", [0.0, 8.0, -10.0])
def test_an_instrument_in_tune_says_nothing(cents):
    w, _ = _watch(_tune(20.0, cents))
    assert w.cents is None
    assert w.measured is not None and abs(w.measured - cents) <= 4.0, "it did measure"


def test_strummed_chords_in_tune_say_nothing():
    w, _ = _watch(strums(20.0, peak_db=-12.0))
    assert w.cents is None


def test_once_she_retunes_the_line_goes_and_is_not_said_again():
    w, _ = _watch(_tune(14.0, 30.0))
    assert w.cents is not None
    w, _ = _watch(_tune(16.0, 0.0, seed=1), w)
    assert w.cents is None
    w, _ = _watch(_tune(16.0, 30.0, seed=2), w)
    assert w.cents is None, "said once per take"


def test_the_line_leaves_on_its_own_and_the_count_in_is_not_counted():
    w, _ = _watch(_tune(14.0, 30.0), waiting=True)
    assert w.cents is not None
    w, _ = _watch(_tune(tuning.SHOW_S - 4.0, 30.0, seed=1), w)
    assert w.cents is not None, "its time starts at the first bar, when the page can show it"
    w, _ = _watch(_tune(8.0, 30.0, seed=2), w)
    assert w.cents is None


def test_nothing_is_read_from_input_that_is_not_hers_alone():
    w, _ = _watch(_tune(20.0, 30.0), hers=False)
    assert w.cents is None and w.measured is None


def test_quiet_input_and_silence_say_nothing():
    w, _ = _watch(np.zeros(SR * 20, dtype=np.float32))
    assert w.cents is None and w.measured is None


def test_a_mic_is_read_only_while_the_band_is_silent():
    w = TuningWatch(SR)
    x = _tune(14.0, 30.0)
    band = np.full(2048, 0.1, dtype=np.float32)
    for i in range(0, len(x), 2048):
        realtime.heed_tuning(w, x[i:i + 2048], band, hers=False, waiting=False)
    assert w.measured is None
    for i in range(0, len(x), 2048):
        realtime.heed_tuning(w, x[i:i + 2048], np.zeros(2048, np.float32), hers=False,
                             waiting=False)
    assert w.cents is not None


def _hum(seconds, base, level_db=-30.0):
    """Mains hum with its low harmonics: a grounding fault, no note played."""
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * base * k * t) / k for k in range(1, 8))
    return (x / np.max(np.abs(x)) * 10.0 ** (level_db / 20.0)).astype(np.float32)


@pytest.mark.parametrize("base", [50.0, 60.0])
def test_hum_alone_is_not_read_as_her_tuning(base):
    w, _ = _watch(_hum(20.0, base))
    assert w.cents is None and w.measured is None


@pytest.mark.parametrize("base", [50.0, 60.0])
def test_hum_under_an_in_tune_instrument_says_nothing(base):
    w, _ = _watch((_tune(20.0, 0.0) + _hum(20.0, base, -20.0)).astype(np.float32))
    assert w.cents is None
    assert w.measured is not None and abs(w.measured) <= 6.0


def test_nothing_read_while_the_input_buzzes_shows_later():
    w = TuningWatch(SR)
    x = _tune(16.0, 30.0)
    for i in range(0, len(x), 2048):
        w.feed(x[i:i + 2048], buzz=True)
    assert w.cents is None
    x = _tune(3.0, 30.0, seed=1)
    for i in range(0, len(x), 2048):
        w.feed(x[i:i + 2048])
    assert w.cents is None, "too little since the buzz to say anything"


def test_the_line_leaves_on_its_own_in_a_take_without_a_count(tmp_path, monkeypatch,
                                                               plume_registry):
    """A take started without --tap-start: its first bar must start the line's time."""
    monkeypatch.setattr(tuning, "MIN_LOOKS", 10)
    monkeypatch.setattr(tuning, "MIN_SPAN_S", 0.5)
    monkeypatch.setattr(tuning, "SHOW_S", 3.0)
    rows = _live_rows(tmp_path, monkeypatch, _lead, _tune(9.0, 30.0), direct=True)
    said = [r["tuning_cents"] for r in rows]
    assert any(c is not None for c in said), [(r["tuning_cents"], r["tuning_measured"]) for r in rows]
    first = next(i for i, c in enumerate(said) if c is not None)
    assert said[-1] is None and first < len(said) - 1, said


# ------------------------------------------------------------------ the band stays at standard pitch


def test_the_band_never_reads_her_tuning():
    """The watch's reading goes to the take's log and the page, and nowhere else: no
    line of the take passes it to anything that makes the band's notes."""
    src = inspect.getsource(realtime.lead)
    uses = [n for n in ast.walk(ast.parse(src.lstrip()))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "tuning"]
    assert {u.attr for u in uses} == {"cents", "measured"}
    for name in ("duet", "compose", "synths", "roles", "midiout", "engine"):
        mod = __import__(f"plume.{name}", fromlist=["_"])
        assert "tuning_cents" not in inspect.getsource(mod)
        assert "TuningWatch" not in inspect.getsource(mod)


def test_a_take_logs_the_new_fields_on_every_bar(tmp_path, monkeypatch, plume_registry):
    rows = _live_rows(tmp_path, monkeypatch, _lead, _hot(strums(9.0, peak_db=-3.0)))
    assert rows
    assert all(isinstance(r.get("input_fixed"), bool) for r in rows)
    assert all("tuning_cents" in r and "tuning_measured" in r for r in rows)
    assert any(r["input_fault"] == "overload" for r in rows)


def test_the_take_feed_carries_both_lines_to_the_bridge(tmp_path):
    """The bridge reads rows through ``watch.Listener``: a field it drops never reaches
    the page, however right the take's log is."""
    import json

    from plume.watch import Listener
    from test_watch import session
    d = session(tmp_path, playing=lambda b: 0.2, bars=1)
    row = json.loads((d / "decisions.ndjson").read_text().splitlines()[1])
    row.update(input_fault="overload", input_fixed=True, tuning_cents=31)
    (d / "decisions.ndjson").write_text('{"kind": "manifest"}\n' + json.dumps(row) + "\n")
    doc = Listener(d, every=1).poll()[0]
    assert doc["input_fixed"] is True and doc["tuning_cents"] == 31
    shown = {k: v for k, v in doc.items() if k in guitake._ROW_FIELDS}
    assert _page(shown) == OVERLOAD_FIXED_LINE
    assert _page({**shown, "input_fault": None}) == tuning_line(31)
