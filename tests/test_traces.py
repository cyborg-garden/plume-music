"""Training traces: one row per bar, and only what plume really knew.

The fixture rows carry the mic-derived text real rows carry (``record_fixture``), so the
allowlist is tested against the text it exists to keep out.  No audio is involved.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

from plume import cli, realtime, traces
from record_fixture import POISON, cue_line, landed, make_row, song, write_take


def _manifest(folder, source):
    doc = json.loads((folder / realtime.REC_MANIFEST).read_text())
    doc["input"] = {"source": source}
    (folder / realtime.REC_MANIFEST).write_text(json.dumps(doc))


def _direct_take(tmp_path, rows, **kw):
    folder = write_take(tmp_path / "take1", rows, **kw)
    _manifest(folder, "direct")
    return folder


def test_a_room_mic_take_says_nothing_about_her(tmp_path):
    rows = song(24, cues={12: landed("busier")})
    folder = write_take(tmp_path / "t", rows, cues=[cue_line("busier", 10, 60.0)])
    _manifest(folder, "room")
    got, why = traces.take_traces(folder)
    assert why is None and len(got) == 24
    assert all(t["hears_her"] is False and t["her"] is None for t in got)
    assert all(t["outcome"]["her_stopped_ahead"] is None for t in got)
    assert all(t["next"] is None or t["next"]["her_density"] is None for t in got)
    text = json.dumps(got)
    for bad in POISON:
        assert bad not in text, f"{bad!r} reached a trace"


def test_an_older_take_that_does_not_say_how_it_heard_is_treated_as_a_room_mic(tmp_path):
    folder = write_take(tmp_path / "t", song(8))
    got, _ = traces.take_traces(folder)
    assert {t["input"] for t in got} == {"unknown"}
    assert not any(t["hears_her"] for t in got)


def test_a_direct_take_keeps_what_she_did_and_what_came_next(tmp_path):
    rows = [make_row(b, playing=b < 6, density=0.2 + 0.1 * b) for b in range(8)]
    folder = _direct_take(tmp_path, rows)
    got, _ = traces.take_traces(folder)
    first = got[0]
    assert first["hears_her"] is True
    assert first["her"]["playing"] is True
    assert first["band"]["density"] == pytest.approx(0.2)
    assert first["next"]["band_density"] == pytest.approx(0.3)
    assert first["next"]["her_playing"] is True
    # Bar 2 looks four bars ahead (3 to 6) and bar 6 is where she stops.
    assert got[2]["outcome"]["her_stopped_ahead"] is True
    assert got[0]["outcome"]["her_stopped_ahead"] is False
    assert got[-1]["next"] is None
    assert got[0]["context"]["key"] == "F major" and got[0]["context"]["chord"] == "Fmaj7"


def test_an_untrusted_playing_reading_is_left_out(tmp_path):
    rows = [make_row(b) for b in range(3)]
    rows[1]["playing_trusted"] = False
    got, _ = traces.take_traces(_direct_take(tmp_path, rows))
    assert got[0]["her"]["playing"] is True
    assert got[1]["her"]["playing"] is None


def test_cues_keep_only_known_words_and_never_the_sender(tmp_path):
    rows = [make_row(b) for b in range(8)]
    cues = [cue_line("busier", 1, 10.0),
            dict(cue_line("play it like my friend Sam does", 2, 15.0), sender="someone"),
            dict(cue_line("record", 3, 20.0), loop={"op": "record"})]
    got, _ = traces.take_traces(_direct_take(tmp_path, rows, cues=cues))
    assert got[1]["cues"] == [{"cue": "busier", "at": "next-phrase", "source": "gui"}]
    assert got[2]["cues"] == [{"cue": traces.OTHER_CUE, "at": "next-phrase", "source": "gui"}]
    assert got[3]["cues"] == []
    assert got[0]["outcome"]["cues_ahead"] == ["busier", traces.OTHER_CUE]
    text = json.dumps(got)
    assert "Sam" not in text and "someone" not in text


def test_applied_cues_are_kept_only_when_they_are_exactly_a_cue(tmp_path):
    rows = [make_row(0, applied="busier"), make_row(1, applied="go to the bit my ex wrote")]
    got, _ = traces.take_traces(_direct_take(tmp_path, rows))
    assert got[0]["band"]["applied_cue"] == "busier"
    assert got[1]["band"]["applied_cue"] is None


def test_notes_on_keys_land_in_the_bar_they_were_played_in(tmp_path):
    rows = [make_row(b, t_s=10.0 + 4.0 * b) for b in range(3)]
    folder = _direct_take(tmp_path, rows)
    midi = [{"t_s": 9.0, "type": "on", "note": 50, "velocity": 90, "channel": 0},
            {"t_s": 10.5, "type": "on", "note": 60, "velocity": 80, "channel": 0},
            {"t_s": 11.0, "type": "off", "note": 60, "channel": 0},
            {"t_s": 14.2, "type": "on", "note": 64, "velocity": 100, "channel": 0},
            {"t_s": 15.0, "type": "on", "note": 300, "velocity": 100, "channel": 0}]
    (folder / realtime.REC_MIDI).write_text("".join(json.dumps(m) + "\n" for m in midi))
    got, _ = traces.take_traces(folder)
    assert [t["her"]["notes"] for t in got] == [[60], [64], []]
    assert got[0]["her"]["velocity"] == 80.0
    assert got[2]["her"]["velocity"] is None


def test_a_take_with_no_keys_has_no_notes_rather_than_none_played(tmp_path):
    got, _ = traces.take_traces(_direct_take(tmp_path, [make_row(0)]))
    assert got[0]["her"]["notes"] is None


def test_a_kept_and_named_take_says_so_without_the_name(tmp_path):
    folder = _direct_take(tmp_path, [make_row(0), make_row(1)])
    (folder / realtime.REC_KEEP).write_text(json.dumps({"kept": True, "name": "for my sister"}))
    got, _ = traces.take_traces(folder)
    assert got[0]["outcome"]["take_kept"] is True and got[0]["outcome"]["take_named"] is True
    assert "sister" not in json.dumps(got)


def test_a_bar_logged_twice_keeps_its_last_line(tmp_path):
    rows = [make_row(0, density=0.1), make_row(0, density=0.9), make_row(1)]
    got, _ = traces.take_traces(_direct_take(tmp_path, rows))
    assert [t["bar"] for t in got] == [0, 1]
    assert got[0]["band"]["density"] == pytest.approx(0.9)


def test_bad_lines_and_odd_values_do_not_stop_a_take(tmp_path):
    folder = _direct_take(tmp_path, [make_row(0), make_row(1)])
    with open(folder / realtime.REC_DECISIONS, "a", encoding="utf-8") as fh:
        fh.write('{"bar": 2, "t_s": 30.0, "density": NaN, "roles": {"Kick!": 1, "hat": "x"}}\n')
        fh.write('{"bar": 3, "t_s"')
    got, _ = traces.take_traces(folder)
    assert [t["bar"] for t in got] == [0, 1, 2]
    assert got[2]["band"]["density"] is None
    assert got[2]["band"]["roles"] == {}


def test_a_folder_with_no_bars_says_why(tmp_path):
    folder = write_take(tmp_path / "t", [])
    assert traces.take_traces(folder) == ([], "no bars were logged")


def test_a_simlead_log_counts_as_heard(tmp_path):
    log = tmp_path / "duet.ndjson"
    lines = [{"bar": b, "t_s": 2.0 * b, "machine_density": 0.5, "human_density": 0.25,
              "human_silent": b == 2, "key": "A minor", "chord": "Am",
              "form": {"section_idx": 0, "action": "hold"}} for b in range(4)]
    log.write_text("".join(json.dumps(x) + "\n" for x in lines))
    got, why = traces.sim_traces(log)
    assert why is None and {t["source"] for t in got} == {traces.SOURCE_SIM}
    assert got[0]["hears_her"] is True
    assert got[0]["band"]["density"] == pytest.approx(0.5)
    assert got[0]["her"]["density"] == pytest.approx(0.25)
    assert got[0]["outcome"]["her_stopped_ahead"] is True


def test_a_shelf_is_read_take_by_take(tmp_path):
    shelf = tmp_path / "shelf"
    write_take(shelf / "a", song(4))
    write_take(shelf / "b", song(6))
    (shelf / "notes").mkdir()
    got = traces.collect([shelf])
    assert len(got["traces"]) == 10
    assert [s["bars"] for s in got["sources"]] == [4, 6]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_the_cli_writes_a_file_only_its_owner_can_read(tmp_path, capsys):
    folder = _direct_take(tmp_path, [make_row(b) for b in range(5)])
    out = tmp_path / "traces.ndjson"
    out.write_text("old")
    os.chmod(out, 0o644)
    assert cli.main(["traces", str(folder), "--out", str(out), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bars"] == 5 and payload["heard_bars"] == 5
    lines = out.read_text().splitlines()
    assert len(lines) == 5 and json.loads(lines[0])["schema"] == traces.SCHEMA
    assert os.stat(out).st_mode & 0o777 == 0o600


def test_the_cli_writes_nothing_without_out_and_fails_on_nothing_found(tmp_path, capsys):
    folder = write_take(tmp_path / "t", song(3))
    assert cli.main(["traces", str(folder)]) == 0
    assert "add --out FILE" in capsys.readouterr().out
    assert list(tmp_path.glob("*.ndjson")) == []
    assert cli.main(["traces", str(tmp_path / "missing")]) == 1
