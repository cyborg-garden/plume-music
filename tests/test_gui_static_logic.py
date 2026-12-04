"""The page's pure logic, run in Node.  No browser, no page, no sound.

Skipped where Node is missing, since plume itself has no JavaScript toolchain.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from plume import gui

STATIC = Path(gui.__file__).with_name("gui_static")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def run_js(tmp_path, *names, body: str):
    """Import static modules, under .mjs names so Node reads them as modules."""
    imports = []
    for name in names:
        shutil.copy(STATIC / f"{name}.js", tmp_path / f"{name}.mjs")
        imports.append(f"import * as {name} from './{name}.mjs';")
    script = tmp_path / "run.mjs"
    script.write_text("\n".join(imports) + f"\nconsole.log(JSON.stringify((() => {{ {body} }})()));\n")
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=120, check=True)
    return json.loads(done.stdout)


def boxes(tmp_path, xs):
    return run_js(tmp_path, "layout", body=f"return layout.hitBoxes({json.dumps(xs)});")


def test_events_on_one_bar_each_get_their_own_target(tmp_path):
    out = boxes(tmp_path, [100.0, 500.0, 500.0, 500.0, 900.0])
    same = out[1:4]
    assert all(b["width"] >= 8 for b in same)
    for a, b in zip(same, same[1:]):
        assert a["left"] + a["width"] <= b["left"] + 1e-6, "one target covers another"
    assert same[0]["left"] <= 500.0 <= same[-1]["left"] + same[-1]["width"]


def test_targets_never_overlap_in_a_crowd(tmp_path):
    xs = [float(i * 3) for i in range(30)]
    out = boxes(tmp_path, xs)
    for a, b in zip(out, out[1:]):
        assert a["left"] + a["width"] <= b["left"] + 1e-6


def test_a_lone_event_has_a_usable_target_around_its_line(tmp_path):
    only = boxes(tmp_path, [300.0])[0]
    assert only["width"] == 24 and only["left"] == 288


@pytest.mark.parametrize("key,at,count,want", [
    ("ArrowRight", 0, 3, 1), ("ArrowRight", 2, 3, 2), ("ArrowLeft", 0, 3, 0), ("ArrowLeft", 2, 3, 1),
    ("Home", 2, 3, 0), ("End", 0, 3, 2), ("a", 1, 3, -1), ("Tab", 1, 3, -1)])
def test_arrow_keys_walk_the_strip(tmp_path, key, at, count, want):
    assert run_js(tmp_path, "layout", body=f"return layout.nextIndex('{key}', {at}, {count});") == want


def test_no_stone_hovers_over_its_own_ground(tmp_path):
    """Seeds that once floated, and many more, at the heights where it showed."""
    out = run_js(tmp_path, "stone", body="""
      const bad = [];
      const seeds = [291, 1455, 2037, 3686]; for (let s = 0; s < 1500; s++) seeds.push(s);
      for (const seed of seeds) for (const height of [0.42, 0.7, 0.98]) {
        const r = stone.rng(seed * 13 + 5);
        const b = stone.blockPlanes({ height, seed }, r);
        for (let f = -0.4; f <= 0.4; f += 0.05) {
          const x = f * b.w, y = 0.01;
          let z = Infinity;
          for (const P of b.planes) z = Math.min(z, P.a * x + P.b * y + P.c);
          if (z <= 0) { bad.push([seed, height, f]); break; }
        }
      }
      return bad;""")
    assert out == []


def test_a_hairline_breaks_only_where_a_label_sits(tmp_path):
    label = {"left": 100, "right": 200, "top": 40, "bottom": 54}
    def spans(x, top=0, bottom=300):
        return run_js(tmp_path, "layout",
                      body=f"return layout.lineSpans({top}, {bottom}, {x}, {json.dumps([label])});")
    assert spans(50) == [[0, 300]]
    assert spans(150) == [[0, 40], [54, 300]]
    assert spans(150, top=45) == [[54, 300]]
    assert spans(150, top=60) == [[60, 300]]
    assert spans(150, bottom=30) == [[0, 30]]


def test_two_labels_can_both_break_one_hairline(tmp_path):
    labels = [{"left": 0, "right": 9, "top": 10, "bottom": 20}, {"left": 0, "right": 9, "top": 30, "bottom": 40}]
    out = run_js(tmp_path, "layout", body=f"return layout.lineSpans(0, 50, 5, {json.dumps(labels)});")
    assert out == [[0, 10], [20, 30], [40, 50]]


@pytest.mark.parametrize("came_by_link,pinned,address,want", [
    (True, "abc", "", "#/take/abc"),     # the link the player opened
    (False, "abc", "", None),            # a reload of the shelf stays on the shelf
    (True, "abc", "#/take/def", None),   # an address wins
    (True, None, "", None),
])
def test_only_the_first_load_jumps_to_the_pinned_take(tmp_path, came_by_link, pinned, address, want):
    args = ", ".join(json.dumps(v) for v in (came_by_link, pinned, address))
    assert run_js(tmp_path, "session", body=f"return session.pinnedRoute({args});") == want


@pytest.mark.parametrize("address,want", [
    ("", {"name": "home"}), ("#/", {"name": "home"}), ("#/takes", {"name": "takes"}),
    ("#/live", {"name": "live"}), ("#/take/0123456789abcdef", {"name": "take", "id": "0123456789abcdef"}),
    ("#/take/nothex", {"name": "home"}), ("#/take/0123456789abcdef/x", {"name": "home"}), ("#k=ab", {"name": "home"}),
    ("#/settings", {"name": "settings"}), ("#/settings/connectors", {"name": "settings", "section": "connectors"}),
    ("#/settings/connectors/", {"name": "home"}), ("#/settings/Connectors", {"name": "home"}),
    ("#/settings/other", {"name": "home"}), ("#/settings/connectors/x", {"name": "home"}),
])
def test_an_address_names_one_screen(tmp_path, address, want):
    assert run_js(tmp_path, "session", body=f"return session.routeOf({json.dumps(address)});") == want


def live_js(tmp_path, expr):
    return run_js(tmp_path, "live", body=f"return {expr};")


@pytest.mark.parametrize("row,doc,want", [
    ({"key": "F major", "style": "midwest", "key_guess": True, "style_guess": True}, {},
     "F major (a guess) · Midwest emo, plume's guess"),
    ({"key": "F major", "style": "midwest", "key_guess": False, "style_guess": True}, {"key": "F major"},
     "F major · Midwest emo, plume's guess"),
    ({"key": "F major", "style": "midwest", "key_guess": True, "style_guess": False}, {"style": "midwest"},
     "F major (a guess) · Midwest emo, chosen"),
    ({"key": "F major", "style": "midwest", "key_guess": False, "style_guess": False}, {"key": "F major", "style": "midwest"},
     "F major · Midwest emo, chosen"),
    ({"key": None, "style": "lofi", "key_guess": True, "style_guess": True}, {}, "Listening for the key · Lo-fi, plume's guess"),
    # A typed value wins, even over a row that calls it a guess.
    ({"key": "F major", "style": "lofi", "key_guess": True, "style_guess": True}, {"key": "F major", "style": "lofi"},
     "F major · Lo-fi, chosen"),
    # A key named by the player but held back until the band comes in.
    ({"key": None, "style": "lofi", "key_guess": False, "style_guess": True}, {"key": "F major"},
     "F major · Lo-fi, plume's guess"),
    # The take itself says she chose it, whatever this page was told at Start.
    ({"key": "G major", "style": "folk", "key_guess": True, "style_guess": False, "style_chosen": True}, {},
     "G major (a guess) · Folk, chosen"),
    # A take that says neither: the style, and no claim either way.
    ({"key": "F major", "style": "midwest", "key_guess": False}, {"key": "F major"}, "F major · Midwest emo"),
    (None, {}, "Listening for the key"),
])
def test_the_key_line_calls_a_guess_a_guess(tmp_path, row, doc, want):
    assert live_js(tmp_path, f"live.keyLine({json.dumps(row)}, {json.dumps(doc)})") == want


@pytest.mark.parametrize("take,want", [
    ({"key": "F major", "key_guess": False, "style": "folk", "style_chosen": True, "style_guess": False},
     "F major · Folk, chosen"),
    ({"key": "F major", "key_guess": True, "style": "folk", "style_chosen": False, "style_guess": True},
     "F major (a guess) · Folk, plume's guess"),
    ({"key": None, "key_guess": False, "style": "rnb", "style_chosen": False, "style_guess": True}, "R&B, plume's guess"),
    ({"key": "A minor", "key_guess": False, "style": "midwest", "style_chosen": False, "style_guess": False},
     "A minor · Midwest emo"),
    ({"key": "A minor", "key_guess": True, "style": None, "style_chosen": False, "style_guess": False}, "A minor (a guess)"),
])
def test_a_take_that_is_over_says_chosen_or_guessed_the_same_way(tmp_path, take, want):
    assert live_js(tmp_path, f"live.settledLine({json.dumps(take)})") == want


def test_every_style_plume_has_a_plain_name(tmp_path):
    from plume.styles_lib import list_styles
    names = live_js(tmp_path, f"{json.dumps(list_styles())}.map(live.styleName)")
    assert names == ["Folk", "Hip hop", "House", "Jazz", "Lo-fi", "Midwest emo", "R&B", "Synthwave", "Trap"]
    # A style added later still reads as a word, not as nothing.
    assert live_js(tmp_path, "live.styleName('polka')") == "Polka"


@pytest.mark.parametrize("trusted,notes,level", [
    (["you_db", "you_busy", "you_notes"], ["F"], -18.0),
    (["you_notes"], ["F"], None),
    ([], None, None),
    (None, None, None),
])
def test_a_field_the_bridge_does_not_trust_is_not_there(tmp_path, trusted, notes, level):
    row = {"input": "room", "you_notes": ["F"], "you_db": -30.0, "you_trusted": trusted}
    out = live_js(tmp_path, f"live.youView({json.dumps(row)}, {{level_db: -18.0}})")
    assert out["notes"] == notes and out["level"] == level
    assert bool(out["why"]) == (trusted != ["you_db", "you_busy", "you_notes"])


def test_the_row_level_stands_in_when_the_recording_has_not_said(tmp_path):
    row = {"input": "direct", "you_notes": [], "you_db": -30.0, "you_trusted": ["you_db", "you_notes"]}
    assert live_js(tmp_path, f"live.youView({json.dumps(row)}, {{level_db: null}})")["level"] == -30.0


def test_with_no_row_the_level_is_the_recordings(tmp_path):
    assert live_js(tmp_path, "live.youView(null, {level_db: -44.0})") == {"notes": None, "level": -44.0, "why": ""}
    assert live_js(tmp_path, "live.youView(null, {})")["level"] is None


def test_a_direct_input_is_not_blamed_on_a_room_mic(tmp_path):
    out = live_js(tmp_path, "live.youView({input: 'direct', you_trusted: []}, {level_db: -18})")
    assert "room mic" not in out["why"] and out["why"]


@pytest.mark.parametrize("db,want", [(-120.0, 0), (-60.0, 0), (-30.0, 0.5), (0.0, 1), (6.0, 1), (None, 0)])
def test_the_meter_stays_on_its_scale(tmp_path, db, want):
    assert live_js(tmp_path, f"live.meterShare({json.dumps(db)})") == want


@pytest.mark.parametrize("doc,want", [
    ({"state": "done", "take": "t1"}, {"take": "t1"}),
    ({"state": "failed", "message": "words"}, {"home": True, "message": "words", "settings": False}),
    ({"state": "idle"}, {"home": True, "message": "", "settings": False}),
    ({"state": "idle", "message": "try another", "settings": True}, {"home": True, "message": "try another", "settings": True}),
    ({"state": "elsewhere", "message": "not a failure"}, {"home": True, "message": "", "settings": False}),
])
def test_where_a_take_lands(tmp_path, doc, want):
    assert live_js(tmp_path, f"live.landing({json.dumps(doc)})") == want


@pytest.mark.parametrize("state,running", [("starting", True), ("waiting", True), ("playing", True), ("stopping", True),
                                           ("idle", False), ("done", False), ("failed", False), ("elsewhere", False)])
def test_what_counts_as_running(tmp_path, state, running):
    assert live_js(tmp_path, f"live.isRunning({{state: '{state}'}})") is running


def test_no_number_means_no_claimed_delay(tmp_path):
    words = live_js(tmp_path, "live.delayLine(null)")
    assert "headphones" in words and "ms" not in words.split()


def test_the_line_on_home_says_what_start_will_use(tmp_path):
    direct = {"name": "Box", "mode": "direct"}
    room = {"name": "Mic", "mode": "room"}
    assert live_js(tmp_path, f"live.routeLine({json.dumps(direct)}, 2, '', '')") == "Box, channel 2"
    assert live_js(tmp_path, f"live.routeLine({json.dumps(room)}, 1, 'F major', 'lofi')") == "Mic, room mic, F major, lofi"
    assert live_js(tmp_path, "live.routeLine(null, 1, '', '')") == "System default, room mic"


def test_a_tab_with_no_key_is_told_why_and_how_to_get_one(tmp_path):
    words = run_js(tmp_path, "session", body="return session.lostWords(false);")
    assert "session" not in words["title"].lower()
    assert "tab" in words["text"] and "new Plume tab" in words["text"]
    assert words["reopen"] is True


def test_a_stale_key_is_not_offered_a_tab_it_could_not_use(tmp_path):
    assert run_js(tmp_path, "session", body="return session.lostWords(true);")["reopen"] is False


def test_a_tab_that_could_not_be_opened_falls_back_to_opening_plume_again(tmp_path):
    words = run_js(tmp_path, "session", body="return [session.reopenWords(true), session.reopenWords(false)];")
    assert "close this one" in words[0]
    assert "open Plume again" in words[1]


def test_a_plume_that_cannot_open_tabs_is_not_asked_again(tmp_path):
    words = run_js(tmp_path, "session", body="return session.reopenWords(false, false);")
    assert "cannot open a tab" in words and "Go back to the tab" in words


@pytest.mark.parametrize("running,armed,send", [(False, False, True), (False, True, True),
                                                (True, False, False), (True, True, True)])
def test_quit_asks_once_before_it_stops_a_running_take(tmp_path, running, armed, send):
    step = run_js(tmp_path, "session", body=f"return session.quitStep({json.dumps(running)}, {json.dumps(armed)});")
    assert step["send"] is send
    if not send:
        assert "stops" in step["note"] and "quit" in step["label"]


def test_the_closed_page_says_where_the_takes_are(tmp_path):
    words = run_js(tmp_path, "session", body="return [session.closedWords(true), session.closedWords(false)];")
    assert all("Plume has closed" in w["title"] and "stay on this computer" in w["text"] for w in words)
    assert "still ending" in words[1]["text"] and "still ending" not in words[0]["text"]


def test_a_stale_key_is_told_why_and_how_to_get_one(tmp_path):
    words = run_js(tmp_path, "session", body="return session.lostWords(true);")
    assert "restarted" in words["text"] and "open Plume again" in words["text"]


#: The live screen's lost-touch hint names a command, and that line is not this test's to judge.
LIVE_LOST_HINT = "'Lost touch with plume gui. If it has closed, plume stop still ends the take.'"
#: The coding agent connector links to the guide page for playing from a terminal.  The link
#: names that page and asks nothing of the player, so the page's name is let through.
TERMINAL_GUIDE_LINK = ("goGuide('terminal')",)
PAGE_COMMANDS = re.compile(r"plume gui|plume stop|\b(?:terminal|command|pip)\b", re.IGNORECASE)
#: The message the coding agent connector copies is written for the agent, not the player: the
#: agent runs plume stop when she asks.  The page shows it only behind "Show the message".
AGENT_MESSAGE_BLOCK = re.compile(r"export const AGENT_MESSAGE = \[.*?\]\.join\('\\n'\);", re.DOTALL)


def page_commands(text):
    """The command-line steps the page's words hand the player, comments aside."""
    text = re.sub(r"/\*.*?\*/|<!--.*?-->", "", text, flags=re.DOTALL)
    text = AGENT_MESSAGE_BLOCK.sub("", text)
    for allowed in (LIVE_LOST_HINT, *TERMINAL_GUIDE_LINK):
        text = text.replace(allowed, "")
    return sorted({found.lower() for found in PAGE_COMMANDS.findall(text)})


def test_no_page_text_sends_the_player_to_a_terminal():
    """The page's own words, in its scripts and its markup, give a next step inside the app."""
    static = Path(gui.__file__).with_name("gui_static")
    pages = sorted([*static.glob("*.js"), *static.glob("*.html")])
    assert "index.html" in {path.name for path in pages}
    for path in pages:
        assert page_commands(path.read_text(encoding="utf-8")) == [], path.name


@pytest.mark.parametrize("line", [
    "note = 'That did not reach plume gui. Run plume stop to end the take.';",
    "note = 'Is plume gui still running?';",
    "note = 'Open a new link from your terminal.';",
    "note = 'Open a Terminal and try again.';",
    "note = 'Type this at the command line.';",
    "note = 'Open a command prompt.';",
    "note = 'Use pip to add the audio part.';",
    "note = 'Lost touch with plume gui. Run plume stop.';",
    "<p>Run pip install in your terminal.</p>",
    "<p>Open one with plume gui --take.</p>",
    "<button id=\"settings-terminal\">Open a terminal</button>"])
def test_the_terminal_check_sees_a_command_however_it_is_spelled(line):
    assert page_commands(line) != []


def test_only_the_agents_own_message_may_name_plume_stop():
    """The copied message is the agent's, so it may say plume stop. Words outside it may not."""
    message = "export const AGENT_MESSAGE = [\n  '- End the take: `plume stop`.'\n].join('\\n');"
    assert page_commands(message) == []
    assert page_commands(message + "\nconst note = 'Run plume stop.';") == ["plume stop"]
    assert page_commands("const AGENT_MESSAGE = ['plume stop'].join(' ');") == ["plume stop"]


@pytest.mark.parametrize("line", [
    "hint = " + LIVE_LOST_HINT + ";",
    "/* A terminal's take is the only thing that takes Start's place. */",
    "<!-- the terminal page -->",
    "<button id=\"agent-guide\" class=\"textlink\" type=\"button\">More in the Guide</button>",
    "$('agent-guide').addEventListener('click', function () { goGuide('terminal'); });",
    "note = 'That did not reach Plume. If it has closed, open it again.';"])
def test_the_terminal_check_lets_through_what_asks_nothing_of_the_player(line):
    assert page_commands(line) == []


def test_only_day_and_night_are_offered():
    static = Path(__file__).resolve().parents[1] / "src" / "plume" / "gui_static"
    for name in ("index.html", "app.js", "theme.js", "plume.css"):
        text = (static / name).read_text(encoding="utf-8")
        assert "theme-dim" not in text and "'dim'" not in text
        assert 'data-theme="dim"' not in text
    assert 'id="theme-day"' in (static / "index.html").read_text(encoding="utf-8")
    assert 'id="theme-night"' in (static / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("hash_,want", [
    ("#/guide", {"name": "guide", "page": None}),
    ("#/guide/terminal", {"name": "guide", "page": "terminal"}),
    ("#/guide/../x", {"name": "home"}), ("#/guide/", {"name": "home"}),
    ("#/guide/" + "a" * 41, {"name": "home"}), ("#/guide/Terminal", {"name": "home"})])
def test_only_a_plain_page_name_is_a_guide_address(tmp_path, hash_, want):
    assert run_js(tmp_path, "session", body=f"return session.routeOf({json.dumps(hash_)});") == want


# ------------------------------------------------------------------ the playhead

AXIS = {"x0": 46, "x1": 1234, "t0": 8.0, "t1": 208.0}


def axis_js(tmp_path, body):
    return run_js(tmp_path, "layout", body=f"const axis = {json.dumps(AXIS)}; {body}")


@pytest.mark.parametrize("t, x", [(8.0, 46), (108.0, 640), (208.0, 1234)])
def test_a_moment_and_its_place_on_the_chart_are_one_mapping(tmp_path, t, x):
    out = axis_js(tmp_path, f"return [layout.axisX(axis, {t}), layout.axisTime(axis, {x})];")
    assert out == [pytest.approx(x), pytest.approx(t)]


def test_the_chart_does_not_start_where_the_recording_does(tmp_path):
    """The first bar comes seconds into the recording, so a share of the width is the wrong moment."""
    out = axis_js(tmp_path, "return [layout.axisX(axis, 0), layout.axisX(axis, 104), layout.axisX(axis, 400)];")
    assert out[0] == 46 and out[2] == 1234
    assert out[1] == pytest.approx(46 + 1188 * 96 / 200)


def test_a_place_off_either_end_is_the_nearest_moment_on_the_chart(tmp_path):
    assert axis_js(tmp_path, "return [layout.axisTime(axis, -50), layout.axisTime(axis, 5000)];") == [8.0, 208.0]


def test_a_chart_of_one_point_still_draws_its_marks(tmp_path):
    out = run_js(tmp_path, "layout", body="""
        const axis = { x0: 46, x1: 1234, t0: 3, t1: 3 };
        return layout.axisX(axis, 3);""")
    assert out == 46


@pytest.mark.parametrize("track, want", [("human", 50.0), ("machine", 50.25), ("together", 50.25)])
def test_the_band_is_recorded_ahead_of_the_player_it_was_heard_by(tmp_path, track, want):
    out = run_js(tmp_path, "layout", body=f"return [layout.takeTime(50, '{track}', 0.25), layout.audioTime({want}, '{track}', 0.25, 300)];")
    assert out == [pytest.approx(want), pytest.approx(50.0)]


@pytest.mark.parametrize("length, want", [(300, 0), ("null", 0), ("NaN", 0)])
def test_no_place_is_before_the_recording_starts(tmp_path, length, want):
    assert run_js(tmp_path, "layout", body=f"return layout.audioTime(0.1, 'machine', 0.25, {length});") == want


def test_no_place_is_past_the_end_of_a_recording_whose_length_is_known(tmp_path):
    out = run_js(tmp_path, "layout", body="return [layout.audioTime(500, 'human', 0, 300), layout.audioTime(500, 'human', 0, null)];")
    assert 299.8 < out[0] < 300, "the very end would read as finished"
    assert out[1] == 500


@pytest.mark.parametrize("axis, ok", [
    ({"x0": 46, "x1": 1234, "t0": 8.0, "t1": 208.0}, True),
    ({"x0": 46, "x1": 1234, "t0": 3.0, "t1": 3.0}, False),
    ({"x0": 46, "x1": 1234, "t0": 0, "t1": 0}, False),
    ({"x0": 46, "x1": 46, "t0": 8.0, "t1": 208.0}, False),
    (None, False)])
def test_only_a_chart_that_spans_time_and_width_can_place_a_moment(tmp_path, axis, ok):
    assert run_js(tmp_path, "layout", body=f"return layout.axisSpans({json.dumps(axis)});") is ok


# ------------------------------------------------------------------ connectors

@pytest.mark.parametrize("href,ok", [
    ("#/settings/connectors", True), ("#/settings", True), ("#/settings/connectorsx", False),
    ("#/settings/connectors/x", False), ("#/settings/other", False), ("#/settings/", False)])
def test_a_guide_page_may_link_to_connectors_and_nothing_near_it(tmp_path, href, ok):
    out = run_js(tmp_path, "guide", body=f"return guide.safeHref({json.dumps(href)});")
    assert out == (href if ok else None)


def connectors_js(tmp_path, expr):
    return run_js(tmp_path, "connectors", body=f"return {expr};")


@pytest.mark.parametrize("choice,daw,want", [
    ("off", "ableton", ""), ("out", None, ", sending MIDI for a DAW"),
    ("only", None, ", band as MIDI only, for a DAW"),
    ("out", "ableton", ", sending MIDI for Ableton Live"), ("only", "logic", ", band as MIDI only, for Logic Pro"),
    ("out", "other", ", sending MIDI for a DAW"), ("out", "cubase", ", sending MIDI for a DAW"),
    ("nonsense", "logic", "")])
def test_home_names_the_daw_only_when_the_band_goes_through_it(tmp_path, choice, daw, want):
    """Plume sends MIDI and never checks the DAW, so no line reads as a connection to it."""
    assert connectors_js(tmp_path, f"connectors.dawGear({json.dumps(choice)}, {json.dumps(daw)})") == want


@pytest.mark.parametrize("on,problem,daw,want", [
    (False, None, "ableton", "Off"), (True, None, None, "Sending MIDI"),
    (True, None, "logic", "Sending MIDI for Logic Pro"),
    (True, None, "other", "Sending MIDI"), (True, "no port", "ableton", "Not on this computer"),
    (False, "no part", None, "Not on this computer")])
def test_the_daw_row_says_its_state_while_closed(tmp_path, on, problem, daw, want):
    args = ", ".join(json.dumps(v) for v in (on, problem, daw))
    assert connectors_js(tmp_path, f"connectors.dawState({args})") == want


def test_each_daw_has_three_to_five_steps_and_one_quiet_line(tmp_path):
    daws = connectors_js(tmp_path, "connectors.DAWS")
    assert [d["id"] for d in daws] == ["ableton", "logic", "other"]
    assert [d["name"] for d in daws] == ["Ableton Live", "Logic Pro", "Another DAW"]
    for daw in daws:
        assert 3 <= len(daw["steps"]) <= 5
        assert daw["untried"].startswith("Not yet tried") and daw["untried"].count(".") == 1
        assert daw["lead"] and daw["lead"].count(".") <= 2
        # Start opens the take's screen and Settings gives way to it, so every step after the one
        # that presses Start must be on the take's screen too. Nothing may be left behind.
        start = next(i for i, step in enumerate(daw["steps"]) if "press Start" in step)
        during = connectors_js(tmp_path, f"connectors.dawDuring({json.dumps(daw['id'])})")
        assert during["steps"][:len(daw["steps"]) - start - 1] == daw["steps"][start + 1:]
        assert any("turn on band plays through a daw" in step.lower() for step in daw["steps"][:start + 1])
    ableton, logic, other = daws
    # Another DAW only sees the plume input while a take runs: switch and Start come first.
    assert other["steps"][0] == "Turn on Band plays through a DAW, below. Then press Start."
    assert "Steps 2 to 5 stay on the take's screen, under Details." in other["lead"]
    assert connectors_js(tmp_path, "connectors.dawDuring('other')") == {
        "title": other["during"]["title"], "start": 2, "steps": other["steps"][1:]}
    # Live records through daw.ableton: AbletonOSC as a control surface, then the check, then
    # Start here, which makes Live record, and Stop, after which Live stops.
    steps = ableton["steps"]
    assert "AbletonOSC" in steps[0] and "Control Surface" in steps[0] and "Link, Tempo & MIDI" in steps[0]
    assert "plume ableton check" in steps[1]
    for name in ("Plume Bass", "Plume Keys", "Plume Lead", "Plume Arp", "Plume Shimmer", "Plume Sub",
                 "Plume Other", "Plume Drums"):
        assert name in steps[1], name
    assert steps[2] == "Turn on Band plays through a DAW, below. Then press Start."
    assert "When you press Start" in steps[3] and "turn Track on for the plume input" in steps[3]
    # The take waits for a count, and Live records only once start has answered (docs/design/daw.md,
    # The page): the count-in comes after the take's screen says so, never before.
    assert steps[3].index("When you press Start") < steps[3].index("Count in once the take's screen says Live is recording")
    assert "If it says Live does not list plume" in steps[3]
    assert "arrangement loop or punch in or out is on" in steps[3] and "metronome" in steps[3]
    assert "plume ableton start" not in " ".join(steps) and "plume ableton stop" not in " ".join(steps)
    assert steps[4].index("press Stop here") < steps[4].index("Live stops recording")
    assert "Steps 4 and 5 stay on the take's screen, under Details." in ableton["lead"]
    assert connectors_js(tmp_path, "connectors.dawDuring('ableton')") == {
        "title": "Record in Live", "start": 4, "steps": steps[3:]}
    # Every command a step names is one plume ableton has.
    for step in steps:
        for action in re.findall(r"plume ableton (\w+)", step):
            assert action in ("check", "start", "stop")
    # Logic follows docs/daw/logic.md: the project is built and saved once, then each take is
    # open the template, press record in Logic, and only then Start.
    assert "Save as Template" in logic["steps"][3] and "turn on Band plays through a DAW" in logic["steps"][3]
    last = logic["steps"][-1]
    assert last.index("open the template") < last.index("press record in Logic") < last.index("press Start")
    assert not any("press Start" in step for step in logic["steps"][:-1])
    assert "Leave MIDI In Port on All" in logic["steps"][1]
    # The two fallbacks from docs/daw/logic.md: a setting that splits MIDI by channel, and a
    # project opened after plume's port is there.
    assert "File > Project Settings > Recording" in logic["steps"][2] and "splits incoming MIDI by channel" in logic["steps"][2]
    assert last.index("press record in Logic") < last.index("If Logic does not see plume, press Start here first, then open the project.")
    assert connectors_js(tmp_path, "connectors.dawDuring('logic')")["steps"] == [
        "If Logic does not see plume, open the project now, while the take runs, then press record in Logic.",
        "When you finish, press Stop here, then press stop in Logic."]
    assert connectors_js(tmp_path, "connectors.dawDuring('cubase')") is None
    assert connectors_js(tmp_path, "connectors.dawOf('nope')") is None
    assert connectors_js(tmp_path, "connectors.dawOf('logic').name") == "Logic Pro"


def test_the_connectors_words_follow_the_page_rules():
    text = (STATIC / "connectors.js").read_text(encoding="utf-8")
    words = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    assert "—" not in words and " -- " not in words, "no dashes for pauses"
    for gear in ("/Users/", "/home/"):
        assert gear not in words
    assert page_commands(text) == []
