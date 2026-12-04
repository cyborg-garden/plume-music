"""What Plume can do with each DAW it names: record, sounds, track names, agent steps.

The table is DAW_CAN in src/plume/gui_static/connectors.js, beside the DAWs' own steps, so the
page shows its gaps.  These checks keep it whole and keep it honest, the same way
tests/test_surfaces.py keeps docs/design/surfaces.json: every DAW states every capability, a
gap says why, and what it says Plume has is really there.  Run in Node, like the page's logic.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from plume import cli, gui
from plume.daw import ableton

STATIC = Path(gui.__file__).with_name("gui_static")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")
CAPABILITIES = ("record", "sounds", "track_names", "agent_steps")
HAS = ("yes", "partial", "no")


@pytest.fixture(scope="module")
def js(tmp_path_factory):
    """The table, the DAWs, the agent's message and each DAW's page words, read from connectors.js."""
    tmp = tmp_path_factory.mktemp("daws")
    shutil.copy(STATIC / "connectors.js", tmp / "connectors.mjs")
    script = tmp / "run.mjs"
    script.write_text(
        "import * as c from './connectors.mjs';\n"
        "console.log(JSON.stringify({capabilities: c.DAW_CAPABILITIES, can: c.DAW_CAN, daws: c.DAWS,"
        " message: c.AGENT_MESSAGE, tracks: c.ABLETON_TRACKS,"
        " gaps: Object.fromEntries(['ableton', 'logic', 'other', 'cubase', 'toString'].map((id) => [id, c.dawGaps(id)]))}));\n")
    done = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=120, check=True)
    return json.loads(done.stdout)


def unstated(can: dict, daw_ids: list[str]) -> list[str]:
    """Every DAW and capability the table leaves unsaid or says badly."""
    wrong = [daw for daw in daw_ids if daw not in can]
    wrong += [f"{daw}: not a DAW the page names" for daw in can if daw not in daw_ids]
    for daw, row in can.items():
        for capability in CAPABILITIES:
            cell = row.get(capability)
            if not isinstance(cell, dict) or cell.get("has") not in HAS:
                wrong.append(f"{daw}.{capability}")
            elif cell["has"] != "yes" and not cell.get("note"):
                wrong.append(f"{daw}.{capability}: a gap with no reason")
            elif cell["has"] != "no" and not cell.get("how"):
                wrong.append(f"{daw}.{capability}: says it has it but not how")
        for capability in set(row) - set(CAPABILITIES):
            wrong.append(f"{daw}.{capability}: not a capability")
    return wrong


def _ids(js) -> list[str]:
    return [daw["id"] for daw in js["daws"]]


def test_the_page_and_the_test_ask_the_same_four_things(js):
    assert tuple(js["capabilities"]) == CAPABILITIES


def test_every_daw_states_every_capability(js):
    assert unstated(js["can"], _ids(js)) == []


@pytest.mark.parametrize("capability", CAPABILITIES)
def test_a_daw_that_leaves_a_capability_unstated_fails(js, capability):
    can = copy.deepcopy(js["can"])
    del can["logic"][capability]
    assert unstated(can, _ids(js)) == [f"logic.{capability}"]


def test_a_daw_missing_from_the_table_fails(js):
    can = copy.deepcopy(js["can"])
    del can["other"]
    assert unstated(can, _ids(js)) == ["other"]


def test_a_gap_must_say_why(js):
    can = copy.deepcopy(js["can"])
    can["logic"]["record"] = {"has": "no"}
    assert unstated(can, _ids(js)) == ["logic.record: a gap with no reason"]


def test_a_yes_must_say_how(js):
    can = copy.deepcopy(js["can"])
    can["ableton"]["record"] = {"has": "yes"}
    assert unstated(can, _ids(js)) == ["ableton.record: says it has it but not how"]


def _ableton_actions() -> tuple[str, ...]:
    parser = cli._build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return next(a for a in sub.choices["ableton"]._actions if a.dest == "action").choices


def test_recording_says_what_starts_it(js):
    """Live records through plume ableton start.  Logic cannot be started by Plume in v1
    (Mackie Control is cut), and that gap is said, not hidden."""
    record = js["can"]["ableton"]["record"]
    assert record["has"] == "yes"
    verb, action = record["how"].split()[1:]
    assert record["how"].startswith("plume ableton ") and verb == "ableton"
    assert action == "start" and action in _ableton_actions()
    assert js["can"]["logic"]["record"]["has"] == "no"
    assert "cannot start recording in Logic" in js["can"]["logic"]["record"]["note"]


def test_no_daw_is_said_to_switch_sounds_until_plume_does(js):
    """Nothing in Plume sends a sound change yet (plan item 5 builds it)."""
    assert {daw: row["sounds"]["has"] for daw, row in js["can"].items()} == {d: "no" for d in _ids(js)}


def test_track_names_are_the_ones_plume_ableton_looks_for(js):
    names = js["can"]["ableton"]["track_names"]
    assert names["has"] == "yes"
    assert set(names["how"].split(", ")) == set(js["tracks"]) == set(ableton.DEFAULT_TRACKS.values())
    for daw, row in js["can"].items():
        if daw != "ableton":
            assert row["track_names"]["has"] == "no", daw


def test_agent_steps_are_in_the_agents_message_exactly_when_the_table_says(js):
    message = js["message"]
    for daw in js["daws"]:
        cell = js["can"][daw["id"]]["agent_steps"]
        if cell["has"] == "no":
            assert daw["name"] not in message, daw["id"]
        else:
            assert cell["how"] in message and daw["name"] in message, daw["id"]


def test_the_page_says_each_gap_in_plain_words(js):
    for daw_id in _ids(js):
        row = js["can"][daw_id]
        want = [row[c]["note"] for c in CAPABILITIES if row[c]["has"] != "yes"]
        assert js["gaps"][daw_id] == want
        for words in want:
            assert words.endswith(".") and "—" not in words
    assert "Plume cannot start recording in Logic. You press record in Logic." in js["gaps"]["logic"]
    assert js["gaps"]["cubase"] == [] and js["gaps"]["toString"] == []


def test_the_page_draws_the_gaps_under_the_steps():
    html = (STATIC / "index.html").read_text()
    app = (STATIC / "app.js").read_text()
    assert html.index('id="daw-steps"') < html.index('id="daw-gaps"') < html.index('id="daw-untried"')
    assert "$('daw-gaps').textContent = dawGaps(daw.id).join(' ');" in app
