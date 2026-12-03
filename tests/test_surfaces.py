"""Each feature the page offers, on each surface: the app window, the browser page, agent commands.

The table is docs/design/surfaces.json.  These checks keep it whole and keep it honest: every
feature states every surface, a gap says why, and what it says a surface has is really there.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pytest

from plume import cli, gui

TABLE = Path(__file__).resolve().parent.parent / "docs" / "design" / "surfaces.json"
STATIC = Path(gui.__file__).with_name("gui_static")
SURFACES = ("app_window", "browser_page", "agent_cli")
#: The features the table must state.  A button added to the page fails
#: test_every_button_on_the_page_is_in_the_table_or_says_why_not until it is placed.
FEATURES = ("start", "stop", "cue", "name_a_take", "play_together", "save_mix", "daw_connectors", "quit")
HAS = ("yes", "partial", "no")


def _table() -> dict:
    return json.loads(TABLE.read_text())


def _verbs() -> set[str]:
    parser = cli._build_parser()
    return set(next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices)


def _page_has(element_id: str) -> bool:
    html = (STATIC / "index.html").read_text()
    return f'id="{element_id}"' in html


def unstated(table: dict) -> list[str]:
    """Every feature and surface the table leaves unsaid or says badly."""
    wrong = []
    if tuple(table.get("surfaces", ())) != SURFACES:
        wrong.append("surfaces")
    features = table.get("features", {})
    for name in FEATURES:
        if name not in features:
            wrong.append(name)
    for name, row in features.items():
        for surface in SURFACES:
            cell = row.get(surface)
            if not isinstance(cell, dict) or cell.get("has") not in HAS:
                wrong.append(f"{name}.{surface}")
            elif cell["has"] != "yes" and not cell.get("note"):
                wrong.append(f"{name}.{surface}: a gap with no reason")
            elif cell["has"] != "no" and not cell.get("how"):
                wrong.append(f"{name}.{surface}: says it has it but not how")
        for surface in set(row) - set(SURFACES):
            wrong.append(f"{name}.{surface}: not a surface")
    return wrong


def test_every_feature_states_every_surface():
    assert unstated(_table()) == []


@pytest.mark.parametrize("surface", SURFACES)
def test_a_feature_that_leaves_a_surface_unstated_fails(surface):
    table = _table()
    del table["features"]["quit"][surface]
    assert unstated(table) == [f"quit.{surface}"]


def test_a_feature_missing_from_the_table_fails():
    table = _table()
    del table["features"]["save_mix"]
    assert unstated(table) == ["save_mix"]


def test_a_gap_must_say_why():
    table = _table()
    table["features"]["name_a_take"]["agent_cli"] = {"has": "no"}
    assert unstated(table) == ["name_a_take.agent_cli: a gap with no reason"]


@pytest.mark.parametrize("name", FEATURES)
def test_what_the_page_is_said_to_have_is_on_the_page(name):
    row = _table()["features"][name]
    for surface in ("app_window", "browser_page"):
        if row[surface]["has"] != "no":
            assert _page_has(row[surface]["how"]), f"{name}.{surface}: no #{row[surface]['how']}"


def test_the_window_and_the_browser_show_the_same_controls():
    for name, row in _table()["features"].items():
        assert row["app_window"].get("how") == row["browser_page"].get("how"), name


@pytest.mark.parametrize("name", FEATURES)
def test_what_agents_are_said_to_have_is_a_plume_command(name):
    cell = _table()["features"][name]["agent_cli"]
    if cell["has"] != "no":
        assert cell["how"] in _verbs(), f"{name}: no plume {cell['how']}"


def _buttons() -> set[str]:
    return set(re.findall(r'<button id="([a-z-]+)"', (STATIC / "index.html").read_text()))


def _feature_controls(table: dict) -> set[str]:
    out = set()
    for row in table["features"].values():
        for surface in ("app_window", "browser_page"):
            cell = row[surface]
            if cell["has"] != "no":
                out.add(cell["how"])
                out.update(cell.get("controls", ()))
    return out


def test_every_button_on_the_page_is_in_the_table_or_says_why_not():
    """A new button fails here until it is a feature's control or listed with a reason."""
    table = _table()
    other = table["other_controls"]
    assert all(isinstance(why, str) and why for why in other.values())
    assert _buttons() - _feature_controls(table) - set(other) == set()


def test_what_the_table_names_is_on_the_page():
    table = _table()
    page = (STATIC / "index.html").read_text()
    for element_id in _feature_controls(table) | set(table["other_controls"]):
        assert f'id="{element_id}"' in page, element_id


def test_a_new_button_left_out_of_the_table_fails():
    table = _table()
    del table["other_controls"]["roast-toggle"]
    assert _buttons() - _feature_controls(table) - set(table["other_controls"]) == {"roast-toggle"}


def test_quit_is_on_the_page_only_when_it_runs_as_the_app():
    app = (STATIC / "app.js").read_text()
    assert "$('quit').hidden = !S.app;" in app
    assert _table()["features"]["quit"]["browser_page"]["has"] == "partial"
