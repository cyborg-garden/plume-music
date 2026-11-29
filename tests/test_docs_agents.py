"""docs/agents.md tells a coding agent which cue words work and shows the cue help.

Both must match the code.  Nothing here runs a take or opens a socket: the cue
words go through the rule parser, and the help is printed by the argument parser.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from plume.mind import parse_cue

PAGE = Path(__file__).resolve().parents[1] / "docs" / "agents.md"


def _text() -> str:
    return PAGE.read_text(encoding="utf-8")


def _table_words() -> list[str]:
    section = _text().split("## Cue words", 1)[1].split("\n## ", 1)[0]
    words = []
    for line in section.splitlines():
        if line.startswith("| `"):
            words += re.findall(r"`([^`]+)`", line.split("|")[1])
    return words


def test_the_cue_table_is_found():
    assert len(_table_words()) > 20, "the cue table scan is broken"


@pytest.mark.parametrize("word", _table_words())
def test_a_listed_cue_word_is_understood(word):
    assert parse_cue(word)["kind"] != "unknown", word


@pytest.mark.parametrize("phrase,kind,value", [
    ("too busy", "texture", "sparser"),
    ("too dark", "texture", "brighter"),
    ("too fast", "tempo", "slower"),
])
def test_too_x_does_the_opposite_as_the_page_says(phrase, kind, value):
    parsed = parse_cue(phrase)
    assert (parsed["kind"], parsed["value"]) == (kind, value)
    assert f"`{phrase}`" in _text()


@pytest.mark.parametrize("word", ["speed up", "halftime", "more reverb",
                                  "kill the reverb", "shinier", "give me room",
                                  "more", "less", "chill", "bring it home"])
def test_a_named_synonym_is_understood(word):
    assert f"`{word}`" in _text()
    assert parse_cue(word)["kind"] != "unknown", word


def test_the_page_does_not_claim_a_closed_list():
    assert "whole list" not in _text()


def test_the_cue_reference_is_the_whole_help():
    shown = _text().split("### plume cue\n\n```text\n", 1)[1].split("```", 1)[0]
    env = dict(os.environ, COLUMNS="88")
    printed = subprocess.run(
        [sys.executable, "-m", "plume", "cue", "--help"], env=env,
        capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert shown.rstrip() == printed.rstrip()
