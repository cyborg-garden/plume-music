"""``plume selfcheck``: a simulated take from start to end, with no audio device.

The full run starts real children (``make``, ``render``, ``simlead`` and the check's
own small ones).  None of them is given the consent to open a device.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from plume import childproc, cli, realtime, selfcheck

BUNDLE_BINARY = str(Path(os.sep, "apps", "plume-bundle", "plume"))


def test_the_whole_check_passes_on_this_install(tmp_path, capsys):
    out = tmp_path / "result.json"
    assert cli.main(["selfcheck", f"--out={out}"]) == 0
    printed = capsys.readouterr().out
    assert "All checks passed. No audio device was opened." in printed
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["ok"] is True and doc["failed"] == []
    by_name = {r["check"]: r for r in doc["results"]}
    take = by_name["a simulated take runs from start to end"]
    assert take["status"] == "pass" and take["detail"]["seconds_of_audio"] > 0
    assert by_name["a take ends when its parent is gone"]["detail"]["reason"] == realtime.END_PARENT_GONE


def test_json_says_the_same(capsys, monkeypatch):
    monkeypatch.setattr(selfcheck, "CHECKS", (("where", selfcheck.check_where),))
    assert cli.main(["selfcheck", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True and [r["check"] for r in doc["results"]] == ["where"]


def _failing(ctx):
    raise RuntimeError("this part is missing")


def test_a_failed_check_is_a_result_and_a_nonzero_exit(monkeypatch, capsys):
    monkeypatch.setattr(selfcheck, "CHECKS", (("where", selfcheck.check_where), ("broken", _failing)))
    assert cli.main(["selfcheck"]) == 1
    printed = capsys.readouterr().out
    assert "FAIL broken: RuntimeError: this part is missing" in printed
    assert "1 check failed." in printed


def test_every_check_runs_after_a_failure():
    ran = []
    doc = selfcheck.run(checks=(("broken", _failing), ("after", lambda ctx: ran.append(1) or {})))
    assert doc["failed"] == ["broken"] and ran == [1]


def test_a_missing_optional_part_is_skipped_unless_strict(monkeypatch):
    monkeypatch.setattr(selfcheck, "OPTIONAL_LIBRARIES", {"no_such_library_here": "extra"})
    loose = selfcheck.check_libraries({"strict": False})
    assert loose["not installed"] == ["no_such_library_here (extra: ModuleNotFoundError)"]
    with pytest.raises(RuntimeError, match="no_such_library_here"):
        selfcheck.check_libraries({"strict": True})


def test_a_frozen_bundle_is_always_strict(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert selfcheck.run(checks=())["strict"] is True


def test_an_install_is_strict_only_when_asked():
    assert selfcheck.run(checks=())["strict"] is False
    assert selfcheck.run(strict=True, checks=())["strict"] is True


def test_no_child_is_given_the_consent_to_open_a_device(monkeypatch):
    monkeypatch.setenv(realtime.AUDIO_CONSENT_ENV, "1")
    env = selfcheck._no_consent_env()  # noqa: SLF001
    assert env[realtime.AUDIO_CONSENT_ENV] in realtime.AUDIO_CONSENT_OFF


def test_a_frozen_child_runs_the_bundle_binary(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", BUNDLE_BINARY)
    assert selfcheck._child_argv("report", "x") == [BUNDLE_BINARY, "selfcheck", "--child", "report", "x"]  # noqa: SLF001


def test_the_bundle_entry_point_reaches_the_check_without_a_window(tmp_path):
    def window():
        raise AssertionError("the window was loaded")

    out = tmp_path / "report.json"
    assert childproc.main(["selfcheck", "--child", "report", str(out)], window=window) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["parent"] == os.getppid()


def test_an_unknown_child_mode_is_refused(capsys):
    assert cli.main(["selfcheck", "--child", "nonsense"]) == 2
    assert "unknown child mode" in capsys.readouterr().err
