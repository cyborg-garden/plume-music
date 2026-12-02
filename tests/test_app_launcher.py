"""``plume app`` under a launcher: it quits once the launcher is gone, and shows its link.

On Windows ``Plume.exe`` runs ``plume app`` in a console with no window and names itself in
:data:`plume.app.LAUNCHER_ENV`.  Ending ``Plume.exe``, or a crash of it, must not leave the
bridge or a take running unseen.  Every launcher pid here is made up, and a stand-in says
whether it is alive.  No browser opens, no audio device is opened and no take starts.
"""
from __future__ import annotations

import os
import stat
import threading

import pytest
from conftest import WINDOWS
from test_app import QUIET, _login, library, state  # noqa: F401 - fixtures

from plume import app as plume_app
from plume import gui, parentwatch

FAKE_PID = 4_000_001


class FakeLauncher:
    """A launcher process that is alive until :meth:`end`, watched the way the app watches it."""

    def __init__(self):
        self.ended = threading.Event()
        self.watches: list[parentwatch.ParentWatch] = []
        self.watched: list[int] = []

    def end(self):
        self.ended.set()

    def watcher(self, pid, on_gone):
        self.watched.append(pid)
        watch = parentwatch.ParentWatch(pid, on_gone, poll=0.02, ppid=lambda: 1,
                                        alive=lambda p: not self.ended.is_set(), windows=False)
        self.watches.append(watch)
        return watch


def _counting_shutdown(monkeypatch):
    stopped = []
    real = gui.guitake.TakeRunner.shutdown

    def shutdown(self, *a, **kw):
        stopped.append("take")
        return real(self, *a, **kw)

    monkeypatch.setattr(gui.guitake.TakeRunner, "shutdown", shutdown)
    return stopped


# ------------------------------------------------------------------ the launcher's pid

def test_the_launchers_pid_is_read_once_and_kept_from_children(monkeypatch):
    monkeypatch.setenv(plume_app.LAUNCHER_ENV, str(FAKE_PID))
    assert plume_app.launcher_pid() == FAKE_PID
    assert plume_app.LAUNCHER_ENV not in os.environ
    assert plume_app.launcher_pid() is None


@pytest.mark.parametrize("mark", ["", "0", "-4", "plume", "1.5", str(os.getpid())])
def test_a_launcher_mark_that_names_nothing_is_no_launcher(monkeypatch, mark):
    monkeypatch.setenv(plume_app.LAUNCHER_ENV, mark)
    assert plume_app.launcher_pid() is None


def test_no_mark_is_no_launcher_even_for_a_take(monkeypatch):
    """The take's own-group mark is a different watch, and never this one."""
    monkeypatch.delenv(plume_app.LAUNCHER_ENV, raising=False)
    monkeypatch.setattr(plume_app.oscompat, "_OWN_GROUP_MARK", str(FAKE_PID))
    assert plume_app.launcher_pid() is None


def test_the_launcher_and_the_app_name_the_same_variable():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "packaging" / "plume_entry.py"
    spec = importlib.util.spec_from_file_location("plume_entry_for_app", path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    assert entry.LAUNCHER_ENV == plume_app.LAUNCHER_ENV


# ------------------------------------------------------------------ quitting after it

def test_the_app_quits_the_way_quit_does_once_its_launcher_is_gone(library, state, monkeypatch):  # noqa: F811
    stopped = _counting_shutdown(monkeypatch)
    launcher = FakeLauncher()
    seen = {}

    def wait(running):
        seen["page"] = _login(running.server.first_url()).get("/api/takes")[0].status
        seen["before"] = running.wait(0.2)
        launcher.end()                   # Plume.exe ended in Task Manager, or crashed
        seen["after"] = running.wait(10)

    doc = plume_app.run(takes=library, opener=lambda url: True, wait=wait, launcher=FAKE_PID,
                        watcher=launcher.watcher, **QUIET)
    assert seen == {"page": 200, "before": False, "after": True}
    assert launcher.watched == [FAKE_PID]
    assert doc == {"already_open": False, "take_stopped": True}
    assert "take" in stopped
    # The watch is over, and nothing is left to say a Plume is open.
    (watch,) = launcher.watches
    assert watch.gone.is_set()
    assert [p.name for p in state.iterdir() if p.suffix == ".json"] == []


def test_a_launcher_that_is_already_gone_closes_the_app_at_once(library, state, monkeypatch):  # noqa: F811
    stopped = _counting_shutdown(monkeypatch)
    launcher = FakeLauncher()
    launcher.end()
    seen = []
    doc = plume_app.run(takes=library, opener=lambda url: True, wait=lambda r: seen.append(r.wait(10)),
                        launcher=FAKE_PID, watcher=launcher.watcher, **QUIET)
    assert seen == [True] and doc["take_stopped"] is True and "take" in stopped


def test_a_live_launcher_keeps_the_app_open_and_quit_still_works(library, state):  # noqa: F811
    launcher = FakeLauncher()
    seen = []

    def wait(running):
        seen.append(running.wait(0.3))
        running.quit()

    doc = plume_app.run(takes=library, opener=lambda url: True, wait=wait, launcher=FAKE_PID,
                        watcher=launcher.watcher, **QUIET)
    assert seen == [False] and doc["take_stopped"] is True
    (watch,) = launcher.watches
    assert not watch.gone.is_set()       # stopped with the app, not fired


def test_with_no_launcher_there_is_no_watch(library, state, monkeypatch):  # noqa: F811
    monkeypatch.delenv(plume_app.LAUNCHER_ENV, raising=False)

    def no_watch(pid, on_gone):
        raise AssertionError("a watch with no launcher")

    plume_app.run(takes=library, opener=lambda url: True, wait=lambda r: r.quit(),
                  watcher=no_watch, **QUIET)


def test_the_launchers_pid_from_the_environment_is_watched(library, state, monkeypatch):  # noqa: F811
    monkeypatch.setenv(plume_app.LAUNCHER_ENV, str(FAKE_PID))
    launcher = FakeLauncher()
    launcher.end()
    seen = []
    plume_app.run(takes=library, opener=lambda url: True, wait=lambda r: seen.append(r.wait(10)),
                  watcher=launcher.watcher, **QUIET)
    assert launcher.watched == [FAKE_PID] and seen == [True]
    assert plume_app.LAUNCHER_ENV not in os.environ


# ------------------------------------------------------------------ the link, with no console

def test_under_a_launcher_the_link_is_shown_not_printed(library, state, monkeypatch, capsys):  # noqa: F811
    shown = []
    monkeypatch.setattr(plume_app, "_show_line", shown.append)
    plume_app.run(takes=library, opener=lambda url: False, wait=lambda r: r.quit(),
                  launcher=FAKE_PID, watcher=FakeLauncher().watcher, **QUIET)
    assert len(shown) == 1 and shown[0].startswith("Open this link in your browser: http://127.0.0.1:")
    assert capsys.readouterr().out == ""


def test_a_second_launch_under_a_launcher_shows_the_first_apps_link(library, state, monkeypatch):  # noqa: F811
    up = threading.Event()

    def wait(running):
        up.set()
        assert running.wait(20)

    thread = threading.Thread(target=lambda: plume_app.run(takes=library, opener=lambda url: True,
                                                           wait=wait, **QUIET), daemon=True)
    thread.start()
    try:
        assert up.wait(10)
        shown = []
        monkeypatch.setattr(plume_app, "_show_line",
                            lambda line, wait=False: shown.append((line, wait)))
        doc = plume_app.run(takes=library, opener=lambda url: False, launcher=FAKE_PID,
                            watcher=FakeLauncher().watcher, **QUIET)
        assert doc["already_open"] is True and doc["opened"] is False
        # Waited for: this process exits next, and its exit would take an open box with it.
        assert shown == [(f"Plume is already open. Open this link in your browser: {doc['link']}",
                          True)]
    finally:
        _login(gui.fresh_url()).post("/api/quit", {})
        thread.join(20)


@pytest.mark.skipif(WINDOWS, reason="on Windows the line goes to a message box")
def test_where_no_box_can_be_shown_the_line_goes_to_a_private_log(state):  # noqa: F811
    plume_app._show_line("Open this link in your browser: http://127.0.0.1:1/auth?token=x")
    plume_app._show_line("second")
    path = plume_app.app_log_path()
    assert path.parent == state
    assert path.read_text(encoding="utf-8").splitlines() == [
        "Open this link in your browser: http://127.0.0.1:1/auth?token=x", "second"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_on_windows_the_line_goes_to_a_message_box_off_the_apps_thread(monkeypatch):
    import ctypes

    boxes = []
    done = threading.Event()

    def box(owner, text, title, flags):
        boxes.append((owner, text, title, flags, threading.current_thread().name))
        done.set()
        return 1

    fake = type("WinDLL", (), {"user32": type("User32", (), {"MessageBoxW": staticmethod(box)})()})()
    monkeypatch.setattr(ctypes, "windll", fake, raising=False)
    plume_app._show_line("Open this link")
    assert done.wait(5)
    ((owner, text, title, flags, thread),) = boxes
    assert (owner, text, title) == (None, "Open this link", "Plume")
    assert flags & 0x40000              # in front, where a person sees it
    assert thread == "plume-app-link"


def _fake_box(monkeypatch, box):
    import ctypes

    fake = type("WinDLL", (), {"user32": type("User32", (), {"MessageBoxW": staticmethod(box)})()})()
    monkeypatch.setattr(ctypes, "windll", fake, raising=False)


def test_a_line_shown_before_exit_waits_for_its_box(monkeypatch):
    up, closed = threading.Event(), threading.Event()

    def box(owner, text, title, flags):
        up.set()
        assert closed.wait(10)
        return 1

    _fake_box(monkeypatch, box)
    caller = threading.Thread(target=lambda: plume_app._show_line("Open this link", wait=True),
                              daemon=True)
    caller.start()
    assert up.wait(5)
    caller.join(0.3)
    assert caller.is_alive()            # held while the box is open
    closed.set()
    caller.join(5)
    assert not caller.is_alive()


def test_a_second_launch_under_a_launcher_returns_only_once_its_box_is_closed(library, state, monkeypatch):  # noqa: F811
    up = threading.Event()

    def wait(running):
        up.set()
        assert running.wait(20)

    first = threading.Thread(target=lambda: plume_app.run(takes=library, opener=lambda url: True,
                                                          wait=wait, **QUIET), daemon=True)
    first.start()
    try:
        assert up.wait(10)
        boxes, closed = [], threading.Event()

        def box(owner, text, title, flags):
            boxes.append(text)
            assert closed.wait(10)
            return 1

        _fake_box(monkeypatch, box)
        docs = []
        second = threading.Thread(target=lambda: docs.append(plume_app.run(
            takes=library, opener=lambda url: False, launcher=FAKE_PID,
            watcher=FakeLauncher().watcher, **QUIET)), daemon=True)
        second.start()
        second.join(1.0)
        assert second.is_alive() and not docs      # the box is up: run has not returned
        closed.set()
        second.join(10)
        assert docs and docs[0]["already_open"] is True
        assert boxes == [f"Plume is already open. Open this link in your browser: {docs[0]['link']}"]
    finally:
        _login(gui.fresh_url()).post("/api/quit", {})
        first.join(20)


# ------------------------------------------------------------------ when the watch starts

def test_the_launcher_is_watched_before_the_app_starts(library, state, monkeypatch):  # noqa: F811
    launcher = FakeLauncher()
    real = plume_app.App.start
    seen = []

    def start(self):
        seen.append(list(launcher.watched))
        launcher.end()                  # gone in the middle of startup
        assert launcher.watches[0].gone.wait(5)
        return real(self)

    monkeypatch.setattr(plume_app.App, "start", start)
    done = []
    plume_app.run(takes=library, opener=lambda url: True, wait=lambda r: done.append(r.wait(10)),
                  launcher=FAKE_PID, watcher=launcher.watcher, **QUIET)
    assert seen == [[FAKE_PID]] and done == [True]


def test_a_window_app_quits_once_its_launcher_is_gone(library, state, monkeypatch):  # noqa: F811
    from test_app_window import FakeToolkit, _no_browser, _page_link

    monkeypatch.setattr(gui, "open_in_browser", _no_browser)
    launcher = FakeLauncher()

    def person(window):
        _page_link(window)
        launcher.end()

    toolkit = FakeToolkit(person)
    doc = plume_app.run(takes=library, window=toolkit, launcher=FAKE_PID,
                        watcher=launcher.watcher, **QUIET)
    (window,) = toolkit.windows
    assert launcher.watched == [FAKE_PID] and window.closed_by == "plume"
    assert doc["already_open"] is False and doc["take_stopped"] is True
