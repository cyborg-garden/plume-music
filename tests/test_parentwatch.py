"""A take never outlives the program that started it.

The unit tests stand in for what the system says.  The process tests kill a real
parent outright, the way a crash or a force-quit does, and run on every system CI
runs.  The transport tests run the real ``lead`` and ``jam`` over the fake audio
device from conftest.  Nothing here opens a real audio device.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

import pytest

from plume import oscompat, parentwatch, realtime, roles as roles_mod, selfcheck
from plume import mind as mind_mod
from plume.compose import PromptSpec, compose
from plume.engine import render

from conftest import fake_audio, patched_module  # noqa: E402

SOME_PID = 4242


def wait_for(event: threading.Event, seconds: float = 5.0) -> bool:
    return event.wait(seconds)


# ------------------------------------------------------------------ which parent

@pytest.mark.parametrize("mark", ["", "0", "-3", "abc", "1.5"])
def test_a_mark_that_names_no_process_watches_nothing(mark):
    assert parentwatch.watched_parent(mark=mark) is None


def test_its_own_pid_is_never_its_parent():
    assert parentwatch.watched_parent(mark=str(os.getpid())) is None


def test_the_mark_names_the_parent():
    assert parentwatch.watched_parent(mark=str(SOME_PID)) == SOME_PID


def test_a_session_started_by_hand_has_no_mark():
    # The test process was not started by a plume parent.
    assert parentwatch.watched_parent() is None


# ------------------------------------------------------------------ one look

def _watch(**kw):
    kw.setdefault("windows", False)
    return parentwatch.ParentWatch(SOME_PID, lambda: None, poll=0.01, **kw)


def test_a_direct_parent_is_gone_when_the_child_is_handed_on():
    ppid = [SOME_PID]
    w = _watch(ppid=lambda: ppid[0], alive=lambda pid: True)
    assert not w.parent_ended()
    ppid[0] = 1                                    # reparented
    assert w.parent_ended()


def test_a_direct_parent_is_not_asked_about_by_pid():
    """A reused pid cannot keep a take alive: the parent pid is what counts."""
    ppid = [SOME_PID]
    w = _watch(ppid=lambda: ppid[0], alive=lambda pid: True)
    ppid[0] = 1
    assert w.parent_ended()


def test_a_parent_further_up_is_asked_about_by_pid():
    alive = [True]
    w = _watch(ppid=lambda: 99, alive=lambda pid: alive[0])
    assert not w.parent_ended()
    alive[0] = False
    assert w.parent_ended()


class Handle:
    def __init__(self, ended=False, broken=False):
        self.is_ended, self.broken, self.closed = ended, broken, False

    def ended(self):
        if self.broken:
            raise OSError("gone wrong")
        return self.is_ended

    def close(self):
        self.closed = True


def test_windows_asks_the_handle_not_the_parent_pid():
    """On Windows getppid keeps the old number after the parent ends."""
    h = Handle()
    w = _watch(windows=True, handle=h, ppid=lambda: SOME_PID, alive=lambda pid: True)
    assert not w.parent_ended()
    h.is_ended = True
    assert w.parent_ended()


def test_windows_without_a_handle_asks_whether_the_pid_is_alive():
    alive = [True]
    w = _watch(windows=True, handle=Handle(broken=True), ppid=lambda: SOME_PID,
               alive=lambda pid: alive[0])
    assert not w.parent_ended()
    alive[0] = False
    assert w.parent_ended()


# ------------------------------------------------------------------ the thread

def test_the_watch_calls_on_gone_once_and_stops_looking():
    calls = []
    alive = [True]
    w = parentwatch.ParentWatch(SOME_PID, lambda: calls.append(1), poll=0.01, windows=False,
                                ppid=lambda: 99, alive=lambda pid: alive[0]).start()
    try:
        time.sleep(0.05)
        assert calls == []
        alive[0] = False
        assert wait_for(w.gone)
        time.sleep(0.05)
        assert calls == [1]
    finally:
        w.stop()


def test_a_failing_callback_does_not_raise_from_the_thread():
    def boom():
        raise RuntimeError("no")

    w = parentwatch.ParentWatch(SOME_PID, boom, poll=0.01, windows=False,
                                ppid=lambda: 99, alive=lambda pid: False).start()
    assert wait_for(w.gone)
    w.stop()


def test_stop_ends_the_thread_and_closes_the_handle():
    h = Handle()
    w = parentwatch.ParentWatch(SOME_PID, lambda: None, poll=0.01, windows=True, handle=h,
                                ppid=lambda: SOME_PID, alive=lambda pid: True).start()
    w.stop()
    assert not w._thread.is_alive() and h.closed  # noqa: SLF001
    assert not w.gone.is_set()


def test_watching_with_no_parent_yields_none(monkeypatch):
    monkeypatch.setattr(parentwatch, "watched_parent", lambda: None)
    with parentwatch.watching(lambda: None) as w:
        assert w is None


# ------------------------------------------------------------------ the ending

def test_end_takes_the_graceful_ending_with_its_reason():
    g = realtime.GracefulSignals()
    g.end(realtime.END_PARENT_GONE)
    assert g.event.is_set() and g.reason == realtime.END_PARENT_GONE
    assert realtime._live_stop_reason(None, None, signals=g) == realtime.END_PARENT_GONE  # noqa: SLF001


def test_end_keeps_a_reason_already_given():
    g = realtime.GracefulSignals()
    g.reason = realtime.END_INTERRUPT
    g.event.set()
    g.end(realtime.END_PARENT_GONE)
    assert g.reason == realtime.END_INTERRUPT


# ------------------------------------------------------------------ real processes

def test_killing_the_parent_ends_the_take_within_seconds(tmp_path):
    """The real thing, on this system: a parent killed outright, a child that ends itself."""
    doc = selfcheck.check_parent_gone({"tmp": tmp_path, "strict": False})
    assert doc["reason"] == realtime.END_PARENT_GONE
    assert doc["seconds"] < selfcheck.PARENT_GONE_S


def test_a_child_reads_its_parent_from_the_mark(tmp_path):
    doc = selfcheck.check_child_launch({"tmp": tmp_path, "strict": False})
    assert doc["frozen"] is False


# ------------------------------------------------------------------ the transports

def _short_sock(name: str) -> str:
    p = Path(tempfile.gettempdir()) / f"plume-W{os.getpid()}-{name}.sock"
    try:
        p.unlink()
    except OSError:
        pass
    return str(p)


@pytest.fixture(scope="module")
def material(tmp_path_factory):
    import numpy as np
    import soundfile as sf

    d = tmp_path_factory.mktemp("parentwatch_material")
    sess = compose(PromptSpec(styles=["lofi"], bpm=80.0, key="C major", movements=1, mood=[],
                              name="parentwatch"), seed=7)
    p = d / "human.wav"
    render(sess, out_path=str(p), movement=0, bars=(0, 8))
    x, _ = sf.read(str(p), dtype="float32", always_2d=True)
    return {"session": sess, "human": x.mean(axis=1).astype(np.float32)}


@pytest.fixture
def parent_that_dies(monkeypatch, tmp_path):
    """A take whose parent is alive for about a second and then gone."""
    monkeypatch.setenv(realtime.SESSION_DIR_ENV, str(tmp_path / "reg"))
    (tmp_path / "reg").mkdir()
    dies_at = [None]

    def alive(pid):
        assert pid == SOME_PID
        if dies_at[0] is None:
            dies_at[0] = time.monotonic() + 1.0
        return time.monotonic() < dies_at[0]

    monkeypatch.setattr(parentwatch, "watched_parent", lambda: SOME_PID)
    monkeypatch.setattr(oscompat, "pid_alive", alive)

    def no_handle(pid):
        raise OSError("no handle in this test")

    monkeypatch.setattr(parentwatch, "_WindowsHandle", no_handle)
    return dies_at


def _ending(rec: Path) -> dict:
    return json.loads((rec / "ending.json").read_text())


# A short cap, so a broken watch fails in seconds on the cap reason instead of
# hanging the run. The parent is gone after about a second, well inside it.
SHORT_CAP_MIN = 0.25


@pytest.mark.usefixtures("fake_device_consent")
def test_lead_ends_with_its_parent(material, parent_that_dies, tmp_path):
    rec = tmp_path / "rec"
    t0 = time.monotonic()
    with patched_module("sounddevice", fake_audio(material["human"], rate_x=12.0)):
        realtime.lead(session=material["session"], seed=0, role=roles_mod.RoleParams(role="lead"),
                      record_dir=str(rec), socket_path=_short_sock("lead"), status=False,
                      max_minutes=SHORT_CAP_MIN)
    assert time.monotonic() - t0 < SHORT_CAP_MIN * 60.0
    assert parent_that_dies[0] is not None, "the take never watched its parent"
    assert _ending(rec)["reason"] == realtime.END_PARENT_GONE


@pytest.mark.usefixtures("fake_device_consent")
def test_jam_ends_with_its_parent(material, parent_that_dies, tmp_path):
    rec = tmp_path / "rec"
    with patched_module("sounddevice", fake_audio(material["human"], rate_x=12.0)):
        realtime.jam(style="lofi", seed=0, params=mind_mod.MindParams(), record_dir=str(rec),
                     socket_path=_short_sock("jam"), max_minutes=SHORT_CAP_MIN)
    assert parent_that_dies[0] is not None, "the take never watched its parent"
    assert _ending(rec)["reason"] == realtime.END_PARENT_GONE
