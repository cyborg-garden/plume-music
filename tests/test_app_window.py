"""``plume app`` in a Mac window of its own, with a stand-in window toolkit.

No window opens and no display is needed: the toolkit here records what it was asked to
do, and a test drives it from another thread the way a person would.  The bridge is real,
on a real loopback port, with a private state folder.  No audio device is opened and no
take starts.  The real window is checked on a Mac runner by packaging/window_check.py.
"""
from __future__ import annotations

import signal
import sys
import threading
import time

import pytest
from conftest import WINDOWS, signal_self
from test_app import QUIET, _login, library, state  # noqa: F401 - fixtures

from plume import app as plume_app
from plume import appwindow, gui
from test_gui_bridge import Client


class _Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def fire(self):
        """True when a handler held the window open, as pywebview's own events say."""
        return any(h() is False for h in self.handlers)


class _Events:
    def __init__(self):
        self.closing = _Event()
        self.loaded = _Event()


class FakeWindow:
    def __init__(self, title, kwargs):
        self.title, self.kwargs = title, kwargs
        self.events = _Events()
        self.loaded: list[str] = []
        self.gone = threading.Event()
        self.closed_by = None

    def load_url(self, url):
        self.loaded.append(url)

    def get_current_url(self):
        return self.loaded[-1] if self.loaded else None

    def destroy(self):
        self.closed_by = self.closed_by or "plume"
        self.gone.set()

    def person_closes(self) -> bool:
        """The red button or Quit in the menu: True if the window went at once."""
        if self.events.closing.fire():
            return False
        self.closed_by = "person"
        self.gone.set()
        return True


class FakeToolkit:
    """pywebview's create_window and start, with the window's run loop as a wait."""

    def __init__(self, person=None):
        self.person = person
        self.windows: list[FakeWindow] = []
        self.started = None
        self.main_thread = None
        self.settings = {"OPEN_EXTERNAL_LINKS_IN_BROWSER": None}

    def create_window(self, title, url=None, **kwargs):
        assert url is None, "the window opens on its own skeleton first"
        window = FakeWindow(title, kwargs)
        self.windows.append(window)
        return window

    def start(self, func=None, args=None, **kwargs):
        self.started = kwargs
        self.main_thread = threading.current_thread() is threading.main_thread()
        (window,) = self.windows
        threading.Thread(target=func, args=args or (), daemon=True).start()
        if self.person is not None:
            threading.Thread(target=self.person, args=(window,), daemon=True).start()
        # The run loop: short waits, so a signal handler can run on this thread.
        until = time.monotonic() + 30
        while not window.gone.wait(0.05):
            assert time.monotonic() < until, "the window never closed"


def _page_link(window, timeout=10.0):
    until = time.monotonic() + timeout
    while not window.loaded:
        assert time.monotonic() < until, "the window never went to the page"
        time.sleep(0.02)
    return window.loaded[0]


def _no_browser(url):
    raise AssertionError(f"a window app opened the browser: {url}")


@pytest.fixture
def no_browser(monkeypatch):
    monkeypatch.setattr(gui, "open_in_browser", _no_browser)


def _run(library, toolkit, monkeypatch=None, stopped=None):
    if stopped is not None:
        real = gui.guitake.TakeRunner.shutdown

        def shutdown(self, *a, **kw):
            stopped.append("take")
            return real(self, *a, **kw)

        monkeypatch.setattr(gui.guitake.TakeRunner, "shutdown", shutdown)
    return plume_app.run(takes=library, window=toolkit, **QUIET)


# ------------------------------------------------------------------ opening

def test_the_window_opens_on_its_skeleton_then_logs_in_to_the_page(library, state, no_browser):  # noqa: F811
    seen = {}

    def person(window):
        url = _page_link(window)
        client = _login(url)
        seen["takes"] = client.get("/api/takes")[0].status
        seen["again"] = client.get("/api/session")[0].status
        window.person_closes()

    toolkit = FakeToolkit(person)
    doc = _run(library, toolkit)
    assert doc == {"already_open": False, "take_stopped": True}
    (window,) = toolkit.windows
    assert toolkit.main_thread is True
    assert window.title == "Plume"
    # No bridge into Python: the page reaches Python only through its bridge's HTTP.
    assert "js_api" not in window.kwargs
    assert window.kwargs["html"] == appwindow.SKELETON
    assert window.kwargs["background_color"] == appwindow.BACKGROUND
    (url,) = window.loaded
    assert url.startswith("http://127.0.0.1:") and "/auth?token=" in url
    assert seen == {"takes": 200, "again": 200}
    # Nothing is left to say a Plume is open.
    assert [p.name for p in state.iterdir() if p.suffix == ".json"] == []


def test_the_skeleton_is_words_alone(state):  # noqa: F811
    page = appwindow.SKELETON.lower()
    assert "<script" not in page and "default-src 'none'" in page
    assert "plume" in page and "opening" in page
    assert appwindow.BACKGROUND.lower() in page
    # The page's own Day colour, so the skeleton and the page are one surface.
    css = (gui._STATIC_DIR / "plume.css").read_text(encoding="utf-8")  # noqa: SLF001
    assert f"--field: {appwindow.BACKGROUND}" in css


# ------------------------------------------------------------------ closing

def test_closing_the_window_quits_the_way_quit_does(library, state, monkeypatch, no_browser):  # noqa: F811
    held = []

    def person(window):
        _page_link(window)
        held.append(window.person_closes())

    stopped = []
    toolkit = FakeToolkit(person)
    doc = _run(library, toolkit, monkeypatch, stopped)
    (window,) = toolkit.windows
    # The close is held a moment, then Plume closes the window itself, once the take is asked.
    assert held == [False] and window.closed_by == "plume"
    assert "take" in stopped and doc["take_stopped"] is True
    assert [p.name for p in state.iterdir() if p.suffix == ".json"] == []


def test_quit_on_the_page_closes_the_window(library, state, monkeypatch, no_browser):  # noqa: F811
    answers = []

    def person(window):
        client = _login(_page_link(window))
        resp, _ = client.post("/api/quit", {})
        answers.append(resp.status)

    stopped = []
    toolkit = FakeToolkit(person)
    doc = _run(library, toolkit, monkeypatch, stopped)
    (window,) = toolkit.windows
    assert answers == [200] and window.closed_by == "plume"
    assert "take" in stopped and doc["take_stopped"] is True


@pytest.mark.parametrize("sig", [s for s in ("SIGTERM", "SIGHUP") if hasattr(signal, s)])
@pytest.mark.skipif(WINDOWS, reason="the window is a Mac's; SIGBREAK is covered by oscompat's own tests")
def test_a_system_shutdown_closes_the_window_the_way_quit_does(library, state, sig, no_browser):  # noqa: F811
    before = signal.getsignal(getattr(signal, sig))

    def person(window):
        _page_link(window)
        signal_self(getattr(signal, sig))

    toolkit = FakeToolkit(person)
    doc = _run(library, toolkit)
    assert toolkit.windows[0].closed_by == "plume" and doc["take_stopped"] is True
    assert signal.getsignal(getattr(signal, sig)) is before


def test_a_close_before_the_page_is_up_still_quits(library, state, monkeypatch, no_browser):  # noqa: F811
    real = plume_app.App.start

    def slow_start(self):
        time.sleep(0.3)
        return real(self)

    monkeypatch.setattr(plume_app.App, "start", slow_start)

    def person(window):
        window.person_closes()

    toolkit = FakeToolkit(person)
    doc = _run(library, toolkit)
    (window,) = toolkit.windows
    assert window.closed_by == "plume" and window.loaded == []
    assert doc["take_stopped"] is True


def test_a_window_whose_app_failed_closes_and_says_why(library, state, monkeypatch, no_browser):  # noqa: F811
    def broken(self):
        raise plume_app.AppError("Plume could not open: test")

    monkeypatch.setattr(plume_app.App, "start", broken)
    toolkit = FakeToolkit()
    with pytest.raises(plume_app.AppError, match="test"):
        _run(library, toolkit)
    assert toolkit.windows[0].gone.is_set()
    assert [p.name for p in state.iterdir() if p.suffix == ".json"] == []


def test_a_window_with_no_driver_left_closes_at_once():
    shell = appwindow.Window(FakeToolkit(), wake=lambda: None)
    assert shell._closing() is None     # noqa: SLF001 - nothing would ever close it otherwise


# ------------------------------------------------------------------ a tab that lost its key

def test_a_fresh_link_goes_to_the_window_not_a_browser(library, state, no_browser):  # noqa: F811
    seen = {}

    def person(window):
        client = _login(_page_link(window))
        keyless = Client(client.server)
        keyless.cookie = client.cookie
        resp, _ = keyless.post("/api/reopen", {})
        seen["reopen"] = resp.status
        seen["loaded"] = list(window.loaded)
        window.person_closes()

    toolkit = FakeToolkit(person)
    _run(library, toolkit)
    assert seen["reopen"] == 200 and len(seen["loaded"]) == 2
    assert seen["loaded"][0] != seen["loaded"][1]


# ------------------------------------------------------------------ held to its own origin

def test_links_that_open_a_new_window_go_to_the_browser_by_plumes_own_word(library, state, no_browser):  # noqa: F811
    toolkit = FakeToolkit(lambda window: (_page_link(window), window.person_closes()))
    _run(library, toolkit)
    assert toolkit.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] is True
    assert appwindow.EXTERNAL_LINKS_IN_BROWSER is True


def test_a_window_that_leaves_its_origin_goes_back_to_plume(library, state, no_browser):  # noqa: F811
    seen = {}

    def person(window):
        first = _page_link(window)
        origin = first.split("/auth?", 1)[0]
        # A page of Plume's own: left where it is.
        window.load_url(origin + "/#takes")
        window.events.loaded.fire()
        seen["own"] = list(window.loaded)
        # Somewhere else: sent back with a fresh link of its own.
        window.load_url("https://example.com/")
        window.events.loaded.fire()
        seen["away"] = list(window.loaded)
        seen["origin"] = origin
        window.person_closes()

    toolkit = FakeToolkit(person)
    _run(library, toolkit)
    assert len(seen["own"]) == 2
    first, _, away, back = seen["away"]
    assert away == "https://example.com/"
    assert back.startswith(seen["origin"] + "/auth?token=") and back != first


def test_the_skeleton_is_left_alone_before_the_app_is_up():
    shell = appwindow.Window(FakeToolkit(), wake=lambda: None)
    shell.window = FakeWindow("Plume", {})
    shell.window.load_url("https://example.com/")
    assert shell._loaded() is False      # noqa: SLF001 - no app yet: nothing to go back to


def test_a_load_before_the_page_is_sent_mints_no_second_link():
    shell = appwindow.Window(FakeToolkit(), wake=lambda: None)
    shell.window = FakeWindow("Plume", {})
    minted = []
    server = type("Server", (), {"origin": "http://127.0.0.1:5555",
                                 "first_url": lambda self: minted.append(1) or "x"})()
    shell.app = type("App", (), {"server": server, "quitting": False})()
    shell.window.load_url("file:///skeleton")
    assert shell._loaded() is False and minted == []    # noqa: SLF001


AT = "@"  # built at run time so the strings never look like a login in a link


@pytest.mark.parametrize("url, ok", [
    ("http://127.0.0.1:5555/", True),
    ("http://127.0.0.1:5555/auth?token=x", True),
    ("http://127.0.0.1:5555", True),
    ("http://127.0.0.1:5556/", False),
    ("https://127.0.0.1:5555/", False),
    ("http://localhost:5555/", False),
    ("http://127.0.0.1.example.com:5555/", False),
    ("http://127.0.0.1:5555" + AT + "example.com/", False),
    ("http://user" + AT + "127.0.0.1:5555/", False),
    ("http://127.0.0.1:notaport/", False),
    ("file:///etc/hosts", False),
    ("about:blank", False),
    ("", False),
    (None, False),
])
def test_only_the_bridges_own_origin_counts(url, ok):
    assert appwindow.on_origin(url, "http://127.0.0.1:5555") is ok


# ------------------------------------------------------------------ which shell

def test_the_browser_is_kept_off_a_mac(monkeypatch):
    monkeypatch.delenv(appwindow.WINDOW_ENV, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "webview", FakeToolkit())
    assert appwindow.toolkit() is None


def test_a_mac_with_the_toolkit_gets_a_window(monkeypatch):
    fake = FakeToolkit()
    monkeypatch.delenv(appwindow.WINDOW_ENV, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", fake)
    assert appwindow.toolkit() is fake


def test_a_mac_without_the_toolkit_gets_the_browser(monkeypatch):
    monkeypatch.delenv(appwindow.WINDOW_ENV, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", None)   # import fails
    assert appwindow.toolkit() is None


def test_the_window_can_be_turned_off(monkeypatch):
    monkeypatch.setenv(appwindow.WINDOW_ENV, "0")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", FakeToolkit())
    assert appwindow.toolkit() is None


def test_off_the_main_thread_it_is_the_browser(monkeypatch):
    monkeypatch.delenv(appwindow.WINDOW_ENV, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", FakeToolkit())
    got = []
    t = threading.Thread(target=lambda: got.append(appwindow.toolkit()))
    t.start()
    t.join()
    assert got == [None]


def test_the_tests_never_open_a_window():
    """conftest sets this for the whole run, whatever is installed."""
    import os
    assert os.environ.get(appwindow.WINDOW_ENV) == "0"
    assert appwindow.toolkit() is None
