"""``plume app``: the bridge run as an app, with Quit, one copy at a time, and a reaper.

Real servers on real loopback ports, with a private state folder and session registry.
No browser opens: every opener here is a stand-in that only records the link, or follows
it the way a browser would.  No audio device is opened and no take starts.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

import pytest
from conftest import WINDOWS, signal_self

from plume import app as plume_app
from plume import cli, gui
from test_gui_bridge import Client


def _no_spawner(argv, log_path):  # noqa: ARG001
    raise AssertionError("nothing in these tests starts a take")


QUIET = {"spawner": _no_spawner, "lister": lambda: [], "sessions": lambda: []}


@pytest.fixture
def state(tmp_path, monkeypatch, plume_registry):  # noqa: ARG001 - a private session registry too
    folder = tmp_path / "state"
    monkeypatch.setenv(gui.STATE_DIR_ENV, str(folder))
    return folder


@pytest.fixture
def library(tmp_path):
    folder = tmp_path / "takes"
    folder.mkdir()
    return folder


def _login(url):
    """Follow a one-time link the way a browser does: a cookie, and the key in the fragment."""
    found = re.fullmatch(r"http://127\.0\.0\.1:(\d+)(/auth\?token=\S+)", url)
    assert found, url
    port = int(found.group(1))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("GET", found.group(2), skip_host=True, skip_accept_encoding=True)
    conn.putheader("Host", f"127.0.0.1:{port}")
    conn.putheader("Sec-Fetch-Site", "none")
    conn.endheaders()
    resp = conn.getresponse()
    resp.read()
    conn.close()
    assert resp.status == 303, resp.status
    client = Client(type("Bridge", (), {"port": port})())
    client.cookie = resp.getheader("Set-Cookie").split(";", 1)[0]
    client.csrf = re.fullmatch(r"/#k=([0-9a-f]{64})", resp.getheader("Location")).group(1)
    return client


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# ------------------------------------------------------------------ the bridge, as an app's

@pytest.fixture
def app_server(library, state):  # noqa: ARG001
    quits, opened = [], []
    srv = gui.GuiServer(roots=[library], log=lambda line: None, on_quit=lambda: quits.append(1),
                        opener=lambda url: opened.append(url) or True, **QUIET).start()
    srv.quits, srv.opened = quits, opened
    yield srv
    srv.close()


def test_the_page_is_told_it_belongs_to_an_app(app_server, library):
    _, out = Client(app_server).login().get("/api/session")
    assert json.loads(out)["app"] is True
    plain = gui.GuiServer(roots=[library], log=lambda line: None, write_state=False, **QUIET).start()
    try:
        _, out = Client(plain).login().get("/api/session")
        assert json.loads(out)["app"] is False
    finally:
        plain.close()


def test_quit_stops_the_take_then_answers_then_asks_the_app_to_close(app_server, monkeypatch):
    order = []
    monkeypatch.setattr(app_server.takes, "shutdown", lambda: order.append("take") or True)
    client = Client(app_server).login()
    resp, out = client.post("/api/quit", {})
    assert resp.status == 200 and json.loads(out) == {"quitting": True, "stopped": True}
    assert order == ["take"] and app_server.quits == [1]


def test_quit_needs_the_page_key(app_server):
    client = Client(app_server).login()
    client.csrf = None
    assert client.post("/api/quit", {})[0].status == 403
    assert app_server.quits == []


def test_a_bridge_someone_runs_themselves_has_no_quit(library, state):  # noqa: ARG001
    srv = gui.GuiServer(roots=[library], log=lambda line: None, **QUIET).start()
    try:
        assert Client(srv).login().post("/api/quit", {})[0].status == 404
    finally:
        srv.close()


def test_a_tab_without_its_key_can_ask_for_a_fresh_tab(app_server):
    client = Client(app_server).login()
    keyless = Client(app_server)
    keyless.cookie = client.cookie
    resp, out = keyless.post("/api/reopen", {})
    assert resp.status == 200 and json.loads(out) == {"opened": True}
    # The fresh link went to the browser, and it works, once.
    (url,) = app_server.opened
    assert url.encode() not in out
    assert _login(url).get("/api/takes")[0].status == 200
    # Not again at once: nothing can fill a screen with tabs.
    assert keyless.post("/api/reopen", {})[0].status == 409
    assert len(app_server.opened) == 1
    assert url.split("token=")[1] not in "".join(str(x) for x in app_server.opened[1:])


def test_a_fresh_tab_still_needs_the_cookie_and_the_origin(app_server):
    anon = Client(app_server)
    assert anon.post("/api/reopen", {})[0].status == 401
    client = Client(app_server).login()
    keyless = Client(app_server)
    keyless.cookie = client.cookie
    assert keyless.post("/api/reopen", {}, Origin="http://evil.example")[0].status == 403
    assert keyless.post("/api/reopen", {}, **{"Sec-Fetch-Site": "cross-site"})[0].status == 403
    assert keyless.post("/api/reopen", {}, **{"Content-Type": "text/plain"})[0].status == 415
    assert keyless.post("/api/reopen", {"x": 1})[0].status == 400
    assert app_server.opened == []


def test_no_browser_means_no_fresh_tab(library, state):  # noqa: ARG001
    srv = gui.GuiServer(roots=[library], log=lambda line: None, **QUIET).start()
    try:
        client = Client(srv).login()
        # Not 409: there is no browser to try again with, and the page stops offering it.
        assert client.post("/api/reopen", {})[0].status == 404
    finally:
        srv.close()


def test_an_apps_refusals_never_name_a_command(app_server):
    anon = Client(app_server)
    for path, site in (("/api/takes", "same-origin"), (f"/auth?token={'0' * 32}.{'0' * 64}", "none")):
        _, out = anon.get(path, headers={"Sec-Fetch-Site": site})
        assert "plume gui" not in out.decode() and "Open Plume again" in out.decode(), path


def test_the_server_binds_without_looking_up_its_own_name(library, state, monkeypatch):  # noqa: ARG001
    """Inside a macOS app bundle that lookup takes 35 seconds."""
    def slow(*args):
        raise AssertionError("looked up the host's name")

    monkeypatch.setattr("socket.getfqdn", slow)
    srv = gui.GuiServer(roots=[library], log=lambda line: None, write_state=False, **QUIET).start()
    try:
        assert srv.httpd.server_name == "127.0.0.1" and srv.httpd.server_port == srv.port
    finally:
        srv.close()


# ------------------------------------------------------------------ the app itself

def _quitting_opener(seen):
    """A browser that opens the page, and a person who presses Quit on it."""
    def opener(url):
        seen.append(url)

        def press_quit():
            client = _login(url)
            assert client.post("/api/quit", {})[0].status == 200

        threading.Thread(target=press_quit, daemon=True).start()
        return True
    return opener


def test_the_app_opens_its_page_and_quit_closes_it(library, state):
    seen = []
    doc = plume_app.run(takes=library, opener=_quitting_opener(seen), write=seen.append, **QUIET)
    assert doc == {"already_open": False, "take_stopped": True}
    assert len(seen) == 1 and seen[0].startswith("http://127.0.0.1:")
    # Nothing is left to say a Plume is open.
    assert [p.name for p in state.iterdir() if p.suffix == ".json"] == []


def test_quit_stops_a_running_take_before_the_app_closes(library, state, monkeypatch):
    stopped = []
    real = gui.GuiServer.close

    def close(self):
        stopped.append("server")
        real(self)

    monkeypatch.setattr(gui.GuiServer, "close", close)

    def wait(running):
        monkeypatch.setattr(running.server.takes, "shutdown", lambda: stopped.append("take") or True)
        running.quit()
        assert running.wait(5)

    doc = plume_app.run(takes=library, opener=lambda url: True, wait=wait, **QUIET)
    # The bridge's own close asks again, and finds nothing left to wait for.
    assert stopped[:2] == ["take", "server"] and doc["take_stopped"] is True


def test_a_take_that_will_not_stop_is_said_without_a_command(library, state, monkeypatch, capsys):  # noqa: ARG001
    monkeypatch.setattr(gui, "open_in_browser", lambda url: True)
    monkeypatch.setattr(gui.guitake.TakeRunner, "shutdown", lambda self, **kw: False)
    monkeypatch.setattr(plume_app.App, "wait", lambda self, timeout=None: True)
    assert cli.main(["app", "--takes", str(library)]) == 0
    out = capsys.readouterr()
    assert "still ending" in out.out
    for words in ("plume stop", "plume gui", "Ctrl-C", "terminal"):
        assert words not in out.out + out.err


def test_with_no_browser_the_link_is_given_in_plain_words(library, state):  # noqa: ARG001
    said = []

    def wait(running):
        running.quit()

    plume_app.run(takes=library, opener=lambda url: False, wait=wait, write=said.append, **QUIET)
    assert len(said) == 1 and said[0].startswith("Open this link in your browser: http://127.0.0.1:")


def test_the_app_never_prints_the_terminal_words_of_plume_gui(library, state, monkeypatch, capsys):  # noqa: ARG001
    seen = []
    monkeypatch.setattr(gui, "open_in_browser", _quitting_opener(seen))
    assert cli.main(["app", "--takes", str(library)]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "Plume has closed."
    for words in ("Ctrl-C", "plume gui", "terminal", "token="):
        assert words not in out.out + out.err


@pytest.mark.parametrize("sig", [s for s in ("SIGTERM", "SIGHUP") if hasattr(signal, s)])
@pytest.mark.skipif(WINDOWS, reason="raise_signal of SIGBREAK on Windows is covered by oscompat's own tests")
def test_a_system_shutdown_quits_the_way_quit_does(library, state, sig):  # noqa: ARG001
    before = signal.getsignal(getattr(signal, sig))

    def wait(running):
        signal_self(getattr(signal, sig))
        assert running.wait(5)

    doc = plume_app.run(takes=library, opener=lambda url: True, wait=wait, **QUIET)
    assert doc["take_stopped"] is True
    assert signal.getsignal(getattr(signal, sig)) is before


def test_a_handler_python_did_not_set_is_left_alone_on_the_way_out(library, state, monkeypatch):  # noqa: ARG001
    """In an embedded host signal.signal can answer None: putting None back would raise."""
    real = signal.signal
    put_back = []

    def fake_signal(sig, handler):
        put_back.append(handler)
        if handler is None:
            raise TypeError("signal handler must be signal.SIG_IGN, signal.SIG_DFL, or a callable")
        return None

    monkeypatch.setattr(plume_app, "_catch_quit_signals", lambda quit_: {signal.SIGINT: None})
    monkeypatch.setattr(signal, "signal", fake_signal)
    try:
        doc = plume_app.run(takes=library, opener=lambda url: True, wait=lambda running: None, **QUIET)
    finally:
        monkeypatch.setattr(signal, "signal", real)
    assert doc["take_stopped"] is True and put_back == []


def test_json_output_is_json_alone_with_the_link_on_stderr(library, state, monkeypatch, capsys):  # noqa: ARG001
    monkeypatch.setattr(gui, "open_in_browser", lambda url: False)
    monkeypatch.setattr(plume_app.App, "wait", lambda self, timeout=None: True)
    assert cli.main(["app", "--json", "--takes", str(library)]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out) == {"already_open": False, "take_stopped": True}
    assert out.err.startswith("Open this link in your browser: http://127.0.0.1:")


# ------------------------------------------------------------------ one at a time

def test_a_second_launch_opens_the_first_apps_page(library, state):  # noqa: ARG001
    up = threading.Event()
    first = {}

    def wait(running):
        first["port"] = running.server.port
        up.set()
        assert running.wait(20)

    thread = threading.Thread(target=lambda: first.update(doc=plume_app.run(
        takes=library, opener=lambda url: True, wait=wait, **QUIET)), daemon=True)
    thread.start()
    try:
        assert up.wait(10)
        seen = []
        doc = plume_app.run(takes=library, opener=lambda url: seen.append(url) or True, **QUIET)
        assert doc == {"already_open": True, "opened": True}
        (url,) = seen
        assert f":{first['port']}/auth?token=" in url
        # It is a real link to the first app.
        assert _login(url).get("/api/takes")[0].status == 200
        # And no second bridge was started.
        assert sorted(p.name for p in state.glob("gui-*.json")) == [f"gui-{first['port']}.json"]
        assert plume_app._read_holder(plume_app.app_state_path()) == (os.getpid(), first["port"])
    finally:
        _login(gui.fresh_url()).post("/api/quit", {})
        thread.join(20)
    assert first["doc"]["already_open"] is False
    assert not plume_app.app_state_path().exists()


def test_a_second_launch_with_no_browser_gives_the_link_in_plain_words(library, state):  # noqa: ARG001
    up = threading.Event()

    def wait(running):
        up.set()
        assert running.wait(20)

    thread = threading.Thread(target=lambda: plume_app.run(takes=library, opener=lambda url: True,
                                                           wait=wait, **QUIET), daemon=True)
    thread.start()
    try:
        assert up.wait(10)
        said = []
        doc = plume_app.run(takes=library, opener=lambda url: False, write=said.append, **QUIET)
        assert said == []                # the command says it, once, in its own words
        assert doc["already_open"] is True and doc["opened"] is False
        assert doc["link"].startswith("http://127.0.0.1:")
    finally:
        _login(gui.fresh_url()).post("/api/quit", {})
        thread.join(20)


def test_a_second_launch_from_the_cli_gives_the_link_once_and_no_blank_line(library, state, monkeypatch, capsys):  # noqa: ARG001
    up = threading.Event()

    def wait(running):
        up.set()
        assert running.wait(20)

    thread = threading.Thread(target=lambda: plume_app.run(takes=library, opener=lambda url: True,
                                                           wait=wait, **QUIET), daemon=True)
    thread.start()
    try:
        assert up.wait(10)
        monkeypatch.setattr(gui, "open_in_browser", lambda url: False)
        assert cli.main(["app", "--takes", str(library)]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("Plume is already open. Open this link in your browser: http://127.0.0.1:")
    finally:
        _login(gui.fresh_url()).post("/api/quit", {})
        thread.join(20)


def test_only_one_launch_can_claim_the_place(state):
    path = plume_app.app_state_path()
    assert plume_app._claim(path) is True
    assert plume_app._claim(path) is False
    assert plume_app._read_holder(path) == (os.getpid(), 0)
    if not WINDOWS:
        assert path.stat().st_mode & 0o777 == 0o600
    plume_app._release(path)
    assert not path.exists()
    assert state.is_dir()


def test_a_place_left_by_a_crash_is_taken_over(state):  # noqa: ARG001
    path = plume_app.app_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": _dead_pid(), "port": 0}))
    assert plume_app.claim_or_find(path, wait=5) is None
    assert plume_app._read_holder(path) == (os.getpid(), 0)


def test_a_place_held_by_a_reused_pid_that_never_answers_is_taken_over(state):  # noqa: ARG001
    """The pid is alive, but it is not Plume: nothing answers on its port."""
    path = plume_app.app_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": os.getppid(), "port": 1}))
    started = time.monotonic()
    assert plume_app.claim_or_find(path, wait=0.3) is None
    assert time.monotonic() - started < 5
    assert plume_app._read_holder(path) == (os.getpid(), 0)


def _aged(path, seconds=3600):
    os.utime(path, (time.time() - seconds, time.time() - seconds))


class _Clock:
    """A clock that a sleep moves on, so a wait runs out without waiting."""

    def __init__(self, on_sleep=None):
        self.now = 0.0
        self.sleeps = 0
        self.on_sleep = on_sleep

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps += 1
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.sleeps)


@pytest.mark.parametrize("junk", ["", "{", "[]", '{"pid": true, "port": 0}', '{"pid": "1", "port": 0}'])
def test_an_old_place_that_cannot_be_read_is_taken_over_at_once(state, junk):  # noqa: ARG001
    path = plume_app.app_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(junk)
    _aged(path)
    clock = _Clock()
    assert plume_app.claim_or_find(path, wait=30, clock=clock, sleep=clock.sleep) is None
    assert clock.sleeps == 0
    assert plume_app._read_holder(path) == (os.getpid(), 0)


@pytest.mark.parametrize("junk", ["", '{"pid": 1'])
def test_a_young_place_that_cannot_be_read_is_an_app_still_starting(state, monkeypatch, junk):  # noqa: ARG001
    """An empty or half-written app.json is a first launch mid-write, not a crash."""
    path = plume_app.app_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(junk)
    monkeypatch.setattr(plume_app, "_link_to", lambda pid, port: "LINK" if port == 5 else None)

    def first_finishes_writing(n):
        if n == 3:
            path.write_text(json.dumps({"pid": os.getpid(), "port": 5}))

    clock = _Clock(first_finishes_writing)
    assert plume_app.claim_or_find(path, wait=30, clock=clock, sleep=clock.sleep) == "LINK"
    assert plume_app._read_holder(path) == (os.getpid(), 5)       # the first app's claim stands


def test_a_young_unreadable_place_is_taken_over_only_once_the_wait_runs_out(state):  # noqa: ARG001
    path = plume_app.app_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    clock = _Clock()
    assert plume_app.claim_or_find(path, wait=2, clock=clock, sleep=clock.sleep) is None
    assert clock.now >= 2
    assert plume_app._read_holder(path) == (os.getpid(), 0)


def test_an_unreadable_place_replaced_while_judged_is_not_removed(state, monkeypatch):  # noqa: ARG001
    """Judged stale, then a launch took the place: the new claim is not the one removed."""
    path = plume_app.app_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    real = plume_app._find_running
    claims = []

    def find_then_replaced(p, **kw):
        found = real(p, **kw)
        if not claims:
            claims.append(1)
            plume_app._unlink(p)
            p.write_text(json.dumps({"pid": os.getppid(), "port": 0}))
        return found

    monkeypatch.setattr(plume_app, "_find_running", find_then_replaced)
    monkeypatch.setattr(plume_app, "_link_to", lambda pid, port: None)
    clock = _Clock()
    with pytest.raises(plume_app.AppError):
        plume_app.claim_or_find(path, wait=0, attempts=1, clock=clock, sleep=clock.sleep)
    assert plume_app._read_holder(path) == (os.getppid(), 0)


def test_app_json_is_never_seen_half_written(state, monkeypatch):  # noqa: ARG001
    """The claim is linked in whole, and the port is moved into place whole."""
    path = plume_app.app_state_path()
    writes = []
    real_write = os.write

    def watched_write(fd, data):
        writes.append(path.exists() and path.read_bytes())
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", watched_write)
    assert plume_app._claim(path) is True
    plume_app._say_port(path, 4321)
    monkeypatch.setattr(os, "write", real_write)
    # Each write landed in a file of its own: app.json was absent, or still whole.
    assert writes[0] is False
    assert json.loads(writes[1]) == {"pid": os.getpid(), "port": 0}
    assert plume_app._read_holder(path) == (os.getpid(), 4321)
    assert sorted(p.name for p in state.iterdir()) == ["app.json"]
    if not WINDOWS:
        assert path.stat().st_mode & 0o777 == 0o600


def test_a_claim_still_holds_where_files_cannot_be_linked(state, monkeypatch):  # noqa: ARG001
    def no_links(src, dst):
        raise OSError("no hard links on this file system")

    monkeypatch.setattr(os, "link", no_links)
    path = plume_app.app_state_path()
    assert plume_app._claim(path) is True
    assert plume_app._claim(path) is False
    assert plume_app._read_holder(path) == (os.getpid(), 0)
    assert sorted(p.name for p in state.iterdir()) == ["app.json"]


def test_a_place_that_keeps_coming_back_is_said_in_plain_words(state, monkeypatch):  # noqa: ARG001
    path = plume_app.app_state_path()
    monkeypatch.setattr(plume_app, "_claim", lambda p, marks=None: False)
    monkeypatch.setattr(plume_app, "_find_running", lambda p, **kw: ("stale", (os.getppid(), 1)))
    with pytest.raises(plume_app.AppError) as raised:
        plume_app.claim_or_find(path, wait=0)
    assert "open Plume again" in str(raised.value) and "plume" not in str(raised.value).replace("Plume", "")


# ------------------------------------------------------------------ the reaper

def test_the_reaper_clears_what_dead_bridges_left_and_keeps_the_living(library, state):
    live = gui.GuiServer(roots=[library], log=lambda line: None, **QUIET).start()
    try:
        key = "00" * 32
        dead = _dead_pid()
        gui._write_state({"pid": dead, "port": 9, "key": key}, state / "gui-9.json")
        gui._write_state({"pid": os.getppid(), "port": 1, "key": key}, state / "gui-1.json")
        (state / "gui-7.json").write_text("{")                     # young: may be being written
        old = state / "gui-8.json"
        old.write_text("{")
        os.utime(old, (time.time() - 3600, time.time() - 3600))
        (state / "setup.json").write_text("{}")                     # not a bridge's: never touched
        (state / "gui-notes.json").write_text("{}")
        gui._write_state({"pid": dead, "port": 0}, plume_app.app_state_path())
        removed = plume_app.reap_stale()
        assert sorted(removed) == ["app.json", "gui-1.json", "gui-8.json", "gui-9.json"]
        left = sorted(p.name for p in state.iterdir())
        assert left == sorted(["gui.json", f"gui-{live.port}.json", "gui-7.json", "setup.json", "gui-notes.json"])
        assert f":{live.port}/" in gui.fresh_url()
    finally:
        live.close()


def test_the_reaper_clears_a_newest_bridge_file_that_names_a_dead_one(state):
    gui._write_state({"pid": _dead_pid(), "port": 9, "key": "00" * 32})
    assert plume_app.reap_stale() == ["gui.json"]
    assert not gui.state_path().exists()


def test_the_reaper_prunes_records_of_sessions_whose_process_died(state, plume_registry):  # noqa: ARG001
    record = plume_registry / f"{_dead_pid()}.json"
    record.write_text("{}")
    plume_app.reap_stale()
    assert not record.exists()


# ------------------------------------------------------------------ takes whose bridge died

def _sleeper():
    """A live process that is not a take, standing in for one.  It plays nothing."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def _owner(state, *, bridge, pid, folder, stop_asked=False):
    path = gui.guitake.takes_running_dir(state / "take.log") / f"{pid}.json"
    gui.guitake.write_private_atomic(path, {"bridge": bridge, "pid": pid, "folder": str(folder),
                                            "stop_asked": stop_asked})
    return path


def _rec(pid, folder):
    from plume import realtime
    return realtime.LiveSession(pid=pid, kind="lead", record_dir=str(folder) + "/")


def test_a_take_whose_bridge_died_is_stopped_by_the_next_launch(state, tmp_path):
    take = _sleeper()
    try:
        folder = tmp_path / "takes" / "2031-02-03-040506"
        path = _owner(state, bridge=_dead_pid(), pid=take.pid, folder=folder)
        stopped = []
        asked = plume_app.reap_orphan_takes(sessions=lambda: [_rec(take.pid, folder)],
                                            stopper=stopped.append, background=False)
        assert asked == [take.pid]
        assert [r.pid for r in stopped] == [take.pid]
        assert not path.exists()
    finally:
        take.kill()
        take.wait()


def test_a_take_is_found_by_its_folder_when_its_record_names_another_pid(state, tmp_path):
    """A Windows venv launcher: the record has the real interpreter's pid."""
    take = _sleeper()
    try:
        folder = tmp_path / "f"
        _owner(state, bridge=_dead_pid(), pid=take.pid, folder=folder)
        stopped = []
        plume_app.reap_orphan_takes(sessions=lambda: [_rec(take.pid + 5000, folder)],
                                    stopper=stopped.append, background=False)
        assert [(r.pid, r.own_group) for r in stopped] == [(take.pid, True)]
    finally:
        take.kill()
        take.wait()


def test_a_take_whose_bridge_lives_is_left_to_it(state, tmp_path):
    folder = tmp_path / "f"
    path = _owner(state, bridge=os.getpid(), pid=os.getpid(), folder=folder)
    stopped = []
    assert plume_app.reap_orphan_takes(sessions=lambda: [_rec(os.getpid(), folder)],
                                       stopper=stopped.append, background=False) == []
    assert stopped == [] and path.exists()


def test_a_take_already_asked_to_stop_is_not_asked_again(state, tmp_path):
    """A second ask would cut its ending short."""
    take = _sleeper()
    try:
        folder = tmp_path / "f"
        path = _owner(state, bridge=_dead_pid(), pid=take.pid, folder=folder, stop_asked=True)
        stopped = []
        plume_app.reap_orphan_takes(sessions=lambda: [_rec(take.pid, folder)],
                                    stopper=stopped.append, background=False)
        assert stopped == [] and path.exists()
    finally:
        take.kill()
        take.wait()


def test_a_reused_pid_with_no_session_record_is_never_signalled(state, tmp_path):
    """The take's pid is alive, but no session names it: only the note goes, once old."""
    folder = tmp_path / "f"
    young = _owner(state, bridge=_dead_pid(), pid=os.getppid(), folder=folder)
    stopped = []
    plume_app.reap_orphan_takes(sessions=lambda: [], stopper=stopped.append, background=False)
    assert stopped == [] and young.exists()          # may be a take still starting
    _aged(young)
    plume_app.reap_orphan_takes(sessions=lambda: [], stopper=stopped.append, background=False)
    assert stopped == [] and not young.exists()


def test_a_note_for_a_take_that_has_ended_is_cleared(state, tmp_path):
    path = _owner(state, bridge=_dead_pid(), pid=_dead_pid(), folder=tmp_path / "f")
    junk = path.with_name("123.json")
    junk.write_text("{")
    _aged(junk)
    plume_app.reap_orphan_takes(sessions=lambda: [], stopper=lambda rec: None, background=False)
    assert not path.exists() and not junk.exists()


def test_the_launch_reaper_ends_orphan_takes_through_the_session_registry(state, tmp_path, plume_registry, monkeypatch):
    from plume import realtime
    take = _sleeper()
    try:
        folder = tmp_path / "f"
        _owner(state, bridge=_dead_pid(), pid=take.pid, folder=folder)
        (plume_registry / f"{take.pid}.json").write_text(json.dumps(_rec(take.pid, folder).to_dict()))
        stopped = []
        done = threading.Event()
        monkeypatch.setattr(realtime, "stop_session", lambda rec, **kw: stopped.append(rec.pid) or done.set())
        plume_app.reap_stale()
        assert done.wait(10) and stopped == [take.pid]
    finally:
        take.kill()
        take.wait()


def test_each_launch_reaps_first(library, state):
    gui._write_state({"pid": _dead_pid(), "port": 9, "key": "00" * 32}, state / "gui-9.json")
    plume_app.run(takes=library, opener=lambda url: True, wait=lambda running: None, **QUIET)
    assert not (state / "gui-9.json").exists()


# ------------------------------------------------------------------ portability

def test_the_app_uses_nothing_posix_only_without_a_windows_branch():
    """os.kill on Windows is TerminateProcess; fork, fcntl and pwd do not exist there."""
    source = plume_app.__file__
    text = open(source, encoding="utf-8").read()
    for name in ("os.kill", "os.fork", "fcntl", "import pwd", "os.getuid", "os.setsid", "SIGKILL", "SIGUSR"):
        assert name not in text, name


def test_plume_app_is_a_verb_with_its_handler_outside_the_cli():
    parser = cli._build_parser()
    args = parser.parse_args(["app", "--takes", "somewhere"])
    assert args.takes == "somewhere"
    assert "def cmd_app" not in open(cli.__file__, encoding="utf-8").read()


# ------------------------------------------------------------------ an update under a running app

def _built_app(tmp_path, monkeypatch):
    """A stand-in for the built app's own executable, so this run counts as one."""
    exe = tmp_path / "bundle" / "plume"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"one build")
    monkeypatch.setattr(gui, "frozen_executable", lambda: str(exe))
    return exe


def _install_over(exe):
    """What an installer does: a new file put in the old one's place."""
    new = exe.with_name(exe.name + ".new")
    new.write_bytes(b"the next build")
    os.replace(new, exe)


def test_start_is_refused_in_plain_words_once_the_app_was_updated(library, state, tmp_path, monkeypatch):  # noqa: ARG001
    exe = _built_app(tmp_path, monkeypatch)
    srv = gui.GuiServer(roots=[library], log=lambda line: None, on_quit=lambda: None,
                        opener=lambda url: True, **QUIET).start()
    try:
        client = Client(srv).login()
        _install_over(exe)
        resp, out = client.post("/api/start", {})
        assert resp.status == 409
        assert json.loads(out)["error"] == "Plume was updated. Quit Plume and open it again."
    finally:
        srv.close()


def test_start_is_not_refused_while_the_app_is_the_one_it_launched_as(library, state, tmp_path, monkeypatch):  # noqa: ARG001
    _built_app(tmp_path, monkeypatch)
    srv = gui.GuiServer(roots=[library], log=lambda line: None, on_quit=lambda: None,
                        opener=lambda url: True, **QUIET).start()
    try:
        resp, out = Client(srv).login().post("/api/start", {})
        assert "updated" not in json.loads(out).get("error", "")
    finally:
        srv.close()


def test_a_run_from_source_never_counts_as_updated(library, state):  # noqa: ARG001
    assert gui.frozen_executable() is None
    srv = gui.GuiServer(roots=[library], log=lambda line: None, write_state=False, **QUIET)
    assert srv.launched_as is None and srv.updated() is False
    assert plume_app.launch_marks()["exe"] is None


def _first_app(library, marks_exe=None):
    """A first app, run on a thread.  Its port, once up, and its result, once closed."""
    up = threading.Event()
    first = {}

    def wait(running):
        first["port"] = running.server.port
        first["app"] = running
        up.set()
        running.wait(20)

    thread = threading.Thread(target=lambda: first.update(doc=plume_app.run(
        takes=library, opener=lambda url: True, wait=wait, **QUIET)), daemon=True)
    thread.start()
    assert up.wait(10)
    return first, thread


def test_opening_an_updated_app_ends_the_copy_from_before_and_starts_fresh(library, state, tmp_path, monkeypatch):  # noqa: ARG001
    exe = _built_app(tmp_path, monkeypatch)
    first, thread = _first_app(library)
    try:
        before = plume_app._read_doc(plume_app.app_state_path())
        assert before["exe"] == str(exe) and before["exe_id"] == gui.executable_identity(str(exe))
        _install_over(exe)
        second = {}
        opened = []

        def wait(running):
            second["port"] = running.server.port
            running.quit()

        doc = plume_app.run(takes=library, opener=lambda url: opened.append(url) or True, wait=wait, **QUIET)
        thread.join(20)
        assert not thread.is_alive() and first["doc"]["already_open"] is False
        assert doc["already_open"] is False and second["port"] != first["port"]
        assert len(opened) == 1 and f":{second['port']}/" in opened[0]
    finally:
        if thread.is_alive():
            first["app"].quit()
            thread.join(20)


def test_an_updated_app_leaves_a_playing_take_alone_and_says_so(library, state, tmp_path, monkeypatch):  # noqa: ARG001
    exe = _built_app(tmp_path, monkeypatch)
    first, thread = _first_app(library)
    take = _sleeper()
    try:
        _owner(state, bridge=os.getpid(), pid=take.pid, folder=library / "2031-02-03-040506")
        _install_over(exe)
        opened, told = [], []
        doc = plume_app.run(takes=library, opener=lambda url: opened.append(url) or True,
                            tell=told.append, **QUIET)
        assert doc["already_open"] is True and doc["updated"] is True
        assert told == ["Plume was updated while a take is playing. "
                        "Finish or stop that take, then open Plume again."]
        # Her page, with the take on it, so she can stop it there.
        assert len(opened) == 1 and f":{first['port']}/auth?token=" in opened[0]
        assert thread.is_alive() and plume_app._read_holder(plume_app.app_state_path())[1] == first["port"]
    finally:
        take.kill()
        take.wait()
        first["app"].quit()
        thread.join(20)


def test_a_run_from_source_opens_the_running_copy_whatever_its_version(library, state):  # noqa: ARG001
    first, thread = _first_app(library)
    try:
        path = plume_app.app_state_path()
        doc = plume_app._read_doc(path)
        gui.guitake.write_private_atomic(path, {**doc, "version": "0.0.1"})
        seen = []
        assert plume_app.run(takes=library, opener=lambda url: seen.append(url) or True,
                             **QUIET) == {"already_open": True, "opened": True}
        assert thread.is_alive()
    finally:
        first["app"].quit()
        thread.join(20)


def test_an_older_version_found_running_is_ended_too(library, state, tmp_path, monkeypatch):  # noqa: ARG001
    """A copy from before this check wrote no version: it is older, and ended the same way."""
    _built_app(tmp_path, monkeypatch)
    first, thread = _first_app(library)
    try:
        path = plume_app.app_state_path()
        held = plume_app._read_holder(path)
        gui.guitake.write_private_atomic(path, {"pid": held[0], "port": held[1]})
        doc = plume_app.run(takes=library, opener=lambda url: True, wait=lambda running: running.quit(), **QUIET)
        thread.join(20)
        assert doc["already_open"] is False and not thread.is_alive()
    finally:
        if thread.is_alive():
            first["app"].quit()
            thread.join(20)


def test_a_copy_that_will_not_close_is_said_in_plain_words(library, state, tmp_path, monkeypatch):  # noqa: ARG001
    exe = _built_app(tmp_path, monkeypatch)
    first, thread = _first_app(library)
    try:
        _install_over(exe)
        monkeypatch.setattr(plume_app, "_ask_to_quit", lambda url: False)
        monkeypatch.setattr(plume_app, "QUIT_WAIT_S", 0.5)
        with pytest.raises(plume_app.AppError, match="Quit it, then open Plume again"):
            plume_app.run(takes=library, opener=lambda url: True, **QUIET)
    finally:
        first["app"].quit()
        thread.join(20)
