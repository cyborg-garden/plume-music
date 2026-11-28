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
        assert client.post("/api/reopen", {})[0].status == 409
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
        assert doc == {"already_open": True, "opened": False}
        assert said[0].startswith("Plume is already open. Open this link in your browser: http://127.0.0.1:")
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


@pytest.mark.parametrize("junk", ["", "{", "[]", '{"pid": true, "port": 0}', '{"pid": "1", "port": 0}'])
def test_a_place_that_cannot_be_read_is_taken_over(state, junk):  # noqa: ARG001
    path = plume_app.app_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(junk)
    assert plume_app.claim_or_find(path, wait=0.3) is None


def test_a_place_that_keeps_coming_back_is_said_in_plain_words(state, monkeypatch):  # noqa: ARG001
    path = plume_app.app_state_path()
    monkeypatch.setattr(plume_app, "_claim", lambda p: False)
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
