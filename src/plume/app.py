"""``plume app``: Plume as an app, in the default browser.

The same page and the same bridge as ``plume gui``, run for someone who opened an app and
not a terminal.  So nothing here prints a step that needs one, and nothing here depends on
owning the main thread's signals: a native window may need that thread later.

- The page offers Quit.  It stops any take this started, then closes the bridge.
- One app at a time.  A second ``plume app`` finds the first and opens a fresh tab of its
  page instead of starting another bridge.  ``app.json`` beside the bridge's state file
  says which process holds that place, and is created with ``O_EXCL`` so only one can.
- Each launch first clears what bridges that died left behind: their state files, a
  stale ``app.json``, and the records of live sessions whose process has gone.

Opens no audio device, and starts nothing until a person clicks Start.
"""
from __future__ import annotations

import json
import os
import signal
import stat
import threading
import time
from pathlib import Path

from . import gui, oscompat

APP_STATE = "app.json"
#: How long a second launch waits for the first to answer before it calls it stale.
FIND_WAIT_S = 15.0
#: A state file that cannot be read is only left by a crash once it is this old.  A younger
#: one may be a bridge that is writing it right now.
UNREADABLE_STALE_S = 60.0
_POLL_S = 0.1


class AppError(gui.GuiError):
    """Plume could not open, said in words for someone who opened an app."""


def app_state_path() -> Path:
    return gui.state_path().with_name(APP_STATE)


# ------------------------------------------------------------------ one at a time

def _read_holder(path: Path) -> tuple[int, int] | None:
    """``(pid, port)`` from ``app.json``.  The port is 0 while that app is starting."""
    try:
        fd = oscompat.open_private(path, oscompat.read_flags())
    except OSError:
        return None
    try:
        with os.fdopen(fd, encoding="utf-8") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            doc = json.load(f)
        pid, port = doc["pid"], doc["port"]
        if isinstance(pid, bool) or isinstance(port, bool) or not isinstance(pid, int) or not isinstance(port, int):
            return None
        return pid, port
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _claim(path: Path) -> bool:
    """Take the app's place, if no one holds it.  Only one process can."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    oscompat.chmod_private(path.parent, 0o700)
    try:
        fd = oscompat.open_private(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    try:
        oscompat.fchmod_private(fd, 0o600)
        os.write(fd, json.dumps({"pid": os.getpid(), "port": 0}).encode())
    finally:
        os.close(fd)
    return True


def _say_port(path: Path, port: int) -> None:
    gui._write_state({"pid": os.getpid(), "port": int(port)}, path)


def _release(path: Path) -> None:
    """Give the place up, if it is still this process's."""
    held = _read_holder(path)
    if held is not None and held[0] == os.getpid():
        _unlink(path)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _link_to(pid: int, port: int) -> str | None:
    """A fresh one-time link to the bridge of the app that holds the place, if it answers."""
    if not port or not oscompat.pid_alive(pid):
        return None
    state = gui._read_state(gui._own_state_path(port))
    if state is None or state[1] != port or state[2] != pid or not gui._port_answers(port):
        return None
    return f"http://127.0.0.1:{port}/auth?token={gui._mint(state[0])}"


def _find_running(path: Path, *, wait: float, clock=time.monotonic, sleep=time.sleep):
    """``("link", url)`` to the app that holds the place, or ``("stale", holder)``.

    An app that is still starting gets ``wait`` seconds to answer.  One whose process has
    gone, or that never answers, is stale.  ``holder`` is what ``app.json`` said, or None.
    """
    until = clock() + wait
    while True:
        held = _read_holder(path)
        if held is None:
            return "stale", None
        url = _link_to(*held)
        if url is not None:
            return "link", url
        if not oscompat.pid_alive(held[0]) or clock() >= until:
            return "stale", held
        sleep(_POLL_S)


def claim_or_find(path: Path | None = None, *, wait: float = FIND_WAIT_S, attempts: int = 3,
                  clock=time.monotonic, sleep=time.sleep) -> str | None:
    """None once this process holds the app's place, or a fresh link to the app that does."""
    path = app_state_path() if path is None else path
    for _ in range(attempts):
        if _claim(path):
            return None
        found, what = _find_running(path, wait=wait, clock=clock, sleep=sleep)
        if found == "link":
            return what
        # Stale.  Removed only if it still says what was judged stale: a launch that
        # cleared it first may already hold the place again.
        if _read_holder(path) == what:
            _unlink(path)
    raise AppError("Plume could not open: another copy of it is not answering. "
                   "Restart the computer, then open Plume again.")


# ------------------------------------------------------------------ the reaper

def _answers(port: int) -> bool:
    """Twice, a moment apart, before a bridge whose process is alive counts as gone."""
    if gui._port_answers(port):
        return True
    time.sleep(0.25)
    return gui._port_answers(port)


def _is_old(path: Path, age: float) -> bool:
    try:
        return time.time() - path.lstat().st_mtime > age
    except OSError:
        return False


def reap_stale(*, unreadable_age: float = UNREADABLE_STALE_S) -> list[str]:
    """Remove what bridges that died left behind.  The names removed, for the tests.

    A bridge's state file stays when its process is killed.  Nothing reads such a file as
    a running bridge, but they pile up, and ``app.json`` from a crash would make the next
    launch wait for an app that is not there.  A pid alone proves little, since it can be
    reused, so a live pid whose port does not answer is also gone.  Live sessions' records
    are pruned the same way, by :func:`plume.realtime.list_sessions`.
    """
    removed = []
    try:
        files = sorted(gui.state_path().parent.glob("gui*.json"))
    except OSError:
        files = []
    for path in files:
        if path.name != "gui.json" and not (path.name.startswith("gui-") and path.stem[4:].isdigit()):
            continue
        state = gui._read_state(path)
        if state is None:
            stale = _is_old(path, unreadable_age)
        else:
            _, port, pid = state
            stale = not oscompat.pid_alive(pid) or not _answers(port)
        if stale:
            _unlink(path)
            removed.append(path.name)
    path = app_state_path()
    held = _read_holder(path)
    if (held is None and path.exists() and _is_old(path, unreadable_age)) or (
            held is not None and not oscompat.pid_alive(held[0])):
        _unlink(path)
        removed.append(path.name)
    try:
        from . import realtime  # noqa: PLC0415

        realtime.list_sessions(prune=True)
    except Exception:  # noqa: BLE001 - tidying must never stop Plume opening
        pass
    return removed


# ------------------------------------------------------------------ the app

class App:
    """The bridge, run as an app.  :meth:`wait` blocks; nothing else here does.

    Any thread may run it.  A window toolkit that needs the main thread runs :meth:`wait`
    on another one, or none at all, and calls :meth:`close` when its window closes.
    """

    def __init__(self, *, takes=None, opener=None, log=None, **server_options):
        self._quit = threading.Event()
        self._opener = gui.open_in_browser if opener is None else opener
        roots = [Path(takes) if takes is not None else gui.default_library()]
        self.server = gui.GuiServer(roots=roots, log=(lambda line: None) if log is None else log,
                                    on_quit=self._quit.set, opener=self.open_url, **server_options)
        self.stopped: bool | None = None

    def start(self) -> "App":
        self.server.start()
        return self

    def open_url(self, url: str) -> bool:
        try:
            return bool(self._opener(url))
        except Exception:  # noqa: BLE001 - no browser is an answer, not a crash
            return False

    def open_page(self) -> str | None:
        """Open the page.  The one-time link if no browser took it, else None."""
        url = self.server.first_url()
        return None if self.open_url(url) else url

    def quit(self) -> None:
        """Ask the app to close.  Safe from any thread and from a signal handler."""
        self._quit.set()

    @property
    def quitting(self) -> bool:
        return self._quit.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Until Quit, or ``timeout``.  True once quitting.

        In short waits: on Windows a wait with no timeout cannot be interrupted.
        """
        until = None if timeout is None else time.monotonic() + timeout
        while not self._quit.wait(0.25):
            if until is not None and time.monotonic() >= until:
                return False
        return True

    def close(self) -> bool:
        """Stop any take this started, then the bridge.  True if no take is left running."""
        if self.stopped is None:
            self.stopped = self.server.takes.shutdown()
        self.server.close()
        return self.stopped


def _catch_quit_signals(quit_) -> dict:
    """A system shutting the app down quits it the way Quit does.

    The handler only asks: it raises nothing, so it cannot land in the middle of closing.
    Set only from the main thread, where Python allows it; elsewhere the caller owns them.
    """
    if threading.current_thread() is not threading.main_thread():
        return {}
    previous = {}
    for name in oscompat.closing_signals():
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[sig] = signal.signal(sig, lambda signum, frame: quit_())  # noqa: ARG005
        except (ValueError, OSError):
            pass
    return previous


def run(*, takes=None, opener=None, wait=None, write=None, **server_options) -> dict:
    """Open Plume, or the Plume already open, and return once it has closed.

    ``wait`` replaces the wait for Quit, for tests: it is called with the running app.
    ``write`` gets the one-time link when no browser opened it.
    """
    write = (lambda line: print(line, flush=True)) if write is None else write
    opener_ = gui.open_in_browser if opener is None else opener
    reap_stale()
    path = app_state_path()
    url = claim_or_find(path)
    if url is not None:
        try:
            opened = bool(opener_(url))
        except Exception:  # noqa: BLE001
            opened = False
        if not opened:
            write(f"Plume is already open. Open this link in your browser: {url}")
        return {"already_open": True, "opened": opened}
    try:
        app = App(takes=takes, opener=opener_, **server_options).start()
    except BaseException:
        _release(path)
        raise
    previous = {}
    try:
        _say_port(path, app.server.port)
        link = app.open_page()
        if link is not None:
            write(f"Open this link in your browser: {link}")
        previous = _catch_quit_signals(app.quit)
        if wait is None:
            app.wait()
        else:
            wait(app)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            app.close()
        except KeyboardInterrupt:
            app.close()
        finally:
            _release(path)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return {"already_open": False, "take_stopped": bool(app.stopped)}


def command(args):
    """``plume app``, for the CLI's table: ``(payload, words, exit code)``."""
    doc = run(takes=args.takes)
    if doc["already_open"]:
        words = "Plume is already open." if doc["opened"] else ""
    elif doc["take_stopped"]:
        words = "Plume has closed."
    else:
        words = "Plume has closed. The take it started is still ending."
    return doc, words, 0
