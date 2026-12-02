"""``plume app``: Plume as an app, in a Mac window of its own or the default browser.

The same page and the same bridge as ``plume gui``, run for someone who opened an app and
not a terminal.  So nothing here prints a step that needs one.  On a Mac with the window
toolkit the page opens in a window of its own (:mod:`plume.appwindow`), whose run loop
holds the main thread; everywhere else it opens in the default browser.

- The page offers Quit.  It stops any take this started, then closes the bridge.
- One app at a time.  A second ``plume app`` finds the first and opens a fresh tab of its
  page instead of starting another bridge.  ``app.json`` beside the bridge's state file
  says which process holds that place, and is created with ``O_EXCL`` so only one can.
- An update installed while Plume is open: the next launch finds the copy from before
  (``app.json`` names its executable and version) and closes it the way Quit does, then
  starts fresh.  A take playing there is never cut short: the launch opens that copy's
  page and asks her to finish or stop the take first.  A run from source skips this.
- Each launch first clears what bridges that died left behind: their state files, a
  stale ``app.json``, the records of live sessions whose process has gone, and any take
  still playing for a bridge that died.  Each take a bridge starts is written down with
  that bridge's pid (:data:`plume.guitake.TAKES_RUNNING`), so the take can be found.
- On Windows, ``Plume.exe`` runs this in a console with no window and names itself in
  :data:`LAUNCHER_ENV`.  Once that process is gone, ended or crashed, the app quits the
  way Quit does.  A link no browser took is shown in a message box there, since that
  console's output goes nowhere.

Opens no audio device, and starts nothing until a person clicks Start.
"""
from __future__ import annotations

import dataclasses
import http.client
import json
import os
import secrets
import signal
import stat
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__, appwindow, gui, guitake, oscompat, parentwatch

APP_STATE = "app.json"
#: How long a second launch waits for the first to answer before it calls it stale.
FIND_WAIT_S = 15.0
#: A state file that cannot be read is only left by a crash once it is this old.  A younger
#: one may be a bridge that is writing it right now.
UNREADABLE_STALE_S = 60.0
_POLL_S = 0.1
#: The pid of the program that started this one with no window of its own: ``Plume.exe``
#: on Windows (packaging/plume_entry.py).  The app quits once it is gone.
LAUNCHER_ENV = "PLUME_LAUNCHER_PID"
#: How long a launch waits for a copy from before an update to close once asked.
QUIT_WAIT_S = 15.0
UPDATED_WHILE_PLAYING = ("Plume was updated while a take is playing. "
                         "Finish or stop that take, then open Plume again.")
UPDATED_WILL_NOT_CLOSE = ("Plume was updated, but the copy open from before will not close. "
                          "Quit it, then open Plume again.")


class AppError(gui.GuiError):
    """Plume could not open, said in words for someone who opened an app."""


class UpdatedWhilePlaying(AppError):
    """The copy from before an update is playing a take.  ``link`` is a way to its page."""

    def __init__(self, link: str):
        super().__init__(UPDATED_WHILE_PLAYING)
        self.link = link


def launch_marks() -> dict:
    """What ``app.json`` says of this launch, so a later one can tell it is out of date."""
    exe = gui.frozen_executable()
    return {"version": __version__, "exe": exe, "exe_id": gui.executable_identity(exe)}


def app_state_path() -> Path:
    return gui.state_path().with_name(APP_STATE)


# ------------------------------------------------------------------ one at a time

def _read_doc(path: Path) -> dict | None:
    """All of ``app.json``, or None if it is not one."""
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
        return doc
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _read_holder(path: Path) -> tuple[int, int] | None:
    """``(pid, port)`` from ``app.json``.  The port is 0 while that app is starting."""
    doc = _read_doc(path)
    return None if doc is None else (doc["pid"], doc["port"])


def _claim(path: Path, marks: dict | None = None) -> bool:
    """Take the app's place, if no one holds it.  Only one process can.

    The claim is written whole to a file of its own, then linked in at ``app.json``, which
    fails if the name is taken.  So no reader ever finds ``app.json`` empty or half
    written.  Where a file system cannot link, an exclusive create is the fallback, and a
    reader treats a young file it cannot read as an app that is still starting.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    oscompat.chmod_private(path.parent, 0o700)
    data = json.dumps({**(marks or {}), "pid": os.getpid(), "port": 0}).encode()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = oscompat.open_private(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            oscompat.fchmod_private(fd, 0o600)
            os.write(fd, data)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        except (OSError, NotImplementedError, AttributeError):
            pass                         # no hard links here
    finally:
        _unlink(tmp)
    try:
        fd = oscompat.open_private(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    try:
        oscompat.fchmod_private(fd, 0o600)
        os.write(fd, data)
    finally:
        os.close(fd)
    return True


def _say_port(path: Path, port: int, marks: dict | None = None) -> None:
    """The port, once the bridge is up.  Moved into place whole, never rewritten in place."""
    guitake.write_private_atomic(path, {**(marks or {}), "pid": os.getpid(), "port": int(port)})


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


def _file_mark(path: Path):
    """Which file is at ``path`` now, so the one judged stale is the one removed."""
    try:
        st = path.lstat()
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


def _find_running(path: Path, *, wait: float, unreadable_age: float = UNREADABLE_STALE_S,
                  clock=time.monotonic, sleep=time.sleep):
    """``("link", url)`` to the app that holds the place, ``("gone", None)`` if no file is
    there any more, or ``("stale", holder)``.

    An app that is still starting gets ``wait`` seconds to answer.  A file that cannot be
    read may be one being written, so it is still starting too, unless it is older than
    ``unreadable_age``.  One whose process has gone, or that never answers, is stale.
    ``holder`` is what ``app.json`` said, or ``("unreadable", mark)`` for a file that could
    not be read.
    """
    until = clock() + wait
    while True:
        held = _read_holder(path)
        if held is None:
            mark = _file_mark(path)
            if mark is None:
                return "gone", None
            if _is_old(path, unreadable_age) or clock() >= until:
                return "stale", ("unreadable", mark)
            sleep(_POLL_S)
            continue
        url = _link_to(*held)
        if url is not None:
            return "link", url
        if not oscompat.pid_alive(held[0]) or clock() >= until:
            return "stale", held
        sleep(_POLL_S)


def _still(path: Path, holder) -> bool:
    """Whether ``app.json`` still says what was judged stale."""
    if holder and holder[0] == "unreadable":
        return _read_holder(path) is None and _file_mark(path) == holder[1]
    return _read_holder(path) == holder


# ------------------------------------------------------------------ a copy from before an update

def _out_of_date(doc: dict | None, marks: dict | None) -> bool:
    """Whether the app ``doc`` describes is from before an update, as this launch sees it.

    Only a built app judges: a run from source has no executable of its own to compare.
    A copy that wrote no version is from before this check, so it is older.
    """
    if doc is None or not marks or marks.get("exe") is None:
        return False
    if doc.get("version") != marks.get("version"):
        return True
    exe, was = doc.get("exe"), doc.get("exe_id")
    return isinstance(exe, str) and was is not None and gui.executable_identity(exe) != was


def _playing_for(bridge: int) -> bool:
    """Whether a take that ``bridge`` started is still playing."""
    folder = guitake.takes_running_dir(_take_log())
    try:
        files = sorted(p for p in folder.glob("*.json") if p.stem.isdigit())
    except OSError:
        return False
    for path in files:
        doc = guitake.read_take_owner(path)
        if doc is not None and doc["bridge"] == bridge and oscompat.pid_alive(doc["pid"]):
            return True
    return False


def _ask_to_quit(url: str, timeout: float = 5.0) -> bool:
    """Press that app's Quit, through its own page's door: the one-time link, then Quit.

    The same as a click on Quit, so it closes the way Quit always does.
    """
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"

    def ask(method, target, headers, body=None):
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
        try:
            conn.putrequest(method, target, skip_host=True, skip_accept_encoding=True)
            for name, value in {"Host": parts.netloc, **headers}.items():
                conn.putheader(name, value)
            if body is not None:
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders(body)
            resp = conn.getresponse()
            resp.read()
            return resp
        finally:
            conn.close()

    try:
        resp = ask("GET", f"{parts.path}?{parts.query}", {"Sec-Fetch-Site": "none"})
        cookie = (resp.getheader("Set-Cookie") or "").split(";", 1)[0]
        key = (resp.getheader("Location") or "").partition("#k=")[2]
        if resp.status != 303 or not cookie or not key:
            return False
        resp = ask("POST", "/api/quit", {"Cookie": cookie, "Origin": origin, "X-Plume-Token": key,
                                         "Content-Type": "application/json",
                                         "Sec-Fetch-Site": "same-origin"}, b"{}")
        return resp.status == 200
    except (OSError, http.client.HTTPException, ValueError):
        return False


def _end_out_of_date(path: Path, holder: tuple[int, int], url: str, *, wait: float,
                     clock=time.monotonic, sleep=time.sleep) -> None:
    """Close the copy from before an update, which holds the place, and wait for it to go.

    A take playing there is hers: it is never stopped from here.
    """
    if _playing_for(holder[0]):
        raise UpdatedWhilePlaying(url)
    if not _ask_to_quit(url):
        raise AppError(UPDATED_WILL_NOT_CLOSE)
    until = clock() + wait
    while _read_holder(path) == holder:
        if clock() >= until:
            raise AppError(UPDATED_WILL_NOT_CLOSE)
        sleep(_POLL_S)


def claim_or_find(path: Path | None = None, *, wait: float = FIND_WAIT_S, attempts: int = 3,
                  marks: dict | None = None, clock=time.monotonic, sleep=time.sleep) -> str | None:
    """None once this process holds the app's place, or a fresh link to the app that does.

    With ``marks`` (:func:`launch_marks`), an app from before an update is closed first, and
    the place taken; :class:`UpdatedWhilePlaying` if it is playing a take.
    """
    path = app_state_path() if path is None else path
    for _ in range(attempts):
        if _claim(path, marks):
            return None
        found, what = _find_running(path, wait=wait, clock=clock, sleep=sleep)
        if found == "link":
            doc = _read_doc(path)
            if not _out_of_date(doc, marks):
                return what
            _end_out_of_date(path, (doc["pid"], doc["port"]), what, wait=QUIT_WAIT_S,
                             clock=clock, sleep=sleep)
            continue
        # Stale.  Removed only if it still says what was judged stale: a launch that
        # cleared it first may already hold the place again.
        if found == "stale" and _still(path, what):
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


def _take_log() -> Path:
    return gui.state_path().with_name("take.log")


def reap_orphan_takes(*, sessions=None, stopper=None, background: bool = True,
                      unreadable_age: float = UNREADABLE_STALE_S) -> list[int]:
    """End each take still playing for a bridge that died.  The take pids asked to stop.

    A take is its own session and outlives a bridge that crashes, so without this it
    plays on to its time limit with no page to stop it.  Only a take that a live
    session's record still names is stopped, by its folder or its pid: a pid alone may be
    reused.  A take that was already asked to stop is ending, and is left to end, since a
    second ask would cut its ending short.  The stop runs on a thread that is not a
    daemon, so a launch that exits at once still finishes it.
    """
    from . import realtime  # noqa: PLC0415

    sessions = (lambda: realtime.list_sessions(prune=True)) if sessions is None else sessions
    stopper = realtime.stop_session if stopper is None else stopper
    folder = guitake.takes_running_dir(_take_log())
    try:
        files = sorted(p for p in folder.glob("*.json") if p.stem.isdigit())
    except OSError:
        return []
    asked = []
    live = None
    for path in files:
        doc = guitake.read_take_owner(path)
        if doc is None:
            if _is_old(path, unreadable_age):
                _unlink(path)
            continue
        if oscompat.pid_alive(doc["bridge"]):
            continue                     # its bridge is still there to stop it
        if live is None:
            try:
                live = list(sessions())
            except Exception:  # noqa: BLE001 - tidying must never stop Plume opening
                return asked
        rec = next((r for r in live if r.pid == doc["pid"] or (
            r.record_dir is not None and guitake._same_dir(r.record_dir, doc["folder"]))), None)
        if rec is None:
            # Not playing.  A take that is still starting has no record yet, so a young
            # file whose take is alive is left for the next look.
            if not oscompat.pid_alive(doc["pid"]) or _is_old(path, unreadable_age):
                _unlink(path)
            continue
        if doc["stop_asked"]:
            continue
        if rec.pid != doc["pid"] and oscompat.pid_alive(doc["pid"]):
            # A Windows venv launcher: the started pid leads the group, as the bridge does.
            rec = dataclasses.replace(rec, pid=doc["pid"], own_group=True)
        try:
            guitake.write_private_atomic(path, {**doc, "stop_asked": True})
        except OSError:
            pass
        asked.append(doc["pid"])

        def stop(rec=rec, path=path):
            try:
                stopper(rec)
            except Exception:  # noqa: BLE001
                pass
            finally:
                _unlink(path)

        if background:
            threading.Thread(target=stop, name="plume-app-reap", daemon=False).start()
        else:
            stop()
    return asked


def reap_stale(*, unreadable_age: float = UNREADABLE_STALE_S) -> list[str]:
    """Remove what bridges that died left behind.  The names removed, for the tests.

    A bridge's state file stays when its process is killed.  Nothing reads such a file as
    a running bridge, but they pile up, and ``app.json`` from a crash would make the next
    launch wait for an app that is not there.  A pid alone proves little, since it can be
    reused, so a live pid whose port does not answer is also gone.  Live sessions' records
    are pruned the same way, by :func:`plume.realtime.list_sessions`, and a take still
    playing for a bridge that died is ended by :func:`reap_orphan_takes`.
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
    for folder in (gui.state_path().parent, guitake.takes_running_dir(_take_log())):
        try:
            temps = sorted(folder.glob(".*.tmp"))
        except OSError:
            temps = []
        for tmp in temps:                # a write that a crash cut off
            if _is_old(tmp, unreadable_age):
                _unlink(tmp)
                removed.append(tmp.name)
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
    try:
        reap_orphan_takes(unreadable_age=unreadable_age)
    except Exception:  # noqa: BLE001
        pass
    return removed


# ------------------------------------------------------------------ the launcher

def launcher_pid() -> int | None:
    """The launcher named in :data:`LAUNCHER_ENV`, or None.  Read once and removed.

    Removed, so a take or any other process the app starts never watches it.
    """
    mark = os.environ.pop(LAUNCHER_ENV, None)
    if mark is None:
        return None
    return parentwatch.watched_parent(mark)


class _QuitOnceAimed:
    """The launcher watch's call: quits whatever it is aimed at, now or once it is aimed.

    The watch starts before the app does, so a launcher that ends during startup is seen.
    A launcher gone before there is anything to quit quits it the moment it is aimed.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._target = None
        self.fired = False

    def __call__(self) -> None:
        with self._lock:
            self.fired = True
            target = self._target
        if target is not None:
            target()

    def aim(self, target) -> None:
        with self._lock:
            self._target = target
            fired = self.fired
        if fired:
            target()


def _watch_launcher(pid: int | None, quit_, watcher=None):
    """A running watch that calls ``quit_`` once ``pid`` is gone, or None for no launcher."""
    if pid is None:
        return None
    watcher = parentwatch.ParentWatch if watcher is None else watcher
    return watcher(pid, quit_).start()


def _show_line(line: str, *, wait: bool = False) -> None:
    """A line for someone with no console: a message box on Windows, else the app's log.

    The box runs on a thread of its own, so the app keeps serving while it is open.  Its
    text can be copied with Ctrl+C.  ``wait`` holds the caller until the box is closed,
    for a process about to exit: its exit would take a box still open with it.
    """
    try:
        import ctypes  # noqa: PLC0415

        box = ctypes.windll.user32.MessageBoxW
    except (ImportError, AttributeError, OSError):
        _log_line(line)
        return

    def show():
        try:
            box(None, line, "Plume", 0x40 | 0x40000)   # MB_ICONINFORMATION | MB_TOPMOST
        except Exception:  # noqa: BLE001
            _log_line(line)

    thread = threading.Thread(target=show, name="plume-app-link", daemon=True)
    thread.start()
    if wait:
        thread.join()


def app_log_path() -> Path:
    return gui.state_path().with_name("app.log")


def _log_line(line: str) -> None:
    """Add a line to ``app.log`` beside the bridge's state, readable by this user only."""
    path = app_log_path()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = oscompat.open_private(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            oscompat.fchmod_private(fd, 0o600)
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        pass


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


def _tell(line: str) -> None:
    """A line someone who opened the app sees: a message box where there is one."""
    if sys.platform == "darwin" and gui.frozen_executable() is not None:
        try:
            import subprocess  # noqa: PLC0415

            subprocess.Popen(["osascript", "-e", "on run argv", "-e",
                              'display alert "Plume" message (item 1 of argv)', "-e", "end run", line],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
        except OSError:
            pass
    _show_line(line, wait=True)


def run(*, takes=None, opener=None, wait=None, write=None, window=None, launcher=None,
        watcher=None, tell=None, **server_options) -> dict:
    """Open Plume, or the Plume already open, and return once it has closed.

    ``window`` is the window toolkit: None picks one (:func:`plume.appwindow.toolkit`, a
    Mac's own window where it can), False keeps the default browser.  ``wait`` replaces the
    wait for Quit in the browser, for tests: it is called with the running app.  ``write``
    gets the one-time link when no browser opened this app's page.  For a Plume already
    open, a link no browser took is in the result as ``link``.

    ``launcher`` is the pid to quit after, read from :data:`LAUNCHER_ENV` when None;
    ``watcher`` replaces :class:`plume.parentwatch.ParentWatch`, for tests.  With a
    launcher, a link no browser took goes to :func:`_show_line`: the launcher's console
    shows nothing.
    """
    launcher = launcher_pid() if launcher is None else launcher
    hidden = launcher is not None
    # Watched from here, before anything starts: a launcher gone during startup is seen,
    # and on Windows its handle is taken while the pid can still name only it.
    on_gone = _QuitOnceAimed()
    watch = _watch_launcher(launcher, on_gone, watcher)
    shown = write is None and hidden
    if write is None:
        write = _show_line if hidden else (lambda line: print(line, flush=True))
    opener_ = gui.open_in_browser if opener is None else opener
    reap_stale()
    path = app_state_path()
    marks = launch_marks()
    try:
        url = claim_or_find(path, marks=marks)
    except UpdatedWhilePlaying as e:
        # Her take's page, where she can stop it, and the reason this did not start fresh.
        if watch is not None:
            watch.stop()
        try:
            opened = bool(opener_(e.link))
        except Exception:  # noqa: BLE001
            opened = False
        (_tell if tell is None else tell)(str(e))
        return {"already_open": True, "opened": opened, "updated": True, "message": str(e)}
    if url is not None:
        if watch is not None:
            watch.stop()
        try:
            opened = bool(opener_(url))
        except Exception:  # noqa: BLE001
            opened = False
        if opened:
            return {"already_open": True, "opened": True}
        if hidden:
            line = f"Plume is already open. Open this link in your browser: {url}"
            if shown:
                _show_line(line, wait=True)      # this process ends next: keep the box up
            else:
                write(line)
        return {"already_open": True, "opened": False, "link": url}
    if window is None:
        try:
            window = appwindow.toolkit()
        except Exception:  # noqa: BLE001 - no window is an answer: the browser
            window = None
    app = None
    previous = {}
    try:
        if window:
            shell = appwindow.Window(window)

            def start_app(shown):
                nonlocal app
                app = App(takes=takes, opener=shown.show, **server_options).start()
                _say_port(path, app.server.port, marks)
                return app

            # Set here, on the main thread; the window wakes it so they run.
            previous = _catch_quit_signals(shell.quit)
            on_gone.aim(shell.quit)
            shell.run(start_app)
        else:
            app = App(takes=takes, opener=opener_, **server_options).start()
            _say_port(path, app.server.port, marks)
            on_gone.aim(app.quit)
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
        if watch is not None:
            watch.stop()
        try:
            if app is not None:
                try:
                    app.close()
                except KeyboardInterrupt:
                    app.close()
        finally:
            _release(path)
            for sig, handler in previous.items():
                if handler is None:
                    continue             # not set from Python: there is nothing to put back
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError, TypeError):
                    pass
    return {"already_open": False, "take_stopped": True if app is None else bool(app.stopped)}


def command(args):
    """``plume app``, for the CLI's table: ``(payload, words, exit code)``."""
    # With --json, stdout is the result alone, so the link while it runs goes to stderr.
    as_json = bool(getattr(args, "json", False))
    write = (lambda line: print(line, file=sys.stderr, flush=True)) if as_json else None
    doc = run(takes=args.takes, write=write)
    if doc.get("updated"):
        words = doc["message"]
    elif doc["already_open"]:
        words = ("Plume is already open." if doc["opened"]
                 else f"Plume is already open. Open this link in your browser: {doc['link']}")
    elif doc["take_stopped"]:
        words = "Plume has closed."
    else:
        words = "Plume has closed. The take it started is still ending."
    return doc, words, 0
