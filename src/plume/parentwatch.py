"""A take that ends when the program that started it is gone.

The page and ``plume voice`` start a take as a detached child: its own session on
macOS and Linux, its own process group on Windows.  That is what keeps one Ctrl-C
from reaching the band twice.  It also means nothing ends the take when its parent
ends.  A closed terminal sends no hangup to another session, and a crashed or
force-quit app sends nothing at all.  Without a watch the band plays on with no
window to stop it from.

So a child that was started this way watches the process that started it.  When that
process is gone, the watch calls ``on_gone`` once, and the take takes its ordinary
graceful ending: it finishes the bar, writes its tail and its records, and exits.

Which parent: the one named by the own-group mark (:data:`plume.oscompat.OWN_GROUP_ENV`).
Only a plume parent that starts a detached child sets it, and each plume process
removes it from its own environment at import, so a grandchild never inherits it.
A session started by hand in a terminal has no mark and no watch.

How each system tells:

- macOS and Linux: when a process dies, its children are handed to another process
  at once, so ``os.getppid()`` changes.  Asking for it costs nothing and cannot be
  fooled by a reused pid.  Where the mark names a process that is not the direct
  parent, the watch asks whether that pid is still alive instead.
- Windows: ``getppid`` keeps the old number after the parent ends.  The watch opens a
  handle to the parent once, at start, and asks the handle whether it has ended.
  A handle stays bound to its process, so a reused pid cannot fool it.  Where no
  handle can be had, it asks whether the pid is alive.
"""
from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Callable, Iterator

from . import oscompat

#: How often the watch looks, in seconds.  A take ends within a second or so of its parent.
POLL_S = 0.5

_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0
_WAIT_TIMEOUT = 0x102


def watched_parent(mark: str | None = None) -> int | None:
    """The pid this process should outlive no longer than, or None to watch nothing.

    ``mark`` defaults to the own-group mark read at import.  A mark that is not a
    positive number other than this process's own pid names nothing.
    """
    mark = oscompat._OWN_GROUP_MARK if mark is None else mark  # noqa: SLF001
    try:
        pid = int(mark) if mark is not None else 0
    except (TypeError, ValueError):
        return None
    if pid <= 0 or pid == os.getpid():
        return None
    return pid


class _WindowsHandle:                             # pragma: no cover - Windows only
    """A handle to one process, asked whether it has ended."""

    def __init__(self, pid: int):
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k.OpenProcess.restype = wintypes.HANDLE
        k.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k.WaitForSingleObject.restype = wintypes.DWORD
        k.CloseHandle.argtypes = (wintypes.HANDLE,)
        k.CloseHandle.restype = wintypes.BOOL
        self._k = k
        self._h = k.OpenProcess(_SYNCHRONIZE, False, int(pid))
        if not self._h:
            raise OSError(ctypes.get_last_error(), "cannot open the parent process")

    def ended(self) -> bool:
        return self._k.WaitForSingleObject(self._h, 0) == _WAIT_OBJECT_0

    def close(self) -> None:
        if self._h:
            self._k.CloseHandle(self._h)
            self._h = None


class ParentWatch:
    """A daemon thread that calls ``on_gone`` once, when ``parent`` has ended.

    ``ppid``, ``alive`` and ``handle`` are for tests: what ``os.getppid``,
    :func:`plume.oscompat.pid_alive` and a Windows process handle would say.
    """

    def __init__(self, parent: int, on_gone: Callable[[], object], *, poll: float | None = None,
                 ppid: Callable[[], int] | None = None, alive: Callable[[int], bool] | None = None,
                 handle=None, windows: bool | None = None):
        self.parent = int(parent)
        self._on_gone = on_gone
        self._poll = POLL_S if poll is None else float(poll)
        self._ppid = os.getppid if ppid is None else ppid
        self._alive = oscompat.pid_alive if alive is None else alive
        self._windows = oscompat.IS_WINDOWS if windows is None else bool(windows)
        self._handle = handle
        self._stop = threading.Event()
        self.gone = threading.Event()
        self._thread: threading.Thread | None = None
        # Read now: on macOS and Linux a change from this is the parent ending.
        self._direct = self._ppid() == self.parent
        if self._windows and self._handle is None:
            try:
                self._handle = _WindowsHandle(self.parent)
            except (OSError, AttributeError, ValueError):
                self._handle = None

    def parent_ended(self) -> bool:
        """One look: True when the parent is gone."""
        if self._handle is not None:
            try:
                return bool(self._handle.ended())
            except OSError:
                pass
        if not self._windows and self._direct:
            return self._ppid() != self.parent
        return not self._alive(self.parent)

    def _run(self) -> None:
        while True:
            if self.parent_ended():
                self.gone.set()
                try:
                    self._on_gone()
                except Exception:                 # noqa: BLE001 - the watch must never raise
                    pass
                return
            if self._stop.wait(self._poll):
                return

    def start(self) -> "ParentWatch":
        self._thread = threading.Thread(target=self._run, name="plume-parent-watch", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2 * self._poll + 1)
        close = getattr(self._handle, "close", None)
        if close is not None:
            with contextlib.suppress(OSError):
                close()


@contextlib.contextmanager
def watching(on_gone: Callable[[], object], *, parent: int | None = None,
             poll: float | None = None) -> Iterator[ParentWatch | None]:
    """Watch the parent for the length of a ``with`` block.  Yields None when there is none."""
    parent = watched_parent() if parent is None else parent
    if parent is None:
        yield None
        return
    watch = ParentWatch(parent, on_gone, poll=poll).start()
    try:
        yield watch
    finally:
        watch.stop()
