"""``plume app`` in a window of its own, on a Mac.

The window is pywebview's WKWebView, opened on the same page and the same bridge as the
browser shell.  There is no app bridge: the window gets no ``js_api``, so the page talks to
Plume over HTTP and nothing else, with the same token link, cookie, page key and Host,
Origin and Sec-Fetch-Site checks.  pywebview still adds its own message channel to each
page, and with no ``js_api`` it calls no Plume code.

The window stays on the bridge's own origin:

- A link that opens a new window goes to the default browser
  (:data:`EXTERNAL_LINKS_IN_BROWSER`, set here, not left to pywebview's default).
- Each time a page finishes loading, a page from anywhere else is replaced with a fresh
  link to Plume's own page.

- The window opens at once on a small page of its own that says Plume is opening, in the
  page's colours, then goes to the bridge's one-time link.  So it is never blank.
- Closing the window, Quit in the app's menu, and Quit on the page all end Plume the same
  way: the window goes, then the app stops any take it started and closes its bridge.
- A tab that has lost its key gets its fresh link in this window, not in a browser.

Used only on macOS, on the main thread, when pywebview imports, and when
``PLUME_APP_WINDOW`` is not ``0``.  Anywhere else ``plume app`` opens the default browser.

Opens no audio device.  The window plays what the page plays, and only on a click.
"""
from __future__ import annotations

import os
import sys
import threading
from urllib.parse import urlsplit

#: ``0`` keeps ``plume app`` in the default browser on a Mac too.  The tests set it, so
#: no test opens a window.
WINDOW_ENV = "PLUME_APP_WINDOW"
TITLE = "Plume"
#: The page's Day field colour, so the window's first frame is the page's.
BACKGROUND = "#D3D1CB"
SIZE = (1100, 760)
#: pywebview's ``OPEN_EXTERNAL_LINKS_IN_BROWSER``, set before the window opens.
EXTERNAL_LINKS_IN_BROWSER = True
MIN_SIZE = (520, 420)
#: How often the main thread is woken while the window is open, in seconds.
WAKE_S = 0.25

#: Shown the moment the window opens, while the bridge starts.  No script, and a content
#: policy that allows none: it is words on the page's colours.  Night is a choice the page
#: remembers, so this shows Day until the page itself is drawn.
SKELETON = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Plume</title>
<style>
  html, body { height: 100%; margin: 0; }
  body { background: #D3D1CB; color: #141416; display: flex; flex-direction: column;
         justify-content: center; align-items: center; gap: 10px;
         font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }
  .mark { font-size: 28px; font-weight: 500; letter-spacing: .01em; }
  .note { font-size: 14px; color: #4F4E4A; }
</style>
</head>
<body>
<div class="mark">plume</div>
<div class="note" role="status">Opening</div>
</body>
</html>
"""


def on_origin(url: str | None, origin: str) -> bool:
    """True when ``url`` is a page of ``origin`` (``http://127.0.0.1:port``), and nowhere else."""
    if not url or not origin:
        return False
    try:
        got, want = urlsplit(url), urlsplit(origin)
        return (got.scheme, got.hostname, got.port) == (want.scheme, want.hostname, want.port) \
            and got.username is None and got.password is None
    except ValueError:
        return False


def toolkit():
    """pywebview, where ``plume app`` opens a window; None where it opens the browser."""
    if sys.platform != "darwin" or os.environ.get(WINDOW_ENV, "").strip() == "0":
        return None
    if threading.current_thread() is not threading.main_thread():
        return None                      # the window's run loop needs the main thread
    try:
        import webview  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - no window toolkit is an answer: the browser
        return None
    return webview


def _main_thread_waker():
    """A call that has the main thread run a moment of Python.

    While the window is open the main thread is inside the toolkit's run loop, and Python
    runs a signal handler only when that thread next runs Python.  So a system asking
    Plume to close would wait for the next click.  Waking the thread lets the handler run.
    """
    try:
        from PyObjCTools import AppHelper  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return lambda: None

    def wake():
        try:
            AppHelper.callAfter(lambda: None)
        except Exception:  # noqa: BLE001 - a run loop that has stopped needs no waking
            pass

    return wake


class Window:
    """One window around one app.  :meth:`run` blocks the main thread until it has gone.

    ``start_app(window)`` builds and starts the app off the main thread and returns it.  It
    is given this window so the app can open links in it with :meth:`show`.
    """

    def __init__(self, webview, *, wake=None):
        self.webview = webview
        self._wake = _main_thread_waker() if wake is None else wake
        self._quit = threading.Event()
        self._ours = threading.Event()   # set once this side closes the window
        self._driver: threading.Thread | None = None
        self.window = None
        self.app = None
        self._paged = False              # set once the app's page has been sent to the window
        self.failure: BaseException | None = None

    # -- what the app and the signal handlers call

    def show(self, url: str) -> bool:
        """Open a link in this window, for the app's opener.  False if there is no window."""
        if self.window is None or self._ours.is_set():
            return False
        try:
            self.window.load_url(url)
        except Exception:  # noqa: BLE001
            return False
        return True

    def quit(self) -> None:
        """Ask Plume to close.  Safe from any thread and from a signal handler."""
        self._quit.set()
        app = self.app
        if app is not None:
            app.quit()

    @property
    def quitting(self) -> bool:
        return self._quit.is_set() or (self.app is not None and self.app.quitting)

    def _loaded(self):
        """A page has loaded.  One that is not the bridge's goes back to Plume's own page.

        Until the app's page has been sent the window shows only its skeleton, which has
        no script and no links, so there is nothing to hold, and a link sent then would be
        a second one.  Returns whether it sent the window back.
        """
        app, window = self.app, self.window
        if not self._paged or app is None or window is None or self._ours.is_set() \
                or self.quitting:
            return False
        try:
            url = window.get_current_url()
        except Exception:  # noqa: BLE001 - a window that is going
            return False
        origin = app.server.origin
        if url is None or on_origin(url, origin):
            return False                 # about:blank between pages, or Plume's own
        try:
            window.load_url(app.server.first_url())
        except Exception:  # noqa: BLE001
            return False
        return True

    # -- the window's events

    def _closing(self):
        """The person closed the window, or chose Quit in the app's menu.

        The window stays a moment, so the close goes the way the page's Quit goes.  False
        holds it; this side closes it once the app has been asked to quit.  A window whose
        driver has already gone closes at once, so it can never be stuck open.
        """
        if self._ours.is_set() or self._driver is None or not self._driver.is_alive():
            return None
        self.quit()
        return False

    def _drive(self, start_app) -> None:
        """Off the main thread: start the app, show its page, wait for Quit, close."""
        try:
            self.app = start_app(self)
            if self._quit.is_set():
                self.app.quit()
            else:
                self._paged = True
                self.window.load_url(self.app.server.first_url())
            while not self.app.wait(WAKE_S):
                self._wake()
        except BaseException as e:  # noqa: BLE001 - the main thread raises it
            self.failure = e
        finally:
            self._ours.set()
            try:
                self.window.destroy()
            except Exception:  # noqa: BLE001 - a window that is already gone
                pass

    def run(self, start_app):
        """Open the window and run until it has closed.  The app, once it has started.

        Must be called on the main thread.  Raises what starting the app raised.
        """
        wv = self.webview
        # Said here, so a change of pywebview's default cannot open other sites in here.
        settings = getattr(wv, "settings", None)
        if settings is not None:
            settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = EXTERNAL_LINKS_IN_BROWSER
        # No js_api: the page has no way to reach Python but its bridge's HTTP.
        self.window = wv.create_window(
            TITLE, html=SKELETON, width=SIZE[0], height=SIZE[1], min_size=MIN_SIZE,
            background_color=BACKGROUND)
        self.window.events.closing += self._closing
        self.window.events.loaded += self._loaded

        def begin():
            self._driver = threading.current_thread()
            self._drive(start_app)

        # The toolkit runs ``begin`` on a thread of its own once the window is up.  Storage
        # is kept on disk, so the page remembers Night between launches; the page key lives
        # in session storage and goes with the window.
        wv.start(begin, private_mode=False)
        if self._driver is not None and self._driver.is_alive():
            # The run loop ended on its own (the window went another way): ask, and wait.
            self.quit()
            self._driver.join(timeout=10)
        if self.failure is not None:
            raise self.failure
        return self.app
