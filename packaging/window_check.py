"""The page inside ``plume app``'s own Mac window, checked from outside.

    python packaging/window_check.py --end quit      (also: close, menu, sigterm)

Opens a real window, so it is for a Mac CI runner or a person who asked for it.  It runs
``plume app`` itself (:func:`plume.app.run` with the real window toolkit), with a made-up
take, a refused Start, no device list and a fake file manager.  No audio device is opened
here and no take starts; the one sound is played muted, at volume zero.

There is no app bridge: the window gets no ``js_api``, so the page talks to Plume over HTTP
and nothing else.  The checks are a script the page loads from its own server, for this check only, since
the page's content policy refuses script from anywhere else.  They report back in the
query of an ordinary request.  Then Plume is ended one of four ways, and it must close
the way the page's Quit does, with the take asked to stop and nothing left behind:

    quit     the page's Quit
    close    the window's close button
    menu     Quit in the app's menu (what Cmd-Q does)
    sigterm  the system asks the process to end

Prints one JSON document.  Exit code 0 when every check passed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ENDS = ("quit", "close", "menu", "sigterm")
RESULT: dict = {"checks": {}, "requests": [], "responses": []}


def _make_take(folder: Path) -> None:
    import numpy as np
    import soundfile as sf

    from plume.realtime import REC_HUMAN, REC_MACHINE

    folder.mkdir(parents=True)
    t = np.arange(48000 * 3) / 48000.0
    for name, hz in ((REC_HUMAN, 220.0), (REC_MACHINE, 330.0)):
        sf.write(str(folder / name), (0.05 * np.sin(2 * np.pi * hz * t)).astype("float32"), 48000,
                 subtype="PCM_16")


PAGE_SCRIPT = r"""
(async () => {
  const out = {};
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const key = () => { try { return sessionStorage.getItem('plume-key') || ''; } catch (e) { return ''; } };
  const get = (path) => fetch(path, { credentials: 'same-origin', headers: { 'X-Plume-Token': key() } });
  const post = (path, body, type) => fetch(path, {
    method: 'POST', credentials: 'same-origin', body: body,
    headers: { 'Content-Type': type || 'application/json', 'X-Plume-Token': key() } });
  const answer = async (r) => ({ status: r.status, doc: await r.json().catch(() => null) });
  const firstId = (doc) => {
    if (doc && typeof doc === 'object') {
      if (typeof doc.id === 'string') return doc.id;
      for (const v of Object.values(doc)) { const f = firstId(v); if (f) return f; }
    }
    return null;
  };
  try {
    for (let i = 0; i < 300 && !key(); i++) await sleep(100);
    /* Quit shows once the page has asked /api/session whether it is an app's page. */
    const quit = () => document.getElementById('quit');
    for (let i = 0; i < 100 && !(quit() && !quit().hidden); i++) await sleep(100);
    out.login = {
      path: location.pathname, query: location.search, hash_has_key: /k=/.test(location.hash),
      cookie_visible_to_script: /plume_/.test(document.cookie), page_key_length: key().length,
      page_drawn: !!document.getElementById('player') && document.body.innerText.length > 0,
      quit_shown: !!document.getElementById('quit') && !document.getElementById('quit').hidden };
    const takes = await answer(await get('/api/takes'));
    const id = firstId(takes.doc);
    out.takes = { status: takes.status, take_listed: !!id };
    if (id) {
      const where = encodeURIComponent(id);
      out.reveal = await answer(await post('/api/reveal', JSON.stringify({ take: id })));
      const box = document.getElementById('video-file');
      out.upload = await answer(await post('/api/video/' + where + '?sound=1',
                                           new Blob([new Uint8Array(4096)]), 'application/octet-stream'));
      out.upload.file_input = box ? { type: box.type, accept: box.accept } : null;
      await post('/api/video/cancel', JSON.stringify({ take: id })).catch(() => null);
      out.audio = {};
      for (const track of ['human', 'machine']) {
        const a = new Audio('/api/take/' + where + '/audio/' + track + '?k=' + key());
        a.muted = true; a.volume = 0; a.preload = 'auto';
        const got = await Promise.race([
          new Promise((done) => {
            a.addEventListener('canplay', () => done({ duration: a.duration, ready: a.readyState }));
            a.addEventListener('error', () => done({ error: a.error && a.error.code,
                                                     message: a.error && a.error.message }));
            a.load();
          }),
          sleep(20000).then(() => ({ error: 'timed out' }))]);
        try {
          await a.play();
          await sleep(1200);
          got.moved_s = a.currentTime;
          a.pause();
        } catch (e) { got.play_refused = String(e); }
        out.audio[track] = got;
      }
    }
    out.bridge = { pywebview: typeof window.pywebview,
                   api_names: window.pywebview && window.pywebview.api ? Object.keys(window.pywebview.api) : null };
  } catch (e) { out.error = String((e && e.stack) || e); }
  await get('/api/guide?check=' + encodeURIComponent(JSON.stringify(out))).catch(() => null);
  if ('__END__' === 'quit') {
    await post('/api/quit', '{}').catch(() => null);
  }
})();
"""


def _judge(out: dict, folder: Path, revealed: list) -> None:
    checks = RESULT["checks"]
    login = dict(out.get("login") or {})
    login["pass"] = (login.get("path") == "/" and not login.get("query") and not login.get("hash_has_key")
                     and not login.get("cookie_visible_to_script") and login.get("page_key_length") == 64
                     and bool(login.get("page_drawn")) and bool(login.get("quit_shown")))
    checks["token link to HttpOnly cookie login"] = login
    takes = out.get("takes") or {}
    checks["api GET with cookie and page key"] = {**takes, "pass": takes.get("status") == 200
                                                  and bool(takes.get("take_listed"))}
    shown = out.get("reveal") or {}
    mix = folder / "mix.wav"
    checks["saving mix.wav (the page asks, the server writes)"] = {
        "status": shown.get("status"), "mix_on_disk": mix.is_file(),
        "pass": shown.get("status") == 200 and mix.is_file()}
    checks["reveal-folder (the page asks, the server opens the file manager)"] = {
        "file_manager_asked": len(revealed), "pass": shown.get("status") == 200 and len(revealed) == 1}
    upload = out.get("upload") or {}
    checks["file upload ('Add a video')"] = {
        **upload,
        # 401, 403 and 415 are the server's own refusals of the request's shape.
        "pass": upload.get("status") not in (None, 401, 403, 415) and bool(upload.get("file_input"))}
    audio = out.get("audio") or {}

    def plays(got) -> bool:
        return (isinstance(got, dict) and isinstance(got.get("duration"), (int, float)) and got["duration"] > 0
                and isinstance(got.get("moved_s"), (int, float)) and got["moved_s"] > 0)

    checks["audio playback (muted)"] = {**audio, "pass": bool(audio) and all(plays(g) for g in audio.values())}
    bridge = out.get("bridge") or {}
    checks["no app bridge"] = {**bridge, "pass": bool(bridge) and not bridge.get("api_names")}
    seen = RESULT["requests"]
    posts = [r for r in seen if r["method"] == "POST"]
    gets = [r for r in seen if r["method"] == "GET"]
    checks["Host / Origin / Sec-Fetch-Site checks"] = {
        "requests": len(seen), "refused_by_these_checks": sum(1 for r in seen if r["refused"]),
        "posts_with_origin": f"{sum(1 for r in posts if r['origin'])}/{len(posts)}",
        "sec_fetch_site_values_on_get": sorted({str(r["site"]) for r in gets}),
        "sec_fetch_site_values_on_post": sorted({str(r["site"]) for r in posts}),
        "pass": bool(posts) and all(r["origin"] for r in posts) and not any(r["refused"] for r in seen)}
    first = RESULT.get("first_request_at")
    shown_at = RESULT.get("shown_at")
    checks["the window shows its skeleton before the page"] = {
        "shown_before_first_request": shown_at is not None and first is not None and shown_at <= first,
        "pass": shown_at is not None and first is not None and shown_at <= first}
    if out.get("error"):
        RESULT["error"] = out["error"]


def _end(shell, how: str) -> None:
    """End Plume the way a person or the system would."""
    from PyObjCTools import AppHelper

    if how == "close":
        native = shell.window.native
        AppHelper.callAfter(native.performClose_, None)
    elif how == "menu":
        import AppKit

        AppHelper.callAfter(AppKit.NSApp().terminate_, None)
    elif how == "sigterm":
        os.kill(os.getpid(), signal.SIGTERM)
    # "quit": the page's script pressed Quit itself.


def _watch(how: str, folder: Path, revealed: list) -> None:
    try:
        until = time.monotonic() + 150
        while "page" not in RESULT and time.monotonic() < until:
            time.sleep(0.2)
        if "page" not in RESULT:
            RESULT["error"] = "the page's script never reported"
        _judge(RESULT.pop("page", {}), folder, revealed)
        shell = RESULT.get("_shell")
        if shell is not None and how != "quit":
            _end(shell, how)
    except Exception as e:  # noqa: BLE001
        RESULT["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"
        shell = RESULT.get("_shell")
        if shell is not None:
            shell.quit()


def _static_with_script(tmp: Path, how: str) -> Path:
    from plume import gui

    copy = tmp / "gui_static"
    shutil.copytree(gui._STATIC_DIR, copy)  # noqa: SLF001
    index = copy / "index.html"
    text = index.read_text(encoding="utf-8")
    index.write_text(text.replace("</body>", '<script src="/static/check.js"></script>\n</body>'),
                     encoding="utf-8")
    (copy / "check.js").write_text(PAGE_SCRIPT.replace("__END__", how), encoding="utf-8")
    return copy


def run(how: str) -> int:
    import webview

    with tempfile.TemporaryDirectory(prefix="plume-window-") as name:
        tmp = Path(name)
        os.environ["PLUME_GUI_STATE_DIR"] = str(tmp / "state")
        os.environ.pop("PLUME_ALLOW_AUDIO", None)
        from plume import app as plume_app
        from plume import appwindow, gui, guitake

        os.environ.pop(appwindow.WINDOW_ENV, None)
        if appwindow.toolkit() is None:
            RESULT["error"] = "no window toolkit here: this check is for a Mac with pywebview"
            print(json.dumps(RESULT, indent=1, default=str))
            return 1

        def no_spawn(argv, log_path):  # noqa: ARG001
            raise guitake.TakeError("this check starts no take")

        revealed: list = []
        stopped: list = []
        library = tmp / "library"
        folder = library / "2026-01-01-000000"
        _make_take(folder)

        inner = gui._Handler._check_common  # noqa: SLF001

        def recorded(self, *, allow_none: bool = False):
            RESULT.setdefault("first_request_at", time.perf_counter())
            if "check=" in self.path:
                from urllib.parse import parse_qs, urlsplit

                RESULT["page"] = json.loads(parse_qs(urlsplit(self.path).query)["check"][0])
                return inner(self, allow_none=allow_none)
            row = {"method": self.command, "origin": bool(self.headers.get("Origin")),
                   "site": self.headers.get("Sec-Fetch-Site"), "refused": False}
            RESULT["requests"].append(row)
            try:
                inner(self, allow_none=allow_none)
            except Exception:
                row["refused"] = True
                raise

        gui._Handler._check_common = recorded  # noqa: SLF001
        gui._STATIC_DIR = _static_with_script(tmp, how)  # noqa: SLF001
        gui.STATIC_FILES["check.js"] = "text/javascript; charset=utf-8"

        shutdown = guitake.TakeRunner.shutdown

        def recorded_shutdown(self, *a, **kw):
            stopped.append(time.perf_counter())
            return shutdown(self, *a, **kw)

        guitake.TakeRunner.shutdown = recorded_shutdown

        class Watched(appwindow.Window):
            def run(self, start_app):
                RESULT["_shell"] = self
                return super().run(start_app)

            def _drive(self, start_app):
                # Before this side asks for the page, so the first request comes after.
                self.window.events.shown += lambda: RESULT.setdefault("shown_at", time.perf_counter())
                if self.window.events.shown.is_set():
                    RESULT.setdefault("shown_at", time.perf_counter())
                threading.Thread(target=_watch, args=(how, folder, revealed), daemon=True).start()
                return super()._drive(start_app)

        appwindow.Window = Watched
        # A wedged window must not hold a runner for its whole time limit.
        watchdog = threading.Timer(240.0, lambda: (print(json.dumps({"error": "timed out"})), os._exit(3)))
        watchdog.daemon = True
        watchdog.start()
        RESULT["pywebview"] = getattr(webview, "__version__", "?")
        RESULT["end"] = how
        began = time.perf_counter()
        doc = plume_app.run(takes=library, write=lambda line: None, spawner=no_spawn,
                            lister=lambda: [], sessions=lambda: [],
                            revealer=lambda where, select: revealed.append(select))
        RESULT["window_seconds"] = round(time.perf_counter() - began, 2)
        watchdog.cancel()
        left = sorted(p.name for p in (tmp / "state").iterdir()) if (tmp / "state").exists() else []
        RESULT["checks"][f"ending by {how} quits the way Quit does"] = {
            "result": doc, "take_asked_to_stop": bool(stopped), "state_left": left,
            "pass": doc.get("already_open") is False and doc.get("take_stopped") is True
            and bool(stopped) and "app.json" not in left}
    RESULT.pop("_shell", None)
    checks = RESULT["checks"]
    RESULT["ok"] = bool(checks) and all(c.get("pass") for c in checks.values()) and "error" not in RESULT
    del RESULT["requests"], RESULT["responses"]
    print(json.dumps(RESULT, indent=1, default=str))
    return 0 if RESULT["ok"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--end", choices=ENDS, default="quit", help="how Plume is ended after the checks")
    return run(parser.parse_args(argv).end)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.exit(main())
