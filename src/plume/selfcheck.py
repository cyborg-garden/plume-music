"""``plume selfcheck``: does this install, or this bundle, have everything a take needs?

It runs a simulated take from start to end and never opens an audio device.  The
take is offline: ``make``, ``render`` and ``simlead`` on the rendered file, each
started as a child the same way the page starts a real take, with the consent to
open a device taken away.  Around that it checks what a frozen bundle most often
leaves out: every plume module, the libraries plume imports only when it needs
them, the data files, and the pitch model.  It also checks the two ways a take is
stopped: the interrupt the page sends, and the parent watch that ends a take when
the program that started it is gone.

Exit code 0 when every check passed, 1 when one failed.  A check of an optional
part that is not installed is skipped, except in ``--strict`` mode, which a frozen
bundle always runs in: a bundle carries every part.

The ``--child`` modes are the children these checks start.  They are not for people.
"""
from __future__ import annotations

import importlib
import json
import os
import pkgutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from . import childproc, oscompat

#: How long a child may take to say it is ready.  A frozen bundle's first start is slow.
READY_S = 120.0
#: How long a take may outlive its parent before this counts as a failure.
PARENT_GONE_S = 10.0
#: How long one offline step of the simulated take may run.
STEP_S = 600.0

#: The libraries plume imports by name, only when they are needed.  A bundler that
#: follows ``import`` lines does not see these.
LAZY_LIBRARIES = ("numpy", "scipy", "soundfile")
#: The same, for parts that are optional in an install and always in a bundle.
OPTIONAL_LIBRARIES = {"sounddevice": "play", "mido": "midi", "rtmidi": "midi",
                      "mido.backends.rtmidi": "midi", "onnxruntime": "notes"}


class Skip(Exception):
    """A check that does not apply here.  Its message says why."""


def _child_argv(*args: str) -> list[str]:
    return [*childproc.plume_argv(), "selfcheck", "--child", *args]


def _no_consent_env() -> dict:
    """This environment, with the consent to open an audio device said no to outright."""
    from .realtime import AUDIO_CONSENT_ENV  # noqa: PLC0415

    env = {k: v for k, v in os.environ.items() if k != AUDIO_CONSENT_ENV}
    env[AUDIO_CONSENT_ENV] = "0"
    return env


def _start(argv: list[str], log_path: Path, *, env: dict | None = None):
    """Start a child the way the page starts a take: detached, leading its own group,
    stderr to a log.  Without the consent to open a device."""
    with open(log_path, "wb") as log:
        return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                                env={**(env or _no_consent_env()), **oscompat.own_group_env()},
                                **oscompat.detached_kwargs())


def _tail(path: Path, n: int = 600) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-n:]
    except OSError:
        return ""


def _wait_for(path: Path, proc, what: str, log: Path, seconds: float = READY_S) -> None:
    deadline = time.monotonic() + seconds
    while not path.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"{what} ended with code {proc.returncode} before it was ready: {_tail(log)}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"{what} was not ready after {seconds:.0f} s: {_tail(log)}")
        time.sleep(0.05)


def _stop_child(proc) -> None:
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


# ------------------------------------------------------------------------- the checks

def check_where(_ctx) -> dict:
    return {"frozen": childproc.is_frozen(), "executable": Path(sys.executable).name,
            "python": sys.version.split()[0], "platform": sys.platform}


def check_modules(_ctx) -> dict:
    import plume  # noqa: PLC0415

    found = sorted(m.name for m in pkgutil.walk_packages(plume.__path__, "plume."))
    failed = {}
    for name in found:
        try:
            importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 - every failure is a result
            failed[name] = f"{type(e).__name__}: {e}"
    for name in plume._LAZY:  # noqa: SLF001
        try:
            getattr(plume, name)
        except Exception as e:  # noqa: BLE001
            failed[f"plume.{name}"] = f"{type(e).__name__}: {e}"
    if "plume.realtime" not in found or "plume.cli" not in found:
        failed["listing"] = f"the package lists only {len(found)} modules"
    if failed:
        raise RuntimeError(json.dumps(failed, sort_keys=True))
    return {"modules": len(found), "lazy_names": len(plume._LAZY)}  # noqa: SLF001


def check_libraries(ctx) -> dict:
    seen = {}
    for name in LAZY_LIBRARIES:
        seen[name] = getattr(importlib.import_module(name), "__version__", "?")
    missing = []
    for name, extra in OPTIONAL_LIBRARIES.items():
        try:
            seen[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception as e:  # noqa: BLE001 - sounddevice raises OSError with no sound system
            missing.append(f"{name} ({extra}: {type(e).__name__})")
    if missing and ctx["strict"]:
        raise RuntimeError("missing: " + ", ".join(missing))
    if missing:
        seen["not installed"] = missing
    return seen


def check_data(_ctx) -> dict:
    from . import gui, samplekit, styles_lib  # noqa: PLC0415
    from .listen import notes  # noqa: PLC0415

    styles = list(styles_lib._STYLES_DIR.glob("*.json"))  # noqa: SLF001
    samples = [p for p in samplekit._SAMPLES.rglob("*") if p.is_file()]  # noqa: SLF001
    missing = [n for n in gui.STATIC_FILES if not (gui._STATIC_DIR / n).is_file()]  # noqa: SLF001
    pages = gui.guide_pages()
    problems = []
    if not styles:
        problems.append("no styles")
    if not samples:
        problems.append("no samples")
    if missing:
        problems.append("page files missing: " + ", ".join(sorted(missing)))
    if len(pages) != len(gui.GUIDE_PAGES) or not all(p["text"] for p in pages):
        problems.append("guide pages missing")
    if not notes.MODEL_PATH.is_file():
        problems.append("no pitch model")
    if problems:
        raise RuntimeError("; ".join(problems))
    return {"styles": len(styles), "samples": len(samples), "page_files": len(gui.STATIC_FILES),
            "guide_pages": len(pages)}


def check_model(ctx) -> dict:
    import numpy as np  # noqa: PLC0415

    from .listen import notes  # noqa: PLC0415

    if not notes.notes_available():
        if ctx["strict"]:
            raise RuntimeError("the pitch model cannot run: onnxruntime or the model is missing")
        raise Skip("onnxruntime is not installed (notes)")
    session = notes._session(notes.MODEL_PATH)  # noqa: SLF001
    feed = {}
    for item in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in item.shape]
        feed[item.name] = np.zeros(shape, dtype=np.float32)
    outs = session.run(None, feed)
    return {"outputs": len(outs)}


def check_soundfile(ctx) -> dict:
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    path = ctx["tmp"] / "roundtrip.wav"
    sf.write(str(path), np.zeros((4800, 2), dtype="float32"), 48000, subtype="PCM_16")
    data, rate = sf.read(str(path))
    if data.shape != (4800, 2) or rate != 48000:
        raise RuntimeError(f"read back {data.shape} at {rate}")
    return {"libsndfile": sf.__libsndfile_version__}


def check_child_launch(ctx) -> dict:
    out, log = ctx["tmp"] / "report.json", ctx["tmp"] / "report.log"
    proc = _start(_child_argv("report", str(out)), log)
    try:
        code = proc.wait(timeout=READY_S)
    finally:
        _stop_child(proc)
    if code != 0 or not out.is_file():
        raise RuntimeError(f"the child ended with code {code}: {_tail(log)}")
    doc = json.loads(out.read_text(encoding="utf-8"))
    problems = []
    if doc["frozen"] != childproc.is_frozen():
        problems.append("the child is not the same kind of plume")
    if doc["parent"] != os.getpid():
        problems.append("a launcher sits between this process and the child")
    if not doc["leads_own_group"]:
        problems.append("the child does not lead its own group")
    if doc["watched_parent"] != os.getpid():
        problems.append("the child would not watch this process")
    if problems and not (oscompat.IS_WINDOWS and not childproc.is_frozen()
                         and problems == ["a launcher sits between this process and the child",
                                          "the child does not lead its own group"]):
        raise RuntimeError("; ".join(problems))
    return {"frozen": doc["frozen"], "direct_child": doc["parent"] == os.getpid(),
            "leads_own_group": doc["leads_own_group"]}


def check_interrupt(ctx) -> dict:
    ready, marker, log = ctx["tmp"] / "wait.ready", ctx["tmp"] / "wait.done", ctx["tmp"] / "wait.log"
    proc = _start(_child_argv("wait", str(ready), str(marker)), log)
    try:
        _wait_for(ready, proc, "the child", log)
        oscompat.interrupt(proc)
        code = proc.wait(timeout=30)
    finally:
        _stop_child(proc)
    from .realtime import END_INTERRUPT  # noqa: PLC0415

    reason = marker.read_text(encoding="utf-8") if marker.is_file() else None
    if code != 0 or reason != END_INTERRUPT:
        raise RuntimeError(f"the child ended with code {code} and reason {reason!r}: {_tail(log)}")
    return {"reason": reason}


def check_parent_gone(ctx) -> dict:
    """A take outlives no parent: kill the parent outright, the take ends on its own."""
    from .realtime import END_PARENT_GONE  # noqa: PLC0415

    tmp = ctx["tmp"]
    ready, marker, pidfile = tmp / "watched.ready", tmp / "watched.done", tmp / "watched.pid"
    log = tmp / "parent.log"
    parent = _start(_child_argv("parent", str(ready), str(marker), str(pidfile)), log)
    take_pid = None
    try:
        _wait_for(ready, parent, "the parent", log)
        began = time.monotonic()
        while not pidfile.is_file() and time.monotonic() - began < PARENT_GONE_S:
            time.sleep(0.02)
        take_pid = int(pidfile.read_text(encoding="utf-8"))
        parent.kill()                       # a crash: no signal it can catch, no goodbye
        parent.wait(timeout=10)
        began = time.monotonic()
        while time.monotonic() - began < PARENT_GONE_S:
            if marker.is_file() and not oscompat.pid_alive(take_pid):
                break
            time.sleep(0.05)
        waited = round(time.monotonic() - began, 2)
    finally:
        _stop_child(parent)
    reason = marker.read_text(encoding="utf-8") if marker.is_file() else None
    if oscompat.pid_alive(take_pid):
        _kill_pid(take_pid)
        raise RuntimeError(f"the take was still running {PARENT_GONE_S:.0f} s after its parent "
                           f"(reason {reason!r}): {_tail(tmp / 'watched.log')}")
    if reason != END_PARENT_GONE:
        raise RuntimeError(f"the take ended for {reason!r}: {_tail(tmp / 'watched.log')}")
    return {"reason": reason, "seconds": waited}


def _kill_pid(pid: int) -> None:
    import signal  # noqa: PLC0415

    try:   # On Windows any signal number but the two console events is TerminateProcess.
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except OSError:
        pass


def check_take(ctx) -> dict:
    import soundfile as sf  # noqa: PLC0415

    work = ctx["tmp"] / "take"
    work.mkdir()
    session, human, mix = work / "s.plume.json", work / "human.wav", work / "mix.wav"
    steps = (
        ("make", ["make", "slow folk at 90", f"--session={session}", "--json"]),
        ("render", ["render", f"--session={session}", f"--out={human}", "--bars", "0", "8", "--json"]),
        ("simlead", ["simlead", str(human), "--prompt", "chill trap at 90", "--bars", "8",
                     f"--out={mix}", "--json"]),
    )
    timing = {}
    for name, args in steps:
        began = time.monotonic()
        log = work / f"{name}.log"
        proc = _start([*childproc.plume_argv(), *args], log)
        try:
            code = proc.wait(timeout=STEP_S)
        finally:
            _stop_child(proc)
        timing[name] = round(time.monotonic() - began, 2)
        if code != 0:
            raise RuntimeError(f"{name} ended with code {code}: {_tail(log)}")
    with sf.SoundFile(str(mix)) as f:
        frames, rate = f.frames, f.samplerate
    decisions = mix.with_suffix(".ndjson")
    lines = sum(1 for _ in decisions.open(encoding="utf-8")) if decisions.is_file() else 0
    if frames <= 0 or lines <= 0:
        raise RuntimeError(f"the take wrote {frames} frames and {lines} decisions")
    return {"seconds_of_audio": round(frames / rate, 2), "decisions": lines, "step_seconds": timing}


#: In order.  The take runs last: it is the slowest, and it needs the rest.
CHECKS: tuple[tuple[str, Callable], ...] = (
    ("where", check_where),
    ("every plume module imports", check_modules),
    ("libraries plume loads by name", check_libraries),
    ("styles, samples, page files, guide and model are there", check_data),
    ("the pitch model runs", check_model),
    ("a WAV writes and reads back", check_soundfile),
    ("a child starts as this plume", check_child_launch),
    ("the page's Stop reaches a take", check_interrupt),
    ("a take ends when its parent is gone", check_parent_gone),
    ("a simulated take runs from start to end", check_take),
)


def run(*, strict: bool | None = None, checks=None) -> dict:
    """Run every check (``checks`` defaults to :data:`CHECKS`).  Never raises: a failure is a result."""
    strict = childproc.is_frozen() if strict is None else bool(strict)
    checks = CHECKS if checks is None else checks
    results = []
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="plume-selfcheck-") as name:
        ctx = {"tmp": Path(name), "strict": strict}
        for title, fn in checks:
            t0 = time.monotonic()
            try:
                detail, status = fn(ctx), "pass"
            except Skip as e:
                detail, status = str(e), "skip"
            except Exception as e:  # noqa: BLE001 - every failure is a result
                detail = f"{type(e).__name__}: {e}"
                if os.environ.get("PLUME_DEBUG"):
                    detail += "\n" + traceback.format_exc(limit=6)
                status = "fail"
            results.append({"check": title, "status": status,
                            "seconds": round(time.monotonic() - t0, 2), "detail": detail})
    failed = [r["check"] for r in results if r["status"] == "fail"]
    return {"ok": not failed, "strict": strict, "failed": failed,
            "seconds": round(time.monotonic() - began, 2), "results": results}


def _human(doc: dict) -> str:
    marks = {"pass": "ok  ", "skip": "skip", "fail": "FAIL"}
    lines = []
    for r in doc["results"]:
        line = f"{marks[r['status']]} {r['check']}"
        if r["status"] != "pass":
            line += f": {r['detail']}"
        lines.append(line)
    n = len(doc["failed"])
    lines.append("All checks passed. No audio device was opened." if not n
                 else f"{n} check{'s' if n != 1 else ''} failed. No audio device was opened.")
    return "\n".join(lines)


# ------------------------------------------------------------------------ the children

def _child(mode: str, args: list[str]) -> int:
    from . import parentwatch, realtime  # noqa: PLC0415

    if mode == "report" and len(args) == 1:
        Path(args[0]).write_text(json.dumps({
            "frozen": childproc.is_frozen(), "parent": os.getppid(),
            "leads_own_group": oscompat.leads_own_group(),
            "watched_parent": parentwatch.watched_parent()}), encoding="utf-8")
        return 0
    if mode in ("wait", "watched") and len(args) == 2:
        ready, marker = Path(args[0]), Path(args[1])
        with realtime.GracefulSignals() as signals, \
                parentwatch.watching(lambda: signals.end(realtime.END_PARENT_GONE)):
            ready.write_text("ready", encoding="utf-8")
            deadline = time.monotonic() + READY_S
            # Short waits: on Windows a handler runs only between waits, never inside one.
            while not signals.event.wait(0.1) and time.monotonic() < deadline:
                pass
        if not signals.event.is_set():
            return 3
        marker.write_text(signals.reason or "", encoding="utf-8")
        return 0
    if mode == "parent" and len(args) == 3:
        ready, marker, pidfile = (Path(a) for a in args)
        take = _start(_child_argv("watched", str(ready), str(marker)), pidfile.with_name("watched.log"),
                      env=dict(os.environ))
        part = pidfile.with_name(pidfile.name + ".part")
        part.write_text(str(take.pid), encoding="utf-8")
        os.replace(part, pidfile)           # whole or absent: the check never reads half a pid
        take.wait(timeout=READY_S)          # killed long before this, by the check
        return 0
    print(f"selfcheck: unknown child mode {mode!r}", file=sys.stderr)
    return 2


def cmd(args) -> tuple[dict, str, int]:
    """The ``plume selfcheck`` verb."""
    if args.child:
        return {}, "", _child(args.child[0], list(args.child[1:]))
    doc = run(strict=True if args.strict else None)
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    return doc, _human(doc), 0 if doc["ok"] else 1
