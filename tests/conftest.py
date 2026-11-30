"""Shared test harness — above all, a FAKE AUDIO DEVICE.

WHY THIS FILE EXISTS.  plume's live transports (``realtime.jam`` and
``realtime.lead``) are the only part of the system with no offline twin: `sim`
and `simlead` prove the *music*, but the threads, the ring buffers, the
schedule, the socket, the recorder and the ending all live in code that only
runs when an audio device is open.  There is no audio device in CI, and a test
must never open a real audio device or play sound: `tests/test_audio_consent.py`
holds that line.

So every live-path test drives the real transport through
:class:`FakeAudioStream`: a duplex stream stand-in pumped by an ordinary
thread out of a numpy buffer, with no CoreAudio, no PortAudio and no sound.
Two copies of roughly this harness had already grown privately inside
`test_session_lifecycle.py` and `test_cli_v2.py`; the round that found the
records-are-buffered and the stop-does-not-stop defects found them precisely
because the live path was under-tested, so the harness moves here, gets the
knobs those defects needed, and is available to every file and every future
round.

The knobs that matter, and the failures they reproduce:

- ``rate_x`` — pump faster than real time.  The planner paces itself against
  the playhead, so this shortens a test without changing a single decision.
- ``block_on_stop`` — ``stop()`` blocks, the way ``Pa_StopStream`` is
  documented to ("waits until all pending audio buffers have been played").
  This is the wedge behind a `plume stop` that does not stop, reproducible with
  no audio hardware at all.
- ``block_on_abort`` — even ``Pa_AbortStream`` does not come back.  The
  pathological case that no amount of politeness inside the process can fix,
  and the one the hard-exit watchdog exists for.
- ``bleed_db`` / ``bleed_delay_s`` — **the laptop.**  What the machine plays
  comes back into the microphone, quieter and later: the fake device models
  speakers and microphone sharing a room (acoustic bleed), the condition every
  self-masking defect lives in.  Without this the fake device is an isolation
  booth and the beat tracker can never hear itself, so a self-masking defect is
  untestable by construction.
- ``latency`` — the stand-in reports a round trip the way ``sounddevice`` does,
  so ``realtime.stream_latency_hops`` aligns the mask to it.
- ``bleed_from_s`` — **headphones coming out.**  The leak starts this far into the take.
- ``bleed_shape`` — **a real speaker in a real room.**  An impulse response for that
  path (see :func:`small_speaker_in_a_room`): the copy in the mic has lost its bass and
  gained a tail, so it is no longer the output arriving late and nothing else.
- ``human_channel`` / ``inputs`` / ``bleed_channels`` — **the audio interface.**
  ``human`` arrives on one input channel, ``inputs`` puts other material on other
  channels (a voice mic, or a loud decoy on the channel plume must not read), and
  ``bleed_channels`` says which inputs can hear the room.  A guitar plugged in is a
  channel the band cannot reach.
- ``hold`` — a callable; the device waits while it is true.  Which lets a test
  that reads the output by the sample keep up on a loaded machine, where a fast
  playhead outruns the planner (tests/test_looper_live.py).

Nothing here is autouse.  Files that do not ask for it are unaffected.
"""
from __future__ import annotations

import collections
import os
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from plume import realtime  # noqa: E402

# Live-path tests read the key from chroma whether or not the optional note model is
# installed, so a take decides the same on every machine and the model's cost stays
# out of the timed tests.  tests/test_key_notes.py covers the note reading itself, and
# runs one live take with it on.
os.environ.setdefault(realtime.NOTES_ENV, "0")

# 'plume app' opens a window of its own on a Mac with the window toolkit.  No test may
# open one, so the app stays in its (stubbed) browser here whatever is installed.  Tests
# of the window itself pass a stand-in toolkit (tests/test_app_window.py).
from plume import appwindow  # noqa: E402

os.environ[appwindow.WINDOW_ENV] = "0"

SR = realtime.SR

#: The longest ``hold`` can pause the fake device: a wedge must still fail the test.
HOLD_MAX_S = 30.0
#: On a shared runner the fake device waits while the ear is this far behind it: more
#: than this much of the input not yet read by the analysis thread.
EAR_BEHIND_S = 0.5
#: ... unless its reader has finished (a take's tail plays on after the ear has
#: stopped), or has not read it for this long: a wedged ear must not hold the take.
#: Long, as a shared runner can leave a working ear unscheduled for over a second, and
#: a device that plays on then runs whole bars past it: her strokes go unheard.
EAR_GONE_S = 5.0
#: Every live ring the transports feed the ear through (in, machine, voice).
_EAR_RINGS: "weakref.WeakSet" = weakref.WeakSet()


def _watch_the_ear() -> None:
    """Note each ring, and when its reader last read it."""
    ring = realtime.RingBuffer
    if getattr(ring, "_ear_watched", False):
        return
    real_init, real_read = ring.__init__, ring.read

    def __init__(self, *a, **kw):
        real_init(self, *a, **kw)
        self._ear_read_at = time.perf_counter()
        _EAR_RINGS.add(self)

    def read(self, *a, **kw):
        self._ear_read_at = time.perf_counter()
        self._ear_reader = threading.current_thread()
        return real_read(self, *a, **kw)

    ring.__init__, ring.read, ring._ear_watched = __init__, read, True


def ear_behind() -> bool:
    """Whether the analysis thread has fallen behind a fake device's input."""
    now = time.perf_counter()
    for ring in list(_EAR_RINGS):
        reader = getattr(ring, "_ear_reader", None)
        if (ring.available > EAR_BEHIND_S * SR
                and (reader is None or reader.is_alive())
                and now - getattr(ring, "_ear_read_at", now) < EAR_GONE_S):
            return True
    return False


# Before any transport builds its rings, so every one of them is watched.
if os.environ.get("PLUME_SKIP_MACHINE_SPEED") == "1":
    _watch_the_ear()

#: The planner's waits for the ear now in progress: when each began (perf_counter), the
#: end of the bar it waits for, and how to ask where the playhead is.
_PLANNER_WAITS: dict = {}
#: The longest the fake device stands still for one of them.  An ear that is running
#: catches up in milliseconds; one that has stopped must not stop the take with it, as
#: the wait gives up by the playhead, which a held device does not move.
PLANNER_WAIT_HOLD_S = 1.0
#: The device has given the ear a bar's end once the playhead is this far past it.
BAR_END_IS_IN_S = 2 * 256 / SR


def _watch_the_planner_wait() -> None:
    """Note when the planner is waiting for the ear to finish a bar (realtime.wait_for_ear)."""
    real = getattr(realtime, "wait_for_ear", None)
    if real is None or getattr(real, "_wait_watched", False):
        return

    def wait_for_ear(heard_to, w_end, playhead_s, *a, **kw):
        me = object()
        _PLANNER_WAITS[me] = (time.perf_counter(), float(w_end), playhead_s)
        try:
            return real(heard_to, w_end, playhead_s, *a, **kw)
        finally:
            _PLANNER_WAITS.pop(me, None)

    wait_for_ear._wait_watched = True
    realtime.wait_for_ear = wait_for_ear


def planner_waiting() -> bool:
    """Whether the planner is waiting for the ear to catch up with audio it already has.

    The fake device stands still while it is, at any speed and on any machine.  The
    wait spends the bar's lead, and a real device at real time loses milliseconds of
    seconds to it.  A fake one at 12x would lose twelve times the share: a twelfth of a
    second of wall time was enough to land the costliest bar late.  Holding the device
    all the time to the same end instead made it crawl where timers are coarse.

    Not while the bar's end has yet to be played (a bar planned early, as when the tempo
    slows): the ear cannot hear what the device has not given it, and standing still
    would only stop the take.  Nor for longer than PLANNER_WAIT_HOLD_S."""
    now = time.perf_counter()
    return any(now - t0 < PLANNER_WAIT_HOLD_S and playhead_s() >= w_end + BAR_END_IS_IN_S
               for t0, w_end, playhead_s in list(_PLANNER_WAITS.values()))


_watch_the_planner_wait()

#: A device table that satisfies ``_resolve_device``: one duplex device.
DUPLEX_DEVICES = [{"name": "Fake Duplex", "max_input_channels": 2,
                   "max_output_channels": 2}]


class FakeCallbackFlags:
    """sounddevice's CallbackFlags as plume uses it: false with no flag set, and one
    property a flag (PortAudio's bits: input underflow 1, input overflow 2, output
    underflow 4, output overflow 8)."""

    def __init__(self, flags: int = 0):
        self.bits = int(flags)

    def __bool__(self):
        return self.bits != 0

    input_underflow = property(lambda self: (self.bits & 1) != 0)
    input_overflow = property(lambda self: (self.bits & 2) != 0)
    output_underflow = property(lambda self: (self.bits & 4) != 0)
    output_overflow = property(lambda self: (self.bits & 8) != 0)


class FakeAudioStream:
    """A ``sounddevice.Stream`` stand-in: a numpy buffer in, captured out.

    Implements the whole surface plume uses — the context manager protocol
    (which is how the transports open it), plus ``start``/``stop``/``close``/
    ``abort``, so a test can assert which of those the ending actually
    reached.  The callback is driven from a daemon thread in exactly the
    shape PortAudio drives it: ``(indata, outdata, frames, time, status)``,
    fixed blocksize, ``outdata`` pre-zeroed and read back after.
    """

    def __init__(self, human=None, *, blocksize: int = 256, callback=None,
                 rate_x: float = 12.0, channels=(1, 2), warmup_s: float = 1.0,
                 block_on_stop: bool = False, block_on_abort: bool = False,
                 block_timeout: float = 30.0, capture: bool = True,
                 bleed_db: float | None = None, bleed_delay_s: float = 0.020,
                 latency: tuple[float, float] | None = None,
                 loop_human: bool = True, human_channel: int = 0,
                 inputs: dict | None = None,
                 bleed_channels: tuple[int, ...] = (0,), hold=None,
                 bleed_shape=None, bleed_from_s: float = 0.0, status=None):
        self._human_ch = int(human_channel)
        #: block index -> what PortAudio's ``status`` says for it (FakeCallbackFlags),
        #: or None, as a device with nothing to report passes.
        self._status = status
        self._inputs = {int(k): np.asarray(v, dtype=np.float32)
                        for k, v in (inputs or {}).items()}
        self._bleed_channels = tuple(int(c) for c in bleed_channels)
        self._human = (np.zeros(0, dtype=np.float32) if human is None
                       else np.asarray(human, dtype=np.float32))
        self._loop_human = bool(loop_human)
        #: while this says so, the device waits, as if the test had paused time.
        # Looked up when asked, so a test can stand in for either.  Not at real time:
        # a real device does not stand still for the planner, and a take at 1x is how
        # a test finds out what a late ear costs a player.
        holds = [lambda: float(rate_x) > 1.0 and planner_waiting()]
        if hold is not None:
            holds.append(hold)
        if os.environ.get("PLUME_SKIP_MACHINE_SPEED") == "1":
            # A shared runner can starve the ear of CPU until it falls whole bars
            # behind a fast fake playhead: no key settles, the band never comes in,
            # and that reads as a broken band.  A real device at real time leaves
            # the ear seconds to spare, so here the device waits for it instead.
            # A fast machine never waits, so it still runs at full speed.
            holds.append(lambda: ear_behind())
        self._hold = lambda: any(h() for h in holds)
        #: speaker -> room -> mic path.  None = headphones (perfect isolation).
        self._bleed = (None if bleed_db is None
                       else float(10.0 ** (float(bleed_db) / 20.0)))
        #: the delay is rounded to whole callback blocks (5.3 ms at 256/48k),
        #: which is plenty of resolution for a 20 ms room and keeps the pump a
        #: deque of blocks rather than an index arithmetic puzzle.
        self._bleed_blocks = max(
            1, int(round(float(bleed_delay_s) * SR / max(1, int(blocksize)))))
        self._echo: collections.deque = collections.deque(
            maxlen=self._bleed_blocks)
        #: the leak only starts this far into the take: headphones coming out partway.
        self._bleed_from = int(float(bleed_from_s) * SR)
        #: what the speaker and the room do to that sound on the way: an impulse
        #: response.  None = a clean copy, which no real speaker or room gives.
        self._bleed_shape = None if bleed_shape is None else _Shaper(bleed_shape, int(blocksize))
        #: what ``sounddevice`` calls ``Stream.latency``: (input, output), s.
        self.latency = ((0.010, 0.010) if latency is None
                        else (float(latency[0]), float(latency[1])))
        self._n = int(blocksize)
        self._cb = callback
        self._rate = float(rate_x)
        self._warmup_s = float(warmup_s)
        self._in_ch = int(channels[0]) if isinstance(channels, (tuple, list)) else 1
        self._out_ch = int(channels[1]) if isinstance(channels, (tuple, list)) else 2
        self._capture = bool(capture)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        #: released by ``abort`` (or the timeout) to unblock a blocking stop
        self._release = threading.Event()
        self._block_on_stop = bool(block_on_stop)
        self._block_on_abort = bool(block_on_abort)
        self._block_timeout = float(block_timeout)

        self.captured: list[np.ndarray] = []
        self.blocks = 0
        self.started = False
        self.aborted = False
        self.stopped = False
        self.closed = False
        #: how long the caller spent inside ``stop`` (the wedge, measured)
        self.stop_blocked_s = 0.0

    # -- the pump -------------------------------------------------------

    def _pump(self):
        pos = 0
        real_period = self._n / float(SR)
        fast_period = real_period / max(1e-6, self._rate)
        t_start = time.perf_counter()
        t_next = t_start
        # Hard cap: a wedged planner must fail the test, not hang the suite.
        span = max(1, self._human.shape[0])
        max_blocks = int(8.0 * (span / self._n) + 40000)
        while not self._stop_evt.is_set() and self.blocks < max_blocks:
            # WARM-UP, and why it is not optional.  `rate_x` accelerates the
            # DEVICE, not the planner: at 12x the playhead eats twelve seconds
            # of schedule per wall second, and if the planner has not placed
            # bar 0 by the time the playhead passes it, `write_at` clamps the
            # whole bar into the past and the machine plays silence.  On an
            # idle machine the planner wins that race easily; under load
            # (several test runs at once) it does not, and the failure looks
            # exactly like a musical regression — "the machine never sounded"
            # — while being nothing but CPU contention.  A test that lies
            # about WHICH thing broke is worse than a slow one, so the first
            # second runs at real time and lets the planner get its bar ahead.
            period = (real_period
                      if time.perf_counter() - t_start < self._warmup_s
                      else fast_period)
            if self._hold is not None and self._hold():
                give_up = time.perf_counter() + HOLD_MAX_S
                while (self._hold() and not self._stop_evt.is_set()
                       and time.perf_counter() < give_up):
                    time.sleep(0.001)
                t_next = time.perf_counter()
            indata = np.zeros((self._n, self._in_ch), dtype=np.float32)
            if self._human.size:
                take = self._human[pos % span:][:self._n]
                if take.size:
                    indata[:take.size, self._human_ch] = take
            for ch, sig in self._inputs.items():
                take = sig[pos % max(1, sig.size):][:self._n]
                indata[:take.size, ch] = take
            # THE ROOM.  What plume played a moment ago is in the mic now,
            # quieter.  Without this the fake device is an isolation booth and
            # self-masking cannot be tested at all — which is exactly how a
            # mask that reached nothing shipped.
            if (self._bleed is not None and len(self._echo) == self._echo.maxlen
                    and pos >= self._bleed_from):
                for ch in self._bleed_channels:
                    if ch < self._in_ch:
                        indata[:, ch] += self._echo[0] * self._bleed
            pos += self._n
            outdata = np.zeros((self._n, self._out_ch), dtype=np.float32)
            if self._cb is not None:
                self._cb(indata, outdata, self._n, None,
                         None if self._status is None else self._status(self.blocks))
            if self._bleed is not None:
                played = outdata.mean(axis=1).astype(np.float32)
                if self._bleed_shape is not None:
                    played = self._bleed_shape.block(played)
                self._echo.append(played)
            if self._capture:
                self.captured.append(outdata.copy())
            self.blocks += 1
            t_next += period
            slack = t_next - time.perf_counter()
            if slack > 0:
                time.sleep(slack)

    # -- the sounddevice.Stream surface ---------------------------------

    def start(self):
        if self._thread is None:
            self.started = True
            self._thread = threading.Thread(target=self._pump,
                                            name="fake-audio-stream",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self, ignore_errors=True):  # noqa: ARG002 - sounddevice's signature
        """``Pa_StopStream``: waits for pending buffers.  Optionally forever."""
        t0 = time.monotonic()
        if self._block_on_stop and not self._release.is_set():
            self._release.wait(self._block_timeout)
        self.stop_blocked_s = time.monotonic() - t0
        self.stopped = True
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def abort(self, ignore_errors=True):  # noqa: ARG002 - sounddevice's signature
        """``Pa_AbortStream``: returns at once, discarding what is queued."""
        self.aborted = True
        if not self._block_on_abort:
            self._release.set()
        self._stop_evt.set()

    def close(self, ignore_errors=True):  # noqa: ARG002
        self.closed = True
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def release(self) -> None:
        """Let a blocked ``stop`` return — what a test does after asserting
        that the process WOULD have exited (we cannot really ``os._exit``
        inside pytest)."""
        self._release.set()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        self.close()
        return False

    # -- assertions helpers ---------------------------------------------

    @property
    def output(self) -> np.ndarray:
        if not self.captured:
            return np.zeros((0, self._out_ch), dtype=np.float32)
        return np.concatenate(self.captured, axis=0)

    def sounded(self, floor: float = 1e-4) -> bool:
        out = self.output
        return bool(out.size) and float(np.abs(out).max()) > floor


class FakeAudioDevice:
    """A whole stand-in ``sounddevice`` module: a device table and a Stream."""

    def __init__(self, human=None, *, devices=None, **stream_kw):
        self._human = human
        self._devices = list(DUPLEX_DEVICES if devices is None else devices)
        self._stream_kw = dict(stream_kw)
        self.streams: list[FakeAudioStream] = []
        #: what each ``Stream(...)`` was opened with: device and channels
        self.opened: list[dict] = []
        self.recorded: list[dict] = []

    def rec(self, frames, *, samplerate, channels, dtype, device):  # noqa: ARG002
        """``sounddevice.rec``: what ``plume inputs --meter`` reads, no pump."""
        self.recorded.append({"device": device, "channels": channels})
        out = np.zeros((int(frames), int(channels)), dtype=np.float32)
        kw = self._stream_kw
        sources = dict(kw.get("inputs") or {})
        if self._human is not None:
            sources[kw.get("human_channel", 0)] = self._human
        for ch, sig in sources.items():
            sig = np.asarray(sig, dtype=np.float32)[:int(frames)]
            out[:sig.size, int(ch)] = sig
        return out

    def wait(self):
        return None

    def query_devices(self):
        return list(self._devices)

    def Stream(self, *, blocksize, callback, **kw):  # noqa: N802 - sd's name
        self.opened.append({"device": kw.get("device"),
                            "channels": kw.get("channels", (1, 2))})
        s = FakeAudioStream(self._human, blocksize=blocksize, callback=callback,
                            channels=kw.get("channels", (1, 2)),
                            **self._stream_kw)
        self.streams.append(s)
        return s

    @property
    def stream(self) -> FakeAudioStream | None:
        return self.streams[-1] if self.streams else None


class patched_module:  # noqa: N801 - used as a context manager
    """``sys.modules`` swap that works outside a monkeypatch fixture."""

    def __init__(self, name, mod):
        self._name, self._mod, self._old, self._had = name, mod, None, False

    def __enter__(self):
        self._had = self._name in sys.modules
        self._old = sys.modules.get(self._name)
        sys.modules[self._name] = self._mod
        return self._mod

    def __exit__(self, *exc):
        if self._had:
            sys.modules[self._name] = self._old
        else:
            sys.modules.pop(self._name, None)


class _Shaper:
    """An impulse response applied to a stream a block at a time, with nothing lost between
    blocks.  By FFT, so a long room costs little even on a fast fake playhead."""

    def __init__(self, impulse, blocksize: int):
        self._ir = np.asarray(impulse, dtype=np.float64)
        self._n = int(blocksize)
        self._size = 1 << int(np.ceil(np.log2(self._ir.size + self._n)))
        self._spectrum = np.fft.rfft(self._ir, self._size)
        self._past = np.zeros(self._ir.size - 1)

    def block(self, x) -> np.ndarray:
        joined = np.concatenate([self._past, np.asarray(x, dtype=np.float64)])
        out = np.fft.irfft(np.fft.rfft(joined, self._size) * self._spectrum, self._size)
        if self._ir.size > 1:
            self._past = joined[-(self._ir.size - 1):]
        # The first len(ir) - 1 samples wrap around; the ones after are this block's own.
        return out[self._ir.size - 1:self._ir.size - 1 + len(x)].astype(np.float32)


def small_speaker_in_a_room(*, low_cut_hz: float = 300.0, rt60_s: float = 0.3, wet: float = 1.0,
                            seed: int = 0) -> np.ndarray:
    """An impulse response for ``bleed_shape``: no bass, as a small speaker has none, and a
    room's tail after it.  Made up, not measured from any speaker or room."""
    taps = 513
    t = np.arange(taps) - taps // 2
    low = np.sinc(2.0 * low_cut_hz / SR * t) * (2.0 * low_cut_hz / SR) * np.hamming(taps)
    high = -low
    high[taps // 2] += 1.0
    tail = np.arange(int(rt60_s * SR)) / SR
    room = np.random.default_rng(seed).standard_normal(tail.size) * 10.0 ** (-3.0 * tail / rt60_s)
    room *= float(wet) / np.sqrt(np.sum(room ** 2))
    room[0] += 1.0
    return np.convolve(high, room)


def fake_audio(human=None, **kw) -> FakeAudioDevice:
    """Build a fake ``sounddevice`` module for ``patched_module``."""
    return FakeAudioDevice(human, **kw)


def short_socket_path(name: str) -> str:
    """An AF_UNIX path short enough for the kernel's ~104-byte ``sun_path``.

    pytest's ``tmp_path`` routinely blows that limit and the resulting OSError
    looks nothing like "your path is too long", so sockets live directly in
    the temp dir under a short name.
    """
    p = Path(tempfile.gettempdir()) / f"plume-t{os.getpid()}-{name}.sock"
    try:
        p.unlink()
    except OSError:
        pass
    return str(p)


# ------------------------------------------------------------------ other platforms
#
# Each mark says exactly which POSIX feature a test needs, so a Windows run skips
# only that and the reason reads as a fact.  The Windows-side logic each one
# guards is tested on every OS in tests/test_cross_platform.py.

WINDOWS = sys.platform == "win32"
#: POSIX file modes: Windows' os.chmod only toggles read-only.
needs_posix_modes = pytest.mark.skipif(WINDOWS, reason="POSIX file modes")
#: SIGINT/SIGTERM/SIGKILL sent with os.kill: on Windows that is TerminateProcess.
needs_posix_signals = pytest.mark.skipif(WINDOWS, reason="POSIX signals")
needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
#: An endless device file: POSIX has one, Windows does not.
DEV_ZERO = os.path.join(os.sep, "dev", "zero")
needs_dev_zero = pytest.mark.skipif(not os.path.exists(DEV_ZERO), reason="no endless device file here")
needs_unix_sockets = pytest.mark.skipif(not hasattr(__import__("socket"), "AF_UNIX"),
                                        reason="no AF_UNIX here")


def _can_symlink() -> bool:
    probe = Path(tempfile.mkdtemp(prefix="plume-link-"))
    try:
        (probe / "l").symlink_to(probe, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        return False
    finally:
        try:
            (probe / "l").unlink()
        except OSError:
            pass
        probe.rmdir()


#: Windows makes symlinks only for administrators or in developer mode.
needs_symlinks = pytest.mark.skipif(not _can_symlink(), reason="cannot make symlinks here")


def _has_dir_fds() -> bool:
    from plume import oscompat
    return oscompat.DIR_FDS


#: A folder opened by handle, so a swap of its name after the check changes nothing.
needs_dir_fds = pytest.mark.skipif(not _has_dir_fds(), reason="no dir_fd support here")


#: A test that reads a fake device's output by the sample, or the planner's own
#: lead time, at a fast playhead (up to 14x).  It proves the planner keeps up, which
#: holds on a laptop and not on a shared 2-4 core CI runner, where it fails as if the
#: music had regressed.  CI sets PLUME_SKIP_MACHINE_SPEED=1; every local run keeps them.
needs_laptop_speed = pytest.mark.skipif(
    os.environ.get("PLUME_SKIP_MACHINE_SPEED") == "1",
    reason="needs a laptop-speed CPU to keep up with a fast fake playhead (skipped in CI)")

#: The fastest a fake playhead runs on a shared runner, for the live-path tests that
#: check what the band did rather than how fast the planner did it.
SHARED_RUNNER_RATE_X = 3.0


def playhead_rate(rate_x: float) -> float:
    """``rate_x`` for a live-path test, slowed to SHARED_RUNNER_RATE_X on a shared runner.

    Starve a runner of CPU and the planner falls a whole bar behind a 12x playhead, so
    every bar lands in the past, or the ear never catches up with the player.  The take
    comes out silent, or with no band, which reads as a broken band.
    These tests still run there, just slower: a band that really is broken is silent at
    any speed.  Keeping up at full speed stays a local check (needs_laptop_speed).
    """
    if os.environ.get("PLUME_SKIP_MACHINE_SPEED") == "1":
        return min(float(rate_x), SHARED_RUNNER_RATE_X)
    return float(rate_x)


def signal_self(sig) -> None:
    """Deliver ``sig`` to this process, the way another process would.

    On POSIX that is ``os.kill``.  On Windows ``os.kill`` on our own pid would be
    TerminateProcess, ending the test run, so the handler is invoked by raise_signal.
    """
    import signal as _signal
    if WINDOWS:
        _signal.raise_signal(sig)
    else:
        os.kill(os.getpid(), sig)


def closing_signal_params() -> list:
    """SIGTERM, plus SIGHUP or SIGBREAK where this platform has them."""
    import signal as _signal
    from plume import oscompat
    return [getattr(_signal, n) for n in oscompat.closing_signals()]


def wait_until(predicate, *, timeout: float = 5.0, poll: float = 0.01) -> bool:
    """Poll ``predicate`` until it is true or the timeout runs out."""
    until = time.monotonic() + float(timeout)
    while time.monotonic() < until:
        if predicate():
            return True
        time.sleep(poll)
    return bool(predicate())


# ------------------------------------------------------------------ CI shards
#
# The whole suite takes most of an hour on one core, and CI runs it on three
# operating systems.  ``PLUME_TEST_SHARD=K/N`` keeps the tests whose node id hashes
# to K of N, so N jobs together run every test exactly once.  Unset: everything.

SHARD_ENV = "PLUME_TEST_SHARD"


def _shard() -> tuple[int, int] | None:
    raw = os.environ.get(SHARD_ENV, "").strip()
    if not raw:
        return None
    k, _, n = raw.partition("/")
    k, n = int(k), int(n)
    if not 1 <= k <= n:
        raise pytest.UsageError(f"{SHARD_ENV} must be K/N with 1 <= K <= N, got {raw!r}")
    return k, n


#: Tests whose failure is never a lost race: they check consent, file hardening and
#: process safety, which a slow runner cannot make fail.  CI reruns a failed live-path
#: test (``--reruns``) because a stalled shared runner can leave one behind its fake
#: playhead; these never get that second chance, so a real regression cannot pass on
#: a lucky retry.
NEVER_RERUN_FILES = {"test_audio_consent.py", "test_cross_platform.py",
                     "test_callback_purity.py"}
NEVER_RERUN_WORDS = ("consent", "symlink", "secret", "token", "private", "refus")


#: ... and nor does a take that ends by what was heard and not by the clock: a slow
#: runner cannot make it fail, only make it slow, and one that reaches its wall-clock
#: cap (minutes) is a starved runner that two more tries would starve again.
ENDS_BY_WHAT_WAS_HEARD = "ends_by_what_was_heard"


def pytest_configure(config):
    config.addinivalue_line(
        "markers", f"{ENDS_BY_WHAT_WAS_HEARD}: the take stops by what the ear heard, "
        "so no slow runner fails it and it is never rerun")


def _never_rerun(item) -> bool:
    name = os.path.basename(str(item.fspath))
    return (name in NEVER_RERUN_FILES
            or any(w in item.name.lower() for w in NEVER_RERUN_WORDS)
            or item.get_closest_marker(ENDS_BY_WHAT_WAS_HEARD) is not None)


def pytest_collection_modifyitems(config, items):
    if config.pluginmanager.hasplugin("rerunfailures"):
        for item in items:
            if _never_rerun(item):
                item.add_marker(pytest.mark.flaky(reruns=0))
    shard = _shard()
    if shard is None:
        return
    import zlib
    k, n = shard
    kept, dropped = [], []
    for item in items:
        # The node id, with / separators on every OS, so a test lands in the same shard.
        nodeid = item.nodeid.replace("\\", "/")
        (kept if zlib.crc32(nodeid.encode()) % n == k - 1 else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = kept


# ------------------------------------------------------------------ fixtures

@pytest.fixture
def fake_device_consent(monkeypatch):
    """The transports refuse to open a device without consent, and tests are no
    exception.  Only for tests that run on the FAKE device.  A child process inherits
    it, so a test using this must not start a real ``plume`` verb."""
    monkeypatch.setenv(realtime.AUDIO_CONSENT_ENV, "1")


@pytest.fixture
def plume_registry(tmp_path, monkeypatch):
    """A private session registry — never the developer's real one.

    Without it a test run could list, and stop, a session a human is actually
    playing: the very incident these tests exist for, caused by its own tests.
    """
    d = tmp_path / "plume-sessions"
    d.mkdir()
    monkeypatch.setenv(realtime.SESSION_DIR_ENV, str(d))
    return d


@pytest.fixture
def fake_device():
    """Factory fixture: ``fake_device(human, rate_x=8.0)`` -> FakeAudioDevice."""
    return fake_audio


# ------------------------------------------------------------- a fake MIDI port
#
# Same rule as the audio device: no test opens a real port.  ``FakeMido`` stands
# in for the whole ``mido`` module through ``patched_module("mido", FakeMido())``.

class FakeMidiMessage:
    """The attributes plume reads off a ``mido.Message``."""

    def __init__(self, type, **kw):  # noqa: A002 - mido's name
        self.type = type
        self.channel = kw.get("channel", 0)
        for name, value in kw.items():
            setattr(self, name, value)


class FakeMidiPort:
    def __init__(self, name, callback, *, fail_close=False):
        self.name, self.callback, self.closed = name, callback, False
        self._fail_close = fail_close

    def send(self, msg):
        """What the library's thread does when a message arrives."""
        if not self.closed:
            self.callback(msg)

    def close(self):
        self.closed = True
        if self._fail_close:
            raise OSError("device is gone")


class FakeMido:
    """A stand-in ``mido`` module: named ports that can be unplugged."""

    def __init__(self, names=("Fake Keys",), *, fail_open=False, fail_list=False,
                 fail_close=False):
        self.names = list(names)
        self.fail_open, self.fail_list = fail_open, fail_list
        self.fail_close = fail_close
        self.ports: list[FakeMidiPort] = []

    def get_input_names(self):
        if self.fail_list:
            raise OSError("backend trouble")
        return list(self.names)

    def open_input(self, name, callback=None):
        if self.fail_open or name not in self.names:
            raise OSError(f"cannot open {name}")
        port = FakeMidiPort(name, callback, fail_close=self.fail_close)
        self.ports.append(port)
        return port

    @property
    def port(self) -> FakeMidiPort | None:
        return self.ports[-1] if self.ports else None
