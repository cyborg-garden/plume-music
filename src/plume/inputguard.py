"""Notice when the input itself has gone wrong, on the analysis thread.

A loose or unplugged cable on a direct input does two things the band should never
pass on.  It can buzz: mains hum, often at full scale, which Hear me would send
straight to the speakers.  And afterwards it can go dead, so plume hears nothing at
all while she thinks she is still playing.

This module only looks.  It runs on the analysis thread, never the audio callback,
and its one way of reaching the callback is ``slot[0]``: a plain float the callback
reads to duck the monitor (see ``realtime.mix_monitor``).  The band keeps playing
either way; what changes is only whether her raw input is heard, plus a short line
for the live page and the decision log (``fault``: None, "buzz" or "silent").

The tests:

* buzz -- the last 80 ms are hum when (1) the lines of a mains grid (50 or 60 Hz and
  its harmonics up to ~500 Hz) carry a good share of their energy, (2) the
  strongest of them sits on its grid, turning evenly, and (3) it holds a steady
  level across the window.  Led by the fundamental, a 50/60 Hz grid may drift up
  to 0.45 Hz (generators and inverters run a little off; beyond 0.3 Hz the drift
  must also be even).  Led by a harmonic, the lines must sit on the grid within half a
  hertz and a second line sharing no factor with the leader must drift in step:
  one held note's partials can sit on grid lines by chance, but they are all
  multiples of that note.  A rectifier's all-even buzz (100/120 Hz and up) counts
  as its own grid.
  Level and clipping are not the test.  Hum is a fixed tone that does not decay;
  a pluck has an attack and decays, and an instrument's notes land on a mains
  line only by tuning accident.  So a clipping bass, a drop-tuned chug and a hot
  input gain all stay heard, and a quiet steady hum well under full scale is
  still caught.  The monitor ducks after two hum hops in a row (the window has to
  fill, so ~80-110 ms from the onset; the ceiling in ``realtime.mix_monitor``
  holds the speakers at -1 dBFS meanwhile) and comes back after half a second
  without hum.  The player is told once most of the last 100 ms, or a third of the
  last second, were hum, or the monitor has been held off for a second.
* silent -- after she has played, the input stays near silence for at least four
  bars and eight seconds, while the take is not ending.  That is only said, never
  acted on: a dead input and a long rest look the same to the band, and the band
  already has its own idea of what a rest means.
* overload -- her input keeps reaching full scale and flattening there, which is
  distortion in the recording and, with Hear me on, in the speakers.  A hop is at
  full scale when at least FULL_SAMPLES of its samples sit at FULL_LEVEL or over (one
  peak just touching it is not a flat top).  Time is cut into FULL_SLOT_S slots, and
  she is told once OVERLOAD_SAY slots within OVERLOAD_WINDOW_S held such a hop: one
  stray thump or hot strum fills one or two.  It stays said until OVERLOAD_CLEAR_S
  have passed with none, so it cannot flap, and what it had counted goes with it.
  Once OVERLOAD_FIXED_S pass with none, it still stands but reads as fixed
  (``overload_fixed``): the live page stops telling her to turn down a gain she has
  already turned down, and says the level is fine now.  One full-scale hop takes
  that back at once.  "Fine now" is said at most once every FINE_EVERY_S, so playing
  that keeps clipping on and off reads as one standing overload, not a line that
  flips between two.

  Two different things do this (a gain set too hot for how she plays, and knocks or
  a crackling connection over quiet playing), and from the signal alone they cannot
  be told apart well enough to give the player one cause: heavy clipping leaves
  little unclipped to measure, and notes far apart look like bursts.  So the one
  line is true of both.  A guess at which it is goes to the log only
  (``guess_clip_hops`` and ``guess_bump_hops``; see :meth:`InputGuard._guess`), for
  whoever reads a take afterwards.  It is only said, never acted on.  A hum at full
  scale is a buzz, which is said instead.  The knocks of a count-in are meant to
  be loud, so nothing is counted while ``counting`` is set, or for COUNT_GRACE_S
  after.
"""
from __future__ import annotations

import collections
import math

import numpy as np

#: Analysis hop, and the window the hum test looks at.
HOP_S = 0.010
WINDOW_S = 0.080
#: Mains grids.  Every line of a grid is demodulated over one period of its
#: fundamental (960 samples at 50 Hz, 800 at 60 Hz), which cancels all the grid's
#: other lines exactly.
MAINS_BASES_HZ = (50.0, 60.0)
#: A full-wave rectifier buzz is all even lines (100 or 120 Hz and up, no 50/60): its
#: own grid, led by its own fundamental, and held to GRID_TOL_HZ (a sharp G2 sits
#: just under 100 Hz).
RECTIFIED_BASES_HZ = (100.0, 120.0)
GRID_TOP_HZ = 500.0
#: How far a fundamental-led buzz may drift, period by period: within GRID_TOL_HZ
#: anything goes (a clipping fault jitters its phase); out to FUNDAMENTAL_TOL_HZ
#: (generators, inverters) the drift must also be even to EVEN_HZ, which two notes
#: beating near mains are not.  The nearest A440 notes (G1 at 49.0 Hz, A#1 58.27,
#: B1 61.74 ...) all sit further off.
GRID_TOL_HZ = 0.3
FUNDAMENTAL_TOL_HZ = 0.45
EVEN_HZ = 0.1
#: A buzz led by a harmonic must sit on the grid itself: each of its lines within this
#: many hertz, period by period.  Off-grid (generator) buzz led by a harmonic is not
#: caught; a sharp low note's partials line up with the upper lines too easily.
HARMONIC_TOL_HZ = 0.5
#: A buzz led by a harmonic needs a second line, at least this strong against the
#: loudest, drifting with it to within this much.
HARMONIC_SECOND = 0.05
HARMONIC_AGREE_HZ = 0.05
#: Share of the window's energy the grid's lines must carry between them.
LINE_SHARE = 0.4
#: Steady: the line's period-by-period level stays within this many dB.
STEADY_DB = 3.0
#: Quieter than this a hum is not worth a word.
HUM_FLOOR_DB = -40.0
#: Hum hops in a row before the monitor ducks; hum hops out of the last
#: SAY_OF before the player is told; the hum-free time that ends it.
DUCK_HOPS = 2
SAY_HOPS, SAY_OF = 8, 10
#: ... or a hum that keeps the monitor off but flickers at the test's edge: this many
#: hum hops out of the last second.
SAY_LONG_HOPS, SAY_LONG_OF = 30, 100
#: ... and, whatever the counts say, a monitor held off this long is always said:
#: one blip holds it off for CLEAN_S, so only a hum that keeps coming back gets here.
SAY_MUTED_S = 1.0
CLEAN_S = 0.5
#: Silence, and what counts as playing.
SILENT_DB = -50.0
PLAYING_DB = -45.0
PLAYED_S = 0.5
SILENT_BARS = 4.0
SILENT_MIN_S = 8.0

#: Full scale: a sample this close to it is on the ceiling ...
FULL_LEVEL = 0.98
#: ... and a hop with this many of them is flattened, not one peak touching it.
FULL_SAMPLES = 3
#: Full-scale hops are counted by the slot: one strum's attack fills one or two.
FULL_SLOT_S = 0.5
#: Slots at full scale within OVERLOAD_WINDOW_S before she is told (bumps can come
#: ten seconds apart), and the time without one that ends it.
OVERLOAD_SAY = 3
OVERLOAD_WINDOW_S = 60.0
OVERLOAD_CLEAR_S = 30.0
#: Without one this long, a standing overload reads as fixed on the live page: well
#: past the gaps between her hot strums (up to ten seconds, measured on a take that
#: kept clipping on and off), and half of OVERLOAD_CLEAR_S.
OVERLOAD_FIXED_S = 15.0
#: "Fine now" at most once in this long: a second clean stretch inside it stays an
#: overload until OVERLOAD_CLEAR_S ends it.
FINE_EVERY_S = 60.0
#: After a count-in ends, its last knock may still be ringing.
COUNT_GRACE_S = 0.5
#: The log's guess at the cause looks this far either side of a full-scale slot.  It
#: reads as clipping when at least GUESS_FULL_SHARE of those hops were at full scale
#: (her notes keep hitting the top), or the rest of her playing sits at GUESS_HOT_DB
#: or over; as a bump otherwise.  A guess: never shown, never acted on.
GUESS_AROUND_S = 1.5
GUESS_FULL_SHARE = 0.05
GUESS_HOT_DB = -20.0

BUZZ_LINE = "Your input is buzzing. Check the cable."
SILENT_LINE = "No sound from your input for a while."
OVERLOAD_LINE = ("Your input is overloading. Turn its gain down a little. "
                 "If it is only pops or bumps, check your cable.")
LINES = {"buzz": BUZZ_LINE, "silent": SILENT_LINE, "overload": OVERLOAD_LINE}
#: The live page knows what the input is, so it names the one control to turn: the
#: gain knob on an interface, the system's input level for a mic.
OVERLOAD_DIRECT_LINE = ("Your input is too loud and distorting. Turn the gain knob on "
                        "your interface down. If it is only pops or bumps, check your cable.")
OVERLOAD_MIC_LINE = ("Your mic is too loud and distorting. Turn the input level down "
                     "in your computer's sound settings.")
OVERLOAD_FIXED_LINE = "Your input level is fine now."


def overload_line(mode: str | None, fixed: bool = False) -> str:
    """The live page's overload line for an input in ``mode`` ("direct" or "room")."""
    if fixed:
        return OVERLOAD_FIXED_LINE
    return OVERLOAD_DIRECT_LINE if mode == "direct" else OVERLOAD_MIC_LINE


def monitor_slot() -> np.ndarray:
    """[duck asked (1.0) or not, monitor gain now].

    ``[1]`` is the audio callback's own (``realtime.mix_monitor``); only ``[0]`` is
    written from here.
    """
    return np.array([0.0, 1.0], dtype=np.float64)


class InputGuard:
    def __init__(self, sr: int, slot: np.ndarray | None = None, *, notices: bool = True):
        self.sr = int(sr)
        self.slot = monitor_slot() if slot is None else slot
        #: False on a MIDI take: her notes are not this input, so nothing is said.
        self.notices = notices
        self.hop = max(1, int(round(HOP_S * sr)))
        self.win = int(round(WINDOW_S * sr))
        # Each grid's lines, demodulated as the input comes in, not once per hop for
        # every hop a sample stays in the window (eight times over), which nearly
        # doubled the analysis thread's work.  On a grid every line's oscillator repeats with its
        # fundamental's period, so one table over the grids' common period serves
        # every sample.  Hops and periods all start on a whole number of ``sub``
        # samples, so the input is summed per sub-block, and a period's sum is the
        # difference of two running sums read at its ends.
        self._grids = []
        lines, periods_all = [], []
        for b in (*MAINS_BASES_HZ, *RECTIFIED_BASES_HZ):
            period = int(round(sr / b))
            periods = self.win // period
            if periods < 3 or abs(sr / period - b) > 1e-9:
                continue
            ks = np.arange(1, int(GRID_TOP_HZ // b) + 1)
            start = sum(len(k) for k, _p in lines)
            self._grids.append((b, period, periods, ks, start))
            lines.append((ks, period))
            periods_all.append(period)
        self._sub = math.gcd(self.hop, *periods_all)
        cycle = math.lcm(*periods_all) if periods_all else self._sub
        self._cycle = cycle // self._sub                 # in sub-blocks
        m = np.arange(cycle)
        osc = (np.concatenate([np.exp(-2j * np.pi * np.outer(ks, m % period) / period)
                               for ks, period in lines])
               if lines else np.zeros((0, cycle), dtype=np.complex128))
        # [sub-block, sample, line] with each line's real and imaginary parts side by
        # side, so a sub-block's turned sums are one real matrix product.
        self._lines = osc.shape[0]
        self._osc = np.ascontiguousarray(
            osc.reshape(self._lines, self._cycle, self._sub).transpose(1, 2, 0)
        ).view(np.float64)
        # The running sums at the last sub-block boundaries, in a ring wide enough
        # for a window plus one batch of hops.
        self._batch = 8
        self._span = (self.win + self._batch * self.hop) // self._sub + 2
        self._sums = np.zeros((self._span, self._lines), dtype=np.complex128)
        self._total = np.zeros(self._lines, dtype=np.complex128)
        self._n = 0                                      # sub-blocks taken in
        # One gather for every grid's period ends: line by line, the window's last
        # ``periods`` periods back from its end (in sub-blocks), then the end again,
        # so a grid with fewer periods than the most gets empty ones after its own.
        top = max((g[2] for g in self._grids), default=0)
        back = np.zeros((self._lines, top + 1), dtype=np.int64)
        #: Per line, what turns its periods' summed power into the mean power of
        #: its periods' means.
        self._scale = np.ones(self._lines)
        self._starts = []
        for _b, period, periods, ks, start in self._grids:
            step = period // self._sub
            ends = (np.arange(top + 1) - periods).clip(max=0) * step
            back[start:start + len(ks)] = ends
            self._scale[start:start + len(ks)] = 1.0 / (period * period * periods)
            self._starts.append(start)
        self._back = back
        #: +inf on a line's empty periods, so they never count as its quietest.
        self._pad = np.where(np.arange(top)[None, :] < np.array(
            [g[2] for g in self._grids for _k in g[3]], dtype=np.int64)[:, None]
            if self._grids else np.zeros((0, top), dtype=bool), 0.0, np.inf)
        self._rows = np.arange(self._lines)[:, None]
        self._ring = np.zeros(self.win, dtype=np.float64)
        self._filled = 0
        self._pending = np.zeros(0, dtype=np.float64)
        self.bar_s = 2.0              # set by the planner as the tempo is known
        self.ending = False           # set while the take is stopping or ending
        self.winding = False          # set while the band fades out (lead)
        self.buzz = False
        self.silent = False
        self.overload = False
        self.counting = False         # set while a count-in is being waited for
        #: Hops at full scale over the whole take, and the log's guess at how many
        #: were her own notes clipping and how many were bumps (see _guess): the
        #: planner logs each bar's share.
        self.full_hops = 0
        self.guess_clip_hops = 0
        self.guess_bump_hops = 0
        self._full_slots: collections.deque = collections.deque()
        self._last_full_hop = -math.inf
        #: A standing overload read as fixed, and the hop "fine now" was last said.
        self._fixed = False
        self._fine_at = -math.inf
        self._count_ended_hop = -math.inf
        #: Each hop over the last 2 * GUESS_AROUND_S: its level, NaN where nothing of
        #: hers sounded, +inf where it was at full scale.
        self._levels: collections.deque = collections.deque(
            maxlen=int(round(2.0 * GUESS_AROUND_S / HOP_S)))
        #: Full-scale slots not yet guessed at: [slot, the hop to guess at, its hops].
        self._unguessed: collections.deque = collections.deque()
        self._hops = 0
        self._run = 0
        self._recent: collections.deque = collections.deque(maxlen=SAY_OF)
        self._recent_n = 0            # how many of _recent were hum (and _long_n)
        self._since_hum = math.inf
        self._long: collections.deque = collections.deque(maxlen=SAY_LONG_OF)
        self._long_n = 0
        self._muted_s = 0.0
        self._quiet_s = 0.0
        self._played_s = 0.0
        self._said: set[str] = set()

    @property
    def fault(self) -> str | None:
        if not self.notices:
            return None
        return ("buzz" if self.buzz else "overload" if self.overload
                else "silent" if self.silent else None)

    @property
    def overload_fixed(self) -> bool:
        """An overload still standing, read as fixed for the page (see _full_scale)."""
        return self.fault == "overload" and self._fixed

    def feed(self, x) -> str | None:
        """Look at more input.  Returns a line to say, the first time a fault is
        standing at the end of what was fed (one set and cleared inside it is not)."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if self._pending.size:
            x = np.concatenate((self._pending, x))
        n_hops = x.size // self.hop
        self._pending = x[n_hops * self.hop:].copy()
        for j in range(0, n_hops, self._batch):
            hops = min(self._batch, n_hops - j)
            chunk = x[j * self.hop:(j + hops) * self.hop]
            n0 = self._demodulate(chunk)
            per = self.hop // self._sub
            for i in range(hops):
                self._hop(chunk[i * self.hop:(i + 1) * self.hop], n0 + (i + 1) * per)
        return self._news()

    # -- one hop

    def _hop(self, h: np.ndarray, end: int) -> None:
        """One hop, whose last sample ends sub-block ``end``."""
        n = h.size
        self._ring[:-n] = self._ring[n:]
        self._ring[-n:] = h
        self._filled = min(self.win, self._filled + n)
        db = 10.0 * math.log10(float(np.dot(h, h)) / n + 1e-12)
        hum = self._filled >= self.win and self._is_hum(end)
        self._run = self._run + 1 if hum else 0
        if len(self._recent) == SAY_OF:
            self._recent_n -= self._recent[0]
        self._recent.append(hum)
        self._recent_n += hum
        self._since_hum = 0.0 if hum else self._since_hum + HOP_S
        clean = self._since_hum >= CLEAN_S
        if len(self._long) == SAY_LONG_OF:
            self._long_n -= self._long[0]
        self._long.append(hum)
        self._long_n += hum
        self._muted_s = self._muted_s + HOP_S if self.slot[0] > 0.5 else 0.0
        if (self._recent_n >= SAY_HOPS or self._long_n >= SAY_LONG_HOPS
                or self._muted_s >= SAY_MUTED_S):
            self.buzz = True
        elif self.buzz and clean:
            self.buzz = False
            self._said.discard("buzz")
        if self._run >= DUCK_HOPS:
            self.slot[0] = 1.0
        elif clean:
            self.slot[0] = 0.0
        # Clipping or not, any non-hum sound over the line is her playing.
        if not hum and db > PLAYING_DB:
            self._played_s += HOP_S
        self._full_scale(h, db, hum)
        self._silence(db)

    def _full_scale(self, h: np.ndarray, db: float, hum: bool) -> None:
        self._hops += 1
        now = self._hops
        if self.counting:
            self._count_ended_hop = now
        counted = now - self._count_ended_hop > COUNT_GRACE_S / HOP_S
        slot = int(now * HOP_S / FULL_SLOT_S)
        full = (counted and not hum
                and int(np.count_nonzero(np.abs(h) >= FULL_LEVEL)) >= FULL_SAMPLES)
        self._levels.append(math.inf if full else
                            db if not hum and db > PLAYING_DB else math.nan)
        if full:
            self.full_hops += 1
            self._last_full_hop = now
            self._fixed = False
            if not self._full_slots or self._full_slots[-1] != slot:
                self._full_slots.append(slot)
            if self._unguessed and self._unguessed[-1][0] == slot:
                self._unguessed[-1][2] += 1
            else:
                self._unguessed.append([slot, now + int(round(GUESS_AROUND_S / HOP_S)), 1])
        while self._unguessed and now >= self._unguessed[0][1]:
            self._guess(self._unguessed.popleft()[2])
        while self._full_slots and slot - self._full_slots[0] > OVERLOAD_WINDOW_S / FULL_SLOT_S:
            self._full_slots.popleft()
        if len(self._full_slots) >= OVERLOAD_SAY and self.notices:
            self.overload = True
        if (self.overload and not self._fixed
                and now - self._last_full_hop >= OVERLOAD_FIXED_S / HOP_S
                and now - self._fine_at >= FINE_EVERY_S / HOP_S):
            self._fixed, self._fine_at = True, now
        # Long enough without one ends it, and what it had counted: the next starts
        # from nothing, so the line cannot flap at the edge of the count.
        if (now - self._last_full_hop >= OVERLOAD_CLEAR_S / HOP_S
                and (self.overload or self._full_slots)):
            self._full_slots.clear()
            self.overload = False
            self._fixed = False
            self._said.discard("overload")

    def _guess(self, hops: int) -> None:
        """For the log only: were a slot's full-scale hops her own notes clipping, or
        bumps over quieter playing?  Read GUESS_AROUND_S on, from the hops either side."""
        around = np.fromiter(self._levels, dtype=np.float64, count=len(self._levels))
        full = np.isinf(around)
        rest = around[~full & ~np.isnan(around)]
        if (float(np.mean(full)) >= GUESS_FULL_SHARE
                or (rest.size and float(np.median(rest)) >= GUESS_HOT_DB)):
            self.guess_clip_hops += hops
        else:
            self.guess_bump_hops += hops

    def _demodulate(self, x: np.ndarray) -> int:
        """Turn whole hops of input by every grid line and add them onto the running
        sums.  Returns the sub-block they start at."""
        n0 = self._n
        blocks = x.size // self._sub
        xs = x.reshape(blocks, self._sub)
        part = np.empty((blocks, 2 * self._lines), dtype=np.float64)
        done = 0
        while done < blocks:                # the table read as views, wrapping round
            c = (n0 + done) % self._cycle
            take = min(blocks - done, self._cycle - c)
            part[done:done + take] = np.matmul(xs[done:done + take, None, :],
                                               self._osc[c:c + take])[:, 0, :]
            done += take
        run = np.cumsum(part.view(np.complex128), axis=0)
        run += self._total
        self._sums[(n0 + 1 + np.arange(blocks)) % self._span] = run
        self._total = run[-1].copy()
        self._n = n0 + blocks
        # Keep the sums near zero: only their differences are read, and those must
        # not lose digits to a total that has grown over a long take.
        if self._n // 4096 != n0 // 4096:
            self._sums -= self._total
            self._total[:] = 0.0
        return n0

    def _is_hum(self, end: int) -> bool:
        """Whether the window is a steady buzz on a mains grid.

        Demodulate every line of a grid over one period of its fundamental at a time:
        a period-long average cancels all the grid's other lines exactly, so what is
        left is each line's own amplitude and phase.  On the grid the phase holds
        still from period to period; a note a hertz away turns through a fiftieth of
        a cycle every period, which is plain to see in 80 ms where a spectrum cannot.
        """
        w = self._ring
        energy = float(np.dot(w, w)) / w.size
        if energy <= 10.0 ** (HUM_FLOOR_DB / 10.0) or not self._grids:
            return False
        # Every line's demodulated mean over each period of its grid, the take's
        # first sample its phase's zero (which turns each line by one constant, so no
        # power or turn moves).  Most input carries little on any grid: one look at
        # every grid's share of the energy settles that.
        at = self._sums[(end + self._back) % self._span, self._rows]
        sums = np.diff(at, axis=1)                       # [line, period], then empty
        powers = sums.real ** 2 + sums.imag ** 2
        means = powers.sum(axis=1) * self._scale     # each line's mean power
        shares = (2.0 * np.add.reduceat(means, self._starts)).tolist()
        # Each line's loudest and quietest period, for the steady test of the leader.
        loud = powers.max(axis=1).tolist()
        quiet = (powers + self._pad).min(axis=1).tolist()
        means = means.tolist()
        floor = LINE_SHARE * energy
        for (b, period, periods, ks, start), share in zip(self._grids, shares):
            # A first look with a hair of slack; the exact tests are the ones below.
            if share < floor * (1.0 - 1e-9):
                continue
            n = len(ks)
            lead = max(range(start, start + n), key=means.__getitem__)
            q = quiet[lead] / (period * period)
            if 10.0 * math.log10(loud[lead] / (period * period) / (q + 1e-30)) \
                    > STEADY_DB + 1e-6:
                continue
            rows = slice(start, start + n)
            z = sums[rows, :periods] / period
            power = np.abs(z) ** 2                       # [line, period]
            line_power = power.mean(axis=1)
            if 2.0 * float(line_power.sum()) < LINE_SHARE * energy:
                continue
            i = int(np.argmax(line_power))
            p = power[i]
            if 10.0 * math.log10(float(p.max()) / (float(p.min()) + 1e-30)) > STEADY_DB:
                continue
            # Each line's turn per period, as the grid's own drift (the fundamental's
            # offset in Hz).  Every period's turn must hold, not just their mean: a
            # neighbouring note beating against a line swings its phase about.
            turns = np.angle(z[:, 1:] * np.conj(z[:, :-1]))
            drift = turns / (2.0 * np.pi * period / self.sr) / ks[:, None]
            worst = np.max(np.abs(drift), axis=1)
            k = int(ks[i])
            if k == 1:
                if float(worst[i]) <= GRID_TOL_HZ:
                    return True
                if b in RECTIFIED_BASES_HZ:
                    continue
                # Off the grid (a generator, an inverter) the drift must also be even:
                # two notes beating near mains swing it about.
                if (float(worst[i]) <= FUNDAMENTAL_TOL_HZ
                        and float(np.ptp(drift[i])) <= EVEN_HZ):
                    return True
                continue
            # Lines in absolute hertz: tolerances scaled up by k would let any partial
            # within a few hertz of an upper line through.
            line_worst = worst * ks
            if float(line_worst[i]) > HARMONIC_TOL_HZ:
                continue
            # Led by a harmonic.  A held note's partials sit at multiples of one
            # frequency, so it takes a second grid line sharing no factor with the
            # leader (the fundamental itself, most often), drifting in step.
            mean = drift.mean(axis=1)
            for j in range(len(ks)):
                if (math.gcd(int(ks[j]), k) == 1 and line_power[j] >= HARMONIC_SECOND * line_power[i]
                        and float(line_worst[j]) <= HARMONIC_TOL_HZ
                        and abs(float(mean[j] - mean[i])) <= HARMONIC_AGREE_HZ):
                    return True
        return False

    def _silence(self, db: float) -> None:
        if self.ending or self.winding or not self.notices:
            self._quiet_s = 0.0
            if self.silent:
                self.silent = False
                self._said.discard("silent")
            return
        if db < SILENT_DB:
            self._quiet_s += HOP_S
        elif db > PLAYING_DB:
            self._quiet_s = 0.0
        if self.silent:
            if self._quiet_s == 0.0:
                self.silent = False
                self._said.discard("silent")
                self._played_s = 0.0
            return
        if (self._played_s >= PLAYED_S
                and self._quiet_s >= max(SILENT_BARS * self.bar_s, SILENT_MIN_S)):
            self.silent = True

    def _news(self) -> str | None:
        fault = self.fault
        if fault is None or fault in self._said:
            return None
        self._said.add(fault)
        return LINES[fault]
