"""Notice when her instrument is out of tune with standard pitch, and only say so.

The band plays at standard pitch (A = 440 Hz) and never moves to meet her: a band
that retunes to the player would be wrong for everyone else who plays along, and
for her own next take.  So when her instrument sits steadily sharp or flat, the one
thing done is a line on the live page that tells her which way to turn the pegs.

How it reads her tuning.  The same way the chroma reader finds pitches
(``listen/features.py``): the spectrum's peaks, each placed between bins by a
parabola.  Here the window is longer (about 170 ms, so a bin is about 6 Hz) and the
parabola fits the log magnitude, which puts a steady partial within a cent or two.
Each peak's distance from the nearest equal-tempered note at A440, in cents, is a
reading of her tuning: every note she plays shares the same offset when the
instrument is in tune with itself.  The loudest few peaks of a look are averaged
round the circle (+49 and -49 cents are two cents apart), weighted by their level.
Upper partials that sit off the tempered grid (the fifth harmonic is 14 cents flat,
the seventh 31) are rarely among the loudest few, and a look whose peaks disagree
with each other is dropped.

Mains hum is not her.  Its lines sit on 50 or 60 Hz and their multiples, which land
between the tempered notes (50 Hz is +49 cents off G1), so a peak within MAINS_TOL_HZ
of a line of either grid is never read.  A look also needs a note she played: a
rise of RISE_DB in the last LOOK_S within NOTE_S, which a steady hum never makes.
While the input guard says the input buzzes nothing is read, and what was pooled
before it is dropped, so a reading of the buzz cannot be said once it stops.

When it is said.  Only from what is hers: never on a MIDI take, and on a mic only
while the band is silent or she has said it is only in her headphones.  The looks
of the last WINDOW_S of her playing are pooled; once there are at least MIN_LOOKS of
them over MIN_SPAN_S, and most of them (STEADY_SHARE) sit within STEADY_CENTS of
their mean, a mean OFF_CENTS or more from standard pitch is said.  It is said once
per take.  It goes when she is back within BACK_CENTS, and on its own after SHOW_S
on the page (time before the first bar, when the page shows the count, is not
counted): she may choose to play on as she is, and a line that never leaves would
nag.  It is only ever said: nothing here reaches the band.
"""
from __future__ import annotations

import collections
import math

import numpy as np

#: One look at her tuning every LOOK_S, over a window of WINDOW_LOOK_S.
LOOK_S = 0.05
WINDOW_LOOK_S = 0.17
#: Where her notes' strongest partials are; a mains hum line (50/60 Hz) is below.
FMIN_HZ = 70.0
FMAX_HZ = 1500.0
#: The loudest this many peaks of a look are read, if within PEAK_RANGE_DB of the top.
PEAKS = 4
PEAK_RANGE_DB = 20.0
#: A look counts only when she is playing (the input guard's line) ...
PLAYING_DB = -45.0
#: ... and its peaks agree: the length of their mean direction round the circle.
AGREE = 0.8
#: A peak this close to a line of a 50 or 60 Hz grid is hum, not hers.
MAINS_BASES_HZ = (50.0, 60.0)
MAINS_TOL_HZ = 2.0
#: Hum's lines are read as hum up to here; above it they are faint and her partials
#: are packed too close to the grids to give any up.
MAINS_TOP_HZ = 600.0
#: A look counts within NOTE_S of a rise of RISE_DB (the newest LOOK_S against the
#: quietest of the RISE_LOOKS before it): she struck a note.
RISE_DB = 4.0
RISE_LOOKS = 4
NOTE_S = 2.0
#: Past this far a reading may have wrapped (60 sharp reads as 40 flat), so no way
#: to turn is said.
FAR_CENTS = 38.0
#: Pooling: looks from the last WINDOW_S of her playing.
WINDOW_S = 12.0
MIN_LOOKS = 80
MIN_SPAN_S = 6.0
#: Steady: this share of the looks within STEADY_CENTS of the pooled mean.
STEADY_SHARE = 0.6
STEADY_CENTS = 20.0
#: Said at this far from standard pitch; gone again once back within BACK_CENTS.
OFF_CENTS = 18.0
BACK_CENTS = 8.0
#: The longest the line stays up, in seconds of input after the first bar.
SHOW_S = 30.0


def tuning_line(cents: float) -> str:
    """The page's words for an instrument ``cents`` away from standard pitch."""
    off = abs(cents)
    way = "sharp" if cents > 0 else "flat"
    turn = "down" if cents > 0 else "up"
    if off >= FAR_CENTS:
        return "You're far out of tune. Check your tuning against A 440."
    # Three sizes, not a cent count: she turns a peg by ear, and "a third" against "a
    # quarter" would change nothing she does.
    size = "a third" if off >= 24.0 else "a fifth"
    return f"You're about {size} of a semitone {way}. Tune {turn} a little."


class TuningWatch:
    """Fed her input on the analysis thread.  ``cents`` is what the page should say,
    or None: her offset from standard pitch while the line stands."""

    def __init__(self, sr: int):
        self.sr = int(sr)
        self.hop = max(1, int(round(LOOK_S * sr)))
        self.n = 1 << int(math.ceil(math.log2(WINDOW_LOOK_S * sr)))
        self._win = np.hanning(self.n)
        freqs = np.fft.rfftfreq(self.n, 1.0 / self.sr)
        self._lo = int(np.searchsorted(freqs, FMIN_HZ))
        self._hi = int(np.searchsorted(freqs, min(FMAX_HZ, 0.45 * sr)))
        self._bin_hz = self.sr / self.n
        self._buf = np.zeros(self.n, dtype=np.float64)
        self._fill = 0
        self._since = 0
        self._t = 0.0                    # seconds of input seen
        #: (time, cents) of each look that counted.
        self._looks: collections.deque = collections.deque()
        self.cents: float | None = None
        #: The pooled reading, once there is one: for the log.
        self.measured: float | None = None
        self._shown = 0.0                # seconds it has stood since the first bar
        self._levels: collections.deque = collections.deque(maxlen=RISE_LOOKS)
        self._rise_t = -math.inf         # when she last struck a note
        self._done = False               # said and gone: never again this take

    def feed(self, x, hers: bool = True, waiting: bool = False, buzz: bool = False) -> None:
        """More of her input.  ``hers``: nothing but her is in it right now.
        ``waiting``: no bar yet, so the page is not showing the line.  ``buzz``: the
        input guard hears a buzz."""
        if self._done:
            return
        if buzz:
            self._looks.clear()
            self._rise_t = -math.inf
            hers = False
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        i = 0
        while i < x.size:
            take = min(x.size - i, self.hop - self._since)
            chunk = x[i:i + take]
            self._buf = np.roll(self._buf, -take)
            self._buf[-take:] = chunk
            self._fill = min(self.n, self._fill + take)
            self._since += take
            self._t += take / self.sr
            if self.cents is not None and not waiting:
                self._shown += take / self.sr
            i += take
            if self._since >= self.hop:
                self._since = 0
                if hers and self._fill >= self.n:
                    self._look()
                self._decide()

    def _look(self) -> None:
        w = self._buf
        tail = w[-self.hop:]
        now_db = 10.0 * math.log10(float(np.dot(tail, tail)) / tail.size + 1e-12)
        if self._levels and now_db - min(self._levels) >= RISE_DB:
            self._rise_t = self._t
        self._levels.append(now_db)
        if self._t - self._rise_t > NOTE_S:
            return
        if 10.0 * math.log10(float(np.dot(w, w)) / w.size + 1e-12) < PLAYING_DB:
            return
        mag = np.abs(np.fft.rfft(w * self._win))[self._lo - 1:self._hi + 1]
        db = 20.0 * np.log10(mag + 1e-12)
        mid = db[1:-1]
        peak = (mid > db[:-2]) & (mid >= db[2:])
        idx = np.nonzero(peak)[0]
        a, b, c = db[idx], db[idx + 1], db[idx + 2]
        den = a - 2.0 * b + c
        delta = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / np.where(den != 0, den, 1.0), 0.0)
        freq = (self._lo + idx + np.clip(delta, -0.5, 0.5)) * self._bin_hz
        hers = np.ones(freq.size, dtype=bool)
        for base in MAINS_BASES_HZ:
            hers &= np.abs(freq - base * np.round(freq / base)) > MAINS_TOL_HZ
        hers |= freq > MAINS_TOP_HZ
        idx, b, freq = idx[hers], b[hers], freq[hers]
        if idx.size == 0:
            return
        keep = b >= float(b.max()) - PEAK_RANGE_DB
        order = np.argsort(b[keep])[::-1][:PEAKS]
        b, freq = b[keep][order], freq[keep][order]
        midi = 69.0 + 12.0 * np.log2(freq / 440.0)
        turn = np.exp(2j * np.pi * (midi - np.round(midi)))
        weight = 10.0 ** (b / 20.0)
        mean = complex(np.sum(weight * turn) / np.sum(weight))
        if abs(mean) < AGREE:
            return
        self._looks.append((self._t, 100.0 * math.atan2(mean.imag, mean.real) / (2 * math.pi)))

    def _decide(self) -> None:
        while self._looks and self._t - self._looks[0][0] > WINDOW_S:
            self._looks.popleft()
        if self.cents is not None and self._shown >= SHOW_S:
            self.cents, self._done = None, True
            return
        if (len(self._looks) < MIN_LOOKS
                or self._looks[-1][0] - self._looks[0][0] < MIN_SPAN_S):
            return
        cents = np.fromiter((c for _t, c in self._looks), dtype=np.float64)
        mean_turn = np.mean(np.exp(2j * np.pi * cents / 100.0))
        mean = 100.0 * math.atan2(mean_turn.imag, mean_turn.real) / (2 * math.pi)
        apart = np.abs((cents - mean + 50.0) % 100.0 - 50.0)
        self.measured = mean
        if float(np.mean(apart <= STEADY_CENTS)) < STEADY_SHARE:
            return
        if self.cents is not None:
            # The words stay as said: a line whose size wobbled between looks would
            # read as two different problems.
            if abs(mean) <= BACK_CENTS:
                self.cents, self._done = None, True
        elif not self._done and abs(mean) >= OFF_CENTS:
            self.cents = mean
