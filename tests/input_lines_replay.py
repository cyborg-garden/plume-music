"""Replay a RECORDED take through the input guard and the tuning watch, and print what
the live page would have said at each bar.

Not a test: it reads a take's ``human.wav``, and ``*.wav`` is gitignored (see
``grid_guard_replay.py`` for why a test that silently does not run is not a test).
Run with::

    .venv/bin/python tests/input_lines_replay.py <take folder> [--mic]

``--mic`` reads the take as a room mic (the overload line then names the system's
input level, not an interface's gain knob).

It is OFFLINE.  It opens no audio device and writes no audio.  The take's own
``decisions.ndjson`` gives the bar times: everything before the first bar is read as
the count-in (as ``plume lead --tap-start`` does), and each bar's line is what the
guard and the watch stand at when that bar is logged.  The page itself, and the band,
are not run.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from plume import guitake                                       # noqa: E402
from plume.inputguard import InputGuard                         # noqa: E402
from plume.tuning import TuningWatch                            # noqa: E402

BLOCK = 2048


def replay(folder: str, mode: str = "direct"):
    """[(bar, seconds, line or None)] for each logged bar of the take in ``folder``."""
    x, sr = sf.read(os.path.join(folder, "human.wav"), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    with open(os.path.join(folder, "decisions.ndjson")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    bars = [(r["bar"], float(r["t_s"])) for r in rows if "bar" in r and "t_s" in r]
    if not bars:
        return []
    first = bars[0][1]
    guard, tuning = InputGuard(sr), TuningWatch(sr)
    out, i = [], 0
    for bar, t in bars:
        end = min(len(x), int(t * sr))
        while i < end:
            block = x[i:min(i + BLOCK, end)]
            counting = i / sr < first
            guard.counting = counting
            guard.feed(block)
            tuning.feed(block, hers=True, waiting=counting, buzz=guard.buzz)
            i += block.size
        row = {"bar": bar, "input_fault": guard.fault, "input_fixed": guard.overload_fixed,
               "tuning_cents": None if tuning.cents is None else round(tuning.cents)}
        take = SimpleNamespace(phase="playing", row=row, stop_asked=False,
                               route=SimpleNamespace(mode=mode))
        out.append((bar, t, guitake.TakeRunner._hint(take, 0.0)))
    return out


def main(argv):
    mode = "room" if "--mic" in argv else "direct"
    for folder in [a for a in argv if not a.startswith("--")]:
        print(folder)
        for bar, t, line in replay(folder, mode):
            print(f"  bar {bar:3d}  {t:6.1f} s  {line or '-'}")


if __name__ == "__main__":
    main(sys.argv[1:])
