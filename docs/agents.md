# Driving plume from a coding agent

A coding agent is too slow to play notes, but fast enough to steer. Plume plays bar
by bar on its own. The agent finds the running take, sends a few words with
`plume cue`, and reads what the band did in the take's decision log.

Everything here runs from a shell on the machine that runs the take. Nothing on this
page needs a network.

## For the agent: paste this in

Copy this block into the agent's instructions or the start of a chat.

```text
You can steer a plume take that a person has started. Rules:

- Never start a take, and never set PLUME_ALLOW_AUDIO, unless the person asks you
  to in this conversation. A take makes real sound in the room.
- Find the take: `plume sessions --json`. Each session has "socket" and
  "record_dir". No sessions means nothing is playing. Say so and stop.
- Steer: `plume cue "busier" --json`. Main words: busier, sparser, faster,
  slower, half time, double time, ritard, next section, previous section,
  go to the chorus, louder, quieter, darker, brighter, warmer, wet, dry,
  take it out. Common synonyms work too, and "too X" does the opposite of X.
  The "parsed" field of the --json reply says how plume read your words.
  A cue lands at the next phrase unless you add --at.
- Say who you are: add `--source agent --from <a short name>` to every cue. The
  take's story then says "<name> asked for busier".
- The reply means the take queued the cue, not that the music changed. To see what
  happened, read <record_dir>/decisions.ndjson: a row with form.applied_cue
  set is where a cue landed, form.dropped_cue is one that ran out of time.
- Watch: `plume watch <record_dir> --every 8 --changes-only` prints a JSON line
  as the take goes. Trust section, stage, key and chord. Trust a you_* field
  only when you_trusted names it.
- Stop: `plume stop`. Only when the person asks.
- To check your own work, run the tests. They use a fake audio device.
```

## Cue words

`plume cue "..."` sends a few words to the running take. They are read by a fixed
set of rules, not a language model. The table lists the main words. Common
synonyms work too, such as `speed up`, `halftime`, `more reverb`, `kill the reverb`,
`shinier`, `give me room`, `more`, `less`, `chill` and `bring it home`. The full lists
are in `src/plume/mind.py`.

| Words | What the band does |
|---|---|
| `busier`, `sparser`, `fill it up`, `denser`, `strip it back`, `thin it out`, `simplify` | More or fewer notes |
| `faster`, `slower` | A small tempo step |
| `half time`, `double time` | Half or twice the feel |
| `ritard` | Slows a little more each bar |
| `next section`, `previous section`, `go to the chorus` (or another section name) | Moves through the song. A name plume can't place is logged and ignored |
| `louder`, `bigger`, `lift it` / `quieter`, `calmer`, `bring it down` | Jumps to a hotter or calmer section, when the song has one |
| `darker`, `brighter`, `warmer`, `wet`, `dry` | Tilts the top end or the reverb, over about a second |
| `take it out`, `wrap it up`, `last chorus`, `stop` | Ends the tune |

`too X` asks for the opposite of X: `too busy` thins the band out, `too dark` makes
it brighter, `too fast` slows it down.

A style name such as `jazz` is understood but changes nothing: the style is set when
the take starts. Words plume can't read at all are logged as not understood, and
nothing changes.

To check how a phrase was read, look at `parsed` in the reply of
`plume cue "..." --json`. Its `kind` is `unknown` when plume did not understand the
words. To check a phrase with no take running, run
`python -c "from plume.mind import parse_cue; print(parse_cue('too busy'))"`, which
prints `{'kind': 'texture', 'value': 'sparser', 'text': 'too busy'}`.

Loop cues, such as `make a loop of this` and `list loops`, go to the looper and are
answered at once. See "Making a loop" in [PLAYING.md](PLAYING.md). With Hear me on,
`sound dreamy` and the other `sound` words change the player's own sound.

When a cue lands:

- `--at next-phrase` is the default.
- `--at now`, `--at next-bar` and `--at next-section` change that.
- A cue that has not landed within 16 bars is dropped. `--ttl-bars N` changes the
  number.

`--json` prints exactly one JSON document, with how plume read the words under
`parsed`.

## Naming the sender

```bash
plume cue "busier" --source agent --from helper
```

`--source` says which door the cue came through: `cli` (the default), `agent`,
`gui` or `voice`. `--from NAME` is the name the take's story shows, so the line
reads "helper asked for busier." in place of "Another terminal asked for busier.".
With `--source agent` and no name, the story says "An agent".

The name is a claim. Any program on the machine can send any name, so it is
useful for following a take and proves nothing about who sent a cue. plume keeps
it to 24 printable characters, and turns down a name that reads as one of its own
words for a sender, such as "You" or "plume", in any case, spacing, punctuation or
common look-alike letters from other scripts. A cue with a turned-down name still goes in, with no name.

A take from an older plume still takes a cue sent with `--from` or
`--source agent`. It shows no name, and calls the sender "Someone" when the door
is `agent`. An older `plume cue` with no `--from` still cues a take from this one.

`plume lead --from-bar` is a different flag and has nothing to do with senders.

## Finding the running take

`plume sessions --json` lists every take running on this machine. A take started
from the page's Start is listed the same way as one started from a terminal. In this
example the paths are shortened.

```json
{
  "count": 1,
  "registry": "<tmpdir>/plume-sessions",
  "sessions": [
    {
      "kind": "lead",
      "max_minutes": 60.0,
      "pid": 31958,
      "record_dir": "takes",
      "remaining_s": 3598.0,
      "role": "lead",
      "session": null,
      "socket": "<tmpdir>/plume-live.sock",
      "started_at": 1795876932.886,
      "stop_command": "plume stop --pid 31958",
      "style": "lofi",
      "uptime": "2s",
      "uptime_s": 2.0
    }
  ]
}
```

- `socket` is where cues go. `plume cue` uses the default socket on its own. With
  more than one take running, pass `--socket` with the one you mean.
- `record_dir` is the take's folder, or `null` for a take that is not recording. A
  take started from the page always records, to a new folder under `~/Music/Plume`.
- No sessions is not an error. Both `plume sessions` and `plume stop` exit 0 and say
  that nothing is running.

`plume cue` with nothing listening fails cleanly and changes nothing:

```text
error: no running plume session at <tmpdir>/plume-live.sock — start one with
'plume lead' or 'plume jam --role lead' (or point PLUME_SOCKET at the session's socket)
```

## The decision log

A recording take writes these files as it plays, one flushed line at a time, so an
agent can read them while the take runs:

| File | What is in it |
|---|---|
| `session.json` | What is playing. Written before the first bar |
| `decisions.ndjson` | One line per bar: section, key, chord, tempo, and what happened to cues |
| `cues.ndjson` | One line per cue the take received: `text`, `source`, `at`, `ttl_bars`, `bar`, `t_s` |
| `ending.json` | Why the take stopped. Written last |

In each `decisions.ndjson` line, the `form` object says what happened to cues at that
bar:

- `form.applied_cue`: the words of a cue that landed on this bar.
- `form.dropped_cue`: the words of a cue that ran out of bars.
- `form.reason`: one plain line on what the form did and why.
- `cue_effects`: what a cue changed in the sound, such as a density change.

A cue that is not understood still lands, as a logged no-op. Its `form.reason` says
`not understood — no change`.

This snippet lists where each cue landed:

```python
import json, sys

for line in open(f"{sys.argv[1]}/decisions.ndjson", encoding="utf-8"):
    row = json.loads(line)
    form = row.get("form") or {}
    if form.get("applied_cue"):
        print(row["bar"], "applied", form["applied_cue"], "|", form["reason"])
    if form.get("dropped_cue"):
        print(row["bar"], "dropped", form["dropped_cue"])
```

`plume.story` reads the same two files into one list of plain events, the list the
page shows. `story.story(rows, cues, ending, live=False)` takes the decision rows,
the cue rows and `ending.json`, and returns events in order, each with a short
`sentence`.

## An example

A take started by a person is already playing. The replies below are real output,
captured from a cue socket with no band behind it, so no audio device was opened.

```text
$ plume sessions
pid      kind   role       style        up       ends in   session
---      ----   ----       -----        --       -------   -------
31958    lead   lead       lofi         2s       59m       -

stop it:   plume stop --pid 31958

$ plume cue "busier"
cued 'busier' (texture) for next-phrase at bar 12 — 1 queued

$ plume cue "play it like a whale"
cued 'play it like a whale' (unknown) for next-phrase at bar 12 — 2 queued

$ plume cue "go to the chorus" --at next-section
cued 'go to the chorus' (section) for next-section at bar 12 — 3 queued
```

`queued` means the take holds the cue. The decision log says what happened next.
`plume simlead` runs a take offline with no sound, and this command sends the same
three cues at 8, 12 and 16 seconds:

```bash
plume simlead --prompt "lofi in F major at 90 bpm" --bars 24 \
  --cue "8:busier" --cue "12:play it like a whale" \
  --cue "16:go to the chorus@next-section" \
  --out takes/sim/solo.wav
```

It writes the decision rows next to the wav, as `takes/sim/solo.ndjson`. The rows
with a cue say:

```text
bar 4   applied busier                 cue 'busier' (texture:busier): understood
bar 8   applied play it like a whale   cue 'play it like a whale': not understood — no change
bar 16  applied go to the chorus       overridden by cue 'go to the chorus' (section:chorus)
```

Given those rows and the three cue rows, `plume.story` tells the same take as:

```text
The band started, at 90 bpm.
Another terminal asked for busier.
Busier, from bar 4.
Another terminal sent a cue I did not understand.
Another terminal asked for go to the chorus.
Go to the chorus, from bar 16.
No ending record. plume was killed or the machine stopped. The recording holds what reached the disk. 1:01 in all.
```

A simulated take writes no `ending.json`, so the last line says there is none.

`busier` waited for the next phrase. `go to the chorus` waited for the next section.

## Starting a take

Only when the person asks. Without a terminal attached, plume refuses to make sound
unless `PLUME_ALLOW_AUDIO=1` is set, so an agent can't start one by accident.

```bash
PLUME_ALLOW_AUDIO=1 plume lead --tap-start "lofi in F major" --record takes/ &
```

This line and the paste block use POSIX shell syntax. In PowerShell, set the
variable first with `$env:PLUME_ALLOW_AUDIO = "1"`, then run the command.

A live take plays out loud in whatever room the machine is in. To check its own work,
an agent runs the tests, which use the fake audio device in `tests/conftest.py`.

## Not yet available

- An `events` request on the cue socket, for the story of a take that is not
  recording: planned, not built.
- `plume watch` printing story events, and a bare `plume watch` that finds the
  running take on its own: planned, not built. Today `plume watch` needs the
  take's folder.

## Reference

The help text of the commands an agent uses, as `plume <verb> --help` prints it
at 88 columns. `cue` and `watch` are shown whole. `sessions`, `stop` and `simlead`
are cut to the parts an agent needs. Regenerate it with
`COLUMNS=88 plume <verb> --help`.

### plume cue

```text
usage: plume cue [-h] [--session SESSION] [--json] [--at AT] [--ttl-bars N]
                 [--socket PATH] [--source {cli,gui,voice,agent}] [--from NAME]
                 text

positional arguments:
  text                  the cue, e.g. "darker", "go to the chorus"

options:
  -h, --help            show this help message and exit
  --session SESSION     path to the session file (*.plume.json)
  --json                machine output: exactly one JSON document on stdout
  --at AT               boundary to apply it at: now | next-bar | next-phrase
                        (default) | next-section
  --ttl-bars N          drop the cue if it has not applied within N bars (default: 16)
  --socket PATH         cue socket path (default: $PLUME_SOCKET or <tmpdir>/plume-
                        live.sock)
  --source {cli,gui,voice,agent}
                        which door the cue comes through, for the take's cues.ndjson
                        (default: cli; a coding agent uses agent)
  --from NAME           the name to show as the sender, e.g. --from helper. A claim,
                        not proof: any program can send any name

Send one cue to a running 'plume lead' / 'plume jam --role lead' session over
a local socket ($PLUME_SOCKET, else <tmpdir>/plume-live.sock; --socket
overrides). On Windows, which has no unix sockets, that path is a private file
naming a loopback port and a secret instead; nothing else changes. The session queues it and applies it at --at; it lands in the
decision log with its effect.

  plume cue "darker"
  plume cue "go to the chorus" --at next-section
  plume cue "take it out" --at now

Cue kinds are rule-parsed: energy / section / texture / tempo / end / style,
plus "unknown" for text we did not understand (applied as an explicit no-op
and logged as such — guessing would change the music for no traceable
reason). --json reports the parse alongside the session's reply.

A cue asking for a loop goes to the looper instead, which answers at once, and
refuses by name what it cannot follow. See docs/PLAYING.md, "Making a loop":

  plume cue "make a loop of this"
  plume cue "make a 4 bar loop called bass"
  plume cue "that's the loop"
  plume cue "mute the bass loop"
  plume cue "stop the loop"
  plume cue "swap the bass loop for the keys loop"
  plume cue "drop the bass loop"
  plume cue "list loops"

With nothing listening this errors cleanly and changes nothing.
```

### plume sessions

```text
usage: plume sessions [-h] [--session SESSION] [--json]

options:
  -h, --help         show this help message and exit
  --session SESSION  path to the session file (*.plume.json)
  --json             machine output: exactly one JSON document on stdout

Location: $PLUME_SESSION_DIR, else <tmpdir>/plume-sessions/<pid>.json

--json emits {"sessions": [...], "count": N, "registry": PATH} with every field
above plus uptime/uptime_s/remaining_s/stop_command.
Nothing running is not an error: both verbs exit 0 and say so.
```

### plume watch

```text
usage: plume watch [-h] [--session SESSION] [--json] [--every N] [--changes-only]
                   record_dir

positional arguments:
  record_dir         the session's --record directory

options:
  -h, --help         show this help message and exit
  --session SESSION  path to the session file (*.plume.json)
  --json             machine output: exactly one JSON document on stdout
  --every N          one line per N bars (default: 4)
  --changes-only     only lines where something changed
```

What a `watch` line holds, and which fields to trust, is in "With a coding agent as
the brains" in [PLAYING.md](PLAYING.md).

### plume stop

```text
usage: plume stop [-h] [--session SESSION] [--json] [--pid N] [--all]
                  [--timeout SECONDS] [--force]

options:
  -h, --help         show this help message and exit
  --session SESSION  path to the session file (*.plume.json)
  --json             machine output: exactly one JSON document on stdout
  --pid N            stop just this session ('plume sessions' lists pids)
  --all              stop every running live session

  plume stop                 the one running session (errors if several)
  plume stop --pid 4212      that one
  plume stop --all           all of them
```

`plume stop` asks the take to finish its bar and write its records, the same as
Ctrl-C. `plume stop --help` has the full ladder, `--timeout` and `--force`.

### plume simlead

```text
usage: plume simlead [-h] [--session SESSION] [--json] [--prompt PROMPT] [--out OUT]
                     [--decisions d.ndjson] [--human-offset S] [--seed SEED]
                     [--style STYLE] [--bars N] [--mix-human-db DB] [--role R]
                     [--roles K=V] [--mind K=V] [--cue "T:TEXT"] [--full-trace]
                     [HUMAN.wav]

  --cue "T:TEXT"        queue a cue at T seconds (repeatable), e.g. "8.0:darker" or
                        "16:go to the chorus@next-section"
```
