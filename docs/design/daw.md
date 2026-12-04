# Plume and a DAW

Plume sends its band out as MIDI. A DAW plays those notes on its own instruments and
records them. This page fixes the parts both sides must agree on: track names,
channels, the MIDI port, the template files, and what `plume ableton` does.

It covers Ableton Live and Logic Pro. Live has record control through `plume ableton`.
Logic has a recipe, and no record control in v1. Its template is not built yet.

How to play this way is in [PLAYING.md](../PLAYING.md), under "Sending the band to
Ableton".

## Track names

A DAW track for one of Plume's parts has one of these names. Live and Logic use the
same eight.

| Part | Track name | Channel |
| --- | --- | --- |
| drums | `Plume Drums` | 10 |
| bass | `Plume Bass` | 1 |
| pad and keys | `Plume Keys` | 2 |
| lead | `Plume Lead` | 3 |
| arp | `Plume Arp` | 4 |
| shimmer | `Plume Shimmer` | 5 |
| sub | `Plume Sub` | 6 |
| any other part with notes | `Plume Other` | 7 |

Plume finds a track by its exact name. Case matters. A set can hold any other tracks
as well; Plume leaves them alone.

A name can change per part: `plume ableton check --track bass="My Bass"`. The flag
repeats. Each part needs a track of its own, so two parts with one name are refused.

A set does not need all eight. A part with no track is sent but not recorded.

## Channels

The channels are the ones Plume already sends on. They are fixed in
`src/plume/midiout.py` (`ROLE_CHANNELS`, `OTHER_CHANNEL`, `DRUM_CHANNEL`).
`plume ableton` reads them from there, so the two cannot drift apart.

Drums use General MIDI notes: kick 36, rim 37, snare 38, clap 39, closed hat 42, pedal
hat 44, open hat 46, crash 49.

## The MIDI port

`--midi-out virtual` makes a port named `plume` while a take runs. `plume ableton`
looks for an input with that name. `--port NAME` gives another name, written the way
the DAW lists it.

Windows cannot make a port by itself. A loopback port named `plume` plays the same
role there.

### Open: which port is the default

One test decides this, in Live, on a Mac:

1. Start a take with `--midi-out virtual`.
2. Set one track's MIDI From to `plume`. Save the set. End the take.
3. Close the set. Start a new take. Open the set again.
4. Does the track take MIDI from `plume` again without a click?

| Answer | Default |
| --- | --- |
| Yes | The virtual port, on Mac and Linux. The template is saved with its tracks set to `plume`. |
| No | A port that is always there: the IAC Driver on Mac, a loopback port on Windows. The docs carry one manual step, done once. `--port` names it. |

The template is built after this answer.

Either way `plume ableton start` sets each track's input itself, so the answer changes
only what a player sees when they open the template by hand.

### Name matching

AbletonOSC sets a track's input by exact name. `plume ableton` passes the name as
given and reads it back. When the name is not in the list, `check` shows the inputs
that contain it, so the right `--port` value is one copy away.

### The page

When Ableton Live is the DAW chosen on the page and the band goes out as MIDI, Start
makes Live record with the same `start` as `plume ableton start`, and the take's end
runs `stop`. `start` runs on a thread of its own once the take has started, since the
`plume` port exists only while the take runs and `start` waits for it. The take never
waits on Live: when Live does not answer or `start` refuses, the take plays on and the
take's screen shows `start`'s own words. When the take ends, or Plume quits, a `start`
still under way sends nothing more to Live, so it never acts on a later take, and `stop`
runs whenever record or play went out. A stop Live does not confirm is said on the take.
The Start click is the consent.

The page offers no named port in v1. `build_argv` in `src/plume/guitake.py` keeps its
rule: the port is always Plume's own, never a name from anywhere else.

## Templates

A template holds eight MIDI tracks, named as above, in the order of the table.

- Each track has a stock instrument that ships with every edition of the DAW.
- Each track has a starting level, so the band is balanced before anyone touches a
  fader.
- There is no audio track for the player. Some editions limit the number of tracks,
  and eight is a common limit (unverified).
- There are no clips, no samples from outside the DAW's own library, and no
  third-party plug-ins.
- Monitor is set to In on each track.

Templates go in `templates/`. A file is added only after it passes the inspection
below, so the folder is absent until the first one does.

| File | Saved in |
| --- | --- |
| `templates/Plume.als` | Not built. The Live version is written here when the file is saved. |
| `templates/Plume.logicx` | Not built. The Logic version is written here when the file is saved. |

A DAW opens files from older versions, not newer ones. Each template is saved in the
oldest version on hand, and this table names it.

### Inspect and scrub before commit

A template is saved on someone's machine, and the file can carry details of that
machine. The repository's sanitization gate reads text. It does not look inside these
files. So each template is opened and read by hand before every commit.

A `.als` file is gzip-compressed XML:

```bash
gunzip -c Plume.als > Plume.xml
grep -nE '/Users/|/home/|/Volumes/|[A-Za-z]:\\|FileRef|RelativePath|PluginDevice|AuPluginDevice|Vst' Plume.xml
```

The commit goes ahead only when all of these hold:

- No absolute path, user name or machine name appears anywhere in the XML.
- No file reference points outside the DAW's own library.
- No third-party plug-in is named.
- The only track names are the eight above.
- There are no clips, annotations or notes.
- The unpacked XML is not committed.

The element names in the `grep` are a starting list (unverified against a real file).
Read the whole XML the first time.

A `.logicx` file is a folder. It gets the same reading: every file in it, with
`plutil -p` for the property lists (unverified until a real file exists).

## AbletonOSC

`plume ableton` talks to Live through [AbletonOSC](https://github.com/ideoforms/AbletonOSC),
a remote script that Live loads. Plume links to it. Plume does not bundle or fork it.

Install it as its own README says, then choose it in Live's settings, under Link, Tempo
& MIDI, as a Control Surface.

AbletonOSC listens for messages on UDP port 11000 and sends every answer to UDP port
11001. As published, it listens on every network interface of the machine. Plume
sends only to `127.0.0.1` and listens only there.

### Messages

`plume ableton` uses these messages and no others. Each one is in the published
AbletonOSC source, read at commit `0ca6821`.

| Message | Used by | Defined in |
| --- | --- | --- |
| `/live/application/get/version` | check | `abletonosc/application.py` |
| `/live/song/get/track_names` | check, start | `abletonosc/song.py` |
| `/live/song/get/is_playing` | start, stop | `abletonosc/song.py` |
| `/live/song/get/song_length` | start | `abletonosc/song.py` |
| `/live/song/get/current_song_time` | start | `abletonosc/song.py` |
| `/live/song/set/current_song_time` | start | `abletonosc/song.py` |
| `/live/song/get/record_mode` | start | `abletonosc/song.py` |
| `/live/song/set/record_mode` | start, stop | `abletonosc/song.py` |
| `/live/song/get/metronome` | start | `abletonosc/song.py` |
| `/live/song/set/metronome` | start | `abletonosc/song.py` |
| `/live/song/get/loop` | start | `abletonosc/song.py` |
| `/live/song/get/punch_in` | start | `abletonosc/song.py` |
| `/live/song/get/punch_out` | start | `abletonosc/song.py` |
| `/live/song/continue_playing` | start | `abletonosc/song.py` |
| `/live/song/stop_playing` | start, stop | `abletonosc/song.py` |
| `/live/track/get/has_midi_input` | check | `abletonosc/track.py` |
| `/live/track/get/available_input_routing_types` | check, start | `abletonosc/track.py` |
| `/live/track/get/input_routing_type` | check, start | `abletonosc/track.py` |
| `/live/track/set/input_routing_type` | start | `abletonosc/track.py` |
| `/live/track/get/input_routing_channel` | check, start | `abletonosc/track.py` |
| `/live/track/set/input_routing_channel` | start | `abletonosc/track.py` |
| `/live/track/set/current_monitoring_state` | start | `abletonosc/track.py` |
| `/live/track/get/arm` | start | `abletonosc/track.py` |
| `/live/track/set/arm` | start | `abletonosc/track.py` |
| `/live/track/get/arrangement_clips/start_time` | start | `abletonosc/track.py` |
| `/live/track/get/arrangement_clips/length` | start | `abletonosc/track.py` |

A "set" message has no answer. For each value a recording depends on, Plume reads it
back with the matching "get" before it relies on it: the port, the channel, the arm
state, the playhead, playing and record. Monitor and the metronome are set and not
read back.

An answer carries the address of its question. A track answer also carries the track's
number first. Plume matches both, so a late answer to an old question is never taken
for a new one.

### The reply port

AbletonOSC sends answers to port 11001 whatever port the question came from. Only one
program can hold that port.

- One client holds it for a whole command. `check`, `start` and `stop` share that one
  client.
- When the port is taken, `check` and `start` stop with a plain message that names
  the port. They do not retry.
- `stop` still sends its two messages when the port is taken. It says that it could
  not hear the answer.

## `plume ableton`

```
plume ableton check
plume ableton start
plume ableton stop
```

Flags: `--track PART=NAME` (repeats), `--port NAME`, `--wait SECONDS`, `--osc-port N`,
`--reply-port N`, `--json`.

The command is in a build only when `src/plume/daw/ableton.py` is. This section and
[Tests](#tests) are the contract for that file. It uses the standard library only.
`cli.py` holds the parser lines.

### A take

1. Open Live and the set.
2. Start the take with `--midi-out`. The take waits for the count.
3. Run `plume ableton start`. Live starts recording.
4. Count in and play.
5. End the take. Run `plume ableton stop`.

Steps 2 and 3 can swap: `start` waits for the port.

### check

`check` only reads. It sends nothing that changes the set or moves the transport.

It reports:

- Whether AbletonOSC answers, and Live's version.
- Each of the eight tracks: its place in the set and its channel, or `missing`.
- A track with the right name that is not a MIDI track.
- A name the set holds twice. Plume uses the first.
- Whether the MIDI port is among Live's inputs, and near matches when it is not.
- The exact next step for each thing that is missing.

When nothing answers, it says so, lists the three steps that bring AbletonOSC up, and
names the tracks and the port it could not look for.

It exits 0 when AbletonOSC answers and the set has at least one of the tracks, with
none of them an audio track. Otherwise it exits 1.

### start

`start` does these in order. Any step that fails ends the command with a plain
message, exit 1, and nothing recording.

1. Read the track names. Find Plume's tracks.
2. Stop if Live is already playing.
3. Wait for the MIDI port to appear among a track's inputs. The wait is 30 seconds
   unless `--wait` says otherwise. There is no fixed sleep.
4. Read the arrangement loop, punch in and punch out. Stop if any of them is on, or
   if Live does not say. Plume does not turn them off.
5. Find the end of the last clip in the whole arrangement, on every track.
6. Put the playhead four beats after that end, or at the top of an empty set. The
   target stays inside the song's length, on the assumption that Live does not take
   a position past it (unverified).
7. Read the playhead back.
8. Point each track at the port and its channel, set Monitor to In, and arm it. Read
   the port, the channel and the arm state back.
9. Disarm each track that did not take all three, and read that back. A track that
   still reads armed ends the command.
10. Read the metronome, turn it off, turn record on, and start the transport. When
    the metronome was on, `start` says it stays off after the take.
11. Read back that Live is playing and recording. If not, stop it again.

**The rule that does not bend.** Live records only when the playhead reads back after
every clip in the set, within one beat of where Plume put it, and the arrangement
loop, punch in and punch out all read back off. A loop sends the playhead back to the
loop start, and punch moves where recording starts and stops, so either could record
over an earlier clip. A missing answer about any clip, the song length, the loop,
punch or the playhead means no recording. An earlier take is never
recorded over.

`start` moves Live's transport, so it needs the same consent as a live take: a person
at the terminal, or `PLUME_ALLOW_AUDIO=1`.

A track that does not take the port and its channel, or does not arm, is disarmed
and named, and the rest record. Only Plume's tracks on Plume's port and their own
channels are armed by Plume. When no track is ready, nothing records.

Plume leaves other tracks as they are. A track the player armed records too, after
the last clip like the rest, and `start` names it.

### stop

`stop` stops the transport and turns record off. It then asks whether Live is still
playing and says what it heard. It needs no consent.

### Tempo

`plume ableton` does not set Live's tempo in v1. The notes are recorded where they are
played, whatever tempo Live shows. To line the grid up afterwards, set Live's tempo to
the take's tempo; `band.mid` in the take's folder carries it.

## Tests

The tests run against a fake Live in `tests/ableton_fake.py`, beside the
tests. No test reaches a real one.

- Plume's code sends from one function and binds in one function. The tests replace
  both with a guard.
- The guard lets a message out only to a port that is proven to be the fake: the
  fake's socket is open in the test process and bound there, the port cannot be bound
  a second time, it is not 11000 or 11001, and it answers a challenge with a secret
  only that process holds.
- The proof runs before the first message. Without it the send raises and nothing
  leaves.
- The fake holds its reply port for as long as it lives, and lends it to one client
  at a time.
- The fake speaks OSC with its own code, so an encoding mistake cannot cancel itself
  out.

"Tested" in the docs for `plume ableton` waits for one real take through the command
on AbletonOSC as published. That take answers what the fake cannot:

- Whether Live takes a playhead position past the song's length.
- How Live answers the arrangement-clip questions for a group track. `start` asks
  every track in the set, and stops without recording when one does not answer.
- Whether a track that is told to disarm reads back disarmed.
- Whether Monitor and the metronome end up as set.
- Whether the loop, punch in and punch out questions answer with Live's transport
  bar, so a loop that is on is seen.

## Logic

Logic uses the same eight track names, the same channels and the same port rule. Its
recipe is [docs/daw/logic.md](../daw/logic.md). Record is pressed by hand. The Logic
template is not built yet.
