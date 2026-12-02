"""Ableton Live as plume's band: ``plume ableton check | start | stop``.

Plume sends the band out as MIDI, one channel per part (plume.midiout).  This module
talks to Live through AbletonOSC, a remote script Live loads, so that Live records
those notes into the arrangement:

- ``check`` asks whether AbletonOSC answers and which of plume's tracks the set has.
  It only reads.
- ``start`` waits for plume's MIDI port to show up in Live, checks that the
  arrangement loop and punch in and out are off, puts the playhead after
  everything already in the arrangement, reads the playhead back, points each of
  plume's tracks at the port and its channel, arms them and starts recording.
- ``stop`` stops the transport and turns recording off.

The rule ``start`` never bends: it records only when the playhead reads back at a
point after every clip in the set, with the arrangement loop and punch in and out
off.  If any answer is missing, or the playhead is not where it must be, nothing is
recorded, so an earlier take is never recorded over.

AbletonOSC listens on UDP port 11000 and sends every answer to UDP port 11001 on the
machine that asked.  Only one program can hold 11001, so one :class:`Client` is the
single owner for a whole command, and a busy port is a plain message, not a retry.
Everything here goes to this machine only (127.0.0.1).

Standard library only: the OSC encoding below is the small part of OSC 1.0 that
AbletonOSC speaks.  The design is docs/design/daw.md.
"""
from __future__ import annotations

import math
import socket
import struct
import sys
import time

from ..midiout import DRUM_CHANNEL, OTHER_CHANNEL, ROLE_CHANNELS, VIRTUAL_NAME

#: Where AbletonOSC lives.  Plume links to it and does not bundle it.
UPSTREAM_URL = "https://github.com/ideoforms/AbletonOSC"

#: This machine only.  There is no option to send anywhere else.
HOST = "127.0.0.1"
#: The UDP port AbletonOSC listens on.
OSC_PORT = 11000
#: The UDP port AbletonOSC answers on.  It is fixed on AbletonOSC's side.
REPLY_PORT = 11001

#: Plume's parts, in the order a set shows them.
ROLES = ("drums", "bass", "keys", "lead", "arp", "shimmer", "sub", "other")
#: The track each part records into, found by name.  ``--track`` changes one.
DEFAULT_TRACKS = {role: f"Plume {role.capitalize()}" for role in ROLES}

#: How long one question waits for its answer, in seconds.
ASK_TIMEOUT_S = 2.0
#: How long ``start`` waits for the MIDI port to appear in Live, in seconds.
PORT_WAIT_S = 30.0
#: How often ``start`` looks for the port while it waits.
PORT_POLL_S = 0.5
#: How long Live gets to move the playhead before it is read back.
SETTLE_S = 0.3
#: How far the playhead may read from where it was put, in beats.
PLAYHEAD_SLACK_BEATS = 1.0
#: The gap left after the last clip, in beats.
GAP_BEATS = 4

#: Live's number for "monitor In": the track plays what arrives on its input.
MONITOR_IN = 0

ERROR_ADDRESS = "/live/error"


class AbletonError(Exception):
    """A plain message for the person at the terminal."""


class ReplyPortBusy(AbletonError):
    """Another program holds the port AbletonOSC answers on."""


def channels() -> dict[str, int]:
    """Each part's MIDI channel as a DAW shows it (1 to 16), from plume.midiout."""
    out = {role: ROLE_CHANNELS[role] + 1 for role in ROLES if role in ROLE_CHANNELS}
    out["other"] = OTHER_CHANNEL + 1
    out["drums"] = DRUM_CHANNEL + 1
    return out


def channel_label(channel: int) -> str:
    """A channel the way Live names it in a track's input chooser."""
    return f"Ch. {channel}"


def parse_tracks(pairs) -> dict[str, str]:
    """``["bass=My Bass", ...]`` laid over :data:`DEFAULT_TRACKS`."""
    tracks = dict(DEFAULT_TRACKS)
    for pair in pairs or ():
        role, sep, name = str(pair).partition("=")
        role, name = role.strip().lower(), name.strip()
        if not sep or role not in tracks or not name:
            raise AbletonError(f"--track takes PART=NAME, where PART is one of "
                               f"{', '.join(ROLES)}; got '{pair}'")
        tracks[role] = name
    # One Live track takes one input channel.  Two parts on one track would route it
    # twice: the last channel wins, the other part fails its read-back and the shared
    # track is disarmed.
    seen: dict[str, str] = {}
    for role in ROLES:
        other = seen.setdefault(tracks[role], role)
        if other != role:
            raise AbletonError(f"--track gives '{tracks[role]}' to both {other} and "
                               f"{role}. Each part needs a track of its own; rename "
                               "one of them with --track PART=NAME.")
    return tracks


# ------------------------------------------------------------------ OSC, the small part

def _pad(raw: bytes) -> bytes:
    """An OSC string: the bytes, a null, then nulls up to a multiple of four."""
    return raw + b"\x00" * (4 - len(raw) % 4)


def encode(address: str, *args) -> bytes:
    """One OSC message.  Arguments are ints, floats, strings or bools."""
    tags, body = ",", b""
    for arg in args:
        if isinstance(arg, bool):
            tags += "T" if arg else "F"
        elif isinstance(arg, int):
            tags += "i"
            body += struct.pack(">i", arg)
        elif isinstance(arg, float):
            tags += "f"
            body += struct.pack(">f", arg)
        elif isinstance(arg, str):
            tags += "s"
            body += _pad(arg.encode("utf-8"))
        else:
            raise TypeError(f"cannot send {type(arg).__name__} over OSC")
    return _pad(address.encode("utf-8")) + _pad(tags.encode("ascii")) + body


def _string(data: bytes, at: int) -> tuple[str, int]:
    end = data.index(b"\x00", at)
    return data[at:end].decode("utf-8"), end + 4 - (end - at) % 4


_FIXED = {"i": ">i", "f": ">f", "h": ">q", "d": ">d", "t": ">Q"}
_BARE = {"T": True, "F": False, "N": None, "I": math.inf}


def decode(data: bytes) -> tuple[str, list] | None:
    """An OSC message as ``(address, arguments)``, or None for anything else."""
    try:
        address, at = _string(data, 0)
        if not address.startswith("/"):
            return None
        if at >= len(data):
            return address, []
        tags, at = _string(data, at)
        if not tags.startswith(","):
            return None
        args: list = []
        for tag in tags[1:]:
            if tag in _FIXED:
                size = struct.calcsize(_FIXED[tag])
                args.append(struct.unpack(_FIXED[tag], data[at:at + size])[0])
                at += size
            elif tag in ("s", "S"):
                value, at = _string(data, at)
                args.append(value)
            elif tag == "b":
                size = struct.unpack(">i", data[at:at + 4])[0]
                args.append(data[at + 4:at + 4 + size])
                at += 4 + size + (-size) % 4
            elif tag in _BARE:
                args.append(_BARE[tag])
            else:
                return None
        return address, args
    except (ValueError, struct.error, UnicodeDecodeError):
        return None


# ------------------------------------------------------------------ the one client

def _bind(port: int) -> socket.socket:
    """The reply socket.  The only place this module binds a port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((HOST, port))
    except OSError:
        sock.close()
        raise
    return sock


def _send(sock: socket.socket, data: bytes, addr: tuple[str, int]) -> None:
    """One datagram out.  The only place this module sends anything."""
    sock.sendto(data, addr)


class Client:
    """The one talker to AbletonOSC for a whole command, and the one owner of the
    reply port while it lives."""

    def __init__(self, port: int = OSC_PORT, reply_port: int = REPLY_PORT, *,
                 timeout: float | None = None, clock=time.monotonic):
        self.port = int(port)
        self.reply_port = int(reply_port)
        self.timeout = float(ASK_TIMEOUT_S if timeout is None else timeout)
        self.clock = clock
        #: What AbletonOSC reported on its error address, oldest first.
        self.errors: list[str] = []
        self._out: socket.socket | None = None
        self._in: socket.socket | None = None

    @property
    def listening(self) -> bool:
        """True once the reply port is held, so questions can be answered."""
        return self._in is not None

    def open(self) -> "Client":
        """Take the reply port.  Raises :class:`ReplyPortBusy` when it is taken."""
        if self._in is None:
            try:
                self._in = _bind(self.reply_port)
            except OSError:
                raise ReplyPortBusy(
                    f"another program is using UDP port {self.reply_port}, where "
                    "AbletonOSC sends its answers. Close it (another 'plume ableton' "
                    "command, or another AbletonOSC client) and run this again."
                ) from None
        return self

    def close(self) -> None:
        for sock in (self._in, self._out):
            if sock is not None:
                sock.close()
        self._in = self._out = None

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def tell(self, address: str, *args) -> None:
        """Send one message that has no answer."""
        if self._out is None:
            self._out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        _send(self._out, encode(address, *args), (HOST, self.port))

    def ask(self, address: str, *args, timeout: float | None = None) -> list | None:
        """Send a question and return its answer, or None when none comes.

        A track question is answered with the track's number first; that number is
        checked and dropped, so the answer is only the values.
        """
        if address.startswith("/live/track/"):
            got = self.ask_tracks(address, [args[0]], *args[1:], timeout=timeout)
            return got.get(args[0])
        if not self.listening:
            return None
        self._drain()
        self.tell(address, *args)
        for got_address, values in self._replies(timeout):
            if got_address == address:
                return values
        return None

    def ask_tracks(self, address: str, indices, *args,
                   timeout: float | None = None) -> dict[int, list]:
        """Ask the same thing of several tracks at once.  Returns the answers that
        came, by track number; a track with no answer is not in the result."""
        indices = list(indices)
        if not self.listening or not indices:
            return {}
        self._drain()
        for index in indices:
            self.tell(address, int(index), *args)
        waiting, out = set(indices), {}
        for got_address, values in self._replies(timeout):
            if got_address == address and values and values[0] in waiting:
                out[values[0]] = values[1:]
                waiting.discard(values[0])
                if not waiting:
                    break
        return out

    def _from_live(self, sender) -> bool:
        """True only for a datagram from AbletonOSC's own address.  The reply port is
        open to every local program; anything else sending to it is ignored."""
        try:
            return (sender[0], int(sender[1])) == (HOST, self.port)
        except (TypeError, ValueError, IndexError):
            return False

    def _replies(self, timeout: float | None):
        """Answers as they arrive, until the time is up or AbletonOSC reports an error."""
        deadline = self.clock() + (self.timeout if timeout is None else timeout)
        while True:
            left = deadline - self.clock()
            if left <= 0:
                return
            self._in.settimeout(left)
            try:
                data, sender = self._in.recvfrom(65536)
            except (TimeoutError, socket.timeout):
                return
            except OSError:
                return
            if not self._from_live(sender):
                continue
            message = decode(data)
            if message is None:
                continue
            if message[0] == ERROR_ADDRESS:
                self.errors.append(" ".join(str(v) for v in message[1]))
                return
            yield message

    def _drain(self) -> None:
        """Drop answers left over from an earlier question."""
        self._in.setblocking(False)
        try:
            while True:
                data, sender = self._in.recvfrom(65536)
                if not self._from_live(sender):
                    continue
                message = decode(data)
                if message and message[0] == ERROR_ADDRESS:
                    self.errors.append(" ".join(str(v) for v in message[1]))
        except OSError:
            pass


# ------------------------------------------------------------------ what a set has

def _no_answer(client: Client) -> str:
    return "\n".join([
        f"AbletonOSC did not answer on port {client.port}.",
        "Next:",
        "  1. Open Ableton Live.",
        "  2. In Live's settings, under Link, Tempo & MIDI, choose AbletonOSC as a "
        "Control Surface.",
        f"  3. If AbletonOSC is not in that list, install it from {UPSTREAM_URL} "
        "and start Live again.",
    ])


def _find(names: list, tracks: dict[str, str]) -> tuple[dict[str, int], list[str]]:
    """Where each part's track is in the set, and the names that are not there.
    A name the set has twice is the first one."""
    found, missing = {}, []
    for role in ROLES:
        name = tracks[role]
        if name in names:
            found[role] = names.index(name)
        else:
            missing.append(name)
    return found, missing


def _missing_line(missing: list[str]) -> str:
    return ("Missing tracks: " + ", ".join(missing) + ". Next: add a MIDI track with "
            "each of these names, or open the Plume template set.")


def check(client: Client, tracks: dict[str, str] | None = None,
          port_name: str = VIRTUAL_NAME):
    """What is there and what is missing.  Only reads: nothing here changes the set
    or moves the transport."""
    tracks = tracks or dict(DEFAULT_TRACKS)
    chans = channels()
    payload = {"answers": False, "port": client.port, "midi_port": port_name,
               "tracks": [], "missing": [tracks[r] for r in ROLES], "ready": False}
    version = client.ask("/live/application/get/version")
    names = client.ask("/live/song/get/track_names") if version is not None else None
    if names is None:
        human = _no_answer(client) + (
            "\nNot checked, because nothing answered: the tracks "
            + ", ".join(tracks[r] for r in ROLES) + f", and the MIDI port '{port_name}'.")
        return payload, human, 1

    payload["answers"] = True
    payload["live_version"] = ".".join(str(v) for v in version)
    found, missing = _find(names, tracks)
    payload["missing"] = missing
    order = [found[r] for r in ROLES if r in found]
    takes_midi = client.ask_tracks("/live/track/get/has_midi_input", order)
    inputs = client.ask_tracks("/live/track/get/available_input_routing_types", order)
    routed = client.ask_tracks("/live/track/get/input_routing_type", order)
    routed_ch = client.ask_tracks("/live/track/get/input_routing_channel", order)

    lines = [f"AbletonOSC answers on port {client.port} (Live {payload['live_version']})."]
    width = max(len(n) for n in tracks.values())
    port_seen, near = False, set()
    for role in ROLES:
        name, chan = tracks[role], chans[role]
        row = {"part": role, "name": name, "channel": chan, "index": found.get(role)}
        if role not in found:
            lines.append(f"  {name:<{width}}  missing")
            payload["tracks"].append(row)
            continue
        i = found[role]
        row["count"] = names.count(name)
        row["midi_track"] = bool(takes_midi[i][0]) if takes_midi.get(i) else None
        seen = inputs.get(i)
        row["port_listed"] = None if seen is None else port_name in seen
        port_seen = port_seen or bool(row["port_listed"])
        if seen and not row["port_listed"]:
            near.update(s for s in seen if port_name.lower() in str(s).lower())
        row["routed"] = (routed.get(i) == [port_name]
                         and routed_ch.get(i) == [channel_label(chan)])
        notes = [f"track {i + 1}", f"channel {chan}"]
        if row["midi_track"] is False:
            notes.append("not a MIDI track")
        if row["routed"]:
            notes.append(f"takes MIDI from {port_name}")
        if row["count"] > 1:
            notes.append(f"the set has {row['count']} tracks with this name; "
                         "plume uses the first")
        lines.append(f"  {name:<{width}}  " + ", ".join(notes))
        payload["tracks"].append(row)

    if missing:
        lines.append(_missing_line(missing))
    wrong = [r["name"] for r in payload["tracks"] if r.get("midi_track") is False]
    if wrong:
        lines.append("Not MIDI tracks: " + ", ".join(wrong) + ". Next: replace each "
                     "with a MIDI track of the same name.")
    payload["midi_port_listed"] = port_seen
    if found and not port_seen:
        line = (f"The MIDI port '{port_name}' is not among Live's inputs right now. "
                "Next: start a take with --midi-out, and in Live's settings, under "
                "Link, Tempo & MIDI, turn Track on for that input. 'plume ableton "
                "start' waits for the port.")
        if near:
            line += (" Live lists " + ", ".join(f"'{n}'" for n in sorted(near))
                     + "; pass one with --port if that is plume's.")
        lines.append(line)
    payload["ready"] = bool(found) and not wrong
    if payload["ready"] and not missing and port_seen:
        lines.append("Ready: 'plume ableton start' records the take after everything "
                     "already in the set.")
    return payload, "\n".join(lines), 0 if payload["ready"] else 1


# ------------------------------------------------------------------ start and stop

def _first(values: list | None):
    return values[0] if values else None


def _wait_for_port(client: Client, track: int, port_name: str, wait_s: float,
                   sleep, say) -> bool | None:
    """True once Live lists the port as an input for the track, False when the wait
    runs out, None when Live stops answering."""
    deadline = client.clock() + wait_s
    said = False
    while True:
        seen = client.ask("/live/track/get/available_input_routing_types", track)
        if seen is None:
            return None
        if port_name in seen:
            return True
        if client.clock() >= deadline:
            return False
        if not said:
            say(f"Waiting up to {wait_s:.0f} s for the MIDI port '{port_name}' to "
                "show up in Live.")
            said = True
        sleep(PORT_POLL_S)


def _end_of_arrangement(client: Client, count: int) -> float | None:
    """The beat the last clip in the set ends on, 0.0 for an empty arrangement, or
    None when any track did not say, since a guess here could cost a take."""
    indices = list(range(count))
    starts = client.ask_tracks("/live/track/get/arrangement_clips/start_time", indices)
    lengths = client.ask_tracks("/live/track/get/arrangement_clips/length", indices)
    end = 0.0
    for i in indices:
        if i not in starts or i not in lengths or len(starts[i]) != len(lengths[i]):
            return None
        for at, length in zip(starts[i], lengths[i]):
            if not isinstance(at, (int, float)) or not isinstance(length, (int, float)):
                return None
            end = max(end, float(at) + float(length))
    return end


def start(client: Client, tracks: dict[str, str] | None = None,
          port_name: str = VIRTUAL_NAME, *, wait_s: float = PORT_WAIT_S,
          sleep=time.sleep, say=lambda line: None):
    """Record the take into Live's arrangement, after everything already there.

    Nothing is recorded unless the playhead reads back after every clip in the set.
    """
    tracks = tracks or dict(DEFAULT_TRACKS)
    chans = channels()
    payload = {"recording": False, "tracks": [], "missing": []}

    def refuse(reason: str, **extra):
        payload.update(extra, reason=reason)
        return payload, f"Ableton: not recording. {reason}", 1

    names = client.ask("/live/song/get/track_names")
    if names is None:
        payload["reason"] = "AbletonOSC did not answer"
        return payload, _no_answer(client), 1
    found, missing = _find(names, tracks)
    payload["missing"] = missing
    if not found:
        return refuse("The set has none of plume's tracks. " + _missing_line(missing))

    playing = client.ask("/live/song/get/is_playing")
    if playing is None:
        return refuse("Live did not say whether it is playing.")
    if playing[0]:
        return refuse("Live is already playing. Stop it, then run this again.")

    first = found[next(r for r in ROLES if r in found)]
    there = _wait_for_port(client, first, port_name, wait_s, sleep, say)
    if there is None:
        return refuse("Live stopped answering while plume waited for the MIDI port.")
    if not there:
        return refuse(
            f"The MIDI port '{port_name}' did not show up in Live within "
            f"{wait_s:.0f} s. Next: start the take with --midi-out first, and in "
            "Live's settings, under Link, Tempo & MIDI, turn Track on for that "
            "input. 'plume ableton check' lists the inputs Live has.")

    # Live's arrangement loop sends the playhead back to the loop start when it reaches
    # the loop end, and punch in or out moves where recording starts and stops.  Either
    # could record over an earlier clip wherever the playhead starts, so both must read
    # back off.  Plume does not turn them off: the set is the player's.
    held = {name: _first(client.ask(f"/live/song/get/{name}"))
            for name in ("loop", "punch_in", "punch_out")}
    unknown = [name for name, on in held.items() if not isinstance(on, (bool, int))]
    if unknown:
        return refuse("Live did not say whether its arrangement loop and punch in and "
                      "out are off, so plume cannot be sure the take stays after the "
                      "last clip.")
    on = [name for name, value in held.items() if value]
    if on:
        what = {"loop": "the arrangement loop", "punch_in": "punch in",
                "punch_out": "punch out"}
        many = len(on) > 1
        return refuse("In Live, " + " and ".join(what[n] for n in on)
                      + (" are on. With them on" if many else " is on. With it on")
                      + ", recording can go back over earlier clips. Next: turn "
                      + ("them" if many else "it") + " off in Live's transport bar, "
                      "then run this again.",
                      held_on=on)

    # Record after everything already there.  Live is taken not to accept a position
    # past the song's length (unverified against a real Live), so aim just after the
    # last clip and read it back: if the playhead is not where it must be, do not
    # record at all.
    length = _first(client.ask("/live/song/get/song_length"))
    end = _end_of_arrangement(client, len(names))
    if end is None or not isinstance(length, (int, float)):
        return refuse("Live did not say where every clip in the set ends, so plume "
                      "cannot be sure where an earlier take stops.")
    at = 0.0 if end == 0 else min(float(int(end) + GAP_BEATS), max(end, length - 0.5))
    client.tell("/live/song/set/current_song_time", float(at))
    sleep(SETTLE_S)
    back = _first(client.ask("/live/song/get/current_song_time"))
    if (not isinstance(back, (int, float)) or abs(back - at) > PLAYHEAD_SLACK_BEATS
            or at < end or back < end):
        where = f"{back:.0f}" if isinstance(back, (int, float)) else "unknown"
        return refuse(f"The playhead is at beat {where} and had to be at beat "
                      f"{at:.0f}, after the last clip. Plume still records its own "
                      "take if it was started with --record.",
                      playhead=back, wanted=at)

    order = [found[r] for r in ROLES if r in found]
    for role in ROLES:
        if role in found:
            i = found[role]
            client.tell("/live/track/set/input_routing_type", i, port_name)
            client.tell("/live/track/set/input_routing_channel", i,
                        channel_label(chans[role]))
            client.tell("/live/track/set/current_monitoring_state", i, MONITOR_IN)
    # A track with no input cannot be armed, so arming comes after the routing.
    for i in order:
        client.tell("/live/track/set/arm", i, 1)
    routed = client.ask_tracks("/live/track/get/input_routing_type", order)
    routed_ch = client.ask_tracks("/live/track/get/input_routing_channel", order)
    armed = client.ask_tracks("/live/track/get/arm", order)
    ready, not_ready, disarm = [], [], []
    for role in ROLES:
        if role not in found:
            continue
        i = found[role]
        ok = (routed.get(i) == [port_name]
              and routed_ch.get(i) == [channel_label(chans[role])]
              and bool(_first(armed.get(i))))
        (ready if ok else not_ready).append(tracks[role])
        if not ok:
            disarm.append(i)
        payload["tracks"].append({"part": role, "name": tracks[role], "index": i,
                                  "channel": chans[role], "armed": ok})
    # A track that armed without its port and channel would record whatever input it
    # kept.  Take the arm off again and read that back: a track plume says it is not
    # recording on must not be armed when record goes on.
    for i in disarm:
        client.tell("/live/track/set/arm", i, 0)
    still = client.ask_tracks("/live/track/get/arm", disarm)
    stuck = [tracks[role] for role in ROLES if role in found and found[role] in disarm
             and (found[role] not in still or _first(still[found[role]]))]
    if stuck:
        return refuse("Live did not confirm that " + ", ".join(stuck) + " is "
                      "disarmed, and the track is not set to plume's port and channel, "
                      "so it could record the wrong input. Next: 'plume ableton "
                      "check' says what each track is missing.", not_disarmed=stuck)
    if not ready:
        return refuse("None of plume's tracks took the MIDI port and armed. Next: "
                      "'plume ableton check' says what each track is missing.")
    # Plume leaves other tracks as they are.  One the player armed records too, after
    # the last clip like the rest, so name it.
    others = [i for i in range(len(names)) if i not in order]
    other_armed = client.ask_tracks("/live/track/get/arm", others)
    also = [names[i] for i in others if _first(other_armed.get(i))]

    # The metronome is off for the take.  Live keeps that setting after the take, so
    # say so when it was on (or when Live did not say).
    click = _first(client.ask("/live/song/get/metronome"))
    client.tell("/live/song/set/metronome", 0)
    client.tell("/live/song/set/record_mode", 1)
    client.tell("/live/song/continue_playing")
    rolling = _first(client.ask("/live/song/get/is_playing"))
    recording = _first(client.ask("/live/song/get/record_mode"))
    if not rolling or not recording:
        client.tell("/live/song/stop_playing")
        client.tell("/live/song/set/record_mode", 0)
        if click:
            client.tell("/live/song/set/metronome", 1)
        return refuse("Live did not confirm that it is recording, so plume stopped it.")

    payload.update(recording=True, beat=at, metronome_was_on=click)
    lines = [f"Ableton: recording the take from beat {at:.0f} on "
             + ", ".join(ready) + "."]
    if not_ready:
        lines.append("Not recording on " + ", ".join(not_ready) + ": the track did "
                     "not take the MIDI port and its channel, or did not arm. It is "
                     "disarmed.")
    if also:
        payload["also_armed"] = also
        lines.append("Also armed in Live, so also recording: " + ", ".join(also)
                     + ". Plume leaves these tracks as they are.")
    if missing:
        lines.append(_missing_line(missing))
    if click or click is None:
        lines.append("Live's metronome is off for the take and stays off after it. "
                     "Turn it back on in Live when you want it.")
    lines.append("When the take ends, run 'plume ableton stop'.")
    return payload, "\n".join(lines), 0


def stop(client: Client):
    """Stop Live and turn recording off.  Works even when no answer can be heard."""
    client.tell("/live/song/stop_playing")
    client.tell("/live/song/set/record_mode", 0)
    payload = {"sent": True, "confirmed": False}
    if not client.listening:
        return payload, ("Ableton: stop sent. Plume could not hear the answer, because "
                         f"another program is using UDP port {client.reply_port}."), 0
    playing = client.ask("/live/song/get/is_playing")
    if playing is None:
        return payload, ("Ableton: stop sent, but AbletonOSC did not answer, so Live "
                         "may not be running."), 1
    if playing[0]:
        return payload, "Ableton: stop sent, but Live says it is still playing.", 1
    payload["confirmed"] = True
    return payload, "Ableton: recording stopped.", 0


# ------------------------------------------------------------------ the command line

def _transport_allowed() -> tuple[bool, str]:
    """The same consent a live take needs: a person at the terminal, or the opt-in."""
    from .. import realtime
    return realtime.audio_output_allowed()


def cmd(args):
    """``plume ableton ACTION``, for plume.cli: returns (payload, text, exit code)."""
    tracks = parse_tracks(getattr(args, "track", None))
    port_name = args.port or VIRTUAL_NAME
    if args.action == "start":
        allowed, why = _transport_allowed()
        if not allowed:
            from ..realtime import AUDIO_CONSENT_ENV
            raise AbletonError(
                f"refusing to start Live's transport: {why}. A recording in Live can "
                "make sound in someone's room, so it is opt-in when nothing is "
                f"attached to the terminal. Set {AUDIO_CONSENT_ENV}=1 to allow it. "
                "'plume ableton check' never plays anything.")
    quiet = bool(getattr(args, "json", False))
    with Client(args.osc_port, args.reply_port) as client:
        if args.action == "stop":
            try:
                client.open()
            except ReplyPortBusy:
                pass
            return stop(client)
        client.open()
        if args.action == "check":
            return check(client, tracks, port_name)
        return start(client, tracks, port_name, wait_s=args.wait,
                     say=lambda line: None if quiet else print(line, file=sys.stderr,
                                                               flush=True))
