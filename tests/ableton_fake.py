"""A FAKE Ableton Live for tests of plume.daw.ableton, and the guard that keeps those
tests away from a real one.

WHY THE GUARD.  A real Live with AbletonOSC may be running on the machine that runs
these tests, on the ports plume uses by default.  A test that reached it would move
its transport and could record into someone's set.  So:

- :func:`guard` replaces the two places plume.daw.ableton touches the network (its
  one send and its one bind).  A send goes out only to a port in :data:`PROVEN`; a
  bind is allowed only on a reply port this harness handed out.  Anything else
  raises :class:`RealHostRefused` before a byte leaves.
- A fake holds its reply port from the moment it exists until it is closed, so no
  other program can take the port in between.  The guard lends that held socket to
  the one client that opens the port; a second client meets a port that is truly
  taken.
- A port gets into :data:`PROVEN` only through :func:`prove`, which shows the thing
  on that port is the :class:`FakeLive` in this process: its socket is ours, open and
  bound there, nothing else can bind the port, the port is not one AbletonOSC uses,
  and it answers a challenge with a secret only this process holds.

:class:`FakeLive` models the part of Live that AbletonOSC exposes and plume uses: a
set of tracks with arrangement clips, inputs, arming, a playhead and a transport.  Its
answers have the shapes the upstream AbletonOSC source produces.  It makes no sound
and knows nothing about audio.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import socket
import struct
import threading

from plume.daw import ableton

LOOPBACK = "127.0.0.1"
#: Ports a real AbletonOSC uses.  No test may send to or bind either.
REAL_PORTS = frozenset({ableton.OSC_PORT, ableton.REPLY_PORT})

#: Ports shown to be a FakeLive in this process.  Only :func:`prove` adds to it.
PROVEN: set[int] = set()
#: Reply ports this harness handed out.
REPLY_PORTS: set[int] = set()
#: The socket each open fake holds its reply port with, by port.
HELD: dict[int, socket.socket] = {}
#: The copy of that socket lent to a client, by port.  It is out while it is open.
LENT: dict[int, socket.socket] = {}

PROVE = "/plume-fake/prove"
PROOF = "/plume-fake/proof"


class RealHostRefused(AssertionError):
    """A test tried to reach something that is not a proven fake."""


def free_port() -> int:
    """A UDP port nothing holds right now, on this machine only."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind((LOOPBACK, 0))
        port = s.getsockname()[1]
    assert port not in REAL_PORTS
    return port


# The fake speaks OSC with its own few lines, not plume's encoder, so a mistake in
# plume's encoding cannot cancel itself out.

def _pad(raw: bytes) -> bytes:
    return raw + b"\x00" * (4 - len(raw) % 4)


def pack(address: str, values) -> bytes:
    tags, body = ",", b""
    for v in values:
        if v is True or v is False:
            tags += "T" if v else "F"
        elif v is None:
            tags += "N"
        elif isinstance(v, int):
            tags += "i"
            body += struct.pack(">i", v)
        elif isinstance(v, float):
            tags += "f"
            body += struct.pack(">f", v)
        else:
            tags += "s"
            body += _pad(str(v).encode("utf-8"))
    return _pad(address.encode("utf-8")) + _pad(tags.encode("ascii")) + body


def unpack(data: bytes):
    def string(at):
        end = data.index(b"\x00", at)
        return data[at:end].decode("utf-8"), at + len(_pad(data[at:end]))
    address, at = string(0)
    tags, at = string(at)
    values = []
    for tag in tags[1:]:
        if tag == "i":
            values.append(struct.unpack(">i", data[at:at + 4])[0])
            at += 4
        elif tag == "f":
            values.append(struct.unpack(">f", data[at:at + 4])[0])
            at += 4
        elif tag == "s":
            value, at = string(at)
            values.append(value)
        elif tag in "TF":
            values.append(tag == "T")
        else:
            raise ValueError(f"the fake does not read OSC type {tag!r}")
    return address, values


class Track:
    def __init__(self, name, clips=(), *, midi=True):
        self.name = name
        self.midi = midi
        #: (start beat, length in beats) of each arrangement clip.
        self.clips = list(clips)
        self.routing = "All Ins"
        self.channel = "All Channels"
        self.arm = False
        self.monitoring = 1


class FakeLive:
    """Live with AbletonOSC loaded, as far as plume can tell.  ``silent`` is a machine
    where nothing answers: it still writes down what it was sent."""

    def __init__(self, tracks=(), *, silent=False, song_length=None, port="plume",
                 port_after=0, stuck_playhead=False, deaf=(), wont_arm=(),
                 wont_route=(), wont_disarm=(), playing=False, wont_record=False,
                 playhead_lands=0.0, loop=None, punch_in=False, punch_out=False):
        self.tracks = [t if isinstance(t, Track) else Track(t) for t in tracks]
        self.silent = silent
        self.port_name = port
        #: The port shows up after this many looks at a track's inputs; None is never.
        self.port_after = port_after
        self.stuck_playhead = stuck_playhead
        #: Addresses this Live never answers.
        self.deaf = set(deaf)
        self.wont_arm = set(wont_arm)
        #: Tracks that take the port but keep "All Channels" whatever they are told.
        self.wont_route = set(wont_route)
        #: Tracks that arm and then stay armed whatever they are told.
        self.wont_disarm = set(wont_disarm)
        self.wont_record = wont_record
        #: The playhead lands this many beats from where it was put.
        self.playhead_lands = playhead_lands
        self._song_length = song_length
        #: The arrangement loop as (start beat, length in beats), or None when off.
        self.loop = loop
        self.punch_in = punch_in
        self.punch_out = punch_out
        self.song_time = 0.0
        self.is_playing = playing
        self.record_mode = False
        self.metronome = True
        #: The beat each recording started on.
        self.recorded_from: list[float] = []
        #: The tracks that were armed when each recording started, with the input
        #: each one had: (name, port, channel).
        self.recorded_on: list[list[tuple[str, str, str]]] = []
        #: Every message received, in order: (address, values).
        self.log: list[tuple[str, list]] = []
        self._looks = 0
        self._secret = secrets.token_bytes(16)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((LOOPBACK, 0))
        self.sock.settimeout(0.05)
        self.port = self.sock.getsockname()[1]
        # The reply port is bound while the fake's own port is held, so the two
        # differ, and it stays bound until close(), so nothing else can take it.
        self._reply_hold = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._reply_hold.bind((LOOPBACK, 0))
        self.reply_port = self._reply_hold.getsockname()[1]
        assert self.reply_port != self.port and self.reply_port not in REAL_PORTS
        REPLY_PORTS.add(self.reply_port)
        HELD[self.reply_port] = self._reply_hold
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # -- what a test reads

    @property
    def end(self) -> float:
        """The beat the last clip in the set ends on."""
        return max((a + n for t in self.tracks for a, n in t.clips), default=0.0)

    @property
    def song_length(self) -> float:
        return self.end + 16.0 if self._song_length is None else self._song_length

    def settle(self) -> None:
        """Wait until the fake has handled everything sent to it so far.  A message
        with no answer is on its way when the sender returns, so a test settles
        before it reads what the fake did, or what it did not do."""
        if self._stop.is_set():
            return
        nonce = secrets.token_hex(8)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind((LOOPBACK, 0))
            s.settimeout(5)
            s.sendto(pack(PROVE, [nonce]), (LOOPBACK, self.sock.getsockname()[1]))
            s.recvfrom(65536)

    def sent(self, address: str) -> list[list]:
        self.settle()
        return [values for a, values in self.log if a == address]

    @property
    def live_messages(self) -> list[tuple[str, list]]:
        self.settle()
        return [(a, v) for a, v in self.log if a.startswith("/live/")]

    @property
    def changes(self) -> list[tuple[str, list]]:
        """Messages that change the set or move the transport: all but the reads."""
        return [(a, v) for a, v in self.live_messages if "/get/" not in a]

    def expected_proof(self, nonce: str) -> str:
        return hmac.new(self._secret, nonce.encode(), hashlib.sha256).hexdigest()

    def answer_challenge(self, nonce: str) -> str:
        """What goes out on the wire for a challenge."""
        return self.expected_proof(nonce)

    def close(self) -> None:
        self._stop.set()
        self.thread.join(timeout=2)
        PROVEN.discard(self.port)
        self.sock.close()
        if HELD.get(self.reply_port) is self._reply_hold:
            del HELD[self.reply_port]
            LENT.pop(self.reply_port, None)
            REPLY_PORTS.discard(self.reply_port)
        self._reply_hold.close()

    # -- the wire

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, sender = self.sock.recvfrom(65536)
            except (TimeoutError, socket.timeout, ConnectionResetError):
                continue          # Windows reports an answer nobody was there to hear
            except OSError:
                return
            address, values = unpack(data)
            self.log.append((address, values))
            if address == PROVE:
                self.sock.sendto(pack(PROOF, [self.answer_challenge(values[0])]), sender)
                continue
            if self.silent or address in self.deaf:
                continue
            try:
                answer = self._handle(address, values)
            except Exception as e:  # noqa: BLE001 - upstream reports and carries on
                self._reply(sender, "/live/error", [str(e)])
                continue
            if answer is not None:
                self._reply(sender, address, answer)

    def _reply(self, sender, address, values) -> None:
        # AbletonOSC answers on its fixed reply port, not to the port that asked.
        self.sock.sendto(pack(address, values), (sender[0], self.reply_port))

    def _inputs(self) -> list[str]:
        listed = self.port_after is not None and self._looks >= self.port_after
        return ["All Ins", "Computer Keyboard"] + ([self.port_name] if listed else [])

    def _handle(self, address, v):
        if address == "/live/application/get/version":
            return [12, 1]
        if address == "/live/song/get/track_names":
            return [t.name for t in self.tracks]
        if address == "/live/song/get/song_length":
            return [float(self.song_length)]
        if address == "/live/song/get/is_playing":
            return [self.is_playing]
        if address == "/live/song/get/record_mode":
            return [self.record_mode]
        if address == "/live/song/get/current_song_time":
            return [float(self.song_time)]
        if address == "/live/song/set/current_song_time":
            if not self.stuck_playhead:
                self.song_time = (min(float(v[0]), float(self.song_length))
                                  + self.playhead_lands)
            return None
        if address == "/live/song/get/loop":
            return [self.loop is not None]
        if address == "/live/song/get/loop_start":
            return [float(self.loop[0] if self.loop else 0.0)]
        if address == "/live/song/get/loop_length":
            return [float(self.loop[1] if self.loop else 16.0)]
        if address == "/live/song/get/punch_in":
            return [self.punch_in]
        if address == "/live/song/get/punch_out":
            return [self.punch_out]
        if address == "/live/song/get/metronome":
            return [self.metronome]
        if address == "/live/song/set/metronome":
            self.metronome = bool(v[0])
            return None
        if address == "/live/song/set/record_mode":
            self.record_mode = bool(v[0]) and not self.wont_record
            return None
        if address == "/live/song/continue_playing":
            self.is_playing = True
            if self.record_mode:
                self.recorded_from.append(self.song_time)
                if self.loop is not None:
                    # A playhead before the loop end jumps back to the loop start
                    # and keeps recording there.
                    start, length = self.loop
                    if self.song_time < start + length:
                        self.recorded_from.append(float(start))
                self.recorded_on.append([(t.name, t.routing, t.channel)
                                         for t in self.tracks if t.arm])
            return None
        if address == "/live/song/stop_playing":
            self.is_playing = False
            return None
        if address.startswith("/live/track/"):
            i, rest = v[0], v[1:]
            t = self.tracks[i]
            what = address[len("/live/track/"):]
            if what == "get/arrangement_clips/start_time":
                return [i, *(float(a) for a, _ in t.clips)]
            if what == "get/arrangement_clips/length":
                return [i, *(float(n) for _, n in t.clips)]
            if what == "get/has_midi_input":
                return [i, t.midi]
            if what == "get/available_input_routing_types":
                inputs = self._inputs()
                self._looks += 1
                return [i, *inputs]
            if what == "get/input_routing_type":
                return [i, t.routing]
            if what == "get/input_routing_channel":
                return [i, t.channel]
            if what == "get/arm":
                return [i, t.arm]
            if what == "set/input_routing_type":
                if rest[0] in self._inputs():      # an unknown name changes nothing
                    t.routing, t.channel = rest[0], "All Channels"
                return None
            if what == "set/input_routing_channel":
                if (t.routing == self.port_name and t.name not in self.wont_route
                        and rest[0] in [f"Ch. {n}" for n in range(1, 17)]):
                    t.channel = rest[0]
                return None
            if what == "set/current_monitoring_state":
                t.monitoring = rest[0]
                return None
            if what == "set/arm":
                if rest[0] and t.name not in self.wont_arm:
                    t.arm = True
                elif not rest[0] and t.name not in self.wont_disarm:
                    t.arm = False
                return None
        raise LookupError(f"Unknown OSC address: {address}")


def prove(fake: FakeLive) -> int:
    """Show the port is this process's FakeLive and nothing else, then allow sends to
    it.  The checks that need no send come first; the challenge goes only to a port
    those checks already showed to be ours."""
    port = fake.port
    if port in REAL_PORTS or fake.reply_port in REAL_PORTS:
        raise RealHostRefused(f"port {port} is one a real AbletonOSC uses")
    if not isinstance(fake, FakeLive) or not fake.thread.is_alive():
        raise RealHostRefused("the fake is not running")
    if fake.sock.fileno() == -1 or fake.sock.getsockname() != (LOOPBACK, port):
        raise RealHostRefused("the fake's socket is not bound where it says")
    other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        other.bind((LOOPBACK, port))
    except OSError:
        pass                      # held, and by the socket above: only the fake reads it
    else:
        raise RealHostRefused(f"port {port} could be bound twice")
    finally:
        other.close()
    nonce = secrets.token_hex(8)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind((LOOPBACK, 0))
        s.settimeout(2)
        s.sendto(pack(PROVE, [nonce]), (LOOPBACK, port))
        try:
            address, values = unpack(s.recvfrom(65536)[0])
        except (TimeoutError, socket.timeout):
            raise RealHostRefused("nothing answered the challenge") from None
    if address != PROOF or not hmac.compare_digest(values[0], fake.expected_proof(nonce)):
        raise RealHostRefused("the answer to the challenge is not the fake's")
    PROVEN.add(port)
    return port


def guard(monkeypatch) -> dict:
    """Put the guard on plume.daw.ableton's one send and one bind.  Returns counts of
    what it let through and what it refused."""
    seen = {"sent": 0, "refused": 0}
    real_send, real_bind = ableton._send, ableton._bind

    def send(sock, data, addr):
        if addr[0] != LOOPBACK or addr[1] in REAL_PORTS or addr[1] not in PROVEN:
            seen["refused"] += 1
            raise RealHostRefused(f"a test tried to send to {addr}, which is not a "
                                  "proven fake")
        seen["sent"] += 1
        real_send(sock, data, addr)

    def bind(port):
        if port in REAL_PORTS or port not in REPLY_PORTS:
            seen["refused"] += 1
            raise RealHostRefused(f"a test tried to bind port {port}, which this "
                                  "harness did not hand out")
        held, lent = HELD.get(port), LENT.get(port)
        if held is None or (lent is not None and lent.fileno() != -1):
            # Not held by an open fake, or already lent: plume's own bind runs, and
            # fails as it would when another program has the port.
            return real_bind(port)
        if held.getsockname() != (LOOPBACK, port):
            raise RealHostRefused(f"the socket held for port {port} is not bound there")
        LENT[port] = held.dup()       # the same bound socket: the port is never free
        return LENT[port]

    monkeypatch.setattr(ableton, "_send", send)
    monkeypatch.setattr(ableton, "_bind", bind)
    return seen
