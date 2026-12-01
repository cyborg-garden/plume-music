"""plume ableton check | start | stop (plume.daw.ableton), against a FAKE Live.

No test here may reach a real Ableton Live.  Every test runs under the guard in
tests/ableton_fake.py: plume's one send and one bind refuse anything that is not a
fake proven to live in this process.  The first tests below show the guard itself
refuses, since a guard that cannot fail protects nothing.
"""
from __future__ import annotations

import random
import re
import select
import socket
import struct
import sys
from pathlib import Path

import pytest
from ableton_fake import (HELD, LOOPBACK, PROVEN, REAL_PORTS, REPLY_PORTS, FakeLive,
                          RealHostRefused, Track, free_port, guard, prove, unpack)

from plume import cli, midiout, realtime
from plume.daw import ableton
from plume.daw.ableton import DEFAULT_TRACKS, ROLES, Client

BAND = [DEFAULT_TRACKS[r] for r in ROLES]


@pytest.fixture(autouse=True)
def guarded(monkeypatch):
    """On for every test in this file, asked for or not."""
    return guard(monkeypatch)


@pytest.fixture
def live():
    """Makes fakes, proves each one before handing it over, and closes them after."""
    made = []

    def make(tracks=BAND, **kw) -> FakeLive:
        fake = FakeLive(tracks, **kw)
        made.append(fake)
        prove(fake)
        return fake

    yield make
    for fake in made:
        fake.close()


class SettlingClient(Client):
    """A client that, when closed, waits for the fake to have handled all it sent, so
    the test reads what the fake did and not what it was about to do."""
    fake: FakeLive

    def close(self):
        super().close()
        self.fake.settle()


def client_for(fake: FakeLive, timeout: float = 0.4, **kw) -> Client:
    c = SettlingClient(fake.port, fake.reply_port, timeout=timeout, **kw)
    c.fake = fake
    return c.open()


def main(fake: FakeLive, action: str, *more) -> int:
    """The command line against a fake, settled."""
    code = cli.main(["ableton", action, "--osc-port", str(fake.port), "--reply-port",
                     str(fake.reply_port), *more])
    fake.settle()
    return code


def no_sleep(_s):
    pass


def run_start(fake, **kw):
    with client_for(fake) as c:
        kw.setdefault("sleep", no_sleep)
        return ableton.start(c, **kw)


# ------------------------------------------------------------- the guard can fail

class TestTheHarnessRefusesARealHost:
    def test_the_default_ports_are_refused_before_anything_is_sent(self, guarded):
        c = Client()                                   # 11000 and 11001: a real Live's
        with pytest.raises(RealHostRefused):
            c.tell("/live/song/stop_playing")
        with pytest.raises(RealHostRefused):
            c.open()
        c.close()
        assert guarded == {"sent": 0, "refused": 2}

    def test_the_cli_with_default_ports_is_refused_too(self, guarded, capsys):
        for action in ("check", "stop"):
            assert cli.main(["ableton", action]) == 1
            assert "error: a test tried to bind port 11001" in capsys.readouterr().err
        assert guarded == {"sent": 0, "refused": 2}

    def test_an_unproven_fake_gets_nothing(self, guarded):
        fake = FakeLive(BAND)                          # running, but never proven
        try:
            c = Client(fake.port, fake.reply_port, timeout=0.2).open()
            with pytest.raises(RealHostRefused):
                c.ask("/live/song/get/track_names")
            c.close()
            assert fake.log == [] and guarded["sent"] == 0
        finally:
            fake.close()

    def test_a_port_that_is_not_the_fakes_cannot_be_proven(self):
        fake = FakeLive(BAND)
        try:
            fake.port = free_port()                    # claims a port it does not hold
            with pytest.raises(RealHostRefused):
                prove(fake)
            assert fake.port not in PROVEN
        finally:
            fake.close()

    def test_a_real_port_cannot_be_proven(self):
        fake = FakeLive(BAND)
        try:
            held = fake.port
            fake.port = ableton.OSC_PORT
            with pytest.raises(RealHostRefused):
                prove(fake)
            fake.port = held
            assert not (PROVEN | REPLY_PORTS) & REAL_PORTS
        finally:
            fake.close()

    def test_a_stopped_fake_cannot_be_proven(self):
        fake = FakeLive(BAND)
        fake.close()
        with pytest.raises(RealHostRefused):
            prove(fake)

    def test_a_wrong_answer_to_the_challenge_is_refused(self):
        fake = FakeLive(BAND)
        try:
            fake.answer_challenge = lambda nonce: "not the secret"
            with pytest.raises(RealHostRefused):
                prove(fake)
            assert fake.port not in PROVEN
        finally:
            fake.close()

    def test_the_module_touches_the_network_in_two_places_only(self):
        """The guard covers ``_send`` and ``_bind``; nothing else may send or bind."""
        src = Path(ableton.__file__).read_text()
        assert len(re.findall(r"\.sendto\(", src)) == 1
        assert len(re.findall(r"\.bind\(", src)) == 1
        assert ".connect(" not in src and ".send(" not in src
        assert "0.0.0.0" not in src and ableton.HOST == LOOPBACK

    def test_a_closed_fake_is_no_longer_proven(self, live):
        fake = live()
        assert fake.port in PROVEN
        fake.close()
        assert fake.port not in PROVEN

    def test_the_reply_port_is_never_free_while_the_fake_lives(self, live):
        """Nothing else can take the port between the fake handing it out and the
        client opening it, or between one client and the next."""
        def taken() -> bool:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                try:
                    s.bind((LOOPBACK, fake.reply_port))
                except OSError:
                    return True
            return False

        fake = live()
        assert fake.reply_port != fake.port and taken()
        for _ in range(2):                             # one client, then the next
            with client_for(fake) as c:
                assert taken() and c.ask("/live/song/get/track_names") == BAND
            assert taken()
        fake.close()
        assert not taken()                             # the check above can fail
        assert fake.reply_port not in REPLY_PORTS and fake.reply_port not in HELD

    def test_a_closed_fakes_reply_port_cannot_be_opened(self, live):
        fake = live()
        fake.close()
        with pytest.raises(RealHostRefused):
            Client(fake.port, fake.reply_port).open()

    def test_many_fakes_never_share_a_port(self):
        fakes = [FakeLive(()) for _ in range(40)]
        try:
            ports = [p for f in fakes for p in (f.port, f.reply_port)]
            assert len(set(ports)) == len(ports) and not set(ports) & REAL_PORTS
        finally:
            for f in fakes:
                f.close()


# ------------------------------------------------------------- OSC

class TestOsc:
    def test_a_message_is_laid_out_as_osc_1_0_says(self):
        assert ableton.encode("/live/test") == b"/live/test\x00\x00,\x00\x00\x00"
        assert (ableton.encode("/a", 3, "plume", 1.5)
                == b"/a\x00\x00,isf\x00\x00\x00\x00" + struct.pack(">i", 3)
                + b"plume\x00\x00\x00" + struct.pack(">f", 1.5))
        assert ableton.encode("/abc", True, False) == b"/abc\x00\x00\x00\x00,TF\x00"
        assert len(ableton.encode("/live/track/set/arm", 0, 1)) % 4 == 0

    def test_the_fake_reads_what_plume_writes(self):
        assert unpack(ableton.encode("/live/track/set/input_routing_channel", 7,
                                     "Ch. 10")) == (
            "/live/track/set/input_routing_channel", [7, "Ch. 10"])

    def test_answers_decode_with_every_type_abletonosc_sends(self):
        data = (b"/x\x00\x00,ifsTFNhd\x00\x00\x00" + struct.pack(">i", -2)
                + struct.pack(">f", 0.25) + b"Pl\xc3\xbcme\x00\x00"
                + struct.pack(">q", 2 ** 40) + struct.pack(">d", 1.5))
        assert ableton.decode(data) == ("/x", [-2, 0.25, "Plüme", True, False, None,
                                               2 ** 40, 1.5])

    @pytest.mark.parametrize("junk", [b"", b"\x00\x00\x00\x00", b"hello", b"/x\x00\x00,i\x00\x00",
                                      b"/x\x00\x00,?\x00\x00", b"#bundle\x00" + b"\x00" * 8,
                                      b"/x\x00\x00nocomma\x00"])
    def test_junk_is_dropped_not_raised(self, junk):
        assert ableton.decode(junk) is None

    def test_what_cannot_be_sent_is_refused(self):
        with pytest.raises(TypeError):
            ableton.encode("/x", None)


# ------------------------------------------------------------- names and channels

class TestNamesAndChannels:
    def test_the_channel_map_is_the_one_the_band_is_sent_on(self):
        assert ableton.channels() == {"bass": 1, "keys": 2, "lead": 3, "arp": 4,
                                      "shimmer": 5, "sub": 6, "other": 7, "drums": 10}
        assert ableton.channels()["bass"] == midiout.ROLE_CHANNELS["bass"] + 1
        assert ableton.channels()["drums"] == midiout.DRUM_CHANNEL + 1

    def test_the_default_track_names(self):
        assert BAND == ["Plume Drums", "Plume Bass", "Plume Keys", "Plume Lead",
                        "Plume Arp", "Plume Shimmer", "Plume Sub", "Plume Other"]

    def test_a_track_can_be_renamed(self):
        tracks = ableton.parse_tracks(["bass=My Bass", "Drums = Kit"])
        assert tracks["bass"] == "My Bass" and tracks["drums"] == "Kit"
        assert tracks["keys"] == "Plume Keys"

    @pytest.mark.parametrize("pairs", [['keys=Plume Bass'],
                                       ['bass=Shared', 'lead=Shared']])
    def test_two_parts_on_one_track_are_refused(self, pairs):
        with pytest.raises(ableton.AbletonError, match="track of its own"):
            ableton.parse_tracks(pairs)

    @pytest.mark.parametrize("bad", ["bass", "tuba=Low", "bass=", "=x"])
    def test_a_bad_rename_says_what_it_takes(self, bad):
        with pytest.raises(ableton.AbletonError, match="PART=NAME"):
            ableton.parse_tracks([bad])


# ------------------------------------------------------------- the client

class TestClient:
    def test_an_answer_is_matched_to_its_question(self, live):
        fake = live()
        with client_for(fake) as c:
            assert c.ask("/live/song/get/track_names") == BAND
            assert c.ask("/live/track/get/arm", 3) == [False]
            assert c.ask_tracks("/live/track/get/has_midi_input", [0, 5]) == {
                0: [True], 5: [True]}

    def test_no_answer_is_none_and_takes_the_timeout_only(self, live):
        fake = live(silent=True)
        with client_for(fake, timeout=0.2) as c:
            assert c.ask("/live/song/get/track_names") is None
            assert c.ask_tracks("/live/track/get/arm", [0, 1]) == {}
        assert [a for a, _ in fake.live_messages] == [
            "/live/song/get/track_names", "/live/track/get/arm", "/live/track/get/arm"]

    def test_an_error_from_abletonosc_ends_the_question(self, live):
        fake = live()
        with client_for(fake) as c:
            assert c.ask("/live/song/get/no_such_thing") is None
            assert c.errors == ["Unknown OSC address: /live/song/get/no_such_thing"]

    def test_a_late_answer_to_an_old_question_is_not_taken_for_a_new_one(self, live):
        fake = live()
        with client_for(fake) as c:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.sendto(ableton.encode("/live/song/get/song_length", 999.0),
                         (LOOPBACK, fake.reply_port))
                s.sendto(b"not osc", (LOOPBACK, fake.reply_port))
            assert c.ask("/live/song/get/is_playing") == [False]
            assert c.ask("/live/song/get/song_length") == [16.0]

    def test_a_late_answer_to_the_same_question_is_not_taken(self, live):
        """A stale answer with the very address being asked, already waiting."""
        fake = live(port_after=None)                   # the port is never listed

        def stale(c, address, *args):
            """Leave an old answer waiting, and wait until it is there to be read."""
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.sendto(ableton.encode(address, *args), (LOOPBACK, fake.reply_port))
            assert select.select([c._in], [], [], 2.0)[0], "the old answer never came"

        with client_for(fake) as c:
            stale(c, "/live/song/get/song_length", 999.0)
            assert c.ask("/live/song/get/song_length") == [16.0]
            stale(c, "/live/track/get/arm", 0, True)
            assert c.ask_tracks("/live/track/get/arm", [0]) == {0: [False]}
            stale(c, "/live/track/get/available_input_routing_types", 0, "plume")
            assert "plume" not in c.ask("/live/track/get/available_input_routing_types", 0)

    def test_a_busy_reply_port_is_a_plain_message(self, live):
        fake = live()
        with client_for(fake):
            with pytest.raises(ableton.ReplyPortBusy, match=str(fake.reply_port)):
                Client(fake.port, fake.reply_port).open()

    def test_without_the_reply_port_a_question_is_not_sent(self, live):
        fake = live()
        c = Client(fake.port, fake.reply_port)
        assert c.ask("/live/song/get/track_names") is None
        c.close()
        assert fake.live_messages == []


# ------------------------------------------------------------- check

class TestCheck:
    def test_when_nothing_answers_it_names_what_is_missing(self, live):
        fake = live(silent=True)
        with client_for(fake, timeout=0.2) as c:
            payload, human, code = ableton.check(c)
        assert code == 1 and payload["answers"] is False and payload["ready"] is False
        assert f"AbletonOSC did not answer on port {fake.port}" in human
        assert "Open Ableton Live" in human and "Control Surface" in human
        assert ableton.UPSTREAM_URL in human
        for name in BAND:
            assert name in human
        assert payload["missing"] == BAND

    def test_it_only_reads(self, live):
        for fake in (live(), live(silent=True), live(["Plume Bass", "Guitar"])):
            with client_for(fake, timeout=0.2) as c:
                ableton.check(c)
            assert fake.live_messages and fake.changes == []
            assert not fake.is_playing and not fake.record_mode

    def test_it_says_which_tracks_are_there_and_which_are_missing(self, live):
        fake = live(["Guitar", "Plume Bass", "Plume Drums"])
        with client_for(fake) as c:
            payload, human, code = ableton.check(c)
        assert payload["answers"] and payload["live_version"] == "12.1"
        assert payload["missing"] == ["Plume Keys", "Plume Lead", "Plume Arp",
                                      "Plume Shimmer", "Plume Sub", "Plume Other"]
        assert "Missing tracks: Plume Keys, Plume Lead" in human
        assert "add a MIDI track" in human
        rows = {r["part"]: r for r in payload["tracks"]}
        assert rows["bass"]["index"] == 1 and rows["bass"]["channel"] == 1
        assert rows["drums"]["index"] == 2 and rows["drums"]["channel"] == 10
        assert rows["keys"]["index"] is None
        assert "Plume Bass     track 2, channel 1" in human
        assert code == 0                               # something to record into

    def test_a_set_with_none_of_the_tracks_is_not_ready(self, live):
        fake = live(["Guitar", "Vocals"])
        with client_for(fake) as c:
            payload, human, code = ableton.check(c)
        assert code == 1 and payload["missing"] == BAND and not payload["ready"]

    def test_a_port_that_is_not_there_yet_gets_its_next_step(self, live):
        fake = live(port_after=None)
        with client_for(fake) as c:
            payload, human, code = ableton.check(c)
        assert payload["midi_port_listed"] is False
        assert "The MIDI port 'plume' is not among Live's inputs" in human
        assert "--midi-out" in human and "turn Track on" in human
        assert "Ready" not in human and code == 0

    def test_a_near_name_is_offered(self, live):
        fake = live(port="Plume Bus 1")
        with client_for(fake) as c:
            _, human, _ = ableton.check(c)
        assert "Live lists 'Plume Bus 1'; pass one with --port" in human

    def test_everything_there_reads_ready(self, live):
        fake = live()
        with client_for(fake) as c:
            payload, human, code = ableton.check(c)
        assert code == 0 and payload["ready"] and payload["midi_port_listed"]
        assert human.splitlines()[-1].startswith("Ready")

    def test_an_audio_track_with_the_name_is_called_out(self, live):
        fake = live([Track("Plume Bass", midi=False), "Plume Drums"])
        with client_for(fake) as c:
            payload, human, code = ableton.check(c)
        assert "Not MIDI tracks: Plume Bass" in human and code == 1

    def test_two_tracks_with_one_name(self, live):
        fake = live(["Plume Bass", "Plume Bass"])
        with client_for(fake) as c:
            _, human, _ = ableton.check(c)
        assert "2 tracks with this name; plume uses the first" in human

    def test_renamed_tracks_are_looked_for_by_their_new_names(self, live):
        fake = live(["Kit"])
        with client_for(fake) as c:
            payload, human, _ = ableton.check(c, ableton.parse_tracks(["drums=Kit"]))
        assert "Kit" not in payload["missing"] and "Plume Drums" not in human


# ------------------------------------------------------------- start

def recorded_safely(fake) -> bool:
    """The one rule: a recording never starts before the end of what is there."""
    return all(at >= fake.end for at in fake.recorded_from)


def recorded_on_the_right_inputs(fake, port="plume") -> bool:
    """Every track armed when a recording started is one of plume's, on plume's port
    and its own channel."""
    want = {DEFAULT_TRACKS[r]: (port, f"Ch. {n}") for r, n in ableton.channels().items()}
    return all(want.get(name) == (routing, channel)
               for armed in fake.recorded_on for name, routing, channel in armed)


class TestStart:
    def test_an_empty_set_records_from_the_top(self, live):
        fake = live()
        payload, human, code = run_start(fake)
        assert code == 0 and payload["recording"] and payload["beat"] == 0.0
        assert fake.recorded_from == [0.0] and fake.is_playing and fake.record_mode
        assert "recording the take from beat 0" in human
        assert "plume ableton stop" in human

    def test_it_records_after_everything_already_there(self, live):
        fake = live([Track("Guitar", [(0, 64)]), Track("Plume Bass", [(0, 32), (40, 21.5)]),
                     "Plume Drums"])
        payload, _, code = run_start(fake)
        assert code == 0 and fake.end == 64
        assert fake.recorded_from == [68.0] and payload["beat"] == 68.0

    def test_each_track_gets_the_port_its_channel_and_is_armed(self, live):
        fake = live(["Guitar", *BAND])
        run_start(fake)
        chans = ableton.channels()
        for role in ROLES:
            t = next(t for t in fake.tracks if t.name == DEFAULT_TRACKS[role])
            assert (t.routing, t.channel, t.arm, t.monitoring) == (
                "plume", f"Ch. {chans[role]}", True, 0)
        guitar = fake.tracks[0]
        assert (guitar.routing, guitar.arm) == ("All Ins", False)   # not plume's: untouched
        assert fake.metronome is False

    def test_a_metronome_left_off_is_said(self, live):
        fake = live()
        payload, human, code = run_start(fake)
        assert code == 0 and fake.metronome is False and payload["metronome_was_on"]
        assert "metronome is off for the take and stays off" in human

    def test_a_metronome_already_off_is_not_mentioned(self, live):
        fake = live()
        fake.metronome = False
        payload, human, code = run_start(fake)
        assert code == 0 and "metronome" not in human

    def test_a_take_that_does_not_record_puts_the_metronome_back(self, live):
        fake = live(wont_record=True)
        _, _, code = run_start(fake)
        assert code == 1 and fake.metronome is True

    def test_tempo_is_never_set(self, live):
        fake = live()
        run_start(fake)
        assert not any("tempo" in a for a, _ in fake.log)

    def test_a_playhead_that_does_not_move_means_no_recording(self, live):
        fake = live([Track("Plume Bass", [(0, 64)])], stuck_playhead=True)
        payload, human, code = run_start(fake)
        assert code == 1 and not payload["recording"]
        assert "not recording" in human and "had to be at beat 68" in human
        assert fake.recorded_from == [] and not fake.is_playing and not fake.record_mode
        assert fake.sent("/live/song/continue_playing") == []
        assert not any(t.arm for t in fake.tracks)

    def test_a_playhead_live_holds_short_of_the_last_clip_means_no_recording(self, live):
        fake = live([Track("Plume Bass", [(0, 64)])], song_length=40.0)
        payload, _, code = run_start(fake)
        assert code == 1 and fake.recorded_from == [] and not fake.is_playing

    def test_a_playhead_that_lands_somewhere_else_means_no_recording(self, live):
        fake = live([Track("Plume Bass", [(0, 64)])], playhead_lands=3.0)
        _, human, code = run_start(fake)                # past the clips, but not where put
        assert code == 1 and "is at beat 71 and had to be at beat 68" in human
        assert fake.recorded_from == [] and not fake.is_playing

    def test_a_playhead_just_inside_the_last_clip_means_no_recording(self, live):
        fake = live([Track("Plume Bass", [(0, 64)])], song_length=64.0,
                    playhead_lands=-0.5)                # within the slack, but before the end
        _, _, code = run_start(fake)
        assert code == 1 and fake.recorded_from == [] and not fake.is_playing

    def test_a_short_song_length_still_lands_after_the_last_clip(self, live):
        fake = live([Track("Plume Bass", [(0, 64)])], song_length=66.0)
        _, _, code = run_start(fake)
        assert code == 0 and fake.recorded_from == [65.5]

    @pytest.mark.parametrize("deaf", [
        "/live/track/get/arrangement_clips/start_time",
        "/live/track/get/arrangement_clips/length",
        "/live/song/get/song_length",
        "/live/song/get/current_song_time",
        "/live/song/get/is_playing",
    ])
    def test_a_missing_answer_means_no_recording(self, live, deaf):
        fake = live([Track("Plume Bass", [(0, 64)]), "Plume Drums"], deaf=[deaf])
        payload, human, code = run_start(fake)
        assert code == 1 and not payload["recording"] and "not recording" in human
        assert fake.recorded_from == [] and not fake.is_playing
        assert fake.sent("/live/song/continue_playing") == []

    @pytest.mark.parametrize("kw,said", [
        ({"loop": (0.0, 256.0)}, "the arrangement loop is on"),
        ({"loop": (60.0, 8.0)}, "the arrangement loop is on"),
        ({"punch_in": True}, "punch in is on"),
        ({"punch_out": True}, "punch out is on"),
        ({"loop": (0.0, 256.0), "punch_in": True}, "the arrangement loop and punch in are on"),
    ])
    def test_a_loop_or_punch_that_is_on_means_no_recording(self, live, kw, said):
        """A loop over the last clip sends the playhead back over it mid-take."""
        fake = live([Track("Plume Bass", [(0, 64)]), "Plume Drums"], **kw)
        payload, human, code = run_start(fake)
        assert code == 1 and not payload["recording"] and said in human
        assert ("turn them off" if len(payload["held_on"]) > 1 else "turn it off") in human
        assert payload["held_on"]
        assert fake.recorded_from == [] and fake.changes == []    # the set is untouched
        assert fake.loop == kw.get("loop") and fake.punch_in == kw.get("punch_in", False)

    def test_the_loop_check_has_teeth(self, live):
        """The fake records over earlier clips when told to record with a loop on."""
        fake = live([Track("Plume Bass", [(0, 64)])], loop=(0.0, 256.0))
        with client_for(fake) as c:
            c.tell("/live/song/set/current_song_time", 68.0)
            c.tell("/live/song/set/record_mode", 1)
            c.tell("/live/song/continue_playing")
            assert c.ask("/live/song/get/is_playing") == [True]
        assert 68.0 in fake.recorded_from and not recorded_safely(fake)

    @pytest.mark.parametrize("deaf", ["/live/song/get/loop", "/live/song/get/punch_in",
                                      "/live/song/get/punch_out"])
    def test_no_answer_about_the_loop_means_no_recording(self, live, deaf):
        fake = live([Track("Plume Bass", [(0, 64)])], deaf=[deaf])
        with client_for(fake, timeout=0.2) as c:
            payload, human, code = ableton.start(c, sleep=no_sleep)
        assert code == 1 and "loop and punch" in human
        assert fake.recorded_from == [] and fake.changes == []

    def test_another_armed_track_is_named(self, live):
        fake = live(["Guitar", "Vocals", *BAND])
        fake.tracks[0].arm = True
        payload, human, code = run_start(fake)
        assert code == 0 and payload["also_armed"] == ["Guitar"]
        assert "Also armed in Live, so also recording: Guitar." in human
        assert "Vocals" not in human and fake.tracks[0].arm is True

    def test_no_other_armed_track_no_line(self, live):
        fake = live(["Guitar", *BAND])
        payload, human, code = run_start(fake)
        assert code == 0 and "also_armed" not in payload and "Also armed" not in human

    def test_every_track_is_set_to_monitor_in(self, live):
        fake = live()
        run_start(fake)
        sent = fake.sent("/live/track/set/current_monitoring_state")
        assert sorted(sent) == [[i, 0] for i in range(len(BAND))]
        assert all(t.monitoring == 0 for t in fake.tracks)

    def test_two_tracks_on_the_wrong_channel_are_both_disarmed(self, live):
        fake = live(wont_route=["Plume Bass", "Plume Lead"])
        payload, human, code = run_start(fake)
        assert code == 0 and fake.record_mode
        for name in ("Plume Bass", "Plume Lead"):
            assert next(t for t in fake.tracks if t.name == name).arm is False
        disarmed = [v for v in fake.sent("/live/track/set/arm") if v[1] == 0]
        assert sorted(disarmed) == [[1, 0], [3, 0]]
        assert recorded_on_the_right_inputs(fake)
        assert len(fake.recorded_on[0]) == len(BAND) - 2

    def test_a_live_that_is_already_playing_is_left_alone(self, live):
        fake = live(playing=True)
        _, human, code = run_start(fake)
        assert code == 1 and "already playing" in human and fake.changes == []

    def test_when_nothing_answers_nothing_is_changed(self, live):
        fake = live(silent=True)
        with client_for(fake, timeout=0.2) as c:
            payload, human, code = ableton.start(c, sleep=no_sleep)
        assert code == 1 and "AbletonOSC did not answer" in human and fake.changes == []

    def test_a_set_with_none_of_the_tracks(self, live):
        fake = live(["Guitar"])
        _, human, code = run_start(fake)
        assert code == 1 and "none of plume's tracks" in human
        assert "Plume Drums" in human and fake.changes == []

    def test_missing_tracks_are_named_and_the_rest_record(self, live):
        fake = live(["Plume Bass", "Plume Drums"])
        payload, human, code = run_start(fake)
        assert code == 0 and "on Plume Drums, Plume Bass." in human
        assert "Missing tracks: Plume Keys" in human
        assert payload["missing"][0] == "Plume Keys"

    def test_it_waits_for_the_port_then_records(self, live):
        fake = live(port_after=3)
        said, naps = [], []
        payload, _, code = run_start(fake, sleep=naps.append, say=said.append)
        assert code == 0 and fake.recorded_from == [0.0]
        assert naps.count(ableton.PORT_POLL_S) == 3
        assert len(said) == 1 and "Waiting up to 30 s for the MIDI port 'plume'" in said[0]

    def test_a_port_that_never_comes_is_a_plain_message_and_no_recording(self, live):
        fake = live(port_after=None)
        now = [0.0]
        with client_for(fake, clock=lambda: now[0]) as c:
            # Each nap is the poll; the clock only moves when plume waits.
            payload, human, code = ableton.start(
                c, wait_s=2.0, sleep=lambda s: now.__setitem__(0, now[0] + s))
        assert code == 1 and "did not show up in Live within 2 s" in human
        assert "--midi-out" in human and fake.changes == []

    def test_a_track_that_will_not_arm_is_named(self, live):
        fake = live(wont_arm=["Plume Sub"])
        payload, human, code = run_start(fake)
        assert code == 0 and "Not recording on Plume Sub" in human
        assert "Plume Sub" not in human.splitlines()[0]
        assert "Plume Sub" not in [name for name, _, _ in fake.recorded_on[0]]

    def test_a_track_that_arms_without_its_channel_is_disarmed_and_named(self, live):
        fake = live(wont_route=["Plume Bass"])
        payload, human, code = run_start(fake)
        bass = next(t for t in fake.tracks if t.name == "Plume Bass")
        assert code == 0 and fake.is_playing and fake.record_mode
        assert (bass.routing, bass.channel) == ("plume", "All Channels")
        assert bass.arm is False                       # it armed, and was disarmed again
        assert [1, 1] in fake.sent("/live/track/set/arm")
        assert [1, 0] in fake.sent("/live/track/set/arm")
        assert "Not recording on Plume Bass" in human and "disarmed" in human
        assert "Plume Bass" not in human.splitlines()[0]
        assert sorted(n for n, _, _ in fake.recorded_on[0]) == sorted(
            n for n in BAND if n != "Plume Bass")
        assert recorded_on_the_right_inputs(fake)
        assert [t["armed"] for t in payload["tracks"] if t["name"] == "Plume Bass"] == [
            False]

    def test_a_track_that_stays_armed_on_the_wrong_input_means_no_recording(self, live):
        fake = live(wont_route=["Plume Bass"], wont_disarm=["Plume Bass"])
        payload, human, code = run_start(fake)
        assert code == 1 and not payload["recording"]
        assert payload["not_disarmed"] == ["Plume Bass"]
        assert "Plume Bass is disarmed" in human and "not recording" in human
        assert fake.recorded_from == [] and not fake.is_playing and not fake.record_mode

    def test_no_answer_about_a_disarm_means_no_recording(self, live):
        """The arm question is answered once, then not again: the disarm of the track
        that kept the wrong channel cannot be confirmed."""
        fake = live(wont_route=["Plume Bass"])
        handle, asked = fake._handle, []

        def once(address, v):
            if address == "/live/track/get/arm":
                asked.append(v[0])
                if len(asked) > len(BAND):
                    return None
            return handle(address, v)

        fake._handle = once
        with client_for(fake, timeout=0.2) as c:
            payload, human, code = ableton.start(c, sleep=no_sleep)
        assert code == 1 and payload["not_disarmed"] == ["Plume Bass"]
        assert fake.recorded_from == [] and not fake.is_playing

    def test_the_right_inputs_check_has_teeth(self, live):
        """The check fails for a Live that records with a track on the wrong input."""
        fake = live(["Plume Bass"])
        with client_for(fake) as c:
            c.tell("/live/track/set/input_routing_type", 0, "plume")
            c.tell("/live/track/set/arm", 0, 1)
            c.tell("/live/song/set/record_mode", 1)
            c.tell("/live/song/continue_playing")
            assert c.ask("/live/song/get/is_playing") == [True]
        assert fake.recorded_on == [[("Plume Bass", "plume", "All Channels")]]
        assert not recorded_on_the_right_inputs(fake)

    def test_no_track_armed_means_no_recording(self, live):
        fake = live(wont_arm=BAND)
        _, human, code = run_start(fake)
        assert code == 1 and fake.recorded_from == [] and not fake.is_playing

    def test_a_live_that_does_not_go_into_record_is_stopped_again(self, live):
        fake = live(wont_record=True)
        payload, human, code = run_start(fake)
        assert code == 1 and "did not confirm" in human
        assert not fake.is_playing and fake.recorded_from == []

    def test_another_port_name(self, live):
        fake = live(port="Loop Bus 1")
        _, _, code = run_start(fake, port_name="Loop Bus 1")
        assert code == 0 and fake.tracks[0].routing == "Loop Bus 1"

    def test_whatever_the_set_and_whatever_goes_wrong_no_take_is_recorded_over(self, live):
        """Many random sets and faults.  Each either records at or after the end of
        every clip, or does not record."""
        rng = random.Random(20261127)
        knobs = ["/live/track/get/arrangement_clips/start_time",
                 "/live/track/get/arrangement_clips/length", "/live/song/get/song_length",
                 "/live/song/get/current_song_time", "/live/track/get/arm",
                 "/live/song/get/loop", "/live/song/get/punch_in"]
        outcomes = {0: 0, 1: 0}
        for _ in range(60):
            tracks = []
            for name in rng.sample(BAND + ["Guitar", "Vocals", "Pad"], rng.randint(1, 9)):
                clips, at = [], 0.0
                for _ in range(rng.randint(0, 3)):
                    at += rng.choice([0, 0.25, 4, 17.5])
                    n = rng.choice([0.5, 4, 31.75, 128])
                    clips.append((at, n))
                    at += n
                tracks.append(Track(name, clips))
            end = max((a + n for t in tracks for a, n in t.clips), default=0.0)
            fault = rng.random()
            kw = {}
            if fault < 0.2:
                kw["stuck_playhead"] = True
            elif fault < 0.4:
                kw["song_length"] = max(0.0, end + rng.choice([-40, -1, 0, 0.25, 2]))
            elif fault < 0.6:
                kw["deaf"] = [rng.choice(knobs)]
            elif fault < 0.7:
                kw["wont_route"] = rng.sample(BAND, rng.randint(1, 3))
                kw["wont_disarm"] = rng.sample(kw["wont_route"], rng.randint(0, 1))
            elif fault < 0.85:
                kw["loop"] = (rng.choice([0.0, 4.0, end]), rng.choice([4.0, 64.0, 512.0]))
                kw["punch_in"] = rng.random() < 0.3
            fake = live(tracks, **kw)
            with client_for(fake, timeout=0.15) as c:
                payload, _, code = ableton.start(c, sleep=no_sleep)
            outcomes[code] += 1
            assert recorded_safely(fake), (tracks, kw)
            assert recorded_on_the_right_inputs(fake), (tracks, kw)
            assert payload["recording"] == bool(fake.recorded_from) == (code == 0)
            if code:
                assert not fake.is_playing and not fake.record_mode
            fake.close()
        assert outcomes[0] >= 10 and outcomes[1] >= 10     # both happened: the test has teeth

    def test_the_rule_has_teeth(self, live):
        """The check above fails for a Live that was told to record too early."""
        fake = live([Track("Plume Bass", [(0, 64)])])
        with client_for(fake) as c:
            c.tell("/live/song/set/current_song_time", 8.0)
            c.tell("/live/song/set/record_mode", 1)
            c.tell("/live/song/continue_playing")
            assert c.ask("/live/song/get/is_playing") == [True]
        assert not recorded_safely(fake)


# ------------------------------------------------------------- stop

class TestStop:
    def test_it_stops_a_recording(self, live):
        fake = live()
        run_start(fake)
        with client_for(fake) as c:
            payload, human, code = ableton.stop(c)
        assert code == 0 and payload["confirmed"] and human == "Ableton: recording stopped."
        assert not fake.is_playing and not fake.record_mode

    def test_it_still_stops_when_the_reply_port_is_taken(self, live):
        fake = live()
        run_start(fake)
        with client_for(fake):                         # someone else holds the reply port
            c = Client(fake.port, fake.reply_port)
            payload, human, code = ableton.stop(c)
            c.close()
        assert code == 0 and not payload["confirmed"] and "could not hear" in human
        assert not fake.is_playing and not fake.record_mode

    def test_when_nothing_answers_it_says_so(self, live):
        fake = live(silent=True)
        with client_for(fake, timeout=0.2) as c:
            _, human, code = ableton.stop(c)
        assert code == 1 and "did not answer" in human
        assert [a for a, _ in fake.changes] == ["/live/song/stop_playing",
                                                "/live/song/set/record_mode"]


# ------------------------------------------------------------- the command line

class TestCli:
    @pytest.fixture
    def nobody_at_the_terminal(self, monkeypatch):
        monkeypatch.delenv(realtime.AUDIO_CONSENT_ENV, raising=False)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)

    @pytest.fixture
    def someone_said_yes(self, monkeypatch):
        monkeypatch.setattr(ableton, "_transport_allowed", lambda: (True, ""))
        monkeypatch.setattr(ableton, "SETTLE_S", 0.0)

    def test_check_names_what_is_missing_when_nothing_answers(self, live, capsys,
                                                               monkeypatch):
        monkeypatch.setattr(ableton, "ASK_TIMEOUT_S", 0.2)
        fake = live(silent=True)
        assert main(fake, "check") == 1
        out = capsys.readouterr().out
        assert "AbletonOSC did not answer" in out and "Plume Drums" in out
        assert fake.changes == []

    def test_check_as_json(self, live, capsys):
        import json
        fake = live(["Plume Bass"])
        assert main(fake, "check", "--json") == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["answers"] and "Plume Drums" in doc["missing"]

    def test_start_with_no_one_at_the_terminal_sends_nothing(self, live, capsys,
                                                              nobody_at_the_terminal):
        fake = live()
        assert main(fake, "start") == 1
        err = capsys.readouterr().err
        assert "refusing to start Live's transport" in err
        assert realtime.AUDIO_CONSENT_ENV in err
        assert fake.live_messages == []

    def test_an_explicit_no_beats_a_terminal(self, live, capsys, monkeypatch):
        monkeypatch.setenv(realtime.AUDIO_CONSENT_ENV, "0")
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
        fake = live()
        assert main(fake, "start") == 1
        assert fake.live_messages == []

    def test_check_and_stop_need_no_consent(self, live, capsys, nobody_at_the_terminal):
        fake = live()
        assert main(fake, "check") == 0
        assert main(fake, "stop") == 0
        assert "recording stopped" in capsys.readouterr().out

    def test_the_cli_refuses_two_parts_on_one_track_before_sending(
            self, live, capsys, someone_said_yes):
        fake = live()
        assert main(fake, "start", "--track", "keys=Plume Bass") != 0
        captured = capsys.readouterr()
        assert "track of its own" in captured.err + captured.out
        assert fake.live_messages == [] and fake.recorded_from == []

    def test_start_then_stop(self, live, capsys, someone_said_yes):
        fake = live(["Guitar", "Kit", "Plume Bass"])
        assert main(fake, "start", "--track", "drums=Kit") == 0
        out = capsys.readouterr().out
        assert "recording the take from beat 0 on Kit, Plume Bass." in out
        assert fake.tracks[1].channel == "Ch. 10" and fake.recorded_from == [0.0]
        assert main(fake, "stop") == 0
        assert not fake.is_playing

    def test_start_with_a_busy_reply_port_changes_nothing(self, live, capsys,
                                                          someone_said_yes):
        fake = live()
        with client_for(fake):
            assert main(fake, "start") == 1
        assert "another program is using UDP port" in capsys.readouterr().err
        assert fake.live_messages == []

    def test_a_bad_track_flag(self, live, capsys):
        fake = live()
        assert main(fake, "check", "--track", "tuba=Low") == 1
        assert "PART=NAME" in capsys.readouterr().err and fake.live_messages == []


def test_nothing_rig_specific_is_in_the_module():
    """The module is for anyone's machine: no gear, no shell, no home paths."""
    src = Path(ableton.__file__).read_text().lower()
    for word in ("system_profiler", "bluetooth", "zsh", "~/", "expanduser", "subprocess",
                 "pythonosc"):
        assert word not in src


class TestOnlyLiveIsHeard:
    """The reply port is open to every local program.  Only AbletonOSC's own address
    counts: anything else sending there is dropped before it is read."""

    def test_a_forged_error_from_another_sender_is_not_taken(self, live):
        """Fails without the sender check: the forged error lands in ``errors``."""
        fake = live()
        with client_for(fake) as c:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.sendto(ableton.encode(ableton.ERROR_ADDRESS, "forged"),
                         (LOOPBACK, fake.reply_port))
            assert select.select([c._in], [], [], 2.0)[0], "the forged datagram never came"
            assert c.ask("/live/song/get/is_playing") == [False]
            assert c.errors == []

    def test_a_forged_answer_mid_question_is_not_taken(self, live):
        fake = live()
        with client_for(fake) as c:
            real = c._in
            forged = ableton.encode("/live/song/get/is_playing", True)
            honest = ableton.encode("/live/song/get/is_playing", False)

            OTHER_LOOPBACK = LOOPBACK.rsplit(".", 1)[0] + ".2"  # another loopback sender

            class Inbox:
                """Hands out a forged answer first, then the real one."""
                queue = [(forged, (LOOPBACK, fake.reply_port + 1)),
                         (forged, (OTHER_LOOPBACK, fake.port)),
                         (honest, (LOOPBACK, fake.port))]

                def settimeout(self, _t):
                    pass

                def recvfrom(self, _n):
                    if not self.queue:
                        raise socket.timeout
                    return self.queue.pop(0)

            c._in = Inbox()
            try:
                assert [m for m in c._replies(1.0)] == [("/live/song/get/is_playing", [False])]
            finally:
                c._in = real
