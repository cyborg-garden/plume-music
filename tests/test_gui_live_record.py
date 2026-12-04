"""A take started from the page makes Ableton Live record, against a FAKE Live.

No test here may reach a real Ableton Live.  The guard from tests/ableton_fake.py is on for
every test: plume.daw.ableton's one send and one bind refuse anything that is not a fake
proven to live in this process.  The runner is handed a client factory aimed at that fake,
and each test counts the factory's calls and reads the fake's own log, so the fake is shown
to be what was asked.  No take starts either: the child is the fake process from
tests/test_gui_take.py.
"""
from __future__ import annotations

import threading

import pytest
from ableton_fake import FakeLive, RealHostRefused, Track, guard, prove
from conftest import wait_until
from test_gui_take import Rig

from plume import guitake
from plume.daw.ableton import DEFAULT_TRACKS, ROLES, Client

BAND = [DEFAULT_TRACKS[r] for r in ROLES]


@pytest.fixture(autouse=True)
def guarded(monkeypatch):
    return guard(monkeypatch)


@pytest.fixture
def live():
    made = []

    def make(tracks=BAND, **kw) -> FakeLive:
        fake = FakeLive(tracks, **kw)
        made.append(fake)
        prove(fake)
        return fake

    yield make
    for fake in made:
        fake.close()


@pytest.fixture
def rig(tmp_path):
    made = Rig(tmp_path / "shelf", tmp_path / "state")
    yield made
    if made.human is not None:
        made.human.close()


class Clients:
    """The factory the runner gets: every client it makes points at the fake."""

    def __init__(self, fake: FakeLive, gate: threading.Event | None = None, timeout: float = 0.4):
        self.fake = fake
        self.gate = gate
        self.timeout = timeout
        self.made: list[Client] = []

    def __call__(self) -> Client:
        if self.gate is not None:
            assert self.gate.wait(5)
        client = Client(self.fake.port, self.fake.reply_port, timeout=self.timeout)
        self.made.append(client)
        return client


def runner_for(rig, tmp_path, clients, midi="out"):
    runner = rig.runner(setup_path=lambda: tmp_path / "setup.json", midi_check=lambda: None,
                        live_client=clients)
    runner.choose_midi({"midi": midi})
    return runner


def started(runner, body):
    doc = runner.start(body)
    take = runner._take
    if take is not None and take.live is not None:
        take.live.thread.join(10)
        assert not take.live.thread.is_alive()
    return doc


def test_start_makes_live_record_and_the_takes_end_stops_it(rig, tmp_path, live, guarded):
    fake = live(BAND, song_length=0.0)
    clients = Clients(fake)
    runner = runner_for(rig, tmp_path, clients)
    started(runner, {"daw": "ableton"})
    assert "--midi-out=virtual" in rig.spawned[0]
    doc = runner.live()
    assert doc["daw"].startswith("Ableton: recording the take from beat 0 on Plume Drums, Plume Bass")
    assert "\n" not in doc["daw"]
    # The fake is what was asked, and nothing was refused on the way.
    assert len(clients.made) == 1 and fake.recorded_from == [0.0] and fake.is_playing
    assert guarded["sent"] > 0 and guarded["refused"] == 0
    assert fake.sent("/live/song/stop_playing") == []

    rig.hit_first_bar()
    rig.die(0)
    runner.tick()
    fake.settle()
    assert len(clients.made) == 2
    assert fake.sent("/live/song/stop_playing") == [[]] and not fake.is_playing and not fake.record_mode
    assert runner.live()["state"] == "done"
    runner.tick()                        # landed once, stopped once
    assert len(fake.sent("/live/song/stop_playing")) == 1
    log = (rig.state_dir / "take.log").read_text()
    assert "plume gui: Ableton: recording stopped." in log


def test_when_live_does_not_answer_the_take_plays_on_and_says_so(rig, tmp_path, live, guarded):
    fake = live(BAND, silent=True)
    clients = Clients(fake)
    runner = runner_for(rig, tmp_path, clients)
    started(runner, {"daw": "ableton"})
    doc = runner.live()
    assert doc["state"] == "starting" and rig.proc.code is None and rig.stopped == []
    assert doc["daw"] == f"Ableton: not recording. AbletonOSC did not answer on port {fake.port}."
    assert fake.sent("/live/song/get/track_names") == [[]] and guarded["refused"] == 0
    rig.die(0)
    runner.tick()
    # It never recorded, so there is nothing to stop.
    assert fake.sent("/live/song/stop_playing") == [] and len(clients.made) == 1


def test_a_refusal_is_ableton_s_own_line_and_changes_nothing(rig, tmp_path, live):
    fake = live(BAND, playing=True)
    runner = runner_for(rig, tmp_path, Clients(fake))
    started(runner, {"daw": "ableton"})
    assert runner.live()["daw"] == ("Ableton: not recording. Live is already playing. "
                                    "Stop it, then run this again.")
    assert fake.changes == [] and fake.recorded_from == []
    rig.die(0)
    runner.tick()
    assert fake.sent("/live/song/stop_playing") == []


def test_a_busy_reply_port_is_one_plain_line(rig, tmp_path, live):
    fake = live(BAND)
    holder = Client(fake.port, fake.reply_port, timeout=0.4).open()      # another program has it
    try:
        runner = runner_for(rig, tmp_path, Clients(fake))
        started(runner, {"daw": "ableton"})
        assert runner.live()["daw"] == (f"Ableton: not recording. Another program is using UDP port "
                                        f"{fake.reply_port}, where AbletonOSC sends its answers.")
        assert fake.live_messages == []
    finally:
        holder.close()


def test_a_take_that_ends_while_live_waits_for_its_port_never_moves_live(rig, tmp_path, live):
    fake = live(BAND, song_length=0.0, port_after=None)        # the port never shows up
    runner = runner_for(rig, tmp_path, Clients(fake))
    runner.start({"daw": "ableton"})
    first = runner._take.live
    assert wait_until(lambda: fake.sent("/live/track/get/available_input_routing_types"))
    rig.die(0)
    runner.tick()                        # it has ended: its start gives up at once
    assert not first.thread.is_alive()
    assert first.line == "Ableton: not recording. The take ended first."
    assert fake.changes == [] and fake.recorded_from == []


def test_a_stale_start_never_acts_on_the_next_take(rig, tmp_path, live):
    """Take A ends before its port shows up.  Take B opens the same port: only B records."""
    fake = live(BAND, song_length=0.0, port_after=None)
    clients = Clients(fake)
    runner = runner_for(rig, tmp_path, clients)
    runner.start({"daw": "ableton"})
    assert wait_until(lambda: fake.sent("/live/track/get/available_input_routing_types"))
    rig.die(0)
    runner.tick()
    fake.port_after = 0                  # B's port is there
    started(runner, {"daw": "ableton"})
    assert runner.live()["daw"].startswith("Ableton: recording the take from beat 0")
    assert fake.recorded_from == [0.0] and len(fake.sent("/live/song/continue_playing")) == 1
    assert fake.sent("/live/song/stop_playing") == []


def test_quitting_while_live_is_starting_still_stops_it(rig, tmp_path, live):
    """Play has gone out but start is still waiting to hear Live confirm it."""
    fake = live(BAND, song_length=0.0, deaf={"/live/song/get/record_mode"})
    runner = runner_for(rig, tmp_path, Clients(fake, timeout=1.0))
    runner.start({"daw": "ableton"})
    assert wait_until(lambda: fake.is_playing)
    assert runner.shutdown(timeout=5) is True
    # By the time Quit goes ahead, Live has been told to stop, not later.
    assert fake.sent("/live/song/stop_playing") and not fake.is_playing and not fake.record_mode


def test_a_quit_that_gives_up_on_the_take_still_stops_live(rig, tmp_path, live):
    fake = live(BAND, song_length=0.0)
    runner = runner_for(rig, tmp_path, Clients(fake))
    started(runner, {"daw": "ableton"})
    assert fake.is_playing
    rig.stop_hangs = True                # the take will not end
    assert runner.shutdown(timeout=0.1) is False
    fake.settle()
    assert fake.sent("/live/song/stop_playing") == [[]] and not fake.is_playing and not fake.record_mode


def test_a_stop_live_never_confirms_is_said_on_the_take(rig, tmp_path, live):
    fake = live(BAND, song_length=0.0)
    runner = runner_for(rig, tmp_path, Clients(fake))
    started(runner, {"daw": "ableton"})
    fake.deaf.add("/live/song/get/is_playing")
    rig.hit_first_bar()
    rig.die(0)
    runner.tick()
    doc = runner.live()
    assert doc["state"] == "done" and doc["note"] == guitake.LIVE_NOT_STOPPED
    assert fake.sent("/live/song/stop_playing") == [[]]


def test_other_armed_tracks_are_still_said(rig, tmp_path, live):
    fake = live([*BAND, Track("Vocals")], song_length=0.0)
    fake.tracks[-1].arm = True
    runner = runner_for(rig, tmp_path, Clients(fake))
    started(runner, {"daw": "ableton"})
    line = runner.live()["daw"]
    assert line.startswith("Ableton: recording the take from beat 0")
    assert "Also armed in Live, so also recording: Vocals." in line
    assert "plume ableton stop" not in line and "\n" not in line


@pytest.mark.parametrize("body,midi", [({"daw": "logic"}, "out"), ({"daw": "other"}, "only"),
                                       ({}, "out"), ({"daw": "ableton"}, "off")])
def test_live_is_asked_only_for_ableton_with_the_band_as_midi(rig, tmp_path, live, guarded, body, midi):
    fake = live(BAND)
    clients = Clients(fake)
    runner = runner_for(rig, tmp_path, clients, midi=midi)
    started(runner, body)
    rig.die(0)
    runner.tick()
    assert clients.made == [] and runner._take is None and guarded["sent"] == 0
    assert "daw" not in runner.live()


def test_a_midi_choice_that_cannot_be_had_asks_nothing_of_live(rig, tmp_path, live, guarded):
    fake = live(BAND)
    clients = Clients(fake)
    runner = rig.runner(setup_path=lambda: tmp_path / "setup.json", midi_check=lambda: None,
                        live_client=clients)
    runner.choose_midi({"midi": "out"})
    runner._midi_check = lambda: guitake.MIDI_NO_PORT
    started(runner, {"daw": "ableton"})
    assert clients.made == [] and guarded["sent"] == 0 and "--midi-out=virtual" not in rig.spawned[0]


@pytest.mark.parametrize("daw", ["cubase", "", 1, ["ableton"], {"id": "ableton"}])
def test_a_daw_the_page_does_not_offer_is_refused(rig, tmp_path, live, daw):
    clients = Clients(live(BAND))
    runner = runner_for(rig, tmp_path, clients)
    with pytest.raises(guitake.Refused) as err:
        runner.start({"daw": daw})
    assert err.value.status == 400 and rig.spawned == [] and clients.made == []


def test_the_real_client_does_not_run_under_pytest(rig, tmp_path, guarded):
    with pytest.raises(guitake.TakeError):
        guitake.default_live_client()
    # A runner left with the real one says it could not reach Live, and sends nothing.
    runner = rig.runner(setup_path=lambda: tmp_path / "setup.json", midi_check=lambda: None)
    runner.choose_midi({"midi": "out"})
    started(runner, {"daw": "ableton"})
    assert runner.live()["daw"] == guitake.LIVE_UNREACHED
    assert guarded == {"sent": 0, "refused": 0}


def test_the_default_ports_stay_refused_by_the_guard(guarded):
    """The guard this file leans on can fail: a client on Live's real ports is stopped."""
    c = Client()
    with pytest.raises(RealHostRefused):
        c.open()
    c.close()
    assert guarded == {"sent": 0, "refused": 1}
