"""Opening the page never puts the one-time link on a command line.

On Linux the browser is started with the URL in its argv, which other users can
read.  There plume writes a private launch file and opens that instead.  macOS
(osascript on stdin) and Windows (the shell) get the URL as before.  No test here
starts a browser: the browse call is a stand-in that records what it was given.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plume import gui  # noqa: E402

URL = "http://127.0.0.1:50123/auth?token=abc.def&x=<1>"


@pytest.fixture
def state(tmp_path, monkeypatch):
    d = tmp_path / "state"
    monkeypatch.setenv(gui.STATE_DIR_ENV, str(d))
    later = []
    monkeypatch.setattr(gui, "_remove_later", lambda p, delay=gui.LAUNCH_FILE_S: later.append(p))
    return d, later


def _opened(platform):
    seen = []

    def browse(target):
        seen.append(target)
        return True

    return seen, browse


def _path_of(uri: str) -> Path:
    return Path(url2pathname(urlsplit(uri).path))


@pytest.mark.parametrize("platform", ["linux", "freebsd14"])
def test_the_token_is_not_in_what_the_browser_is_given(state, platform):
    d, later = state
    seen, browse = _opened(platform)
    assert gui.open_in_browser(URL, platform=platform, browse=browse) is True
    [target] = seen
    assert "abc.def" not in target and "?" not in target
    assert target.startswith("file://")
    launch = _path_of(target)
    assert launch.parent == d and launch.name.startswith("launch-")
    assert later == [launch]


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="needs POSIX modes")
def test_the_launch_file_is_private_and_sends_the_browser_on(state):
    d, _ = state
    seen, browse = _opened("linux")
    gui.open_in_browser(URL, platform="linux", browse=browse)
    launch = _path_of(seen[0])
    assert stat.S_IMODE(os.stat(launch).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    page = launch.read_text(encoding="utf-8")
    escaped = "http://127.0.0.1:50123/auth?token=abc.def&amp;x=&lt;1&gt;"
    assert f'http-equiv="refresh" content="0;url={escaped}"' in page
    assert f'href="{escaped}"' in page
    assert "<1>" not in page


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_a_planted_symlink_is_not_written_through(state, tmp_path, monkeypatch):
    d, _ = state
    d.mkdir(mode=0o700)
    victim = tmp_path / "victim"
    victim.write_text("keep")
    (d / "launch-0000000000000000.html").symlink_to(victim)
    monkeypatch.setattr(gui.secrets, "token_hex", lambda n=16: "0" * (2 * n))
    seen, browse = _opened("linux")
    assert gui.open_in_browser(URL, platform="linux", browse=browse) is False
    assert seen == []                    # never falls back to the URL itself
    assert victim.read_text() == "keep"


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_macos_and_windows_get_the_url_as_before(state, platform):
    d, later = state
    seen, browse = _opened(platform)
    assert gui.open_in_browser(URL, platform=platform, browse=browse) is True
    assert seen == [URL]
    assert not d.exists() and later == []


def test_old_launch_files_go_at_the_next_open(state):
    d, _ = state
    d.mkdir(mode=0o700)
    old = d / "launch-old.html"
    new = d / "launch-new.html"
    other = d / "gui.json"
    for p in (old, new, other):
        p.write_text("x")
    os.utime(old, (1, 1))
    os.utime(other, (1, 1))
    seen, browse = _opened("linux")
    gui.open_in_browser(URL, platform="linux", browse=browse)
    assert not old.exists()
    assert new.exists() and other.exists()


def test_the_launch_file_is_removed_after_the_delay(tmp_path):
    p = tmp_path / "launch-x.html"
    p.write_text("x")
    gui._remove_later(p, delay=0.01)
    import time

    deadline = time.monotonic() + 2.0
    while p.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not p.exists()


def test_a_browser_that_will_not_open_still_cleans_up(state):
    _, later = state
    assert gui.open_in_browser(URL, platform="linux", browse=lambda _t: False) is False
    assert len(later) == 1
