"""On POSIX the session folder and the cue socket must belong to this user.

On Linux they sit in /tmp, which every user can write to, so whoever makes a path
first owns it.  These tests stand in for "another user" by changing what
``os.getuid`` returns, or what ``os.fstat`` reports, in tmp folders only.  No test
here touches the real temp folder's plume paths, opens a socket, or plays a note.
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plume import realtime  # noqa: E402

posix_only = pytest.mark.skipif(not hasattr(os, "getuid"), reason="needs POSIX uids")


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A session folder path in tmp that does not exist yet."""
    d = tmp_path / "plume-sessions"
    monkeypatch.setenv(realtime.SESSION_DIR_ENV, str(d))
    monkeypatch.setattr(realtime, "_WARNED", set())
    return d


def _someone_else(monkeypatch):
    other = os.getuid() + 1
    monkeypatch.setattr(realtime.os, "getuid", lambda: other)
    return other


def _write_record(d: Path, pid: int) -> Path:
    d.mkdir(mode=0o700, exist_ok=True)
    p = d / f"{pid}.json"
    p.write_text(json.dumps({"pid": pid, "kind": "lead", "started_at": 1.0}))
    return p


@posix_only
class TestSessionFolder:
    def test_a_new_folder_is_made_private(self, registry):
        assert realtime.register_session(kind="lead") is not None
        st = os.stat(registry)
        assert stat.S_IMODE(st.st_mode) == 0o700
        assert st.st_uid == os.getuid()
        assert [r.pid for r in realtime.list_sessions(prune=False)] == [os.getpid()]

    def test_a_folder_another_user_owns_is_refused_out_loud(self, registry, monkeypatch, capsys):
        """Fails if the ownership check is removed: the record would be written and listed."""
        _write_record(registry, os.getpid())
        other = _someone_else(monkeypatch)
        assert realtime.register_session(kind="lead") is None
        assert realtime.list_sessions(prune=False) == []
        err = capsys.readouterr().err
        assert "belongs to another user" in err and f"uid {os.stat(registry).st_uid}" in err
        assert realtime.SESSION_DIR_ENV in err
        assert other != os.stat(registry).st_uid

    def test_the_refusal_is_said_once(self, registry, monkeypatch, capsys):
        registry.mkdir(mode=0o700)
        _someone_else(monkeypatch)
        for _ in range(3):
            realtime.list_sessions()
        assert capsys.readouterr().err.count("belongs to another user") == 1

    def test_a_loose_folder_of_ours_is_tightened(self, registry):
        registry.mkdir()
        os.chmod(registry, 0o777)
        assert realtime.register_session(kind="lead") is not None
        assert stat.S_IMODE(os.stat(registry).st_mode) == 0o700

    def test_a_loose_folder_that_cannot_be_tightened_is_refused(self, registry, monkeypatch, capsys):
        registry.mkdir()
        os.chmod(registry, 0o777)
        monkeypatch.setattr(realtime.os, "chmod", lambda *a, **k: None)
        try:
            assert realtime.register_session(kind="lead") is None
            assert "open to other users" in capsys.readouterr().err
        finally:
            os.chmod(registry, 0o700)

    def test_a_file_where_the_folder_should_be_is_refused(self, registry, capsys):
        registry.write_text("not a folder")
        assert realtime.register_session(kind="lead") is None
        assert realtime.list_sessions() == []
        assert "is not a folder" in capsys.readouterr().err

    def test_a_symlink_another_user_planted_is_refused(self, registry, tmp_path, monkeypatch, capsys):
        real = tmp_path / "theirs"
        real.mkdir(mode=0o700)
        registry.symlink_to(real)
        # The link and its target both read as someone else's.
        _someone_else(monkeypatch)
        assert realtime.register_session(kind="lead") is None
        assert "belongs to another user" in capsys.readouterr().err
        assert list(real.iterdir()) == []

    def test_no_folder_yet_lists_nothing_quietly(self, registry, capsys):
        assert realtime.list_sessions() == []
        assert capsys.readouterr().err == ""

    def test_without_uids_the_old_behaviour_holds(self, registry, monkeypatch):
        """Windows has no uids: the folder is used as it always was."""
        _someone_else(monkeypatch)
        monkeypatch.setattr(realtime, "_checks_owner", lambda: False)
        assert realtime.register_session(kind="lead") is not None
        assert [r.pid for r in realtime.list_sessions(prune=False)] == [os.getpid()]


@posix_only
class TestSessionRecords:
    def test_our_record_is_listed(self, registry):
        _write_record(registry, os.getpid())
        assert [r.pid for r in realtime.list_sessions(prune=False)] == [os.getpid()]

    def test_a_record_another_user_owns_is_skipped_and_left(self, registry, monkeypatch):
        """Fails if the per-record check is removed: the record would be listed."""
        rec = _write_record(registry, os.getpid())
        real_fstat = os.fstat

        def theirs(fd):
            st = real_fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return st
            fields = list(st[:10])
            fields[4] = st.st_uid + 1          # st_uid
            return os.stat_result(fields)

        monkeypatch.setattr(realtime.os, "fstat", theirs)
        assert realtime.list_sessions(prune=True) == []
        assert rec.exists()


@posix_only
class TestCueSocketOwner:
    def test_a_path_another_user_owns_is_not_bound(self, tmp_path, monkeypatch):
        """Fails if the check is removed: the server would take the path over."""
        p = tmp_path / "cue"
        p.write_text("{}")
        _someone_else(monkeypatch)
        server = realtime.CueServer(str(p), transport="tcp")
        with pytest.raises(realtime.RealtimeError, match="belongs to another user"):
            server.start()
        assert p.read_text() == "{}"

    def test_a_client_refuses_a_path_another_user_owns(self, tmp_path, monkeypatch):
        p = tmp_path / "cue"
        p.write_text(json.dumps({"port": 9, "token": "0" * 64, "pid": 1}))
        _someone_else(monkeypatch)
        with pytest.raises(realtime.RealtimeError, match="belongs to another user"):
            realtime.send_status(socket_path=str(p), timeout=0.1)

    def test_our_own_path_is_not_refused(self, tmp_path):
        p = tmp_path / "cue"
        p.write_text("{}")
        realtime._refuse_foreign_path(str(p))      # no raise

    def test_the_default_paths_are_unchanged(self, monkeypatch):
        import tempfile

        monkeypatch.delenv(realtime.SOCKET_ENV, raising=False)
        monkeypatch.delenv(realtime.SESSION_DIR_ENV, raising=False)
        tmp = Path(tempfile.gettempdir())
        assert realtime.default_socket_path() == str(tmp / "plume-live.sock")
        assert realtime.session_dir() == tmp / "plume-sessions"
