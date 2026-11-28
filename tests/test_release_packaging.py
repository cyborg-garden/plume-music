"""The release build's own pieces: the archive script, the bundle's entry point, and
the rule that only a pushed tag reaches the draft release.

Nothing here builds a bundle or opens a device.  The build itself is proved by the
release workflow, which runs the self-check inside each unpacked archive.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, PACKAGING / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def archive():
    return _load("archive")


def _built(tmp_path: Path) -> Path:
    folder = tmp_path / "Plume"
    (folder / "_internal" / "plume").mkdir(parents=True)
    program = folder / "plume"
    program.write_bytes(b"#!/bin/sh\necho hi\n")
    program.chmod(0o755)
    (folder / "_internal" / "plume" / "style.json").write_text("{}", encoding="utf-8")
    return folder


@pytest.mark.parametrize("fmt", ["tar.gz", "zip"])
def test_pack_then_unpack_gives_the_same_folder(archive, tmp_path, fmt):
    built = _built(tmp_path)
    packed = archive.pack(built, "plume-1.2.3-test", tmp_path / "out", fmt)
    assert packed.name == f"plume-1.2.3-test.{fmt}"
    line = (packed.parent / f"{packed.name}.sha256").read_text(encoding="utf-8")
    assert re.fullmatch(rf"[0-9a-f]{{64}}  {re.escape(packed.name)}\n", line)
    assert line.split()[0] == archive.sha256_of(packed)

    top = archive.unpack(packed, tmp_path / "check")
    assert top.name == "plume-1.2.3-test"
    assert (top / "plume").read_bytes() == (built / "plume").read_bytes()
    assert (top / "_internal" / "plume" / "style.json").is_file()
    if fmt == "tar.gz" and os.name != "nt":
        assert os.access(top / "plume", os.X_OK), "the program lost its execute bit"


@pytest.mark.skipif(os.name == "nt", reason="links in a Windows build are not used")
def test_a_tar_keeps_the_bundles_links(archive, tmp_path):
    built = _built(tmp_path)
    (built / "_internal" / "link.json").symlink_to(Path("plume") / "style.json")
    top = archive.unpack(archive.pack(built, "p", tmp_path / "out", "tar.gz"), tmp_path / "check")
    link = top / "_internal" / "link.json"
    assert link.is_symlink() and link.read_text(encoding="utf-8") == "{}"


def test_unpack_refuses_an_archive_its_checksum_does_not_match(archive, tmp_path):
    packed = archive.pack(_built(tmp_path), "p", tmp_path / "out", "tar.gz")
    with open(packed, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        archive.unpack(packed, tmp_path / "check")
    assert not (tmp_path / "check").exists()


def test_unpack_refuses_a_checksum_file_for_another_archive(archive, tmp_path):
    packed = archive.pack(_built(tmp_path), "p", tmp_path / "out", "tar.gz")
    sums = packed.parent / f"{packed.name}.sha256"
    sums.write_text(sums.read_text(encoding="utf-8").replace(packed.name, "other.tar.gz"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not name"):
        archive.unpack(packed, tmp_path / "check")


def test_unpack_refuses_a_path_outside_its_folder(archive, tmp_path):
    bad = tmp_path / "out" / "p.tar.gz"
    bad.parent.mkdir()
    payload = tmp_path / "payload.txt"
    payload.write_text("x", encoding="utf-8")
    with tarfile.open(bad, "w:gz") as tar:
        tar.add(payload, arcname="../escaped.txt")
    archive.write_checksum(bad)
    with pytest.raises(tarfile.TarError):
        archive.unpack(bad, tmp_path / "check")
    assert not (tmp_path / "escaped.txt").exists()


def test_pack_will_not_overwrite(archive, tmp_path):
    built = _built(tmp_path)
    archive.pack(built, "p", tmp_path / "out", "zip")
    with pytest.raises(FileExistsError):
        archive.pack(built, "p", tmp_path / "out", "zip")


def test_cli_unpack_prints_a_forward_slash_path(archive, tmp_path, capsys):
    packed = archive.pack(_built(tmp_path), "p", tmp_path / "out", "zip")
    assert archive.main(["unpack", str(packed), "--into", str(tmp_path / "check")]) == 0
    printed = capsys.readouterr().out.strip()
    assert "\\" not in printed and printed.endswith("/p")


# ------------------------------------------------------------------ the entry point

@pytest.fixture
def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(PACKAGING))
    return _load("plume_entry")


def test_entry_runs_the_cli_with_arguments_and_the_page_without(entry, monkeypatch):
    from plume import childproc

    seen = []
    monkeypatch.setattr(childproc, "main", lambda args, window=None: seen.append((args, window)) or 7)
    assert entry.main(["styles", "--json"]) == 7
    assert entry.main([]) == 7
    assert seen[0][0] == ["styles", "--json"]
    assert seen[1][0] == []
    assert seen[1][1] is entry._window


def test_entry_runs_the_selfcheck_only_for_its_own_prefix(entry, monkeypatch):
    from plume import childproc

    selfcheck = _load("plume_selfcheck")
    monkeypatch.setitem(sys.modules, "plume_selfcheck", selfcheck)
    ran = []
    monkeypatch.setattr(selfcheck, "run", lambda args: ran.append(args) or 0)
    monkeypatch.setattr(childproc, "main", lambda args, window=None: pytest.fail("the CLI ran"))
    assert entry.main(["--selfcheck", "--ci"]) == 0
    assert entry.main(["--selfcheck-wait", "a", "b"]) == 0
    assert ran == [["--selfcheck", "--ci"], ["--selfcheck-wait", "a", "b"]]


def test_no_plume_verb_starts_with_the_selfcheck_prefix(entry):
    from plume import cli

    parser = cli._build_parser()
    verbs = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction").choices
    assert not [v for v in verbs if v.startswith(entry.SELFCHECK_PREFIX.lstrip("-"))]
    assert not [v for v in verbs if v.startswith("-")]


def test_the_selfcheck_children_reach_plume_through_childproc():
    text = (PACKAGING / "plume_selfcheck.py").read_text(encoding="utf-8")
    assert "childproc.plume_argv()" in text
    assert "PLUME_ALLOW_AUDIO" in text


# ------------------------------------------------------------------ the workflow

def _jobs(text: str) -> dict[str, str]:
    """Each top-level job's block of release.yml, by name."""
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([a-z][a-z0-9_-]*):\n", body)
    return dict(zip(parts[1::2], parts[2::2]))


def test_only_a_pushed_v_tag_reaches_the_draft_release():
    jobs = _jobs(WORKFLOW.read_text(encoding="utf-8"))
    assert set(jobs) == {"build", "release"}
    cond = re.search(r"(?m)^    if: (.+)$", jobs["release"]).group(1)
    assert "github.event_name == 'push'" in cond
    assert "github.ref_type == 'tag'" in cond
    assert "startsWith(github.ref, 'refs/tags/v')" in cond
    assert "||" not in cond
    assert "--draft" in jobs["release"]
    assert "gh release" not in jobs["build"]


def test_only_the_release_job_can_write():
    text = WORKFLOW.read_text(encoding="utf-8")
    head = text.split("\njobs:\n", 1)[0]
    assert re.search(r"(?m)^permissions:\n  contents: read$", head)
    jobs = _jobs(text)
    assert "write" not in jobs["build"]
    assert "contents: write" in jobs["release"]


def test_triggers_are_a_tag_a_request_and_packaging_pull_requests():
    head = WORKFLOW.read_text(encoding="utf-8").split("\njobs:\n", 1)[0]
    on = head.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
    assert re.findall(r"(?m)^  ([a-z_]+):", on) == ["push", "workflow_dispatch", "pull_request"]
    assert 'tags: ["v*"]' in on and "branches" not in on
    paths = re.findall(r'(?m)^      - "(.+)"$', on)
    assert paths == ["packaging/**", ".github/workflows/release.yml"]


def test_the_build_checks_the_unpacked_archive_with_no_audio_consent():
    build = _jobs(WORKFLOW.read_text(encoding="utf-8"))["build"]
    assert "packaging/constraints.txt" in build
    assert "--only-binary :all:" in build
    check = build.split("Self-check inside the unpacked archive", 1)[1].split("- name:", 1)[0]
    assert "unset PLUME_ALLOW_AUDIO" in check
    assert "archive.py unpack" in check
    assert "--selfcheck" in check
    assert "PLUME_ALLOW_AUDIO=" not in build
