"""The release build's own pieces: the archive script, the bundle's entry point, the
notices, the Mac signing script, and the rule that only a pushed tag reaches the
draft release.

Nothing here builds a bundle or opens a device.  The build itself is proved by the
release workflow, which runs the self-check inside each unpacked archive.
"""
from __future__ import annotations

import importlib.util
import os
import plistlib
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
SPEC = PACKAGING / "plume.spec"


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


def test_entry_with_no_arguments_opens_the_app(entry, monkeypatch):
    from plume import cli

    seen = []
    monkeypatch.setattr(cli, "main", lambda argv=None: seen.append(argv) or 0)
    assert entry._window() == 0
    assert seen == [["app"]]


def _as_windows(monkeypatch, name):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(Path("C:/apps/Plume") / name))


def test_only_the_windows_program_with_no_console_is_the_launcher(entry, monkeypatch):
    assert not entry.is_windowed_launcher()
    _as_windows(monkeypatch, entry.WINDOWED_EXE)
    assert entry.is_windowed_launcher()
    _as_windows(monkeypatch, entry.CONSOLE_EXE)
    assert not entry.is_windowed_launcher()
    _as_windows(monkeypatch, entry.WINDOWED_EXE)
    monkeypatch.setattr(sys, "frozen", False)
    assert not entry.is_windowed_launcher()


def test_the_two_windows_programs_have_names_windows_tells_apart(entry):
    assert entry.WINDOWED_EXE.lower() != entry.CONSOLE_EXE.lower()
    assert entry.WINDOWED_EXE == "Plume.exe"


def test_the_launcher_starts_the_console_program_with_no_window_and_waits(entry, monkeypatch):
    _as_windows(monkeypatch, entry.WINDOWED_EXE)
    calls = []

    def popen(argv, **kw):
        calls.append((argv, kw))
        return SimpleNamespace(wait=lambda: 3)

    assert entry.run_console_program(["--selfcheck-hidden-stop", "x"], popen=popen) == 3
    argv, kw = calls[0]
    assert os.path.basename(argv[0]) == entry.CONSOLE_EXE
    assert os.path.dirname(argv[0]) == os.path.dirname(sys.executable)
    assert argv[1:] == ["--selfcheck-hidden-stop", "x"]
    assert kw["creationflags"] == entry.CREATE_NO_WINDOW == 0x08000000
    assert kw["stdin"] == kw["stdout"] == kw["stderr"] == subprocess.DEVNULL
    # The console program is told who to quit after, and keeps the rest of the environment.
    assert kw["env"][entry.LAUNCHER_ENV] == str(os.getpid())
    assert {k: v for k, v in kw["env"].items() if k != entry.LAUNCHER_ENV} == {
        k: v for k, v in os.environ.items() if k != entry.LAUNCHER_ENV}


def test_the_launcher_hands_every_argument_on_and_runs_nothing_itself(entry, monkeypatch):
    from plume import childproc

    _as_windows(monkeypatch, entry.WINDOWED_EXE)
    handed = []
    monkeypatch.setattr(entry, "run_console_program", lambda args: handed.append(args) or 0)
    monkeypatch.setattr(childproc, "main", lambda args, window=None: pytest.fail("the CLI ran"))
    assert entry.main([]) == 0
    assert entry.main(["--selfcheck", "--ci"]) == 0
    assert handed == [[], ["--selfcheck", "--ci"]]


def test_no_plume_verb_starts_with_the_selfcheck_prefix(entry):
    from plume import cli

    parser = cli._build_parser()
    verbs = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction").choices
    assert not [v for v in verbs if v.startswith(entry.SELFCHECK_PREFIX)]
    assert not [v for v in verbs if v.startswith("-")]


def test_the_selfcheck_verb_goes_to_the_cli_not_the_bundle_check(entry, monkeypatch):
    from plume import childproc

    seen = []
    monkeypatch.setattr(childproc, "main", lambda args, window=None: seen.append(args) or 0)
    assert entry.main(["selfcheck", "--json"]) == 0
    assert seen == [["selfcheck", "--json"]]


def test_the_selfcheck_children_reach_plume_through_childproc():
    text = (PACKAGING / "plume_selfcheck.py").read_text(encoding="utf-8")
    assert "childproc.plume_argv()" in text
    assert "PLUME_ALLOW_AUDIO" in text


def test_the_selfcheck_routes_its_child_verbs(monkeypatch):
    selfcheck = _load("plume_selfcheck")
    seen = []
    monkeypatch.setattr(selfcheck, "_child_hidden_stop", lambda folder: seen.append(folder) or 0)
    assert selfcheck.run(["--selfcheck-hidden-stop", "somewhere"]) == 0
    assert seen == ["somewhere"]
    assert selfcheck.run(["--selfcheck-nonsense"]) == 2


def test_the_selfcheck_app_check_fails_outside_an_app_only_when_asked(monkeypatch, tmp_path):
    selfcheck = _load("plume_selfcheck")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Plume" / "plume"))
    assert selfcheck.app_bundle(False).startswith("skip")
    with pytest.raises(RuntimeError, match="not inside a .app"):
        selfcheck.app_bundle(True)


def test_the_selfcheck_reads_an_apps_info_plist(monkeypatch, tmp_path):
    selfcheck = _load("plume_selfcheck")
    app = tmp_path / "Plume.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Resources" / "notices").mkdir(parents=True)
    (app / "Contents" / "Resources" / "notices" / "THIRD-PARTY-NOTICES.txt").write_text("x")
    info = {"CFBundleIdentifier": "garden.cyborg.plume", "CFBundleDisplayName": "Plume",
            "CFBundleExecutable": "plume", "NSMicrophoneUsageDescription": "listens",
            "CFBundleShortVersionString": "0.1.0"}
    with open(app / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump(info, f)
    monkeypatch.setattr(sys, "executable", str(app / "Contents" / "MacOS" / "plume"))
    assert selfcheck.app_bundle(True)["app"] == "Plume.app"
    info["NSMicrophoneUsageDescription"] = ""
    with open(app / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump(info, f)
    with pytest.raises(RuntimeError, match="mic string"):
        selfcheck.app_bundle(True)


# ------------------------------------------------------------------ the notices

@pytest.fixture(scope="module")
def notices():
    return _load("notices")


def test_notices_carry_every_required_file_and_line(notices, tmp_path):
    out = notices.write(tmp_path / "notices", source_url="https://example.invalid/src")
    assert notices.check(out) == []
    text = (out / notices.INDEX).read_text(encoding="utf-8")
    assert "https://example.invalid/src" in text
    assert "carries no ffmpeg" in text
    assert (out / "LICENSE.txt").read_bytes() == (ROOT / "LICENSE").read_bytes()
    assert (out / "licenses" / "numpy").is_dir()


def test_the_wurlitzer_credit_in_the_notices_is_the_one_in_credits(notices):
    credits = (ROOT / "CREDITS.md").read_text(encoding="utf-8")
    quoted = [line[2:] for line in credits.splitlines() if line.startswith("> ")]
    assert list(notices.REQUIRED_LINES[:2]) == quoted[:2]


def test_notices_check_names_what_is_missing(notices, tmp_path):
    out = notices.write(tmp_path / "notices")
    (out / "licenses" / "fonts" / "LICENSE-dm-mono.txt").unlink()
    index = out / notices.INDEX
    index.write_text(index.read_text(encoding="utf-8").replace(notices.REQUIRED_LINES[0], "a credit"), encoding="utf-8")
    missing = notices.check(out)
    assert "licenses/fonts/LICENSE-dm-mono.txt" in missing
    assert any("Wurlitzer" in m for m in missing)


def test_notices_will_not_overwrite(notices, tmp_path):
    (tmp_path / "notices").mkdir()
    with pytest.raises(FileExistsError):
        notices.write(tmp_path / "notices")


def test_notices_follow_a_librarys_requirements(notices):
    names = notices.library_names(("soundfile",))
    assert "soundfile" in names and "cffi" in names and "numpy" in names


# ------------------------------------------------------------------ the Mac app

@pytest.fixture(scope="module")
def macsign():
    return _load("macsign")


def _fake_app(tmp_path: Path) -> Path:
    app = tmp_path / "Plume.app"
    for sub in ("MacOS", "Frameworks/numpy/_core", "Resources"):
        (app / "Contents" / sub).mkdir(parents=True)
    with open(app / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump({"CFBundleExecutable": "plume"}, f)
    macho = b"\xcf\xfa\xed\xfe" + b"\0" * 12
    (app / "Contents" / "MacOS" / "plume").write_bytes(macho)
    (app / "Contents" / "Frameworks" / "libpython3.12.dylib").write_bytes(macho)
    (app / "Contents" / "Frameworks" / "numpy" / "_core" / "_multiarray.so").write_bytes(b"\xca\xfe\xba\xbe" + b"\0" * 12)
    (app / "Contents" / "Resources" / "style.json").write_text("{}")
    (app / "Contents" / "Resources" / "libpython3.12.dylib").symlink_to("../Frameworks/libpython3.12.dylib")
    return app


@pytest.mark.skipif(os.name == "nt", reason="an app bundle is a macOS layout")
def test_macsign_signs_inner_files_deepest_first_and_the_app_last(macsign, tmp_path):
    app = _fake_app(tmp_path)
    inner = [p.relative_to(app).as_posix() for p in macsign.inner_binaries(app)]
    assert inner == ["Contents/Frameworks/numpy/_core/_multiarray.so", "Contents/Frameworks/libpython3.12.dylib"]
    cmds = macsign.sign_commands(app, PACKAGING / "entitlements.plist")
    assert all(c[:5] == ["codesign", "--force", "--options", "runtime", "--timestamp=none"] for c in cmds)
    assert all("--entitlements" not in c for c in cmds[:-1])
    assert cmds[-1][-3:] == ["--entitlements", str(PACKAGING / "entitlements.plist"), str(app)]
    assert cmds[-1][cmds[-1].index("--sign") + 1] == "-"


def test_macsign_verify_wants_the_runtime_flag_and_the_mic(macsign, tmp_path):
    def run(flags, entitlements, verify_code=0):
        def fake(cmd, **kw):
            if "--verify" in cmd:
                return SimpleNamespace(returncode=verify_code, stdout="", stderr="bad" if verify_code else "")
            if "--entitlements" in cmd:
                return SimpleNamespace(returncode=0, stdout=entitlements, stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr=f"CodeDirectory v=20500 flags={flags} hashes=1")
        return fake

    mic = f"<key>{macsign.MIC_ENTITLEMENT}</key><true/>"
    assert macsign.verify(tmp_path, run=run("0x10002(adhoc,runtime)", mic)) == []
    assert len(macsign.verify(tmp_path, run=run("0x2(adhoc)", mic))) == 1
    assert len(macsign.verify(tmp_path, run=run("0x10002(adhoc,runtime)", "<dict/>"))) == 1
    assert len(macsign.verify(tmp_path, run=run("0x10002(adhoc,runtime)", mic, verify_code=1))) == 1


def test_the_entitlements_are_the_mic_and_library_validation_only():
    with open(PACKAGING / "entitlements.plist", "rb") as f:
        assert plistlib.load(f) == {"com.apple.security.device.audio-input": True,
                                    "com.apple.security.cs.disable-library-validation": True}


def test_the_spec_names_the_app_and_its_mic_string():
    text = SPEC.read_text(encoding="utf-8")
    assert 'bundle_identifier="garden.cyborg.plume"' in text
    assert '"CFBundleDisplayName": "Plume"' in text
    assert '"NSMicrophoneUsageDescription"' in text
    assert "BUNDLE(" in text


def test_the_spec_leaves_ffmpeg_out_and_carries_the_notices():
    text = SPEC.read_text(encoding="utf-8")
    excludes = re.search(r"excludes=\[([^\]]*)\]", text).group(1)
    assert '"imageio_ffmpeg"' in excludes
    assert '"imageio_ffmpeg"' not in text.split("third_party = [", 1)[1].split("]", 1)[0]
    assert '(str(NOTICES), "notices")' in text
    assert "plume_entry.CONSOLE_EXE" in text and "plume_entry.WINDOWED_EXE" in text


@pytest.mark.skipif(os.name == "nt", reason="an app bundle is a macOS layout")
def test_the_dmg_holds_the_app_a_link_to_applications_and_the_notices(archive, tmp_path):
    app = _fake_app(tmp_path)
    (tmp_path / "n").mkdir()
    (tmp_path / "n" / "THIRD-PARTY-NOTICES.txt").write_text("x")
    staged = archive.stage_dmg(app, tmp_path / "n", tmp_path / "stage", copy=archive._copytree)
    assert sorted(p.name for p in staged.iterdir()) == [".VolumeIcon.icns", "Applications", "Plume.app", "notices"]
    assert (staged / ".VolumeIcon.icns").read_bytes() == (PACKAGING / "icon" / "plume.icns").read_bytes()
    assert os.readlink(staged / "Applications") == "/Applications"
    assert (staged / "Plume.app" / "Contents" / "Resources" / "libpython3.12.dylib").is_symlink()


def _fake_run(ran, fail=None):
    def run(cmd, **kw):
        ran.append(cmd)
        if cmd[:2] == ["hdiutil", "create"]:
            assert (Path(cmd[cmd.index("-srcfolder") + 1]) / ".VolumeIcon.icns").is_file()
        if cmd[:2] == ["hdiutil", "convert"]:
            Path(cmd[-1]).write_bytes(b"image")
        bad = fail is not None and cmd[0] == fail
        return SimpleNamespace(returncode=1 if bad else 0, stderr="nope" if bad else "")
    return run


@pytest.mark.skipif(os.name == "nt", reason="an app bundle is a macOS layout")
def test_pack_dmg_sets_the_volume_icon_then_compresses(archive, tmp_path):
    app = _fake_app(tmp_path)
    (tmp_path / "n").mkdir()
    ran = []
    run = _fake_run(ran)
    dmg = archive.pack_dmg(app, tmp_path / "n", "plume-1.2.3-macos-arm64", tmp_path / "out", run=run,
                           copy=archive._copytree)
    assert dmg.name == "plume-1.2.3-macos-arm64.dmg"
    assert [c[:2] for c in ran] == [["hdiutil", "create"], ["hdiutil", "attach"],
                                    ["xattr", "-wx"], ["hdiutil", "detach"], ["hdiutil", "convert"]]
    create, attach, icon, detach, convert = ran
    assert "UDRW" in create and "-nobrowse" in attach and "-readwrite" in attach
    mount = attach[attach.index("-mountpoint") + 1]
    assert icon[-1] == mount and detach[-1] == mount
    assert convert[convert.index("-format") + 1] == "UDZO" and convert[-1] == str(dmg)
    assert archive.verify(dmg) == dmg
    with pytest.raises(FileExistsError):
        archive.pack_dmg(app, tmp_path / "n", "plume-1.2.3-macos-arm64", tmp_path / "out", run=run)


def test_the_finder_info_sets_only_the_custom_icon_flag(archive):
    info = bytes.fromhex(archive.CUSTOM_ICON_FINDER_INFO)
    assert len(info) == 32
    assert int.from_bytes(info[8:10], "big") == 0x0400
    assert info[:8] + info[10:] == bytes(30)


@pytest.mark.skipif(os.name == "nt", reason="an app bundle is a macOS layout")
def test_pack_dmg_detaches_even_when_the_icon_step_fails(archive, tmp_path):
    app = _fake_app(tmp_path)
    (tmp_path / "n").mkdir()
    ran = []
    with pytest.raises(OSError, match="volume icon"):
        archive.pack_dmg(app, tmp_path / "n", "p", tmp_path / "out", run=_fake_run(ran, fail="xattr"),
                         copy=archive._copytree)
    assert ran[-1][:2] == ["hdiutil", "detach"]
    assert not (tmp_path / "out" / "p.dmg").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="needs hdiutil")
def test_a_real_dmg_mounts_with_the_custom_icon_flag(archive, tmp_path):
    app = _fake_app(tmp_path)
    (tmp_path / "n").mkdir()
    (tmp_path / "n" / "THIRD-PARTY-NOTICES.txt").write_text("x")
    dmg = archive.pack_dmg(app, tmp_path / "n", "p", tmp_path / "out", copy=archive._copytree)
    mnt = tmp_path / "mnt"
    mnt.mkdir()
    subprocess.run(["hdiutil", "attach", str(dmg), "-readonly", "-nobrowse", "-noautoopen",
                    "-mountpoint", str(mnt)], check=True, capture_output=True)
    try:
        info = subprocess.run(["xattr", "-px", "com.apple.FinderInfo", str(mnt)],
                              check=True, capture_output=True, text=True).stdout
        assert bytes.fromhex("".join(info.split()))[8] & 0x04
        assert (mnt / ".VolumeIcon.icns").read_bytes()[:4] == b"icns"
        assert (mnt / "Plume.app" / "Contents" / "Info.plist").is_file()
    finally:
        subprocess.run(["hdiutil", "detach", str(mnt)], capture_output=True)


def test_pack_dmg_refuses_a_folder_that_is_not_an_app(archive, tmp_path):
    (tmp_path / "n").mkdir()
    with pytest.raises(FileNotFoundError):
        archive.pack_dmg(tmp_path, tmp_path / "n", "p", tmp_path / "out", run=lambda *a, **k: pytest.fail("ran"))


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


def test_the_mac_build_signs_then_checks_inside_the_app_on_the_dmg():
    build = _jobs(WORKFLOW.read_text(encoding="utf-8"))["build"]
    sign = build.index("packaging/macsign.py")
    pack = build.index("archive.py dmg")
    check = build.split("Self-check inside the unpacked archive", 1)[1].split("- name:", 1)[0]
    assert sign < pack < build.index("Self-check inside the unpacked archive")
    assert "packaging/entitlements.plist" in build
    assert "archive.py verify" in check and "hdiutil attach" in check
    assert "-readonly" in check
    assert "Plume.app/Contents/MacOS/plume" in check and "--expect-app" in check
    assert "codesign --verify --deep --strict" in check


def test_the_build_ships_no_ffmpeg_and_checks_for_notices_and_both_windows_programs():
    build = _jobs(WORKFLOW.read_text(encoding="utf-8"))["build"]
    install = build.split("Install with the pins", 1)[1].split("- name:", 1)[0]
    assert "imageio-ffmpeg" not in install
    check = build.split("Self-check inside the unpacked archive", 1)[1].split("- name:", 1)[0]
    assert "--expect-ffmpeg=0" in check and "--expect-ffmpeg=1" not in check
    assert "notices/THIRD-PARTY-NOTICES.txt" in check
    assert "plume-cli.exe" in check and "Plume.exe" in check


def test_the_dmg_is_kept_and_reaches_the_draft():
    jobs = _jobs(WORKFLOW.read_text(encoding="utf-8"))
    assert "release/*.dmg" in jobs["build"]
    assert "*.dmg" in jobs["release"]


def test_every_program_carries_the_plume_icon():
    """The Mac app and both Windows programs use the stone icon, not the bundler's."""
    text = SPEC.read_text()
    icons = PACKAGING / "icon"
    assert 'icon=str(ICON_DIR / "plume.icns")' in text
    assert 'icon=str(ICON_DIR / "plume.ico")' in text
    assert (icons / "plume.icns").read_bytes()[:4] == b"icns"
    assert (icons / "plume.ico").read_bytes()[:4] == b"\x00\x00\x01\x00"


# ------------------------------------------------------------------ the Mac window in the build

def _spec_head() -> str:
    """plume.spec up to the notices: its checks of what is installed, and the module list."""
    text = SPEC.read_text(encoding="utf-8")
    return text[: text.index("\nNOTICES = ")]


def _run_spec_head(monkeypatch, tmp_path, platform, absent=()):
    """Run the head of the spec as PyInstaller would, with ``absent`` not installed."""
    import importlib.util as iu
    import types

    hooks = types.ModuleType("PyInstaller.utils.hooks")
    hooks.collect_submodules = lambda name: [name]
    for name in ("PyInstaller", "PyInstaller.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "path", list(sys.path))
    present = types.SimpleNamespace()
    monkeypatch.setattr(iu, "find_spec", lambda name, *a: None if name in absent else present)
    scope = {"SPECPATH": str(PACKAGING), "workpath": str(tmp_path), "__file__": str(SPEC)}
    exec(compile(_spec_head(), str(SPEC), "exec"), scope)  # noqa: S102 - the repo's own spec
    return scope


def test_a_mac_build_without_pywebview_is_refused(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="webview"):
        _run_spec_head(monkeypatch, tmp_path, "darwin", absent={"webview"})
    with pytest.raises(SystemExit, match="proxy_tools"):
        _run_spec_head(monkeypatch, tmp_path, "darwin", absent={"proxy_tools"})
    with pytest.raises(SystemExit, match="UniformTypeIdentifiers"):
        _run_spec_head(monkeypatch, tmp_path, "darwin", absent={"UniformTypeIdentifiers"})


def test_a_mac_build_names_the_toolkit_and_its_cocoa_backend(monkeypatch, tmp_path):
    scope = _run_spec_head(monkeypatch, tmp_path, "darwin")
    assert "webview" in scope["window_imports"]
    assert "webview.platforms.cocoa" in scope["window_hidden"]
    listed = (tmp_path / "selfcheck_modules.txt").read_text(encoding="utf-8").split()
    assert "webview" in listed and "PyObjCTools.AppHelper" in listed
    # Found, never imported, by the check: importing it makes the Mac application object.
    assert "webview.platforms.cocoa" not in listed
    hidden = re.search(r"hiddenimports=\[([^\]]*)\]", SPEC.read_text(encoding="utf-8")).group(1)
    assert "*window_imports" in hidden and "*window_hidden" in hidden


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_windows_and_linux_builds_carry_no_window_toolkit(monkeypatch, tmp_path, platform):
    scope = _run_spec_head(monkeypatch, tmp_path, platform, absent={"webview", "AppKit"})
    assert scope["window_imports"] == [] and scope["window_hidden"] == []
    listed = (tmp_path / "selfcheck_modules.txt").read_text(encoding="utf-8").split()
    assert "webview" not in listed


def test_missing_modules_names_each_top_level_package_once(entry):
    absent = {"webview", "PyObjCTools"}
    found = entry.missing_modules(["webview", "webview.platforms.cocoa", "PyObjCTools.AppHelper",
                                   "numpy"], find_spec=lambda n: None if n in absent else object())
    assert found == ["webview", "PyObjCTools"]


def _pins() -> dict[str, str]:
    """``name -> the line`` for every pin in constraints.txt."""
    out = {}
    for line in (PACKAGING / "constraints.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.setdefault(line.split("==")[0].lower(), []).append(line)
    return out


def test_the_window_toolkit_is_pinned_exactly_for_macs_only():
    pins = _pins()
    for name in ("pywebview", "proxy-tools", "bottle", "pyobjc-core", "pyobjc-framework-webkit",
                 "pyobjc-framework-cocoa"):
        (line,) = pins[name]
        assert re.fullmatch(rf'{name}==[0-9.]+ ; sys_platform == "darwin"', line, re.I), line
    (line,) = pins["pywebview"]
    version = line.split("==")[1].split()[0]
    window = (ROOT / ".github" / "workflows" / "window.yml").read_text(encoding="utf-8")
    assert f'"pywebview=={version}"' in window


def test_the_mac_build_installs_the_window_toolkit_with_only_proxy_tools_from_source():
    build = _jobs(WORKFLOW.read_text(encoding="utf-8"))["build"]
    step = build.split("- name: Window toolkit (macOS)", 1)[1].split("- name:", 1)[0]
    assert "if: runner.os == 'macOS'" in step
    assert "--only-binary :all:" in step and "-c packaging/constraints.txt" in step
    assert re.findall(r"--no-binary (\S+)", step) == ["proxy-tools"]
    assert "pywebview" in step
    assert build.index("Window toolkit (macOS)") < build.index("- name: Build")
    # Nothing else learns to build from source.
    assert build.count("--no-binary") == 1


def test_the_release_check_wants_the_window_inside_the_mac_app_only():
    build = _jobs(WORKFLOW.read_text(encoding="utf-8"))["build"]
    check = build.split("Self-check inside the unpacked archive", 1)[1].split("- name:", 1)[0]
    mac = check.split('if [ "$RUNNER_OS" = "macOS" ]; then', 1)[1].split("else", 1)[0]
    assert "--expect-window" in mac
    assert check.count("--expect-window") == 1


def test_the_selfcheck_window_check_fails_without_the_toolkit_only_when_asked(monkeypatch):
    selfcheck = _load("plume_selfcheck")
    monkeypatch.setattr(sys, "platform", "linux")
    assert selfcheck.window_toolkit(False).startswith("skip")
    with pytest.raises(RuntimeError, match="not a Mac"):
        selfcheck.window_toolkit(True)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", None)    # the import fails
    assert selfcheck.window_toolkit(False).startswith("skip")
    with pytest.raises(RuntimeError, match="pywebview does not import"):
        selfcheck.window_toolkit(True)


def test_the_selfcheck_runs_the_window_check():
    text = (PACKAGING / "plume_selfcheck.py").read_text(encoding="utf-8")
    assert "_run_check(window_toolkit, expect_window)" in text
    assert '"--expect-window" in argv' in text
