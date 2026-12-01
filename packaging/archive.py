"""Pack a built folder into a release archive with a SHA-256 file, and unpack one.

    python packaging/archive.py pack dist/Plume --name plume-0.1.0-linux-x64 --out release
    python packaging/archive.py unpack release/plume-0.1.0-linux-x64.tar.gz --into check
    python packaging/archive.py dmg dist/Plume.app --notices dist/Plume/notices \
        --name plume-0.1.0-macos-arm64 --out release
    python packaging/archive.py verify release/plume-0.1.0-macos-arm64.dmg

``pack`` writes ``<name>.tar.gz`` (macOS, Linux) or ``<name>.zip`` (Windows), with
the folder inside named ``<name>``, and next to it ``<name>.<ext>.sha256`` in the
``sha256sum`` format: ``<hex>  <file name>``.  A tar keeps the program's execute
bit and the bundle's links; Windows needs neither.

``unpack`` checks the archive against its ``.sha256`` file first and refuses a
mismatch, then unpacks into a folder that must be new.  It prints the path of the
unpacked folder.

``dmg`` (macOS) makes ``<name>.dmg`` holding the app, a link to Applications for
dragging it there, and the notices folder, with a ``.sha256`` file beside it.
The mounted volume shows the Plume icon: the image is built read-write, mounted
once to set the volume's custom-icon flag, then compressed.  The .dmg file
itself keeps the plain disk-image icon, since a file icon lives in a resource
fork that a browser download or a zip drops.
``verify`` checks any archive against its ``.sha256`` file and prints its path.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

CHUNK = 1 << 20


def default_format() -> str:
    return "zip" if sys.platform == "win32" else "tar.gz"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksum(archive: Path) -> Path:
    out = archive.with_name(archive.name + ".sha256")
    out.write_text(f"{sha256_of(archive)}  {archive.name}\n", encoding="utf-8", newline="\n")
    return out


def read_checksum(archive: Path) -> str:
    text = archive.with_name(archive.name + ".sha256").read_text(encoding="utf-8")
    digest, _, name = text.strip().partition("  ")
    if name != archive.name or len(digest) != 64:
        raise ValueError(f"{archive.name}.sha256 does not name {archive.name}")
    return digest.lower()


def pack(folder: Path, name: str, out: Path, fmt: str | None = None) -> Path:
    fmt = fmt or default_format()
    if not folder.is_dir():
        raise FileNotFoundError(f"no built folder at {folder}")
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"{name}.{fmt}"
    if archive.exists():
        raise FileExistsError(f"{archive} is already there")
    if fmt == "tar.gz":
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(folder, arcname=name)
    elif fmt == "zip":
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for root, dirs, files in os.walk(folder):
                dirs.sort()
                for f in sorted(files):
                    full = Path(root, f)
                    z.write(full, Path(name, full.relative_to(folder)).as_posix())
    else:
        raise ValueError(f"unknown format {fmt}")
    write_checksum(archive)
    return archive


def unpack(archive: Path, into: Path) -> Path:
    verify(archive)
    into.mkdir(parents=True, exist_ok=False)
    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(into, filter="data")
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    else:
        raise ValueError(f"not a release archive: {archive.name}")
    tops = [p for p in into.iterdir()]
    if len(tops) != 1 or not tops[0].is_dir():
        raise ValueError(f"{archive.name} should hold one folder, holds {[p.name for p in tops]}")
    return tops[0]


def verify(archive: Path) -> Path:
    """The archive, once its SHA-256 matches its ``.sha256`` file."""
    want = read_checksum(archive)
    have = sha256_of(archive)
    if have != want:
        raise ValueError(f"{archive.name}: SHA-256 is {have}, its .sha256 file says {want}")
    return archive


VOLUME_NAME = "Plume"
VOLUME_ICON = Path(__file__).resolve().parent / "icon" / "plume.icns"
# Finder info for a folder: 32 bytes, flags at bytes 8-9; 0x0400 is "has a custom icon".
CUSTOM_ICON_FINDER_INFO = "00" * 8 + "0400" + "00" * 22


def stage_dmg(app: Path, notices: Path, staging: Path, copy=None, icon: Path = VOLUME_ICON) -> Path:
    """Lay out what the disk image shows: the app, a link to Applications, the
    notices, and the volume icon as ``.VolumeIcon.icns`` (hidden by Finder).

    ``copy`` copies the app; the default keeps links as links and, on macOS, uses
    ``ditto``, which keeps everything a signature covers.
    """
    if not (app / "Contents" / "Info.plist").is_file():
        raise FileNotFoundError(f"no app bundle at {app}")
    if not notices.is_dir():
        raise FileNotFoundError(f"no notices folder at {notices}")
    if icon.read_bytes()[:4] != b"icns":
        raise ValueError(f"{icon} is not an icns file")
    staging.mkdir(parents=True, exist_ok=False)
    if copy is None:
        copy = _ditto if sys.platform == "darwin" else _copytree
    copy(app, staging / app.name)
    shutil.copytree(notices, staging / "notices")
    (staging / "Applications").symlink_to("/Applications")
    shutil.copyfile(icon, staging / ".VolumeIcon.icns")
    return staging


def _ditto(src: Path, dst: Path) -> None:
    subprocess.run(["ditto", str(src), str(dst)], check=True)


def _copytree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, symlinks=True)


def dmg_commands(staging: Path, rw: Path, mount: Path, dmg: Path,
                 volume: str = VOLUME_NAME) -> dict[str, list[str]]:
    """The hdiutil and xattr steps, in order.  hdiutil refuses to overwrite.

    ``hdiutil create -srcfolder`` does not carry the staging folder's own Finder
    info onto the volume root, so the custom-icon flag is set on the mounted
    read-write image instead, with ``xattr``, which every Mac has.
    """
    return {
        "create": ["hdiutil", "create", "-volname", volume, "-srcfolder", str(staging),
                   "-fs", "HFS+", "-format", "UDRW", str(rw)],
        "attach": ["hdiutil", "attach", str(rw), "-readwrite", "-nobrowse", "-noautoopen",
                   "-mountpoint", str(mount)],
        "icon": ["xattr", "-wx", "com.apple.FinderInfo", CUSTOM_ICON_FINDER_INFO, str(mount)],
        "detach": ["hdiutil", "detach", str(mount)],
        "convert": ["hdiutil", "convert", str(rw), "-format", "UDZO", "-o", str(dmg)],
    }


def pack_dmg(app: Path, notices: Path, name: str, out: Path, run=subprocess.run, copy=None,
             icon: Path = VOLUME_ICON) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    dmg = out / f"{name}.dmg"
    if dmg.exists():
        raise FileExistsError(f"{dmg} is already there")

    def step(cmd: list[str], what: str) -> None:
        done = run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise OSError(f"{what} failed: {done.stderr.strip()[-400:]}")

    with tempfile.TemporaryDirectory(prefix="plume-dmg-") as tmp:
        staging = stage_dmg(app, notices, Path(tmp) / VOLUME_NAME, copy=copy, icon=icon)
        mount = Path(tmp) / "mount"
        mount.mkdir()
        cmds = dmg_commands(staging, Path(tmp) / "rw.dmg", mount, dmg)
        step(cmds["create"], "hdiutil create")
        step(cmds["attach"], "hdiutil attach")
        try:
            step(cmds["icon"], "setting the volume icon")
        finally:
            done = run(cmds["detach"], capture_output=True, text=True)
            if done.returncode != 0:
                run(cmds["detach"] + ["-force"], capture_output=True, text=True)
        step(cmds["convert"], "hdiutil convert")
    write_checksum(dmg)
    return dmg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    sub = parser.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("pack")
    p.add_argument("folder", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--format", choices=("tar.gz", "zip"), default=None)
    p = sub.add_parser("unpack")
    p.add_argument("archive", type=Path)
    p.add_argument("--into", type=Path, required=True)
    p = sub.add_parser("dmg")
    p.add_argument("app", type=Path)
    p.add_argument("--notices", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("verify")
    p.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.verb == "pack":
            print(pack(args.folder, args.name, args.out, args.format))
        elif args.verb == "dmg":
            print(pack_dmg(args.app, args.notices, args.name, args.out))
        elif args.verb == "verify":
            print(verify(args.archive).as_posix())
        else:
            # Forward slashes on Windows too, so a bash step can run what it names.
            print(unpack(args.archive, args.into).as_posix())
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError, zipfile.BadZipFile) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
