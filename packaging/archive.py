"""Pack a built folder into a release archive with a SHA-256 file, and unpack one.

    python packaging/archive.py pack dist/Plume --name plume-0.1.0-linux-x64 --out release
    python packaging/archive.py unpack release/plume-0.1.0-linux-x64.tar.gz --into check

``pack`` writes ``<name>.tar.gz`` (macOS, Linux) or ``<name>.zip`` (Windows), with
the folder inside named ``<name>``, and next to it ``<name>.<ext>.sha256`` in the
``sha256sum`` format: ``<hex>  <file name>``.  A tar keeps the program's execute
bit and the bundle's links; Windows needs neither.

``unpack`` checks the archive against its ``.sha256`` file first and refuses a
mismatch, then unpacks into a folder that must be new.  It prints the path of the
unpacked folder.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile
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
    want = read_checksum(archive)
    have = sha256_of(archive)
    if have != want:
        raise ValueError(f"{archive.name}: SHA-256 is {have}, its .sha256 file says {want}")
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
    args = parser.parse_args(argv)
    try:
        if args.verb == "pack":
            print(pack(args.folder, args.name, args.out, args.format))
        else:
            # Forward slashes on Windows too, so a bash step can run what it names.
            print(unpack(args.archive, args.into).as_posix())
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
