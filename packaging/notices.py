"""Write the notices folder that goes inside every release artifact.

    python packaging/notices.py --out build/notices [--source-url URL]

The folder holds:

- ``THIRD-PARTY-NOTICES.txt``: what the app carries that other people made, and
  under which licence.  The Wurlitzer sample credit, the basic-pitch notice and
  the font copyrights are written out in it in full.
- ``LICENSE.txt``: Plume's own licence.
- ``licenses/``: each licence file those parts ship with, copied unchanged, one
  folder per part.  The Python libraries' files come from the build machine's
  installed copies, so they match the versions in the bundle.

The release spec (packaging/plume.spec) calls :func:`write` during the build, and
the self-check (packaging/plume_selfcheck.py) checks :data:`REQUIRED` inside the
bundle.  Nothing here downloads anything.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "plume"

INDEX = "THIRD-PARTY-NOTICES.txt"

#: The Python libraries the app is built with.  Their own requirements are added
#: by :func:`library_names`.
LIBRARIES = ("numpy", "scipy", "soundfile", "sounddevice", "mido", "python-rtmidi", "onnxruntime")

#: Licence files that sit in the source tree, by the folder they go to under
#: ``licenses/``.
SOURCE_FILES = {
    "basic-pitch": [PKG / "listen" / "models" / "LICENSE-basic-pitch",
                    PKG / "listen" / "models" / "NOTICE-basic-pitch"],
    "fonts": [PKG / "gui_static" / "fonts" / "LICENSE-dm-mono.txt",
              PKG / "gui_static" / "fonts" / "LICENSE-schibsted-grotesk.txt"],
}

#: The files every notices folder must have, relative to it.  The self-check and
#: the tests read this.
REQUIRED = (
    INDEX,
    "LICENSE.txt",
    "licenses/basic-pitch/LICENSE-basic-pitch",
    "licenses/basic-pitch/NOTICE-basic-pitch",
    "licenses/fonts/LICENSE-dm-mono.txt",
    "licenses/fonts/LICENSE-schibsted-grotesk.txt",
)

#: Lines the index must hold, word for word.  The first is the credit the
#: Wurlitzer samples' CC-BY licence asks for.
REQUIRED_LINES = (
    '"Wurlitzer EP200 Electric Piano" samples by Greg Sullivan,',
    "https://creativecommons.org/licenses/by/3.0/, trimmed and normalised for plume.",
    "Basic Pitch",
    "Copyright 2022 Spotify AB",
    "Copyright 2020 The DM Mono Project Authors",
    "Copyright 2023 The Schibsted-Grotesk Project Authors",
)

_LICENCE_NAME = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", re.IGNORECASE)


def _requirement_names(dist) -> list[str]:
    """The names a distribution needs at run time: no extras, markers for this machine."""
    names = []
    for line in dist.requires or ():
        try:
            from packaging.requirements import Requirement  # noqa: PLC0415

            req = Requirement(line)
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue
            names.append(req.name)
        except Exception:  # noqa: BLE001 - no packaging, or a line it cannot read
            if ";" in line and "extra" in line.split(";", 1)[1]:
                continue
            match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line)
            if match:
                names.append(match.group(1))
    return names


def library_names(roots=LIBRARIES) -> list[str]:
    """The installed distributions the app is built from, with what they need, sorted."""
    seen: dict[str, metadata.Distribution] = {}
    todo = list(roots)
    while todo:
        name = todo.pop()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[key] = dist
        todo.extend(_requirement_names(dist))
    return sorted(seen)


def licence_label(dist) -> str:
    """The licence a distribution names in its metadata, short, or ``""``."""
    meta = dist.metadata
    label = (meta.get("License-Expression") or "").strip()
    if not label:
        found = [c.rsplit("::", 1)[1].strip() for c in meta.get_all("Classifier") or ()
                 if c.startswith("License ::") and c.count("::") >= 2]
        label = ", ".join(found)
    if not label:
        label = (meta.get("License") or "").strip()
    label = label.splitlines()[0] if label else ""
    return label if len(label) <= 60 else ""


def library_licences(name: str) -> tuple[str, str, list[Path]]:
    """``(version, licence label, licence files)`` of one installed distribution."""
    dist = metadata.distribution(name)
    files = []
    for f in dist.files or ():
        if f.suffix in (".py", ".pyc") or not _LICENCE_NAME.search(f.name):
            continue
        path = Path(dist.locate_file(f))
        if path.is_file():
            files.append(path)
    return dist.version, licence_label(dist), files


def python_licence() -> Path | None:
    """The licence of the Python the bundle carries, from the build machine."""
    base = Path(sys.base_prefix)
    for candidate in (base / "LICENSE.txt",
                      base / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt"):
        if candidate.is_file():
            return candidate
    return None


def _version() -> str:
    import tomllib  # noqa: PLC0415

    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


def index_text(*, version: str, source_url: str | None, libraries: list[tuple[str, str, str]],
               python: str, ffmpeg: bool) -> str:
    source = source_url or "the Plume source repository"
    lines = [
        f"Plume {version}",
        "",
        "Plume is free software under the GNU Affero General Public License,",
        "version 3 or later. LICENSE.txt in this folder is its text. The source",
        f"code of this build is at {source}.",
        "",
        "This app carries parts made by other people. Each keeps its own licence.",
        "The licence files they ship with are in the licenses folder next to this",
        "file, one folder per part.",
        "",
        "",
        "SAMPLES",
        "",
        "The drum kit and the pitched instruments come from open sample",
        "libraries. All are CC0-1.0 except the electric piano.",
        "",
        "  Drum kit: Virtuosity Drums, Versilian Studios. CC0-1.0.",
        "  Brush hits: Frankensnare, Karoryfer Samples. CC0-1.0.",
        "  Cajon, vibraphone, grand piano: Versilian Community Sample Library. CC0-1.0.",
        "  Finger bass: Sneakybass, Karoryfer Samples. CC0-1.0.",
        "  Upright bass: Double bass, D. Smolken. CC0-1.0.",
        "  Electric piano: Wurlitzer EP200, Greg Sullivan. CC-BY-3.0.",
        "",
        "The electric piano's licence asks for this credit:",
        "",
        '"Wurlitzer EP200 Electric Piano" samples by Greg Sullivan,',
        "https://creativecommons.org/licenses/by/3.0/, trimmed and normalised for plume.",
        "",
        "If you publish audio that uses the wurli voice, put the two lines above",
        "in its description.",
        "",
        "CC0-1.0: https://creativecommons.org/publicdomain/zero/1.0/",
        "",
        "",
        "NOTE MODEL",
        "",
        "The note model is the one from Spotify's basic-pitch 0.4.0, unmodified,",
        "under the Apache License 2.0. Its licence and notice are in",
        "licenses/basic-pitch. The notice reads:",
        "",
        "Basic Pitch",
        "Copyright 2022 Spotify AB",
        "",
        "This product includes software developed at",
        "Spotify AB (http://www.spotify.com/).",
        "",
        "",
        "FONTS",
        "",
        "The page uses two fonts under the SIL Open Font License 1.1. Their",
        "licence texts are in licenses/fonts.",
        "",
        "  DM Mono. Copyright 2020 The DM Mono Project Authors.",
        "  Schibsted Grotesk. Copyright 2023 The Schibsted-Grotesk Project Authors.",
        "",
        "",
        "PYTHON AND LIBRARIES",
        "",
        f"The app carries Python {python}, under the Python Software Foundation",
        "License (licenses/python), and these libraries. The licence files each",
        "one ships are in licenses/<name>.",
        "",
    ]
    lines += [f"  {name} {ver}" + (f". {label}." if label else "") for name, ver, label in libraries]
    lines += [
        "",
        "Two of them carry native libraries of their own, which the app loads as",
        "separate files:",
        "",
        "  PortAudio (with sounddevice, and from the build system on Linux).",
        "    MIT licence. Copyright Ross Bencina and Phil Burk.",
        "  libsndfile (with soundfile). GNU Lesser General Public License 2.1 or",
        "    later. Copyright Erik de Castro Lopo. Its text is the COPYING file in",
        "    licenses/soundfile. It is a separate library file in this app and",
        "    can be replaced with another build of it.",
        "",
        "",
        "FFMPEG",
        "",
    ]
    if ffmpeg:
        lines += [
            "This build carries an ffmpeg program from imageio-ffmpeg. Its licence",
            "files are in licenses/imageio-ffmpeg.",
        ]
    else:
        lines += [
            "This build carries no ffmpeg. \"Add a video\" uses an ffmpeg already on",
            "this computer, when there is one.",
        ]
    lines += [""]
    return "\n".join(lines)


def write(out: Path, *, source_url: str | None = None, ffmpeg: bool = False,
          roots=LIBRARIES) -> Path:
    """Write the notices folder at ``out``, which must not exist yet.  Returns ``out``."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} is already there")
    names = library_names(roots)
    if ffmpeg and "imageio-ffmpeg" not in names:
        names = sorted([*names, "imageio-ffmpeg"])
    licences = out / "licenses"
    licences.mkdir(parents=True)
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE.txt")
    for folder, files in SOURCE_FILES.items():
        (licences / folder).mkdir()
        for f in files:
            shutil.copyfile(f, licences / folder / f.name)
    found = []
    for name in names:
        version, label, files = library_licences(name)
        found.append((name, version, label))
        if not files:
            continue
        dest = licences / name
        dest.mkdir()
        used = set()
        for f in files:
            target = f.name
            n = 2
            while target.lower() in used:     # numpy ships several files called LICENSE
                target = f"{f.stem}-{n}{f.suffix}"
                n += 1
            used.add(target.lower())
            shutil.copyfile(f, dest / target)
    python = python_licence()
    if python is not None:
        (licences / "python").mkdir()
        shutil.copyfile(python, licences / "python" / "LICENSE.txt")
    text = index_text(version=_version(), source_url=source_url, libraries=found,
                      python=sys.version.split()[0], ffmpeg=ffmpeg)
    (out / INDEX).write_text(text, encoding="utf-8", newline="\n")
    missing = check(out)
    if missing:
        raise RuntimeError(f"the notices are missing {missing}")
    return out


def check(folder: Path) -> list[str]:
    """What a notices folder lacks: required files, then required lines.  Empty when whole."""
    folder = Path(folder)
    missing = [rel for rel in REQUIRED if not (folder / rel).is_file()]
    if (folder / INDEX).is_file():
        text = (folder / INDEX).read_text(encoding="utf-8")
        missing += [f"line: {line}" for line in REQUIRED_LINES if line not in text]
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-url", default=None)
    parser.add_argument("--ffmpeg", action="store_true", help="the build carries imageio-ffmpeg")
    args = parser.parse_args(argv)
    try:
        print(write(args.out, source_url=args.source_url, ffmpeg=args.ffmpeg))
    except (OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
