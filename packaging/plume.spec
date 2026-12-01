# -*- mode: python ; coding: utf-8 -*-
# One-folder build of Plume.
#
#   python -m PyInstaller packaging/plume.spec --noconfirm
#
# The result is dist/Plume: a folder with the `plume` program in it.  Run with
# arguments it is the CLI; with none it opens the app (`plume app`).
# `plume --selfcheck` runs the in-bundle check (packaging/plume_selfcheck.py).
#
# Windows: the folder holds two programs from one build.  Plume.exe has no console
# and is the one to double-click; plume-cli.exe is the console program (see
# packaging/plume_entry.py for why they differ).
#
# macOS: also dist/Plume.app, the same build as an app bundle.  Sign it afterwards
# with packaging/macsign.py: the hardened runtime is not on until then.  The Mac
# build carries pywebview, so `plume app` opens in a window of its own
# (plume.appwindow), and refuses to build without it.  Windows and Linux open the
# default browser and carry no window toolkit.
#
# Every build carries a notices folder (packaging/notices.py): inside the bundle,
# where the self-check finds it, and at the top of dist/Plume.  PLUME_SOURCE_URL
# names the source in it.
#
# imageio-ffmpeg is left out: every ffmpeg it carries is a GPL build, and one is
# marked unredistributable (docs/design/packaging.md, Extras).
import ctypes.util
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

HERE = Path(SPECPATH)
# The app icon: a carved stone in one pale line, with the amber "now" dot.
ICON_DIR = HERE / "icon"
SRC = HERE.parent / "src"
PKG = SRC / "plume"
sys.path.insert(0, str(HERE))
import notices  # noqa: E402
import plume_entry  # noqa: E402

with open(HERE.parent / "pyproject.toml", "rb") as f:
    VERSION = tomllib.load(f)["project"]["version"]

# plume imports its own modules by name (cli._import, plume.__getattr__), which the
# analysis cannot follow.  Take every one.
plume_modules = sorted(collect_submodules("plume"))
# mido loads its backend by name.
third_party = ["numpy", "scipy", "soundfile", "sounddevice", "mido", "mido.backends.rtmidi",
               "rtmidi", "onnxruntime"]
# The Mac window toolkit, and its Cocoa backend, which pywebview finds by name.
window_imports, window_hidden = plume_entry.window_modules(sys.platform)
missing = plume_entry.missing_modules([*third_party, *window_imports, *window_hidden])
if missing:
    raise SystemExit(f"not installed, so the build would leave them out: {missing}")

# The self-check reads this list back and imports each name inside the bundle.
listing = Path(workpath) / "selfcheck_modules.txt"
listing.parent.mkdir(parents=True, exist_ok=True)
listing.write_text("\n".join([*plume_modules, *third_party, *window_imports]) + "\n",
                   encoding="utf-8")

NOTICES = Path(workpath) / "notices"
if NOTICES.exists():
    shutil.rmtree(NOTICES)
notices.write(NOTICES, source_url=os.environ.get("PLUME_SOURCE_URL") or None, ffmpeg=False)

datas = [(str(listing), "selfcheck"), (str(NOTICES), "notices")]
for folder in ("styles", "samples", "gui_static", "guide", "listen/models"):
    datas.append((str(PKG / folder), f"plume/{folder}"))

binaries = []
if sys.platform.startswith("linux"):
    # The sounddevice wheel carries PortAudio on macOS and Windows only.  The
    # soundfile wheel carries libsndfile on all three.
    soname = ctypes.util.find_library("portaudio")
    found = None
    if soname:
        cache = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
        for line in cache.splitlines():
            if soname in line and "=>" in line:
                found = line.split("=>")[1].strip()
                break
    if not found:
        raise SystemExit("libportaudio2 is not installed: the Linux bundle would have no PortAudio")
    binaries.append((found, "."))

a = Analysis(
    [str(HERE / "plume_entry.py")],
    pathex=[str(SRC), str(HERE)],
    binaries=binaries,
    datas=datas,
    hiddenimports=[*plume_modules, *third_party, *window_imports, *window_hidden,
                   "plume_selfcheck", "plume_entry", "notices"],
    runtime_hooks=[str(HERE / "rth_portaudio.py")],
    # pytest: plume refuses to start a real child when pytest is loaded.  imageio_ffmpeg:
    # its ffmpeg must not ship (above).  The rest is weight nothing here uses.
    excludes=["pytest", "_pytest", "imageio_ffmpeg", "tkinter", "setuptools", "pip", "wheel"],
    noarchive=False,
)
pyz = PYZ(a.pure)
programs = []
if sys.platform == "win32":
    # Two programs, one build.  The names come from plume_entry, which tells them apart.
    for name, console in ((plume_entry.CONSOLE_EXE, True), (plume_entry.WINDOWED_EXE, False)):
        programs.append(EXE(
            pyz, a.scripts, [],
            exclude_binaries=True,
            name=name.removesuffix(".exe"),
            console=console,
            upx=False,
            icon=str(ICON_DIR / "plume.ico"),
        ))
else:
    programs.append(EXE(
        pyz, a.scripts, [],
        exclude_binaries=True,
        name="plume",
        console=True,
        upx=False,
    ))
coll = COLLECT(*programs, a.binaries, a.datas, name="Plume", upx=False)

# The notices at the top of the folder too, where a person who unpacks it sees them.
shutil.copytree(NOTICES, Path(DISTPATH) / "Plume" / "notices", dirs_exist_ok=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Plume.app",
        bundle_identifier="garden.cyborg.plume",
        icon=str(ICON_DIR / "plume.icns"),
        version=VERSION,
        info_plist={
            "CFBundleName": "Plume",
            "CFBundleDisplayName": "Plume",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSMicrophoneUsageDescription":
                "Plume listens to your playing so the band can follow you.",
            "NSHighResolutionCapable": True,
            "LSApplicationCategoryType": "public.app-category.music",
        },
    )
