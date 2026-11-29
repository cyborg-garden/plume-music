# -*- mode: python ; coding: utf-8 -*-
# One-folder build of Plume.
#
#   python -m PyInstaller packaging/plume.spec --noconfirm
#
# The result is dist/Plume: a folder with the `plume` program in it (plume.exe on
# Windows).  Run with arguments it is the CLI; with none it opens the page.
# `plume --selfcheck` runs the in-bundle check (packaging/plume_selfcheck.py).
import ctypes.util
import importlib.util
import subprocess
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

HERE = Path(SPECPATH)
SRC = HERE.parent / "src"
PKG = SRC / "plume"

# plume imports its own modules by name (cli._import, plume.__getattr__), which the
# analysis cannot follow.  Take every one.
plume_modules = sorted(collect_submodules("plume"))
# mido loads its backend by name.
third_party = ["numpy", "scipy", "soundfile", "sounddevice", "mido", "mido.backends.rtmidi",
               "rtmidi", "onnxruntime", "imageio_ffmpeg"]
missing = [m for m in third_party if importlib.util.find_spec(m.split(".")[0]) is None]
if missing:
    raise SystemExit(f"not installed, so the build would leave them out: {missing}")

# The self-check reads this list back and imports each name inside the bundle.
listing = Path(workpath) / "selfcheck_modules.txt"
listing.parent.mkdir(parents=True, exist_ok=True)
listing.write_text("\n".join([*plume_modules, *third_party]) + "\n", encoding="utf-8")

datas = [(str(listing), "selfcheck")]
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
    hiddenimports=[*plume_modules, *third_party, "plume_selfcheck"],
    runtime_hooks=[str(HERE / "rth_portaudio.py")],
    # pytest: plume refuses to start a real child when pytest is loaded.  The rest is
    # weight nothing here uses.
    excludes=["pytest", "_pytest", "tkinter", "setuptools", "pip", "wheel"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="plume",
    console=True,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Plume", upx=False)
