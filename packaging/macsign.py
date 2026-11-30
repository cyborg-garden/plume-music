"""Sign Plume.app with the hardened runtime, inside out.  macOS only.

    python packaging/macsign.py dist/Plume.app --entitlements packaging/entitlements.plist [--identity -]

PyInstaller signs what it collects, but not with the hardened runtime when the
identity is ad-hoc (``-``).  So every Mach-O file in the bundle is signed again,
deepest first, with ``--options runtime``.  The app itself is signed last, with
the entitlements: the mic, and library validation off, which an ad-hoc build
needs (see docs/design/packaging.md, Signing).  A real identity changes only
``--identity``.

Then ``codesign --verify --deep --strict`` must pass, the signature must carry
the runtime flag, and the entitlements must hold the mic.  Exit 0 when all of
that is true.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

#: The first four bytes of a Mach-O file, thin or universal, either byte order.
MACHO_MAGIC = {
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",   # 32-bit
    b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",   # 64-bit
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",   # universal
}
MIC_ENTITLEMENT = "com.apple.security.device.audio-input"


def is_macho(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) in MACHO_MAGIC
    except OSError:
        return False


def inner_binaries(app: Path) -> list[Path]:
    """Every Mach-O file inside the app except its main program, deepest first.

    Links are left out: the file they point at is signed under its own name.
    """
    main = main_program(app)
    found = []
    for root, dirs, files in os.walk(app / "Contents"):
        dirs.sort()
        for name in sorted(files):
            path = Path(root, name)
            if path.is_symlink() or path == main:
                continue
            if is_macho(path):
                found.append(path)
    return sorted(found, key=lambda p: (-len(p.relative_to(app).parts), str(p)))


def main_program(app: Path) -> Path:
    import plistlib  # noqa: PLC0415

    with open(app / "Contents" / "Info.plist", "rb") as f:
        info = plistlib.load(f)
    return app / "Contents" / "MacOS" / info["CFBundleExecutable"]


def sign_commands(app: Path, entitlements: Path, identity: str = "-") -> list[list[str]]:
    """The codesign calls, in order: each inner binary, then the app with its entitlements."""
    base = ["codesign", "--force", "--options", "runtime", "--timestamp=none", "--sign", identity]
    cmds = [[*base, str(p)] for p in inner_binaries(app)]
    cmds.append([*base, "--entitlements", str(entitlements), str(app)])
    return cmds


def verify(app: Path, run=subprocess.run) -> list[str]:
    """What is wrong with the app's signature.  Empty when it is good."""
    problems = []
    done = run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app)],
               capture_output=True, text=True)
    if done.returncode != 0:
        problems.append(f"codesign --verify failed: {done.stderr.strip()[-400:]}")
    done = run(["codesign", "--display", "--verbose=2", str(app)], capture_output=True, text=True)
    details = done.stdout + done.stderr
    flags = next((line for line in details.splitlines() if "flags=" in line), "")
    if "runtime" not in flags:
        problems.append(f"no hardened runtime: {flags or details.strip()[-200:]}")
    done = run(["codesign", "--display", "--entitlements", "-", "--xml", str(app)],
               capture_output=True, text=True)
    if MIC_ENTITLEMENT not in done.stdout:
        problems.append("the mic entitlement is not in the signature")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("app", type=Path)
    parser.add_argument("--entitlements", type=Path, required=True)
    parser.add_argument("--identity", default="-")
    args = parser.parse_args(argv)
    if sys.platform != "darwin":
        print("error: signing runs on macOS only", file=sys.stderr)
        return 2
    cmds = sign_commands(args.app, args.entitlements, args.identity)
    for cmd in cmds:
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            print(f"error: {' '.join(cmd)}\n{done.stderr}", file=sys.stderr)
            return 1
    print(f"signed {len(cmds) - 1} inner files, then the app")
    problems = verify(args.app)
    for p in problems:
        print(f"error: {p}", file=sys.stderr)
    if not problems:
        print("signature verifies, with the hardened runtime and the mic entitlement")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
