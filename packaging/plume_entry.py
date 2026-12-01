"""The program a one-folder build runs: plume's CLI, or the app when there are no arguments.

:func:`plume.childproc.main` does the work: it drops the working folder from the
import path, runs the CLI when there are arguments, and calls the window function
only when there are none.  The window function runs ``plume app``.  A child the
app starts always has arguments.

Arguments that start with ``--selfcheck`` run the in-bundle check
(``plume_selfcheck``) instead.  No plume verb starts that way.

On Windows one build holds two programs made from this file: ``Plume.exe``, with no
console, for a double-click, and ``plume-cli.exe``, a console program.  They cannot
both be called plume, because Windows file names ignore case.  ``Plume.exe`` only
starts ``plume-cli.exe`` with the same arguments, in a console that has no window,
and waits for it.  So the app, and every take it starts, run in a console: the
Ctrl-Break that ends a take gracefully needs one, and a program with no console
cannot send it.

``Plume.exe`` names itself to ``plume-cli.exe`` in :data:`LAUNCHER_ENV`.  ``plume
app`` watches that process and quits the way Quit does once it is gone, so ending
``Plume.exe`` or a crash of it never leaves the bridge or a take running unseen.
"""
import os
import subprocess
import sys

SELFCHECK_PREFIX = "--selfcheck"
#: The Windows programs.  Keep in step with packaging/plume.spec.
WINDOWED_EXE = "Plume.exe"
CONSOLE_EXE = "plume-cli.exe"
#: A console program started with this gets a console with no window.
CREATE_NO_WINDOW = 0x08000000
#: The launcher's pid, for the console program.  Keep in step with plume.app.LAUNCHER_ENV.
LAUNCHER_ENV = "PLUME_LAUNCHER_PID"


def _window():
    from plume.cli import main

    return main(["app"])


def is_windowed_launcher() -> bool:
    """True in the Windows program that has no console."""
    return (sys.platform == "win32" and bool(getattr(sys, "frozen", False))
            and os.path.basename(sys.executable).lower() == WINDOWED_EXE.lower())


def run_console_program(args, popen=subprocess.Popen) -> int:
    """Start the console program beside this one, with no window, and wait for it.

    It is told this process's pid, so ``plume app`` can quit once this process is gone.
    """
    console = os.path.join(os.path.dirname(sys.executable), CONSOLE_EXE)
    env = {**os.environ, LAUNCHER_ENV: str(os.getpid())}
    proc = popen([console, *args], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, close_fds=True,
                 env=env)
    return int(proc.wait() or 0)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if is_windowed_launcher():
        return run_console_program(args)

    from plume import childproc

    if args[:1] and args[0].startswith(SELFCHECK_PREFIX):
        childproc.drop_working_folder()
        import plume_selfcheck

        return plume_selfcheck.run(args)
    return childproc.main(args, window=_window)


if __name__ == "__main__":
    sys.exit(main())
