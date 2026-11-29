"""The program a one-folder build runs: plume's CLI, or the page when there are no arguments.

:func:`plume.childproc.main` does the work: it drops the working folder from the
import path, runs the CLI when there are arguments, and calls the window function
only when there are none.  A child the page starts always has arguments.

Arguments that start with ``--selfcheck`` run the in-bundle check
(``plume_selfcheck``) instead.  No plume verb starts that way.
"""
import sys

SELFCHECK_PREFIX = "--selfcheck"


def _window():
    from plume.cli import main

    return main(["gui"])


def main(argv=None):
    from plume import childproc

    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] and args[0].startswith(SELFCHECK_PREFIX):
        childproc.drop_working_folder()
        import plume_selfcheck

        return plume_selfcheck.run(args)
    return childproc.main(args, window=_window)


if __name__ == "__main__":
    sys.exit(main())
