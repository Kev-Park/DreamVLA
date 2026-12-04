"""Common entry point; optional runtimes are imported only by their commands."""

import argparse
import runpy
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup", "env", "task", "drawer-button"])
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args = parser.parse_args(argv[:1])
    if args.command == "setup":
        from .setup import main as setup_main

        return setup_main(argv[1:])
    if args.command == "env":
        from .environments import main as environment_main

        return environment_main(argv[1:])
    if args.command == "task":
        from .tasks.__main__ import main as task_main

        return task_main(argv[1:])
    # Existing module/argument semantics stay intact.
    sys.argv = ["dreamvla drawer-button", *argv[1:]]
    runpy.run_module("dreamvla_drawer_button", run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
