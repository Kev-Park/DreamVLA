"""Inspect task entry points without importing the simulator."""
import argparse
import json

from .catalog import catalog, get_task


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    describe = commands.add_parser("describe")
    describe.add_argument("name", choices=list(catalog()))
    args = parser.parse_args(argv)
    result = list(catalog()) if args.command == "list" else get_task(args.name).describe()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
