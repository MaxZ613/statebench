"""``python -m statebench.export <format> [options]``: one subcommand per export format.

    python -m statebench.export harbor --task toy_sum --split dev --first 0 --seeds 3 --out exports/harbor

Each format is a module of this package with its own ``main(argv) -> int``; this file only dispatches.
"""

from __future__ import annotations

import importlib
import sys

# subcommand -> module (each has ``main(argv: list[str]) -> int``).
SUBCOMMANDS: dict[str, str] = {
    "harbor": "statebench.export.harbor",  # s6-a: Harbor task folders
    "sft": "statebench.export.sft",  # s6-b: SFT JSONL (imported only when this subcommand runs)
}

USAGE = ("usage: python -m statebench.export {" + ",".join(SUBCOMMANDS) + "} [options]\n"
         "       python -m statebench.export <format> --help\n")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.stderr.write(USAGE)
        return 2
    if args[0] in ("-h", "--help"):
        sys.stdout.write(USAGE)
        return 0
    name, rest = args[0], args[1:]
    module = SUBCOMMANDS.get(name)
    if module is None:
        sys.stderr.write(f"unknown export format {name!r}\n{USAGE}")
        return 2
    return importlib.import_module(module).main(rest)


if __name__ == "__main__":
    sys.exit(main())
