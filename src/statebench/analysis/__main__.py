"""``python -m statebench.analysis advantages --runs RUN_DIR [RUN_DIR ...] [--eps 1e-6] [--examples K] [--json]``.

Reads finished runs' ``episodes.jsonl`` (read-only) and prints what GRPO would learn from them. Exit codes: 0 done,
2 usage or missing folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from statebench.analysis import advantages as adv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m statebench.analysis")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("advantages", help="group attempts by (run, task, grader version, seed) and report signal")
    a.add_argument("--runs", nargs="+", required=True, type=Path, help="run folders (or a folder of runs)")
    a.add_argument("--eps", type=float, default=adv.DEFAULT_EPS)
    a.add_argument("--examples", type=int, default=3, help="how many mixed example groups to explain in words")
    a.add_argument("--json", action="store_true", help="machine output (includes every group)")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    if args.eps < 0 or args.examples < 0:
        print("error: --eps and --examples must be >= 0", file=sys.stderr)
        return 2
    try:
        res = adv.analyse(args.runs, args.eps, args.examples)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(adv.to_json(res) if args.json else adv.to_markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
