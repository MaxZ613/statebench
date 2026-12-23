"""``python -m statebench.gate --task NAME [--runner local|docker] [--seeds N] [--first SEED] [--split dev|heldout]
[--repeats K] [--jobs J]``

Exit 0 when every row is green, 1 on any failure, 2 when the call is wrong (unknown task, bad split or counts, a
grading interpreter that does not exist, a ``--src`` whose grader differs from the task being gated).
``--tasks-dir`` loads a task copy kept elsewhere (the gate's own tests plant broken graders that way); ``--python`` and
``--src`` choose the interpreter and the ``src`` folder the grading subprocess uses (default: this interpreter and the
``src`` this package was imported from). ``--first`` picks where the run of seeds starts (default: the split's first).
"""

from __future__ import annotations

import argparse
import sys

from statebench.gate.runner import (DEFAULT_JOBS, DEFAULT_REPEATS, DEFAULT_SEEDS, GATE_RUNNERS, GATE_SPLITS,
                                    GateUsageError, run_gate)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m statebench.gate", description="Release gate for one task.")
    p.add_argument("--task", required=True)
    p.add_argument("--split", choices=GATE_SPLITS, default="dev")
    p.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="how many consecutive seeds")
    p.add_argument("--first", type=int, default=None, help="first seed (default: the split's first)")
    p.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="gradings per workspace (stability)")
    p.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="actors run in parallel")
    p.add_argument("--tasks-dir", default=None, help="folder of task packages searched first")
    p.add_argument("--runner", choices=GATE_RUNNERS, default="local",
                   help="local: host folders (fast); docker: agent and grader containers (the real sandbox; "
                        "needs Docker running, and the first run builds the images)")
    p.add_argument("--python", default=None, help="interpreter for the grading subprocess")
    p.add_argument("--src", default=None, help="src folder holding statebench for the grading subprocess")
    args = p.parse_args(argv)
    try:
        report = run_gate(args.task, split=args.split, seeds=args.seeds, first=args.first, repeats=args.repeats,
                          tasks_dir=args.tasks_dir, python=args.python, src=args.src, jobs=args.jobs,
                          runner=args.runner)
    except GateUsageError as exc:
        sys.stderr.write(f"gate: error: {exc}\n")
        return 2
    except Exception as exc:
        if args.split != "heldout":
            raise
        # A traceback could show held-out seeds or instance contents: one generic line instead.
        sys.stderr.write(f"gate: error: internal error ({type(exc).__name__}); held-out details are not shown\n")
        return 1
    for line in report.lines():
        print(line)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
