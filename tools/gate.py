"""Run the release gate on THIS checkout's code, whichever checkout the venv's installed package points at.

    .venv/Scripts/python.exe tools/gate.py --task toy_sum --runner docker --first 1 --seeds 2
    <main repo venv python> <worktree>/tools/gate.py --task git_repair --split dev --first 0 --seeds 4

Every argument goes to ``python -m statebench.gate`` unchanged (see its docstring). The venv installs ``statebench``
from the main checkout, so inside a git worktree a plain ``python -m statebench.gate`` would load the main checkout's
tasks ("unknown task" for a task that only exists in the worktree) and, with ``--runner docker``, build the sandbox
images from the main checkout's files. This wrapper puts this checkout's ``src`` first on ``sys.path`` before anything
is imported, so the task registry, the grading subprocess (``--src`` defaults to the imported package's ``src``) and
both Docker images (built from the imported package's files and the ``docker/`` folder beside it) all come from the
same place. It prints that ``src`` folder on stderr as ``gate: using src <path>`` and refuses to run (exit 2) if the
imported package is not the one under this checkout.
"""

from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, SRC)  # before any statebench import: this checkout wins over the installed package
    import statebench

    used = os.path.dirname(os.path.dirname(os.path.abspath(statebench.__file__)))
    sys.stderr.write(f"gate: using src {used}\n")
    if os.path.normcase(os.path.realpath(used)) != os.path.normcase(os.path.realpath(SRC)):
        sys.stderr.write(f"gate: error: imported statebench from {used}, not this checkout's {SRC}\n")
        return 2
    from statebench.gate.__main__ import main as gate_main

    return gate_main(argv)


if __name__ == "__main__":
    sys.exit(main())
