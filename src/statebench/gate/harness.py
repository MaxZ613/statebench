"""How the host starts the standalone grader on a chosen ``src`` folder. Host only (never ships into a container).

``python -I -c GRADE_CLI_HARNESS <src> <grade_cli args...>`` runs ``statebench.core.grade_cli`` as ``__main__`` in
isolated mode with only ``<src>`` on ``sys.path`` (nothing from the current folder), so a worktree grades with its own
code even when the editable install points at another checkout. Used by the release gate and by the tests.
"""

GRADE_CLI_HARNESS = (
    "import sys, runpy; sys.path.insert(0, sys.argv.pop(1)); "
    "runpy.run_module('statebench.core.grade_cli', run_name='__main__', alter_sys=True)"
)
