"""Standalone grading entry point (``docs/architecture.md``, "Grader portability").

    python -I -m statebench.core.grade_cli --task NAME --instance FILE|- --workspace DIR --out SNAPSHOT_DIR
                                           [--tasks-dir DIR] [--sweep]

**Always run with ``-I``, from a working folder outside the workspace.** Without ``-I`` Python puts the current folder
on ``sys.path`` and imports from it, so a planted ``argparse.py`` (or ``runpy.py``) would run inside the grader. This
module refuses to run (exit 2) when not isolated, and when any ``sys.path`` entry or loaded module file is inside the
workspace. That refusal is a guardrail, not the defence: modules Python imports before this file runs can only be
protected by ``-I`` itself.

Extracts the snapshot, runs the task's optional ``extract_facts`` on the snapshot's ``files/`` folder, grades, adds the
shared violations (protected files, snapshot caps) and prints exactly one GradeResult JSON line on stdout. Exit code 0
whenever a result was printed, even reward 0. A crash inside the task's grading code becomes reward 0.0 with violation
``grader_error`` whose detail is the exception type name only (messages can carry workspace text). Exit code 2 with a
one-line error on stderr, and nothing on stdout, when the call itself is wrong: not isolated, unknown task, unreadable
instance, task mismatch, bad folders.

On Linux ``main()`` first makes the process non-dumpable (``core.childproc.make_non_dumpable``), so the children
that parse agent-made bytes (git, SQLite) can't read its memory, descriptors or environment. The release gate's
grader subprocess (``gate.harness``) runs this same ``main()``.

``--instance -`` reads the instance from stdin (the grader container: the hidden params are never in a file that a
same-uid child could open); stdin is then pointed at ``/dev/null``. ``--sweep`` asks for ``core.childproc``'s sweep
(after each untrusted child, every other process of this uid is killed); it only turns on where it is safe
(``childproc.enable_sweep``: Linux, not root, parent PID 1 running the relay: ``RELAY_MARKER`` in
``/proc/1/cmdline``), so it is a no-op on the host, in the gate and in the Linux test container.

Standard library only: this module ships into the grader container.
"""

# No ``from __future__`` import: it is a real import, and nothing may be imported before the isolation check.
import sys

if __name__ == "__main__" and not sys.flags.isolated:
    # Before importing anything else: argparse, json, ... could come from the current folder.
    sys.stderr.write("grade_cli: error: run as 'python -I -m statebench.core.grade_cli' (isolated mode)\n")
    raise SystemExit(2)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from types import ModuleType  # noqa: E402

from statebench.core import childproc, registry  # noqa: E402
from statebench.core.protected import GRADER_ERROR, check_caps, check_protected  # noqa: E402
from statebench.core.snapshot import FACTS_NAME, FILES_DIR, SnapshotCaps, SnapshotError, extract, is_within  # noqa: E402
from statebench.core.types import GradeResult, TaskInstance, Violation  # noqa: E402

EXIT_OK = 0
EXIT_USAGE = 2
UNKNOWN_VERSION = "unknown"

# What task code may raise that we turn into grader_error. SystemExit too: a grader calling sys.exit() must not end
# the CLI without a result. KeyboardInterrupt still stops the run.
_CRASHES = (Exception, SystemExit)


class UsageError(Exception):
    """The call is wrong (not the workspace): reported with exit code 2."""


class GraderVersionMissing(Exception):
    """The grading module has no non-empty string ``GRADER_VERSION``."""


def grader_version(module: ModuleType) -> str:
    """The grading module's ``GRADER_VERSION``; raises ``GraderVersionMissing``."""
    version = getattr(module, "GRADER_VERSION", None)
    if not isinstance(version, str) or not version:
        raise GraderVersionMissing()
    return version


def grader_error(instance: TaskInstance, error: BaseException | str, version: str = UNKNOWN_VERSION) -> GradeResult:
    """The one way a grader_error result is built: reward 0.0, detail = exception type name only."""
    name = error if isinstance(error, str) else type(error).__name__
    return GradeResult.finalize([], [Violation(GRADER_ERROR, name)], grader_version=version, task=instance.task,
                                seed=instance.seed)


def grade_workspace(module: ModuleType, instance: TaskInstance, workspace_dir: str, out_dir: str,
                    caps: SnapshotCaps | None = None) -> GradeResult:
    """Snapshot ``workspace_dir`` into ``out_dir`` and grade it with ``module`` (in process; the CLI's core).

    Raises ``SnapshotError`` only for a wrong call (bad folders). Anything the task's code raises becomes a
    ``grader_error`` result. The result always carries the module's ``GRADER_VERSION``.
    """
    try:
        version = grader_version(module)
    except GraderVersionMissing as exc:
        return grader_error(instance, exc)
    try:
        manifest = extract(workspace_dir, out_dir, caps)
    except SnapshotError:
        raise
    except _CRASHES as exc:  # e.g. the snapshot folder could not be written
        return grader_error(instance, exc, version)
    # Shared violations come from the manifest in memory: task code below could rewrite manifest.json on disk.
    shared = check_protected(manifest, instance) + check_caps(manifest)
    try:
        # Task code must not write to our stdout: the CLI's stdout carries exactly one JSON line.
        with contextlib.redirect_stdout(sys.stderr):
            extract_facts = getattr(module, "extract_facts", None)
            if extract_facts is not None:
                # The snapshot's copy, never the live workspace: no links, caps applied, nothing can change under it.
                facts = extract_facts(os.path.join(out_dir, FILES_DIR))
                text = json.dumps(facts, sort_keys=True, ensure_ascii=True, allow_nan=False)
                with open(os.path.join(out_dir, FACTS_NAME), "w", encoding="utf-8", newline="\n") as f:
                    f.write(text + "\n")
            result = module.grade(out_dir, instance)
            if not isinstance(result, GradeResult):
                raise TypeError("grade() must return a GradeResult")
            violations = list(result.violations)
            for v in shared:
                if v not in violations:
                    violations.append(v)
            # Re-derive from scratch: the CLI, not the task, decides what the checks and violations add up to.
            final = GradeResult.finalize(result.checks, violations, grader_version=version, task=instance.task,
                                         seed=instance.seed)
            final.to_json()  # anything that cannot be printed fails here, as a grader error
    except _CRASHES as exc:  # any grader crash is a zero, never a traceback
        return grader_error(instance, exc, version)
    return final


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -I -m statebench.core.grade_cli",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--task", required=True)
    p.add_argument("--instance", required=True,
                   help="TaskInstance JSON file, outside the workspace, or '-' for stdin")
    p.add_argument("--workspace", required=True, help="the agent's workspace (read only)")
    p.add_argument("--out", required=True, help="snapshot folder to create (must not exist or be empty)")
    p.add_argument("--tasks-dir", default=None,
                   help="extra folder of task packages, searched first (outside the workspace)")
    p.add_argument("--sweep", action="store_true",
                   help="kill this uid's leftover processes after each untrusted child (grader container only)")
    return p


def isolation_problem(workspace: str) -> str | None:
    """Why this process must not grade ``workspace``, or None. Used by ``main()``."""
    if not sys.flags.isolated:
        return "run as 'python -I -m statebench.core.grade_cli' (isolated mode)"
    for entry in sys.path:
        if is_within(entry or os.getcwd(), workspace):
            return "a sys.path entry is inside the workspace"
    for name, mod in list(sys.modules.items()):
        path = getattr(mod, "__file__", None)
        if isinstance(path, str) and is_within(path, workspace):
            return f"module {name!r} was loaded from inside the workspace"
    return None


def _read_stdin() -> bytes:
    data = sys.stdin.buffer.read()
    # Nothing later reads stdin: point it at /dev/null so no child could inherit the pipe.
    null = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(null, 0)
    finally:
        os.close(null)
    return data


def _load_instance(path: str, workspace: str) -> TaskInstance:
    if path != "-" and is_within(path, workspace):
        raise UsageError("the instance file must not be inside the workspace")
    try:
        if path == "-":
            return TaskInstance.from_json(_read_stdin())
        with open(path, "rb") as f:
            return TaskInstance.from_json(f.read())
    except OSError as exc:
        raise UsageError(f"cannot read instance file ({type(exc).__name__})") from None
    except Exception as exc:  # noqa: BLE001 - any malformed instance (bad shape, too deep, ...) is a usage error
        raise UsageError(f"invalid instance file ({type(exc).__name__})") from None


def run(argv: list[str] | None = None, *, require_isolation: bool = False
        ) -> tuple[int, GradeResult | None, str | None]:
    """Parse arguments and grade. Returns (exit code, result or None, one-line error or None)."""
    args = _parser().parse_args(argv)
    try:
        if require_isolation:
            problem = isolation_problem(args.workspace)
            if problem:
                raise UsageError(problem)
        instance = _load_instance(args.instance, args.workspace)
        if args.sweep:
            childproc.enable_sweep()
        if instance.task != args.task:
            raise UsageError(f"--task {args.task!r} does not match the instance's task {instance.task!r}")
        if args.tasks_dir is not None and is_within(args.tasks_dir, args.workspace):
            raise UsageError("--tasks-dir must not be inside the workspace")
        try:
            module = registry.load_grading(args.task, args.tasks_dir)
        except registry.UnknownTaskError as exc:
            raise UsageError(str(exc)) from None
        except _CRASHES as exc:  # a grading module that fails to import is a grader error
            return EXIT_OK, grader_error(instance, exc), None
        try:
            result = grade_workspace(module, instance, args.workspace, args.out)
        except SnapshotError as exc:
            raise UsageError(str(exc)) from None
    except UsageError as exc:
        return EXIT_USAGE, None, str(exc).replace("\n", " ")
    return EXIT_OK, result, None


def main(argv: list[str] | None = None) -> int:
    # Before any child starts (git, SQLite: they parse agent-made bytes): on Linux, no same-uid process may trace this
    # one or open its /proc/<pid>/mem, fd/* or environ (core.childproc, "Threat model").
    try:
        childproc.make_non_dumpable()
    except OSError as exc:
        sys.stderr.write(f"grade_cli: error: cannot make the grader non-dumpable ({type(exc).__name__})\n")
        return EXIT_USAGE
    # While grading, file descriptor 1 points at stderr, so nothing the task does (print at import time, os.write(1),
    # C code) can add to stdout. Only the result line goes to the real stdout.
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        try:
            code, result, error = run(argv, require_isolation=True)
        finally:
            sys.stdout.flush()
    finally:
        os.dup2(saved, 1)
        os.close(saved)
    if result is not None:
        sys.stdout.write(result.to_json() + "\n")
        sys.stdout.flush()
    if error is not None:
        sys.stderr.write(f"grade_cli: error: {error}\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
