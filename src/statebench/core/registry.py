"""Find a task: its grading half (``statebench.tasks.<name>.grading``) or, host-side only, its host half (``task``).

Standard library only: this module ships into the grader container. ``load_grading`` imports only the grading module,
never the task's host half; ``load_task`` (host only) imports the host half and checks it has what the contract needs.

``tasks_dir`` adds a folder of task packages (each ``<tasks_dir>/<name>/`` with ``__init__.py``) searched *before*
``src/statebench/tasks``, so a copy of a task kept elsewhere (for example a deliberately broken grader in the release
gate) is the one that loads. It works under ``python -I``, where ``PYTHONPATH`` is ignored.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType

from statebench.core.seeds import variants_for_split
from statebench.core.types import NAME_RE

TASKS_PACKAGE = "statebench.tasks"
HOST_FUNCTIONS = ("generate", "prompt", "oracle", "cheats", "near_misses")


class UnknownTaskError(LookupError):
    """No such task (or no grading module / grade() for it)."""


class TaskDefinitionError(ValueError):
    """A task's host half is missing something the contract requires."""


def use_tasks_dir(tasks_dir: str | os.PathLike[str]) -> None:
    """Search ``tasks_dir`` for task packages first. Call before importing any task from it."""
    import statebench.tasks as tasks_pkg

    path = os.path.abspath(os.fspath(tasks_dir))
    if not os.path.isdir(path):
        raise UnknownTaskError(f"tasks dir does not exist: {path}")
    if path in tasks_pkg.__path__:
        tasks_pkg.__path__.remove(path)
    tasks_pkg.__path__.insert(0, path)


def _import(name: str, submodule: str, tasks_dir: str | os.PathLike[str] | None) -> ModuleType:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise UnknownTaskError(f"unknown task {name!r}")
    if tasks_dir is not None:
        use_tasks_dir(tasks_dir)
    package = f"{TASKS_PACKAGE}.{name}"
    module_name = f"{package}.{submodule}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name in (package, module_name):
            raise UnknownTaskError(f"unknown task {name!r}") from None
        raise


def load_grading(name: str, tasks_dir: str | os.PathLike[str] | None = None) -> ModuleType:
    """Import and return ``statebench.tasks.<name>.grading``.

    Raises ``UnknownTaskError`` if the name is not snake_case or no such task package / grading module / ``grade()``
    exists. Any other import failure (a broken grading module) propagates unchanged.
    """
    module = _import(name, "grading", tasks_dir)
    if not callable(getattr(module, "grade", None)):
        raise UnknownTaskError(f"task {name!r} has no grade() in its grading module")
    return module


def load_task(name: str, tasks_dir: str | os.PathLike[str] | None = None) -> ModuleType:
    """Host only. Import ``statebench.tasks.<name>.task`` and check it against the Task module contract.

    Checks: ``NAME == name``; ``VARIANTS`` a non-empty sequence of unique non-empty strings; ``HELDOUT_VARIANTS`` a
    sequence of strings, all in ``VARIANTS``, leaving at least one for dev/train; ``generate``, ``prompt``,
    ``oracle``, ``cheats`` and ``near_misses`` callable. Raises ``UnknownTaskError`` or ``TaskDefinitionError``.
    """
    module = _import(name, "task", tasks_dir)
    problems: list[str] = []
    if getattr(module, "NAME", None) != name:
        problems.append(f"NAME must be {name!r}")
    variants = getattr(module, "VARIANTS", None)
    heldout = getattr(module, "HELDOUT_VARIANTS", None)
    if not isinstance(variants, (list, tuple)) or not all(isinstance(v, str) and v for v in variants):
        problems.append("VARIANTS must be a list or tuple of non-empty strings")
    elif not isinstance(heldout, (list, tuple)) or not all(isinstance(v, str) for v in heldout):
        problems.append("HELDOUT_VARIANTS must be a list or tuple of strings")
    else:
        try:
            variants_for_split("dev", variants, heldout)
        except ValueError as exc:
            problems.append(str(exc))
    for fn in HOST_FUNCTIONS:
        if not callable(getattr(module, fn, None)):
            problems.append(f"{fn}() missing")
    if problems:
        raise TaskDefinitionError(f"task {name!r}: " + "; ".join(problems))
    return module
