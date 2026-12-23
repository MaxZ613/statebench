"""Static portability check over every task package: what ships into the grader may import only the standard
library, ``statebench.core`` and the task's own grading module; a task's ``__init__.py`` imports nothing.

Complements test_portability.py (which checks the imports one run actually executed) by also catching imports in
branches a test never reaches.
"""

import ast
import sys
from pathlib import Path

from tests.core._helpers import FAKE_GRADING, SRC

TASKS_ROOT = SRC / "statebench" / "tasks"


def task_packages(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "__init__.py").is_file())


def _imported(tree: ast.AST) -> list[tuple[str, int]]:
    """(module name, relative level) for every import statement, nested ones included."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(alias.name, 0) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                out.append((node.module, node.level))
            else:  # "from . import x": the names are the modules
                out += [(alias.name, node.level) for alias in node.names]
    return out


# The one exception: git_bisect_pair's grader extends git_bisect_hard's by import
# (``from statebench.tasks.git_bisect_hard import grading``), guarded by its EXTENDS version check; every task's
# grading half is in the grader image, and git_bisect_hard's package marker imports nothing. Only that grading module
# is allowed, never another module of the package (its host half, for example; s5h-k2b, review S3).
EXTENDS = {"git_bisect_pair": "statebench.tasks.git_bisect_hard.grading"}


def _extends_ok(tree: ast.AST, mod: str, allowed: str | None) -> bool:
    """Whether every import of ``mod`` in ``tree`` reaches exactly the ``allowed`` module and nothing else."""
    if allowed is None:
        return False
    if mod == allowed:
        return True
    package, _, leaf = allowed.rpartition(".")
    if mod != package:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == package for alias in node.names):
            return False  # "import <package>" reaches every module of it
        if isinstance(node, ast.ImportFrom) and node.module == package and not node.level:
            if any(alias.name != leaf for alias in node.names):
                return False
    return True


def import_problems(pkg: Path) -> list[str]:
    name = pkg.name
    problems = []
    init = pkg / "__init__.py"
    for mod, _ in _imported(ast.parse(init.read_text(encoding="utf-8"))):
        problems.append(f"{name}/__init__.py imports {mod or '.'} (must import nothing)")
    grading = pkg / "grading.py"
    if not grading.is_file():
        return problems + [f"{name}/grading.py missing"]
    own = f"statebench.tasks.{name}.grading"
    tree = ast.parse(grading.read_text(encoding="utf-8"))
    for mod, level in _imported(tree):
        if level:
            problems.append(f"{name}/grading.py relative import {'.' * level}{mod} (use absolute statebench.core)")
        elif mod.split(".")[0] in sys.stdlib_module_names:
            continue
        elif mod == "statebench.core" or mod.startswith("statebench.core.") or mod == own:
            continue
        elif _extends_ok(tree, mod, EXTENDS.get(name)):
            continue
        else:
            problems.append(f"{name}/grading.py imports {mod}")
    return problems


def test_every_task_package_imports_only_portable_modules():
    problems = [p for pkg in task_packages(TASKS_ROOT) for p in import_problems(pkg)]
    assert problems == []


def test_the_scan_is_not_vacuous_and_catches_planted_imports(tmp_path):
    """Today src/statebench/tasks has no tasks; prove the scan works on a temp copy with planted bad imports."""
    root = tmp_path / "tasks"
    good = root / "good_task"
    good.mkdir(parents=True)
    (good / "__init__.py").write_text("", encoding="utf-8")
    (good / "grading.py").write_text(FAKE_GRADING, encoding="utf-8")
    bad = root / "bad_task"
    bad.mkdir()
    (bad / "__init__.py").write_text("from . import task\n", encoding="utf-8")
    (bad / "grading.py").write_text(
        FAKE_GRADING
        + "\ndef _later():\n    import statebench.runners\n    from statebench.tasks.bad_task import task\n"
        + "    import requests\n    from . import helpers\n",
        encoding="utf-8",
    )
    assert [p.name for p in task_packages(root)] == ["bad_task", "good_task"]
    assert import_problems(good) == []
    found = import_problems(bad)
    assert any("__init__.py imports" in p for p in found)
    for planted in ("statebench.runners", "statebench.tasks.bad_task", "requests", "relative import .helpers"):
        assert any(planted in p for p in found), (planted, found)


def test_the_extends_exception_allows_only_the_extended_grading_module(tmp_path):
    """git_bisect_pair may import git_bisect_hard's grading module, and nothing else of that package (s5h-k2b)."""
    pkg = tmp_path / "tasks" / "git_bisect_pair"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for line, ok in (("from statebench.tasks.git_bisect_hard import grading as hg", True),
                     ("import statebench.tasks.git_bisect_hard.grading", True),
                     ("from statebench.tasks.git_bisect_hard.grading import CHECKS", True),
                     ("from statebench.tasks.git_bisect_hard import task", False),
                     ("from statebench.tasks.git_bisect_hard import grading, history", False),
                     ("import statebench.tasks.git_bisect_hard", False),
                     ("from statebench.tasks.git_bisect_hard.task import LIMITS", False)):
        (pkg / "grading.py").write_text(FAKE_GRADING + "\n" + line + "\n", encoding="utf-8")
        assert (import_problems(pkg) == []) == ok, (line, import_problems(pkg))
