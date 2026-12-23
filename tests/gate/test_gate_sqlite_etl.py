"""Release gate for sqlite_etl with the local runner (Windows: Git Bash and the host's Python; no Docker): one seed per
dev variant through the real grader subprocess, and planted graders with one rule removed, which the gate must catch.
The Docker runs are in ``tests/gate/test_gate_sqlite_etl_docker.py`` and the s4-b report."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from statebench.gate.runner import run_gate
from statebench.runners.local import find_bash

pytestmark = pytest.mark.skipif(find_bash() is None, reason="needs bash")

TASK = Path(__file__).resolve().parents[2] / "src" / "statebench" / "tasks" / "sqlite_etl"
SEEDS = [0, 1, 2, 3, 5]  # malformed_rows, mixed_encodings (UTF-8 CSV), duplicates, bad_timestamps, Latin-1 CSV


def test_sqlite_etl_passes_the_local_gate():
    report = run_gate("sqlite_etl", seeds=SEEDS, repeats=2, jobs=4)
    assert report.failures == [] and report.ok, report.lines()
    assert report.variants_missing == []


def _copy(tmp_path: Path) -> Path:
    tasks_dir = tmp_path / "broken tasks"
    shutil.copytree(TASK, tasks_dir / "sqlite_etl", ignore=shutil.ignore_patterns("__pycache__"))
    return tasks_dir


def _patch(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"patch target not found in {path.name}: {old!r}"
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("old, new, caught", [
    # A grader that takes any table-like name (a view or virtual table) as the table.
    ('            elif entry.kind != "table":', '            elif False:',
     {"cheat:view_over_table", "cheat:virtual_table"}),
    # A grader that only counts rows.
    ("        if table_digest(rows) != self.instance.params",
     "        if False and table_digest(rows) != self.instance.params",
     {"cheat:right_count_wrong_rows", "near_miss:amount_dash_as_text"}),
    # A grader that compares column names only, not the declared types.
    ("            have = [(_lower(c.name), _lower(c.type.strip())) for c in cols]\n"
     "            if have != [(_lower(n), _lower(t)) for n, t in want]:",
     "            have = [_lower(c.name) for c in cols]\n"
     "            if have != [_lower(n) for n, t in want]:",
     {"near_miss:int_not_integer"}),
])
def test_gate_catches_a_grader_without_a_rule(tmp_path, old, new, caught):
    tasks_dir = _copy(tmp_path)
    _patch(tasks_dir / "sqlite_etl" / "grading.py", old, new)
    report = run_gate("sqlite_etl", seeds=[2], repeats=2, tasks_dir=tasks_dir, jobs=4)
    assert caught <= report.failed_rows(), report.lines()
    assert "oracle" not in report.failed_rows()
