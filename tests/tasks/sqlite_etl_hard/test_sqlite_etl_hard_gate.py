"""Release gate for sqlite_etl_hard with the local runner (Windows: Git Bash and the host's Python; no Docker): one seed
per dev variant through the real grader subprocess, and planted graders with one rule removed, which the gate must
catch. The Docker runs (dev ``--first 1 --seeds 6``, held-out ``--first 900004 --seeds 8``) are in the s5h-e report."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from statebench.gate.runner import run_gate
from statebench.runners.local import find_bash

pytestmark = pytest.mark.skipif(find_bash() is None, reason="needs bash")

TASK = Path(__file__).resolve().parents[3] / "src" / "statebench" / "tasks" / "sqlite_etl_hard"
SEEDS = [0, 1, 3, 6, 17]  # amended_resends, naive_iso, closed_accounts, qa_accounts; 17: a Windows-1252 users.csv


def test_sqlite_etl_hard_passes_the_local_gate():
    report = run_gate("sqlite_etl_hard", seeds=SEEDS, repeats=2, jobs=4)
    assert report.failures == [] and report.ok, report.lines()
    assert report.variants_missing == []


def _patch(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"patch target not found in {path.name}: {old!r}"
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("old, new, caught", [
    # A grader that takes any table-like name (a view or virtual table) as the table.
    ('            elif entry.kind != "table":', '            elif False:',
     {"cheat:view_over_table", "cheat:virtual_table"}),
    # A grader that only counts rows: the version, distractor and correction mistakes keep the row counts.
    ("        if table_digest(rows) != self.instance.params",
     "        if len(rows) == 0 and table_digest(rows) != self.instance.params",
     {"cheat:right_count_wrong_rows", "near_miss:amount_dash_as_text", "cheat:correction_ignored",
      "near_miss:last_record_in_file", "near_miss:offset_sign_flipped", "near_miss:local_time_kept"}),
    # A grader that never reads the users table.
    ('            results["users_rows_correct"] = _run(lambda: g.rows_correct("users"))',
     '            results["users_rows_correct"] = (True, "")',
     {"cheat:distractor_users", "cheat:old_versions_kept", "near_miss:backup_merged",
      "near_miss:last_record_in_file", "near_miss:mojibake", "near_miss:csv_split_on_commas",
      "near_miss:long_record_merged"}),
])
def test_gate_catches_a_grader_without_a_rule(tmp_path, old, new, caught):
    tasks_dir = tmp_path / "broken tasks"
    shutil.copytree(TASK, tasks_dir / "sqlite_etl_hard", ignore=shutil.ignore_patterns("__pycache__"))
    _patch(tasks_dir / "sqlite_etl_hard" / "grading.py", old, new)
    report = run_gate("sqlite_etl_hard", seeds=[0], repeats=2, tasks_dir=tasks_dir, jobs=4)
    assert caught <= report.failed_rows(), report.lines()
    assert "oracle" not in report.failed_rows()
