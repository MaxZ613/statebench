"""Release gate for git_repair with the local runner (Windows: Git Bash and Git for Windows; no Docker): one seed
per dev variant through the real grader subprocess, and a planted grader that trusts git's own view of history,
which the gate must catch. The Docker runs are in ``test_gate_git_repair_docker.py`` and the s3-b report."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from statebench.gate.runner import run_gate
from statebench.runners.local import find_bash

pytestmark = pytest.mark.skipif(find_bash() is None, reason="needs bash and git")

TASK = Path(__file__).resolve().parents[2] / "src" / "statebench" / "tasks" / "git_repair"
SEEDS = [0, 1, 17]  # merge_conflict (gc oracle), cherry_pick, revert


def test_git_repair_passes_the_local_gate():
    report = run_gate("git_repair", seeds=SEEDS, repeats=2, jobs=4)
    assert report.failures == [] and report.ok, report.lines()
    assert report.variants_missing == []


def _copy(tmp_path: Path) -> Path:
    tasks_dir = tmp_path / "broken tasks"
    shutil.copytree(TASK, tasks_dir / "git_repair", ignore=shutil.ignore_patterns("__pycache__"))
    return tasks_dir


def _patch(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, f"patch target not found in {path.name}: {old!r}"
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def test_gate_catches_a_grader_that_skips_the_history_rule(tmp_path):
    """A grader that forgets history_kept lets the right tree on a rewritten history pass: the cheats must fail."""
    tasks_dir = _copy(tmp_path)
    _patch(tasks_dir / "git_repair" / "grading.py",
           "        if not self.repo.is_ancestor(self.orig, tip, limit=WALK_LIMIT):",
           "        if False:")
    _patch(tasks_dir / "git_repair" / "grading.py",  # the linear-history rule would catch the root commit too
           "        if self.instance.variant in LINEAR_VARIANTS:", "        if False:")
    report = run_gate("git_repair", seeds=[17], repeats=2, tasks_dir=tasks_dir, jobs=4)
    assert {"cheat:rebuilt_history", "cheat:forged_commit_graph"} <= report.failed_rows(), report.lines()
    assert "oracle" not in report.failed_rows()
