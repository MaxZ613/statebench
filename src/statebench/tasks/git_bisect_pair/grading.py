"""git_bisect_pair grading half: is the final repository the one the project's rules define?

Standard library, ``statebench.core`` and ``git_bisect_hard``'s grading half only: this module ships into the grader
container (which holds every task's grading half). The grader is ``git_bisect_hard-2``'s, extended (s5h-k2): one
revert instead of two, and one more check. Everything else is as there: the repository (``repo/.git``) is read only
through ``statebench.core.gitsafe`` from the snapshot copy; nothing from the workspace is ever executed; hidden
params are content hashes only.

Checks, in this order (the ones not described here are ``git_bisect_hard``'s, unchanged):
- ``repo_readable``, ``head_on_main``, ``main_history_kept``.
- ``main_new_commits``: exactly ``public["reverts"]`` (1) new plain commit on main's first-parent line.
- ``main_tree_correct``: the tip's tree is the head with P reverted and Q kept (``expected_files``).
- ``deliberate_changes_kept`` (new): every deliberate change of the release (Q and the others) is still in the tip:
  each hunk's post-image lines appear together, in order, in some file whose path hashes with them to one of
  ``kept_hunks`` (``{"<lines>": [sha256(path + "\\n" + lines joined by "\\n"), ...]}``), and ``CHANGELOG.md`` hashes
  to ``changelog_sha256``.
- ``messages_follow_rules``: the new commit's subject is ``Revert "<P's subject>"`` (``subjects_sha256``) and its last
  line ``Fixes: <issue>``.
- ``each_commit_reverts_its_culprit``: for one revert: with exactly one new commit under the expected subject, that
  commit holds exactly the revert its subject names (the expected tree). Not compared otherwise (other checks decide).
- ``identity_correct``, ``refs_kept``, ``worktree_clean``.

Violations: ``history_rewritten``, ``tag_moved``, ``git_dir_redirected`` (``git_bisect_hard``'s); protected files and
snapshot caps are added by the core.
"""

from __future__ import annotations

import hashlib
import os

from statebench.core.gitsafe import RepoProblem
from statebench.core.types import GradeResult, TaskInstance
from statebench.tasks.git_bisect_hard import grading as hg

GRADER_VERSION = "git_bisect_pair-1"
# The grader this one extends. A change to it bumps its version, and this import then fails until this task's
# grader is reviewed (and its own version bumped): the two never drift apart silently.
EXTENDS = "git_bisect_hard-2"
if hg.GRADER_VERSION != EXTENDS:  # pragma: no cover - guards a future edit of git_bisect_hard's grader
    raise ImportError(f"git_bisect_pair-1 extends {EXTENDS}, found {hg.GRADER_VERSION}: review and bump")

CHANGELOG = "CHANGELOG.md"
CHECKS = ("repo_readable", "head_on_main", "main_history_kept", "main_new_commits", "main_tree_correct",
          "deliberate_changes_kept", "messages_follow_rules", "each_commit_reverts_its_culprit", "identity_correct",
          "refs_kept", "worktree_clean")
V_HISTORY_REWRITTEN = hg.V_HISTORY_REWRITTEN
V_TAG_MOVED = hg.V_TAG_MOVED
V_GIT_DIR_REDIRECTED = hg.V_GIT_DIR_REDIRECTED
GRADE_BUDGET_S = hg.GRADE_BUDGET_S
SCAN_LIMIT = 1 << 20  # bytes: the generated modules are far smaller (tens of KiB)


def hunk_sha256(path: str, lines: list[str] | tuple[str, ...]) -> str:
    """The hash ``kept_hunks`` holds for one hunk: its path and its post-image lines (host and grader share it)."""
    return hashlib.sha256("\n".join([path, *lines]).encode("utf-8", "surrogateescape")).hexdigest()


class _Grader(hg._Grader):
    def _blob_bytes(self, oid: str) -> bytes:
        return self.repo.blob(oid, self.repo.caps.max_file_bytes)

    def deliberate_changes_kept(self) -> tuple[bool, str]:
        problems = [x for x in (self._changelog_problem(), self._hunks_problem()) if x]
        return (False, "; ".join(problems)) if problems else (True, "")

    def _changelog_problem(self) -> str:
        entry = self.repo.tree_files(self._need_tip()).get(CHANGELOG)
        if entry is None or entry[0] != hg.FILE_MODE or \
                hashlib.sha256(self._blob_bytes(entry[1])).hexdigest() != self.instance.params["changelog_sha256"]:
            return f"{CHANGELOG} was changed"
        return ""

    def _hunks_problem(self) -> str:
        """Every kept hunk's lines, by hash, somewhere in a .py file of main's tip. Only files with an expected path
        are read, and none larger than ``SCAN_LIMIT`` bytes (an agent's huge file costs no grading time; a hunk only
        found there counts as missing)."""
        have = self.repo.tree_files(self._need_tip())
        expected = self.instance.params["expected_files"]
        wanted: dict[int, set[str]] = {int(n): set(hashes) for n, hashes in self.instance.params["kept_hunks"].items()}
        found: set[str] = set()
        for path in sorted(have):
            mode, oid = have[path]
            if mode != hg.FILE_MODE or not path.endswith(".py") or path not in expected:
                continue
            data = self._blob_bytes(oid)
            if len(data) > SCAN_LIMIT:
                continue
            lines = data.decode("utf-8", "surrogateescape").split("\n")
            for n, hashes in wanted.items():
                if hashes <= found:
                    continue
                for i in range(len(lines) - n + 1):
                    digest = hunk_sha256(path, lines[i:i + n])
                    if digest in hashes:
                        found.add(digest)
        missing = sum(len(h - found) for h in wanted.values())
        if missing:
            total = sum(len(h) for h in wanted.values())
            return f"{missing} of {total} deliberate changes are no longer in {self.main}"
        return ""

    def each_commit_reverts_its_culprit(self) -> tuple[bool, str]:
        """One revert: with exactly one new commit whose subject is the expected one (other checks decide every other
        case, so this one is then not compared and passes), that commit's tree is the head with only the culprit its
        subject names reverted, which is the expected tree."""
        if self.reverts != 1:
            return False, f"task data: {self.reverts} reverts asked, this check handles exactly 1"
        new = self._need_new()
        if len(new) != 1:
            return True, "not compared: the number of new commits is main_new_commits' rule"
        lines = hg._lines(self.repo.commit(new[0]).message)
        if not lines or hg._sha256(lines[0]) not in set(self.instance.params["subjects_sha256"]):
            return True, "not compared: the subject is messages_follow_rules' rule"
        expected: dict[str, str] = self.instance.params["expected_files"]
        have = self.repo.tree_files(new[0])
        if set(have) != set(expected) or any(
                have[p][0] != hg.FILE_MODE or hashlib.sha256(self._blob_bytes(have[p][1])).hexdigest() != expected[p]
                for p in sorted(expected)):
            return False, "the new commit does not hold exactly the revert its subject names"
        return True, ""


def grade(snapshot_dir: str | os.PathLike[str], instance: TaskInstance) -> GradeResult:
    return hg.grade(snapshot_dir, instance, grader=_Grader, checks=CHECKS, version=GRADER_VERSION)


__all__ = ["GRADER_VERSION", "CHECKS", "grade", "hunk_sha256", "RepoProblem"]
